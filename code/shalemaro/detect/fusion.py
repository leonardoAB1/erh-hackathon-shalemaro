"""Marina's YOLO plus Anomalib checkpoint as a ``Detector`` for the cell.

One stream of ``models/anomaly_detection/fusion_inspector`` (the inspection
camera by default): YOLO finds the brick in the inspect ROI, the square crop
around its box goes to that camera's Anomalib model, and the raw score
becomes a z-score with the good-brick mean and spread from ``calib.json``.
The z-score against the fusion threshold gives the ``DefectResult``, with
the same rule as her ``FusionInspector.decide``: bad when z >= threshold.

Her script is the single source of the crop and the model wrapper: it is
loaded by path, never copied. It needs the station's Anomalib environment
(torch, anomalib, ultralytics, cv2, pyyaml), so every heavy import happens
in ``from_config``.

``[inspect]`` in ``station.toml``::

    backend = "fusion"
    # relative to code/
    fusion_config = "models/anomaly_detection/fusion_inspector/configs/\
fusion.yaml"
    # fusion_stream = "inspection"  # stream of fusion.yaml to run

A relative ``fusion_config`` is relative to ``code/``. Paths inside
``fusion.yaml`` (weights, checkpoints, calibration) may use ``~``; relative
ones are resolved against the folder that holds it.
"""

import importlib.util
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol

import numpy as np

from shalemaro.detect.result import BAD, GOOD, DefectResult

CODE_DIR = Path(__file__).resolve().parents[2]
FUSION_SCRIPT = (
    CODE_DIR
    / "models"
    / "anomaly_detection"
    / "fusion_inspector"
    / "cameras"
    / "fusion_inspector.py"
)
DEFAULT_STREAM = "inspection"
CAMERA = "inspect"
MODEL_NAME = "yolo+{anomaly}"
NO_BRICK = "no_brick"
"""``defect_type`` when YOLO finds nothing: never sort an unseen brick as
good. The score is then the threshold itself (finite, so it stays valid
JSON for the HMI)."""

DEFAULT_THRESHOLD = 3.0
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.45
DEFAULT_IMGSZ = 640
DEFAULT_MAX_DET = 1
MASKED = "masked"
SQUARE = "square"
CROP_FUNCTIONS = {MASKED: "masked_crop", SQUARE: "square_crop"}
"""``crop.mode`` -> function of ``fusion_inspector.py``. ``masked`` is the
crop the released checkpoints were trained on (``anomalib/crop.py``)."""
DEFAULT_CROP_MODE = MASKED
DEFAULT_PADS = {MASKED: 0.05, SQUARE: 0.10}
DEFAULT_CROP_SIZE = 256
STD_FLOOR = 1e-6
"""Smallest spread of good scores, so a bad calibration cannot divide by
zero (the same floor as ``fusion_inspector.Stream``)."""
PICK_LARGEST = "largest"
MS_PER_S = 1e3

TORCH_DEVICES = {"CPU": "cpu"}
"""Station device -> torch device. GPU and NPU need the OpenVINO export."""
PRECISION = "FP32"

Box = tuple[float, float, float, float]
CropFn = Callable[[np.ndarray, Box, float, int], np.ndarray]


class BrickFinder(Protocol):
    def find(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Boxes (N x 4, x0 y0 x1 y1 pixels) and their confidences (N)."""
        ...


class Scorer(Protocol):
    def score(self, crop_bgr: np.ndarray) -> float: ...


def z_score(raw: float, mean: float, std: float) -> float:
    """Raw anomaly score in units of the good-brick spread."""
    return (raw - mean) / max(std, STD_FLOOR)


def verdict(z: float, threshold: float) -> str:
    """Bad at or above the threshold, as ``FusionInspector.decide``."""
    return BAD if z >= threshold else GOOD


def pick_box(boxes: np.ndarray, confs: np.ndarray, pick: str) -> int | None:
    """Index of the most confident box, or the largest with ``largest``."""
    if len(boxes) == 0:
        return None
    if pick == PICK_LARGEST:
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return int(np.argmax(areas))
    return int(np.argmax(confs))


def xyxy_to_xywh(box: Box) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    return (round(x0), round(y0), round(x1 - x0), round(y1 - y0))


def load_fusion_module(path: Path = FUSION_SCRIPT) -> ModuleType:
    """Marina's ``fusion_inspector.py``, loaded by path."""
    spec = importlib.util.spec_from_file_location("fusion_inspector", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def crop_function(module: Any, mode: str) -> CropFn:
    """The crop of ``fusion_inspector.py`` for ``crop.mode``."""
    return getattr(module, CROP_FUNCTIONS[mode])


def resolve(path: str | None, base: Path) -> Path | None:
    if path is None:
        return None
    p = Path(path).expanduser()
    return p if p.is_absolute() else base / p


@dataclass
class StreamSettings:
    """The parts of one ``fusion.yaml`` stream the detector uses."""

    conf: float = DEFAULT_CONF
    iou: float = DEFAULT_IOU
    imgsz: int = DEFAULT_IMGSZ
    max_det: int = DEFAULT_MAX_DET
    pick: str = "conf"
    crop_mode: str = DEFAULT_CROP_MODE
    pad: float = DEFAULT_PADS[DEFAULT_CROP_MODE]
    crop_size: int = DEFAULT_CROP_SIZE
    anomaly: str = ""

    @classmethod
    def from_stream(cls, stream: dict) -> "StreamSettings":
        crop = stream.get("crop") or {}
        mode = str(crop.get("mode", DEFAULT_CROP_MODE))
        if mode not in CROP_FUNCTIONS:
            raise ValueError(
                f"crop mode {mode!r}: one of {list(CROP_FUNCTIONS)}"
            )
        anomaly = stream.get("anomaly") or {}
        return cls(
            conf=float(stream.get("conf", DEFAULT_CONF)),
            iou=float(stream.get("iou", DEFAULT_IOU)),
            imgsz=int(stream.get("imgsz", DEFAULT_IMGSZ)),
            max_det=int(stream.get("max_det", DEFAULT_MAX_DET)),
            pick=str(stream.get("pick", "conf")),
            crop_mode=mode,
            pad=float(crop.get("pad", DEFAULT_PADS[mode])),
            crop_size=int(crop.get("size", DEFAULT_CROP_SIZE)),
            anomaly=str(anomaly.get("model", "")),
        )


class _YoloFinder:
    def __init__(self, weights: Path, settings: StreamSettings) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.settings = settings
        self.device = TORCH_DEVICES["CPU"]

    def find(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = self.settings
        res = self.model.predict(
            frame,
            conf=s.conf,
            iou=s.iou,
            max_det=s.max_det,
            imgsz=s.imgsz,
            device=self.device,
            verbose=False,
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return np.zeros((0, 4)), np.zeros(0)
        return res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()


class FusionDetector:
    """One fusion stream as the cell's ``Detector``."""

    def __init__(
        self,
        finder: BrickFinder,
        scorer: Scorer,
        crop_fn: CropFn,
        settings: StreamSettings,
        mean: float = 0.0,
        std: float = 1.0,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self.finder = finder
        self.scorer = scorer
        self.crop_fn = crop_fn
        self.settings = settings
        self.mean = mean
        self.std = std
        self.threshold = threshold
        self.device = "CPU"
        self.last_crop: np.ndarray | None = None

    @classmethod
    def from_config(
        cls, config_path: Path, stream: str = DEFAULT_STREAM
    ) -> "FusionDetector":
        """Load YOLO, the Anomalib checkpoint and the calibration of one
        stream of ``fusion.yaml``. Station environment only."""
        import yaml

        config_path = resolve(str(config_path), CODE_DIR)
        base = config_path.parent
        cfg = yaml.safe_load(config_path.read_text())
        stream_cfg = cfg["streams"][stream]
        anomaly = stream_cfg.get("anomaly")
        if not anomaly:
            raise ValueError(f"stream {stream!r} has no anomaly model")
        settings = StreamSettings.from_stream(stream_cfg)
        module = load_fusion_module()
        scorer = module.AnomalyModel(
            anomaly["model"],
            str(resolve(anomaly["ckpt"], base)),
            TORCH_DEVICES["CPU"],
        )
        finder = _YoloFinder(resolve(stream_cfg["yolo"], base), settings)
        calib_path = resolve(cfg.get("calibration"), base)
        calib: dict = {}
        if calib_path is not None and calib_path.is_file():
            calib = json.loads(calib_path.read_text()).get(stream, {})
        fusion = cfg.get("fusion") or {}
        return cls(
            finder,
            scorer,
            crop_function(module, settings.crop_mode),
            settings,
            mean=float(calib.get("mean", 0.0)),
            std=float(calib.get("std", 1.0)),
            threshold=float(fusion.get("threshold", DEFAULT_THRESHOLD)),
        )

    def _result(self, label: str, score: float, **kw: Any) -> DefectResult:
        return DefectResult(
            label=label,
            score=score,
            threshold=self.threshold,
            camera=CAMERA,
            model=MODEL_NAME.format(anomaly=self.settings.anomaly),
            device=self.device,
            precision=PRECISION,
            **kw,
        )

    def infer(self, crop_bgr: np.ndarray, brick: str | None) -> DefectResult:
        start = time.perf_counter()
        boxes, confs = self.finder.find(crop_bgr)
        k = pick_box(boxes, confs, self.settings.pick)
        if k is None:
            self.last_crop = None
            return self._result(
                BAD,
                self.threshold,
                brick=brick,
                defect_type=NO_BRICK,
                latency_ms=(time.perf_counter() - start) * MS_PER_S,
            )
        box: Box = tuple(float(v) for v in boxes[k][:4])
        crop = self.crop_fn(
            crop_bgr, box, self.settings.pad, self.settings.crop_size
        )
        self.last_crop = crop
        z = z_score(self.scorer.score(crop), self.mean, self.std)
        return self._result(
            verdict(z, self.threshold),
            z,
            brick=brick,
            box=xyxy_to_xywh(box),
            latency_ms=(time.perf_counter() - start) * MS_PER_S,
        )

    def set_device(self, device: str) -> bool:
        """Only CPU: GPU and NPU come with the OpenVINO export."""
        if device.upper() not in TORCH_DEVICES:
            return False
        self.device = device.upper()
        return True
