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

from shalemaro.detect.result import (
    BAD,
    BAD_EXPOSURE,
    BLURRY,
    CUT_OFF,
    GOOD,
    MOVING,
    NO_BRICK,
    TOO_SMALL,
    DefectResult,
)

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
# A frame that cannot be judged (no brick, or a gate failed) comes back
# bad with its reason as ``defect_type`` (``result.SKIPPED``) and the
# threshold as score (finite, so it stays valid JSON for the HMI). The
# Inspector skips such frames; on its own it never sorts an unseen brick
# as good.

# Gates, as fusion_inspector.Stream.check (Marina's method, 7.1).
BRIGHTNESS = (25.0, 230.0)
"""Mean grey level a usable frame stays within."""
CLIP_DARK = 5
CLIP_BRIGHT = 250
MAX_CLIPPED_PERCENT = 20.0
MAX_MOTION_PERCENT = 0.5
"""Share of pixels that changed since the previous frame."""
MOTION_DIFF = 15
"""Grey-level change that counts a pixel as moved."""
MOTION_WIDTH = 160
"""Width the frame is shrunk to before comparing."""
EDGE_MARGIN_PX = 3
MIN_BOX_FRACTION = 0.02
"""Smallest box, as a share of the frame area."""
GREY_WEIGHTS = (0.114, 0.587, 0.299)
"""B, G, R weights of the grey level (as OpenCV)."""
PERCENT = 100.0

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
TORCH_BACKEND = "torch"
OPENVINO_BACKEND = "openvino"
DEFAULT_OV_PRECISION = "FP16"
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


@dataclass
class Gates:
    """The ``gates:`` of one ``fusion.yaml`` stream."""

    brightness: tuple[float, float] = BRIGHTNESS
    max_clipped: float = MAX_CLIPPED_PERCENT
    max_motion: float = MAX_MOTION_PERCENT
    edge_margin: int = EDGE_MARGIN_PX
    min_box: float = MIN_BOX_FRACTION
    min_sharpness: float | None = None

    @classmethod
    def from_stream(cls, stream: dict) -> "Gates":
        g = stream.get("gates") or {}
        lo, hi = g.get("brightness", BRIGHTNESS)
        sharp = g.get("min_sharpness")
        return cls(
            brightness=(float(lo), float(hi)),
            max_clipped=float(g.get("max_clipped", MAX_CLIPPED_PERCENT)),
            max_motion=float(g.get("max_motion", MAX_MOTION_PERCENT)),
            edge_margin=int(g.get("edge_margin", EDGE_MARGIN_PX)),
            min_box=float(g.get("min_box", MIN_BOX_FRACTION)),
            min_sharpness=None if sharp is None else float(sharp),
        )


def grey(frame_bgr: np.ndarray) -> np.ndarray:
    if frame_bgr.ndim == 2:
        return frame_bgr.astype(np.float32)
    weights = np.asarray(GREY_WEIGHTS, dtype=np.float32)
    return frame_bgr[..., :3].astype(np.float32) @ weights


def exposure_ok(gray: np.ndarray, gates: Gates) -> bool:
    lo, hi = gates.brightness
    clipped = ((gray <= CLIP_DARK) | (gray >= CLIP_BRIGHT)).mean() * PERCENT
    return lo <= float(gray.mean()) <= hi and clipped <= gates.max_clipped


def small_grey(gray: np.ndarray) -> np.ndarray:
    """The frame shrunk to about ``MOTION_WIDTH`` wide by block means."""
    step = max(1, gray.shape[1] // MOTION_WIDTH)
    rows, cols = gray.shape[0] // step, gray.shape[1] // step
    blocks = gray[: rows * step, : cols * step]
    return blocks.reshape(rows, step, cols, step).mean(axis=(1, 3))


def motion_percent(prev: np.ndarray | None, small: np.ndarray) -> float:
    if prev is None or prev.shape != small.shape:
        return 0.0
    return float((np.abs(small - prev) > MOTION_DIFF).mean() * PERCENT)


def box_inside(box: Box, width: int, height: int, margin: int) -> bool:
    """False when the box touches the image edge (brick cut off)."""
    x0, y0, x1, y1 = box
    return (
        x0 > margin
        and y0 > margin
        and x1 < width - 1 - margin
        and y1 < height - 1 - margin
    )


def box_big_enough(
    box: Box, width: int, height: int, min_fraction: float
) -> bool:
    x0, y0, x1, y1 = box
    return (x1 - x0) * (y1 - y0) >= min_fraction * width * height


def _openvino_models(
    stream_cfg: dict, settings: StreamSettings, base: Path, device: str
) -> tuple[Any, Any, str]:
    from shalemaro.detect.fusion_ov import (
        OvScorer,
        OvYoloFinder,
        find_xml,
        make_core,
    )

    precision = str(stream_cfg.get("precision", DEFAULT_OV_PRECISION))
    yolo_root = resolve(stream_cfg["yolo_ir"], base)
    anomaly_root = resolve(stream_cfg["anomaly_ir"], base)
    core = make_core(anomaly_root.parent)
    yolo_xml, _ = find_xml(yolo_root, precision)
    anomaly_xml, precision = find_xml(anomaly_root, precision)
    finder = OvYoloFinder(
        yolo_xml,
        core,
        device.upper(),
        settings.conf,
        settings.iou,
        settings.max_det,
    )
    scorer = OvScorer(anomaly_xml, core, device.upper())
    return finder, scorer, precision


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
        gates: Gates | None = None,
        sharpness: Callable[[np.ndarray], float] | None = None,
    ) -> None:
        self.finder = finder
        self.gates = gates or Gates()
        self.sharpness = sharpness
        """Sharpness of a grey crop (Marina's ``sharpness``); None skips
        the blur gate."""
        self.prev_small: np.ndarray | None = None
        self.scorer = scorer
        self.crop_fn = crop_fn
        self.settings = settings
        self.mean = mean
        self.std = std
        self.threshold = threshold
        self.device = "CPU"
        self.precision = PRECISION
        self.last_crop: np.ndarray | None = None

    @classmethod
    def from_config(
        cls,
        config_path: Path,
        stream: str = DEFAULT_STREAM,
        device: str = "CPU",
        backend: str | None = None,
    ) -> "FusionDetector":
        """Load YOLO, the anomaly model and the calibration of one stream
        of ``fusion.yaml``. ``backend: openvino`` needs only ``openvino``
        and cv2 and runs on ``device``; ``torch`` needs the Anomalib
        environment and runs on CPU."""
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
        backend = backend or str(stream_cfg.get("backend", TORCH_BACKEND))
        precision = PRECISION
        if backend == OPENVINO_BACKEND:
            finder, scorer, precision = _openvino_models(
                stream_cfg, settings, base, device
            )
        elif backend == TORCH_BACKEND:
            scorer = module.AnomalyModel(
                anomaly["model"],
                str(resolve(anomaly["ckpt"], base)),
                TORCH_DEVICES["CPU"],
            )
            finder = _YoloFinder(resolve(stream_cfg["yolo"], base), settings)
        else:
            raise ValueError(f"stream {stream!r}: backend {backend!r}")
        calib_path = resolve(cfg.get("calibration"), base)
        calib: dict = {}
        if calib_path is not None and calib_path.is_file():
            calib = json.loads(calib_path.read_text()).get(stream, {})
        fusion = cfg.get("fusion") or {}
        detector = cls(
            finder,
            scorer,
            crop_function(module, settings.crop_mode),
            settings,
            mean=float(calib.get("mean", 0.0)),
            std=float(calib.get("std", 1.0)),
            threshold=float(fusion.get("threshold", DEFAULT_THRESHOLD)),
            gates=Gates.from_stream(stream_cfg),
            sharpness=lambda crop: module.sharpness(grey(crop)),
        )
        detector.precision = precision
        if backend == OPENVINO_BACKEND:
            detector.device = device.upper()
        return detector

    def _result(self, label: str, score: float, **kw: Any) -> DefectResult:
        return DefectResult(
            label=label,
            score=score,
            threshold=self.threshold,
            camera=CAMERA,
            model=MODEL_NAME.format(anomaly=self.settings.anomaly),
            device=self.device,
            precision=self.precision,
            **kw,
        )

    def _skipped(
        self, reason: str, brick: str | None, start: float, **kw: Any
    ) -> DefectResult:
        self.last_crop = kw.pop("crop", None)
        return self._result(
            BAD,
            self.threshold,
            brick=brick,
            defect_type=reason,
            latency_ms=(time.perf_counter() - start) * MS_PER_S,
            **kw,
        )

    def infer(self, crop_bgr: np.ndarray, brick: str | None) -> DefectResult:
        """One frame through the gates, YOLO, the crop and the model, in
        the order of ``fusion_inspector.Stream.check``."""
        start = time.perf_counter()
        gates = self.gates
        gray = grey(crop_bgr)
        if not exposure_ok(gray, gates):
            return self._skipped(BAD_EXPOSURE, brick, start)
        small = small_grey(gray)
        motion = motion_percent(self.prev_small, small)
        self.prev_small = small
        boxes, confs = self.finder.find(crop_bgr)
        k = pick_box(boxes, confs, self.settings.pick)
        if k is None:
            return self._skipped(NO_BRICK, brick, start)
        box: Box = tuple(float(v) for v in boxes[k][:4])
        height, width = gray.shape[:2]
        xywh = xyxy_to_xywh(box)
        if not box_inside(box, width, height, gates.edge_margin):
            return self._skipped(CUT_OFF, brick, start, box=xywh)
        if not box_big_enough(box, width, height, gates.min_box):
            return self._skipped(TOO_SMALL, brick, start, box=xywh)
        if motion > gates.max_motion:
            return self._skipped(MOVING, brick, start, box=xywh)
        crop = self.crop_fn(
            crop_bgr, box, self.settings.pad, self.settings.crop_size
        )
        if (
            gates.min_sharpness is not None
            and self.sharpness is not None
            and self.sharpness(crop) < gates.min_sharpness
        ):
            return self._skipped(BLURRY, brick, start, box=xywh, crop=crop)
        self.last_crop = crop
        z = z_score(self.scorer.score(crop), self.mean, self.std)
        return self._result(
            verdict(z, self.threshold),
            z,
            brick=brick,
            box=xywh,
            latency_ms=(time.perf_counter() - start) * MS_PER_S,
        )

    def set_device(self, device: str) -> bool:
        """CPU, GPU or NPU on OpenVINO (both models move, live); CPU only
        on torch."""
        device = device.upper()
        movers = [
            m
            for m in (self.finder, self.scorer)
            if callable(getattr(m, "set_device", None))
        ]
        if movers:
            if not all(m.set_device(device) for m in movers):
                return False
        elif device not in TORCH_DEVICES:
            return False
        self.device = device
        return True
