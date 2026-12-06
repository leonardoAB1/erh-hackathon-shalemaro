"""The Identify and Inspect half of the ``Cell``, on the inspect camera.

``Inspector`` takes a frame source (a callable that returns the latest
inspect camera frame, BGR) and a detector. It crops the configured ROI
(optionally putting the brick on the flat grey background of the training
crops) and answers ``identify()`` and ``inspect(brick)`` with the ``Cell``
signatures, so the integrator composes the full ``Cell`` from it and the
survey and grasp parts.

``[inspect]`` in ``station.toml``::

    [inspect]
    roi = [x, y, width, height]  # pixels in the inspect frame; omit = all
    device = "NPU"
    precision = "FP16"
    model = "patchcore"
    default_brick = "red_short"  # model for an unknown brick; omit = fault
    min_confidence = 0.5
    isolate = false  # grey background and reframing like the dataset crops
    frames = 1            # frames per inspection; the brick gets the highest
    frame_interval_s = 0.1  # score of the judged ones (Marina's method).
                            # A model's own ``frames`` option wins.
    backend = "openvino"  # or "fusion": Marina's YOLO + Anomalib checkpoint
    # relative to code/
    fusion_config = "models/anomaly_detection/fusion_inspector/configs/\
fusion.yaml"
    fusion_stream = "inspection"
    fusion_python = "~/anomalib-env/bin/python"  # run it in a worker
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from shalemaro.detect.identify import (
    IDENTIFY_MIN_CONFIDENCE,
    identify_candidates,
    isolate_brick,
)
from shalemaro.detect.layout import DEFAULT_MODEL, DEFAULT_PRECISION
from shalemaro.detect.result import SKIPPED, DefectResult

CROP_SIZE = 224
"""Side of the lego-t1-dataset crops the models were trained on."""
CROP_BACKGROUND = 128
"""Grey the dataset crops put behind the brick."""
CROP_MARGIN = 0.2
"""Space around the brick, as a share of its larger side."""
INSPECT_SECTION = "inspect"
CAMERA = "inspect"
OPENVINO_BACKEND = "openvino"
FUSION_BACKEND = "fusion"

FrameSource = Callable[[], np.ndarray | None]
Roi = tuple[int, int, int, int]


class Detector(Protocol):
    def infer(
        self, crop_bgr: np.ndarray, brick: str | None
    ) -> DefectResult: ...

    def set_device(self, device: str) -> bool: ...


class NoFrameError(RuntimeError):
    """The inspect camera gave no frame."""


def crop_roi(frame: np.ndarray, roi: Roi | None) -> np.ndarray:
    """The ROI of the frame, clipped to it; the whole frame without one."""
    if roi is None:
        return frame
    x, y, width, height = roi
    rows, cols = frame.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(cols, x + width), min(rows, y + height)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"ROI {roi} lies outside the {cols}x{rows} frame")
    return frame[y0:y1, x0:x1]


@dataclass
class InspectSettings:
    roi: Roi | None = None
    device: str = "NPU"
    precision: str = DEFAULT_PRECISION
    model: str = DEFAULT_MODEL
    default_brick: str | None = None
    min_confidence: float = IDENTIFY_MIN_CONFIDENCE
    isolate: bool = False
    """Grey out the background and reframe the brick like the dataset
    crops. Off by default: on the dataset's own test crops it changed the
    PatchCore F1 (red_long 0.89 -> 1.00, red_short 0.75 -> 0.57), so turn
    it on only once the station's raw ROI crops are checked against it."""
    backend: str = OPENVINO_BACKEND
    fusion_config: str | None = None
    fusion_stream: str = "inspection"
    frames: int = 1
    """Frames per inspection, unless the detector has its own ``frames``
    (a ``[models.anomaly]`` option). Frames the detector could not judge
    (no brick, a failed gate) are skipped; the brick gets the highest
    score of the rest."""
    frame_interval_s: float = 0.1
    fusion_backend: str | None = None
    """``openvino`` or ``torch``; None uses the stream's own in
    ``fusion.yaml``."""
    fusion_python: str | None = None
    """Python of the Anomalib environment; set, the detector runs there in
    a worker (``detect.fusion_worker``)."""
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_config(cls, raw: dict) -> "InspectSettings":
        """From the whole station.toml dict (``CellConfig.raw``)."""
        section = dict(raw.get(INSPECT_SECTION, {}))
        roi = section.pop("roi", None)
        known = {
            k: section.pop(k)
            for k in list(section)
            if k in cls.__dataclass_fields__
        }
        return cls(
            roi=tuple(int(v) for v in roi) if roi else None,
            extra=section,
            **known,
        )


class Inspector:
    """Identify and Inspect on the inspect camera crop."""

    def __init__(
        self,
        frame_source: FrameSource,
        detector: Detector,
        settings: InspectSettings | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.frame_source = frame_source
        self.sleep = sleep
        self.detector = detector
        self.settings = settings or InspectSettings()
        self.last_crop: np.ndarray | None = None
        self.last_confidence: float = 0.0
        self.last_result: DefectResult | None = None

    def crop(self) -> np.ndarray:
        """The inspect crop, prepared as the models were trained."""
        frame = self.frame_source()
        if frame is None:
            raise NoFrameError("no frame from the inspect camera")
        crop = crop_roi(frame, self.settings.roi)
        if self.settings.isolate:
            isolated = isolate_brick(
                crop, CROP_SIZE, CROP_BACKGROUND, CROP_MARGIN
            )
            if isolated is not None:
                crop = isolated
        self.last_crop = crop
        return crop

    def identify(self) -> str | None:
        """Brick type of the held block, None if unknown."""
        crop = self.crop()
        candidates = identify_candidates(crop, CAMERA)
        if not candidates:
            self.last_confidence = 0.0
            return None
        brick, confidence = candidates[0]
        self.last_confidence = confidence
        if confidence < self.settings.min_confidence:
            return None
        return brick

    def inspect(self, brick: str | None) -> DefectResult:
        """The brick's result over ``frames`` frames: the highest score of
        the judged frames, or the last skipped one if none was judged
        (labelled bad, so an unseen brick never passes)."""
        best: tuple[DefectResult, np.ndarray] | None = None
        last: tuple[DefectResult, np.ndarray] | None = None
        frames = getattr(self.detector, "frames", None)
        count = max(1, int(frames or self.settings.frames))
        for i in range(count):
            if i:
                self.sleep(self.settings.frame_interval_s)
            crop = self.crop()
            result = self.detector.infer(crop, brick)
            last = (result, crop)
            if result.defect_type in SKIPPED:
                continue
            if best is None or result.score > best[0].score:
                best = (result, crop)
        # latency_ms stays the model's own, per frame; the orchestrator's
        # step timer measures the whole inspection.
        result, crop = best or last
        self.last_crop = crop
        self.last_result = result
        save_heatmap(crop, result)
        return result

    def set_device(self, device: str) -> bool:
        return self.detector.set_device(device)


HEATMAPS_DIR = "heatmaps"


def save_heatmap(crop: np.ndarray, result: DefectResult) -> Path | None:
    """Keep this inspection: the crop beside its heatmap, as a JPEG in
    ``$SHALEMARO_DATA_DIR/heatmaps``, named by time, camera, brick, label
    and score. Never stops the inspection: any error returns None."""
    try:
        import cv2

        from shalemaro.bench.paths import data_dir
        from shalemaro.detect.anomalib_ov import draw_heatmap

        heat = draw_heatmap(crop, result)
        if heat.shape != crop.shape:
            heat = cv2.resize(heat, (crop.shape[1], crop.shape[0]))
        folder = data_dir() / HEATMAPS_DIR
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%S")
        brick = result.brick or "unknown"
        name = (
            f"{stamp}-{result.camera}-{brick}-{result.label}"
            f"-{result.score:.3f}.jpg"
        )
        path = folder / name
        cv2.imwrite(str(path), np.hstack([crop, heat]))
        return path
    except Exception:  # noqa: BLE001 - saving must never stop the cell
        return None


def build_inspector(
    raw_config: dict,
    frame_source: FrameSource,
    models_dir: Path | None = None,
    core: Any = None,
) -> Inspector:
    """An Inspector with the configured detector, from station.toml."""
    settings = InspectSettings.from_config(raw_config)
    if settings.backend == FUSION_BACKEND:
        settings.isolate = False  # YOLO finds the brick in the raw ROI
        return Inspector(frame_source, fusion_detector(settings), settings)
    if settings.backend != OPENVINO_BACKEND:
        raise ValueError(f"unknown inspect backend {settings.backend!r}")
    from shalemaro.detect.anomalib_ov import OpenVinoDetector

    detector = OpenVinoDetector(
        models_dir,
        camera=CAMERA,
        device=settings.device,
        precision=settings.precision,
        model=settings.model,
        default_brick=settings.default_brick,
        core=core,
    )
    return Inspector(frame_source, detector, settings)


def fusion_detector(settings: InspectSettings) -> Detector:
    """Marina's YOLO + Anomalib stream, from ``fusion_config``."""
    from shalemaro.detect.fusion import FusionDetector

    if not settings.fusion_config:
        raise ValueError("backend 'fusion' needs [inspect] fusion_config")
    if settings.fusion_python:
        from shalemaro.detect.fusion_worker import FusionWorkerDetector

        return FusionWorkerDetector(
            settings.fusion_python,
            settings.fusion_config,
            settings.fusion_stream,
            backend=settings.fusion_backend,
        )
    return FusionDetector.from_config(
        Path(settings.fusion_config),
        settings.fusion_stream,
        backend=settings.fusion_backend,
    )
