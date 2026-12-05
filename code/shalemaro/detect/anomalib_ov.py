"""Anomalib inference with OpenVINO, one model per (camera, brick).

``OpenVinoDetector.infer(crop, brick)`` turns one crop into the
``DefectResult`` the policy layer reads. Models load lazily from the IR
tree that ``shalemaro.detect.export`` writes (see ``layout``), are
reshaped to a static batch of one (the NPU needs static shapes) and are
compiled on the configured device. ``set_device`` recompiles them live,
for the HMI's device switch.

Anomalib 2 exports the post-processing into the graph: ``pred_score`` and
``anomaly_map`` come out already normalised, with the threshold at 0.5.
An IR without them (raw scores) is normalised here with the threshold and
min/max that the export wrote to ``metadata.json``, the same way
Anomalib's ``PostProcessor`` does.

Plain ``openvino`` runs it, so it works in Studio's venv, which has
OpenVINO but not Anomalib. Anomalib's ``OpenVINOInferencer`` does the same
pre-processing (RGB, 0..1, NCHW) but neither resizes to the model input nor
makes the shape static, which the NPU needs.
"""

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from shalemaro.detect.layout import (
    DEFAULT_MODEL,
    DEFAULT_PRECISION,
    METADATA_FILE,
    PRECISIONS,
    XML_FILE,
    brick_from_folder,
    check_precision,
    default_models_dir,
    exported_bricks,
    ir_dir,
)
from shalemaro.detect.result import BAD, GOOD, DefectResult

NORMALISED_THRESHOLD = 0.5
"""Anomalib's normalisation puts the threshold at 0.5."""
SCORE_OUTPUT = "pred_score"
MAP_OUTPUT = "anomaly_map"
BOX_PEAK_FRACTION = 0.8
"""For a bad block whose map stays under the threshold, the box covers the
pixels above this share of the map's peak."""
UNKNOWN_DEFECT = "unknown"
MS_PER_S = 1e3
PIXEL_MAX = 255.0
CACHE_SUBDIR = ".ov_cache"
"""Compiled-model cache, so the NPU compiles once per model."""
VIRTUAL_DEVICES = ("AUTO", "HETERO", "MULTI", "BATCH")
HEATMAP_ALPHA = 0.45
TEXT_SCALE = 0.5
TEXT_ORIGIN = (6, 18)
BOX_THICKNESS = 2
BAD_BGR = (0, 0, 255)
GOOD_BGR = (0, 200, 0)


class ModelNotFoundError(LookupError):
    """No IR for the brick and no default model to fall back to."""


def normalise(
    raw: np.ndarray | float,
    threshold: float,
    low: float,
    high: float,
) -> np.ndarray:
    """Min-max normalisation around the threshold, as Anomalib does it.

    The threshold maps to 0.5 and the training range to a span of one,
    clipped to 0..1. A NaN threshold (Anomalib's pixel threshold when the
    training set has no masks) is the middle of the range.
    """
    values = np.asarray(raw, dtype=np.float32)
    if math.isnan(threshold):
        threshold = (low + high) / 2
    span = high - low
    if span == 0:
        return np.where(
            values > threshold,
            1.0,
            np.where(values < threshold, 0.0, NORMALISED_THRESHOLD),
        ).astype(np.float32)
    out = (values - threshold) / span + NORMALISED_THRESHOLD
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def preprocess(crop_bgr: np.ndarray, height: int, width: int) -> np.ndarray:
    """BGR crop -> 1x3xHxW float32 RGB in 0..1."""
    import cv2

    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    chw = resized.astype(np.float32).transpose(2, 0, 1) / PIXEL_MAX
    return chw[np.newaxis]


def box_from_map(
    anomaly_map: np.ndarray, threshold: float
) -> tuple[int, int, int, int] | None:
    """x, y, width, height around the pixels above the threshold, or around
    the hottest pixels when none is."""
    hot = anomaly_map > threshold
    if not hot.any():
        peak = float(anomaly_map.max())
        if peak <= 0:
            return None
        hot = anomaly_map >= peak * BOX_PEAK_FRACTION
    ys, xs = np.nonzero(hot)
    x0, y0 = int(xs.min()), int(ys.min())
    return x0, y0, int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1


def named_outputs(result: Any) -> dict[str, np.ndarray]:
    """Output name -> array, from an OpenVINO result or a plain dict."""
    outputs: dict[str, np.ndarray] = {}
    for key, value in result.items():
        names = key.get_names() if hasattr(key, "get_names") else {str(key)}
        for name in names:
            outputs[name] = np.asarray(value)
    return outputs


def to_result(
    outputs: dict[str, np.ndarray],
    metadata: dict,
    crop_hw: tuple[int, int],
    **fields: Any,
) -> DefectResult:
    """A ``DefectResult`` from the model outputs of one crop.

    ``outputs`` holds ``pred_score`` and ``anomaly_map``. They are taken as
    normalised unless ``metadata`` says ``"normalised": false``, in which
    case they are normalised with its thresholds and min/max.
    """
    import cv2

    score = np.asarray(outputs[SCORE_OUTPUT]).reshape(-1)[0]
    amap = outputs.get(MAP_OUTPUT)
    if not metadata.get("normalised", True):
        score = normalise(
            score,
            metadata["image_threshold"],
            metadata["image_min"],
            metadata["image_max"],
        )
        if amap is not None:
            amap = normalise(
                amap,
                metadata.get("pixel_threshold", math.nan),
                metadata["pixel_min"],
                metadata["pixel_max"],
            )
    score = float(score)
    threshold = NORMALISED_THRESHOLD
    label = BAD if score > threshold else GOOD
    mask = None
    box = None
    if amap is not None:
        amap = np.asarray(amap, dtype=np.float32).squeeze()
        height, width = crop_hw
        mask = cv2.resize(amap, (width, height), interpolation=cv2.INTER_LINEAR)
        if label == BAD:
            box = box_from_map(mask, threshold)
    return DefectResult(
        label=label,
        score=score,
        threshold=threshold,
        defect_type=UNKNOWN_DEFECT if label == BAD else None,
        mask=mask,
        box=box,
        **fields,
    )


def dim_length(dim: Any) -> int:
    """An int or an OpenVINO ``Dimension`` (static) as an int."""
    return int(dim.get_length()) if hasattr(dim, "get_length") else int(dim)


def device_available(device: str, available: list[str]) -> bool:
    """``GPU`` matches ``GPU.0``; AUTO, HETERO and friends always pass."""
    if device.split(":")[0] in VIRTUAL_DEVICES:
        return True
    families = {d.split(".")[0] for d in available}
    return device in available or device.split(".")[0] in families


@dataclass
class _Loaded:
    brick: str
    precision: str
    xml: Path
    metadata: dict
    input_name: str
    input_hw: tuple[int, int]
    model: Any
    compiled: Any


class OpenVinoDetector:
    """Anomalib IR per (camera, brick) on one OpenVINO device."""

    def __init__(
        self,
        models_dir: Path | None = None,
        camera: str = "inspect",
        device: str = "NPU",
        precision: str = DEFAULT_PRECISION,
        model: str = DEFAULT_MODEL,
        default_brick: str | None = None,
        core: Any = None,
    ) -> None:
        self.models_dir = Path(models_dir or default_models_dir())
        self.camera = camera
        self.device = device
        self.precision = check_precision(precision)
        self.model = model
        self.default_brick = default_brick
        self._core = core
        self._loaded: dict[str, _Loaded] = {}

    @property
    def core(self) -> Any:
        if self._core is None:
            import openvino as ov

            self._core = ov.Core()
            try:
                cache = self.models_dir / CACHE_SUBDIR
                cache.mkdir(parents=True, exist_ok=True)
                self._core.set_property({"CACHE_DIR": str(cache)})
            except (OSError, RuntimeError):
                pass  # a cache is an optimisation only
        return self._core

    @property
    def name(self) -> str:
        return f"anomalib-{self.model}"

    def available_devices(self) -> list[str]:
        return list(self.core.available_devices)

    def available_bricks(self) -> list[str]:
        found: set[str] = set()
        for precision in PRECISIONS:
            found.update(
                exported_bricks(
                    self.models_dir, self.camera, self.model, precision
                )
            )
        return sorted(found)

    def _precisions(self) -> list[str]:
        """The configured precision first, then the others."""
        rest = [p for p in PRECISIONS if p != self.precision]
        return [self.precision, *rest]

    def _find_ir(self, brick: str) -> tuple[Path, str] | None:
        for precision in self._precisions():
            folder = ir_dir(
                self.models_dir, self.camera, self.model, brick, precision
            )
            if (folder / XML_FILE).is_file():
                return folder / XML_FILE, precision
        return None

    def resolve_brick(self, brick: str | None) -> str:
        """The brick whose model runs: the asked one, else the default."""
        if brick is not None:
            brick = brick_from_folder(brick)
            if brick in self._loaded or self._find_ir(brick):
                return brick
        if self.default_brick and self._find_ir(self.default_brick):
            return self.default_brick
        raise ModelNotFoundError(
            f"no {self.model} model for brick {brick!r} on camera "
            f"{self.camera!r} in {self.models_dir}, and no default brick. "
            f"Exported: {self.available_bricks() or 'none'}. Export with "
            "python -m shalemaro.detect.export"
        )

    def _compile(self, model: Any, device: str) -> Any:
        return self.core.compile_model(model, device)

    def load(self, brick: str) -> _Loaded:
        if brick in self._loaded:
            return self._loaded[brick]
        found = self._find_ir(brick)
        if found is None:
            raise ModelNotFoundError(f"no IR for {brick!r}")
        xml, precision = found
        metadata_path = xml.parent / METADATA_FILE
        metadata = (
            json.loads(metadata_path.read_text())
            if metadata_path.is_file()
            else {}
        )
        model = self.core.read_model(str(xml))
        port = model.inputs[0]
        input_name = port.get_any_name()
        shape = metadata.get("input_size") or [
            dim_length(d) for d in list(port.get_partial_shape())[-2:]
        ]
        height, width = int(shape[0]), int(shape[1])
        model.reshape({input_name: [1, 3, height, width]})
        loaded = _Loaded(
            brick=brick,
            precision=precision,
            xml=xml,
            metadata=metadata,
            input_name=input_name,
            input_hw=(height, width),
            model=model,
            compiled=self._compile(model, self.device),
        )
        self._loaded[brick] = loaded
        return loaded

    def set_device(self, device: str) -> bool:
        """Recompiles every loaded model on ``device``. On any failure the
        old device stays and the answer is False."""
        if not device_available(device, self.available_devices()):
            return False
        try:
            compiled = {
                brick: self._compile(item.model, device)
                for brick, item in self._loaded.items()
            }
        except RuntimeError:
            return False
        for brick, item in compiled.items():
            self._loaded[brick].compiled = item
        self.device = device
        return True

    def infer(self, crop_bgr: np.ndarray, brick: str | None) -> DefectResult:
        """Scores one crop with the model of its brick, timed."""
        start = time.perf_counter()
        used = self.resolve_brick(brick)
        loaded = self.load(used)
        tensor = preprocess(crop_bgr, *loaded.input_hw)
        outputs = named_outputs(loaded.compiled({loaded.input_name: tensor}))
        result = to_result(
            outputs,
            loaded.metadata,
            crop_bgr.shape[:2],
            brick=used,
            camera=self.camera,
            model=self.name,
            device=self.device,
            precision=loaded.precision,
        )
        result.latency_ms = (time.perf_counter() - start) * MS_PER_S
        return result


def draw_heatmap(
    crop_bgr: np.ndarray,
    result: DefectResult,
    alpha: float = HEATMAP_ALPHA,
) -> np.ndarray:
    """The crop with the anomaly map, the box and the verdict, for the HMI's
    inspect overlay."""
    import cv2

    out = crop_bgr.copy()
    if result.mask is not None:
        heat = np.clip(result.mask * PIXEL_MAX, 0, PIXEL_MAX).astype(np.uint8)
        if heat.shape[:2] != out.shape[:2]:
            heat = cv2.resize(heat, (out.shape[1], out.shape[0]))
        colour = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        out = cv2.addWeighted(colour, alpha, out, 1 - alpha, 0)
    tone = BAD_BGR if result.label == BAD else GOOD_BGR
    if result.box is not None:
        x, y, w, h = result.box
        cv2.rectangle(out, (x, y), (x + w, y + h), tone, BOX_THICKNESS)
    text = f"{result.label.upper()} {result.score:.2f}/{result.threshold:.2f}"
    cv2.putText(
        out,
        text,
        TEXT_ORIGIN,
        cv2.FONT_HERSHEY_SIMPLEX,
        TEXT_SCALE,
        tone,
        1,
        cv2.LINE_AA,
    )
    return out
