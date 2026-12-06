"""Marina's two inspection models on OpenVINO: YOLO and AnomalyDINO.

The IRs come from her checkpoints (see ``documentation/anomaly-detection.md``,
"OpenVINO"): YOLO exported by ultralytics (input 1x3x640x640, output
1x5x8400: box centre, size and the brick score per anchor), AnomalyDINO by
Anomalib with its post-processor removed, so ``pred_score`` is the raw
score her calibration (``calib.json``) is in.

Plain ``openvino`` runs both, so they work in Studio's Python (the HMI's)
without torch, Anomalib or ultralytics, on CPU, GPU or NPU, switchable live.
Shapes are static (the NPU needs them).

IR layout under ``<root>/<PRECISION>/``: one ``*.xml`` plus its ``.bin``.
"""

from pathlib import Path
from typing import Any

import numpy as np

DEVICES = ("CPU", "GPU", "NPU")
PRECISIONS = ("FP16", "FP32")
CACHE_SUBDIR = ".ov_cache"

YOLO_SIZE = 640
LETTERBOX_GREY = 114
"""Fill of the letterbox border, as ultralytics."""
PIXEL_MAX = 255.0
BOX_FIELDS = 4
NMS_IOU = 0.45
SCORE_OUTPUT = "pred_score"


# --- pure helpers -------------------------------------------------------------


def letterbox_params(
    height: int, width: int, size: int = YOLO_SIZE
) -> tuple[float, int, int, int, int]:
    """Scale, new height and width, and top and left padding that fit a
    frame into ``size`` x ``size`` keeping its aspect, centred."""
    scale = min(size / height, size / width)
    new_h, new_w = round(height * scale), round(width * scale)
    top = (size - new_h) // 2
    left = (size - new_w) // 2
    return scale, new_h, new_w, top, left


def unletterbox(
    boxes_xyxy: np.ndarray, scale: float, top: int, left: int
) -> np.ndarray:
    """Boxes from the letterboxed image back to frame pixels."""
    out = boxes_xyxy.astype(np.float32).copy()
    out[:, [0, 2]] = (out[:, [0, 2]] - left) / scale
    out[:, [1, 3]] = (out[:, [1, 3]] - top) / scale
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    """Indices kept by greedy non-maximum suppression, best first."""
    order = list(np.argsort(-scores))
    keep: list[int] = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if not order:
            break
        rest = np.array(order)
        x0 = np.maximum(boxes[i, 0], boxes[rest, 0])
        y0 = np.maximum(boxes[i, 1], boxes[rest, 1])
        x1 = np.minimum(boxes[i, 2], boxes[rest, 2])
        y1 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        union = areas[i] + areas[rest] - inter
        overlap = inter / np.maximum(union, 1e-9)
        order = [int(j) for j, o in zip(rest, overlap, strict=True) if o < iou]
    return keep


def decode_yolo(
    output: np.ndarray, conf: float, iou: float, max_det: int
) -> tuple[np.ndarray, np.ndarray]:
    """Boxes (xyxy, letterbox pixels) and scores from the 1x(4+C)xN head."""
    pred = np.asarray(output)[0]
    scores = pred[BOX_FIELDS:].max(axis=0)
    keep = scores >= conf
    if not keep.any():
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    cx, cy, w, h = pred[:BOX_FIELDS, keep]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    scores = scores[keep]
    kept = nms(boxes, scores, iou)[:max_det]
    return boxes[kept].astype(np.float32), scores[kept].astype(np.float32)


def find_xml(root: Path, precision: str) -> tuple[Path, str]:
    """The IR of ``precision`` under ``root``, else of another precision."""
    order = [precision, *(p for p in PRECISIONS if p != precision)]
    for prec in order:
        found = sorted((root / prec).glob("*.xml"))
        if found:
            return found[0], prec
    raise FileNotFoundError(f"no OpenVINO IR under {root}")


# --- models -------------------------------------------------------------------


class _OvModel:
    """One IR, static shape, compiled on a device that can change live."""

    def __init__(
        self, xml: Path, shape: list[int], core: Any, device: str
    ) -> None:
        self.xml = xml
        self.core = core
        model = core.read_model(str(xml))
        model.reshape({model.inputs[0]: shape})
        self.model = model
        self.device = device
        self.compiled = core.compile_model(model, device)

    def set_device(self, device: str) -> bool:
        device = device.upper()
        if device not in DEVICES:
            return False
        if device != self.device:
            self.compiled = self.core.compile_model(self.model, device)
            self.device = device
        return True


class OvYoloFinder(_OvModel):
    """Her inspection YOLO: frame -> boxes (xyxy, frame pixels), scores."""

    def __init__(
        self,
        xml: Path,
        core: Any,
        device: str,
        conf: float,
        iou: float,
        max_det: int,
    ) -> None:
        super().__init__(xml, [1, 3, YOLO_SIZE, YOLO_SIZE], core, device)
        self.conf, self.iou, self.max_det = conf, iou, max_det

    def find(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import cv2

        h, w = frame.shape[:2]
        scale, new_h, new_w, top, left = letterbox_params(h, w)
        canvas = np.full((YOLO_SIZE, YOLO_SIZE, 3), LETTERBOX_GREY, np.uint8)
        resized = (
            frame
            if (new_h, new_w) == (h, w)
            else cv2.resize(
                frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR
            )
        )
        canvas[top : top + new_h, left : left + new_w] = resized
        rgb = canvas[..., ::-1].transpose(2, 0, 1)[None] / PIXEL_MAX
        out = self.compiled(rgb.astype(np.float32))[self.compiled.outputs[0]]
        boxes, scores = decode_yolo(out, self.conf, self.iou, self.max_det)
        return unletterbox(boxes, scale, top, left), scores


class OvScorer(_OvModel):
    """Her inspection AnomalyDINO: masked crop -> raw anomaly score."""

    def __init__(self, xml: Path, core: Any, device: str) -> None:
        port = core.read_model(str(xml)).inputs[0]
        dims = list(port.get_partial_shape())[-2:]
        self.size = tuple(
            int(d.get_length()) if d.is_static else 256 for d in dims
        )
        super().__init__(xml, [1, 3, *self.size], core, device)

    def score(self, crop_bgr: np.ndarray) -> float:
        import cv2

        h, w = self.size
        # Shrinking: area averaging, like Anomalib's antialiased resize.
        shrink = crop_bgr.shape[0] > h or crop_bgr.shape[1] > w
        interp = cv2.INTER_AREA if shrink else cv2.INTER_LINEAR
        resized = cv2.resize(crop_bgr, (w, h), interpolation=interp)
        rgb = resized[..., ::-1].transpose(2, 0, 1)[None] / PIXEL_MAX
        out = self.compiled(rgb.astype(np.float32))
        port = next(
            o for o in self.compiled.outputs if SCORE_OUTPUT in o.get_names()
        )
        return float(np.asarray(out[port]).flatten()[0])


def make_core(cache_root: Path | None = None) -> Any:
    import openvino as ov

    core = ov.Core()
    if cache_root is not None:
        try:
            cache = cache_root / CACHE_SUBDIR
            cache.mkdir(parents=True, exist_ok=True)
            core.set_property({"CACHE_DIR": str(cache)})
        except (OSError, RuntimeError):
            pass  # a cache only speeds up the next compile
    return core
