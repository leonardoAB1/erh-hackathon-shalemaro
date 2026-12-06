"""Loading YOLOE and turning its boxes into the shared cx, cy, w, h format."""
from __future__ import annotations

from pathlib import Path

from common import model_path


def yoloe(name: str):
    path = model_path(name)
    if not path.is_file():
        raise SystemExit(f"YOLOE weights not found: {path}")
    from ultralytics import YOLOE
    return YOLOE(str(path))


def boxes_of(result) -> tuple[list[list[float]], list[float]]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return [], []
    xywhn = boxes.xywhn.detach().cpu().tolist()
    scores = boxes.conf.detach().cpu().tolist()
    return xywhn, [float(score) for score in scores]


def mean_embedding(vpes):
    """Average every prompt box and every example into one class embedding, shape (1, 1, D)."""
    import torch
    reduced = []
    for embedding in vpes:
        tensor = embedding.detach().float()
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        reduced.append(tensor.mean(dim=1, keepdim=True))
    stacked = torch.stack([item.squeeze(0) for item in reduced], dim=0)
    return stacked.mean(dim=0, keepdim=True)


def visual_embedding(model, image: Path, xyxy: list[list[float]], imgsz: int = 640, device: str | None = None):
    import numpy as np
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

    prompts = {
        "bboxes": np.asarray(xyxy, dtype=np.float32),
        "cls": np.zeros(len(xyxy), dtype=np.float32),
    }
    overrides = {
        "verbose": False, "conf": 0.05, "mode": "predict", "task": "segment",
        "save": False, "batch": 1, "imgsz": int(imgsz),
    }
    if device:
        overrides["device"] = device
    predictor = YOLOEVPSegPredictor(overrides=overrides)
    predictor.set_prompts(prompts)
    predictor.setup_model(model=model.model, verbose=False)
    return predictor.get_vpe(str(image))
