"""OpenVINO helpers of Marina's detector, offline (no OpenVINO needed)."""

import tomllib
from pathlib import Path

import numpy as np
import pytest

from shalemaro.detect.fusion import FusionDetector, StreamSettings
from shalemaro.detect.fusion_ov import (
    decode_yolo,
    find_xml,
    letterbox_params,
    nms,
    unletterbox,
)
from shalemaro.models import Task, parse_models

STATION = Path(__file__).resolve().parents[1] / "station.toml"


def test_letterbox_640x480() -> None:
    scale, h, w, top, left = letterbox_params(480, 640)
    assert (scale, h, w, top, left) == (1.0, 480, 640, 80, 0)


def test_letterbox_round_trip() -> None:
    scale, _, _, top, left = letterbox_params(720, 1280)
    frame_box = np.array([[100.0, 200.0, 300.0, 400.0]])
    lb = frame_box * scale
    lb[:, [0, 2]] += left
    lb[:, [1, 3]] += top
    assert np.allclose(unletterbox(lb, scale, top, left), frame_box)


def test_nms_drops_overlaps() -> None:
    boxes = np.array(
        [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float
    )
    scores = np.array([0.9, 0.8, 0.7])
    assert nms(boxes, scores, 0.45) == [0, 2]


def test_decode_yolo_head() -> None:
    n = 8
    out = np.zeros((1, 5, n), np.float32)
    out[0, :, 3] = [100, 200, 20, 40, 0.9]  # cx cy w h score
    out[0, :, 5] = [101, 201, 20, 40, 0.6]  # overlaps the first
    out[0, :, 6] = [300, 300, 10, 10, 0.1]  # below conf
    boxes, scores = decode_yolo(out, conf=0.25, iou=0.45, max_det=5)
    assert boxes.shape == (1, 4)
    assert np.allclose(boxes[0], [90, 180, 110, 220])
    assert scores[0] == pytest.approx(0.9)
    empty, _ = decode_yolo(out, conf=0.95, iou=0.45, max_det=5)
    assert empty.shape == (0, 4)


def test_find_xml_prefers_precision(tmp_path: Path) -> None:
    for prec in ("FP16", "FP32"):
        (tmp_path / prec).mkdir()
        (tmp_path / prec / "m.xml").write_text("x")
    assert find_xml(tmp_path, "FP32")[1] == "FP32"
    (tmp_path / "FP32" / "m.xml").unlink()
    assert find_xml(tmp_path, "FP32")[1] == "FP16"
    with pytest.raises(FileNotFoundError):
        find_xml(tmp_path / "none", "FP16")


class Mover:
    def __init__(self, ok: set[str]) -> None:
        self.ok = ok
        self.device = "CPU"

    def set_device(self, device: str) -> bool:
        if device not in self.ok:
            return False
        self.device = device
        return True

    def find(self, frame):
        return np.zeros((0, 4)), np.zeros(0)

    def score(self, crop) -> float:
        return 0.0


def test_set_device_moves_both_openvino_models() -> None:
    finder, scorer = Mover({"CPU", "GPU", "NPU"}), Mover({"CPU", "GPU"})
    det = FusionDetector(finder, scorer, lambda *a: a[0], StreamSettings())
    assert det.set_device("gpu")
    assert (det.device, finder.device, scorer.device) == ("GPU",) * 3
    assert not det.set_device("NPU")
    assert det.device == "GPU"


def test_set_device_torch_is_cpu_only() -> None:
    class Plain:
        def find(self, frame):
            return np.zeros((0, 4)), np.zeros(0)

        def score(self, crop) -> float:
            return 0.0

    det = FusionDetector(Plain(), Plain(), lambda *a: a[0], StreamSettings())
    assert det.set_device("CPU")
    assert not det.set_device("GPU")


def test_station_default_is_fusion_on_gpu() -> None:
    raw = tomllib.loads(STATION.read_text())
    candidates, active = parse_models(raw)
    assert active[Task.ANOMALY] == "fusion"
    specs = {s.name: s for s in candidates[Task.ANOMALY]}
    fusion = specs["fusion"]
    assert fusion.device == "GPU"
    assert fusion.options["backend"] == "openvino"
    assert int(fusion.options["frames"]) == 5
    assert "python" not in fusion.options
    assert {"patchcore", "anomalydino", "fusion-torch"} <= set(specs)
    assert specs["fusion-torch"].options["backend"] == "torch"
