"""The fusion detector with a fake YOLO and a fake anomaly model."""

from pathlib import Path

import numpy as np
import pytest

from shalemaro.detect import cell_parts
from shalemaro.detect.cell_parts import (
    FUSION_BACKEND,
    Inspector,
    InspectSettings,
    build_inspector,
)
from shalemaro.detect.fusion import (
    FUSION_SCRIPT,
    NO_BRICK,
    FusionDetector,
    Gates,
    StreamSettings,
    box_big_enough,
    box_inside,
    crop_function,
    exposure_ok,
    grey,
    motion_percent,
    pick_box,
    small_grey,
    verdict,
    xyxy_to_xywh,
    z_score,
)
from shalemaro.detect.result import (
    BAD,
    BAD_EXPOSURE,
    BLURRY,
    CUT_OFF,
    GOOD,
    MOVING,
    SKIPPED,
    TOO_SMALL,
    DefectResult,
)

FRAME = np.full((48, 64, 3), 120, dtype=np.uint8)
"""Mid-grey, so it passes the exposure gate."""
BOX = (10.0, 8.0, 30.0, 28.0)
MEAN = 2.0
STD = 0.5
THRESHOLD = 3.0


class FakeFinder:
    def __init__(self, boxes: list, confs: list) -> None:
        self.boxes = np.array(boxes, dtype=float).reshape(-1, 4)
        self.confs = np.array(confs, dtype=float)

    def find(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.boxes, self.confs


class FakeScorer:
    def __init__(self, raw: float) -> None:
        self.raw = raw
        self.seen: list[np.ndarray] = []

    def score(self, crop_bgr: np.ndarray) -> float:
        self.seen.append(crop_bgr)
        return self.raw


def fake_crop(frame, box, pad, size) -> np.ndarray:
    return np.zeros((size, size, 3), dtype=np.uint8)


def detector(raw: float, boxes=(BOX,), confs=(0.9,)) -> FusionDetector:
    return FusionDetector(
        FakeFinder(list(boxes), list(confs)),
        FakeScorer(raw),
        fake_crop,
        StreamSettings(anomaly="AnomalyDINO"),
        mean=MEAN,
        std=STD,
        threshold=THRESHOLD,
    )


def test_z_score_and_floor() -> None:
    assert z_score(3.0, MEAN, STD) == pytest.approx(2.0)
    assert np.isfinite(z_score(1.0, 0.0, 0.0))


def test_verdict_bad_at_threshold() -> None:
    assert verdict(THRESHOLD, THRESHOLD) == BAD
    assert verdict(THRESHOLD - 0.01, THRESHOLD) == GOOD


def test_pick_box() -> None:
    boxes = np.array([[0, 0, 10, 10], [0, 0, 40, 40]], dtype=float)
    confs = np.array([0.9, 0.3])
    assert pick_box(boxes, confs, "conf") == 0
    assert pick_box(boxes, confs, "largest") == 1
    assert pick_box(np.zeros((0, 4)), np.zeros(0), "conf") is None


def test_xyxy_to_xywh() -> None:
    assert xyxy_to_xywh(BOX) == (10, 8, 20, 20)


def test_good_brick() -> None:
    result = detector(raw=MEAN).infer(FRAME, "red_short")
    assert result.label == GOOD
    assert result.score == pytest.approx(0.0)
    assert result.box == (10, 8, 20, 20)
    assert result.brick == "red_short"
    assert result.model == "yolo+AnomalyDINO"
    assert result.latency_ms is not None


def test_defect_brick() -> None:
    raw = MEAN + (THRESHOLD + 1.0) * STD
    result = detector(raw=raw).infer(FRAME, None)
    assert result.label == BAD
    assert result.score == pytest.approx(THRESHOLD + 1.0)


def test_no_brick_is_bad() -> None:
    det = detector(raw=MEAN, boxes=(), confs=())
    result = det.infer(FRAME, None)
    assert result.label == BAD
    assert result.defect_type == NO_BRICK
    assert np.isfinite(result.score)
    assert det.scorer.seen == []


def test_crop_uses_stream_size() -> None:
    det = detector(raw=MEAN)
    det.infer(FRAME, None)
    assert det.scorer.seen[0].shape[:2] == (256, 256)


def test_set_device_cpu_only() -> None:
    det = detector(raw=MEAN)
    assert det.set_device("cpu")
    assert det.device == "CPU"
    assert not det.set_device("NPU")


def test_stream_settings_from_yaml_dict() -> None:
    stream = {
        "conf": 0.3,
        "pick": "largest",
        "crop": {"pad": 0.2, "size": 128},
        "anomaly": {"model": "Patchcore", "ckpt": "x.ckpt"},
    }
    s = StreamSettings.from_stream(stream)
    assert (s.conf, s.pick, s.pad, s.crop_size) == (0.3, "largest", 0.2, 128)
    assert s.anomaly == "Patchcore"


def test_fusion_script_is_in_the_repo() -> None:
    assert FUSION_SCRIPT.is_file()


def test_settings_default_to_openvino() -> None:
    settings = InspectSettings.from_config({"inspect": {}})
    assert settings.backend == "openvino"


def test_build_inspector_fusion(monkeypatch) -> None:
    fake = detector(raw=MEAN)
    monkeypatch.setattr(cell_parts, "fusion_detector", lambda s: fake)
    raw = {"inspect": {"backend": FUSION_BACKEND, "isolate": True}}
    inspector = build_inspector(raw, lambda: FRAME)
    assert inspector.detector is fake
    assert not inspector.settings.isolate
    assert inspector.inspect(None).label == GOOD


def test_fusion_needs_config() -> None:
    settings = InspectSettings(backend=FUSION_BACKEND)
    with pytest.raises(ValueError):
        cell_parts.fusion_detector(settings)


def test_unknown_backend() -> None:
    with pytest.raises(ValueError):
        build_inspector({"inspect": {"backend": "nope"}}, lambda: FRAME)


def test_crop_mode_defaults_to_masked() -> None:
    s = StreamSettings.from_stream({"crop": {}})
    assert s.crop_mode == "masked"
    assert s.pad == pytest.approx(0.05)


def test_crop_mode_square_keeps_old_pad() -> None:
    s = StreamSettings.from_stream({"crop": {"mode": "square"}})
    assert (s.crop_mode, s.pad) == ("square", pytest.approx(0.10))


def test_crop_mode_unknown() -> None:
    with pytest.raises(ValueError):
        StreamSettings.from_stream({"crop": {"mode": "round"}})


def test_crop_function_by_mode() -> None:
    class Module:
        def masked_crop(self) -> str:
            return "masked"

        def square_crop(self) -> str:
            return "square"

    module = Module()
    assert crop_function(module, "masked")() == "masked"
    assert crop_function(module, "square")() == "square"


def test_repo_fusion_yaml_uses_masked_crops() -> None:
    yaml = pytest.importorskip("yaml")
    path = FUSION_SCRIPT.parents[1] / "configs" / "fusion.yaml"
    cfg = yaml.safe_load(path.read_text())
    for name, stream in cfg["streams"].items():
        assert stream["crop"]["mode"] == "masked", name
        anomaly = stream.get("anomaly")
        if anomaly:
            assert Path(anomaly["ckpt"]).name.startswith(name), name


def test_masked_crop_blacks_out_outside_box() -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("yaml")
    from shalemaro.detect.fusion import load_fusion_module

    module = load_fusion_module()
    img = np.full((100, 100, 3), 200, dtype=np.uint8)
    crop = module.masked_crop(img, (40, 40, 60, 50), 0.05)
    assert crop.shape[0] == crop.shape[1]
    assert crop[0, 0].sum() == 0
    centre = crop.shape[0] // 2
    assert crop[centre, centre].sum() == 3 * 200


# --- gates (Marina's method, 7.1) -------------------------------------------


def gated(finder: FakeFinder, **gates) -> FusionDetector:
    return FusionDetector(
        finder,
        FakeScorer(MEAN),
        fake_crop,
        StreamSettings(),
        mean=MEAN,
        std=STD,
        threshold=THRESHOLD,
        gates=Gates(**gates),
        sharpness=lambda crop: float(crop.mean()),
    )


def test_gates_from_yaml_stream() -> None:
    g = Gates.from_stream(
        {"gates": {"brightness": [10, 200], "min_sharpness": 0.3}}
    )
    assert g.brightness == (10.0, 200.0)
    assert g.min_sharpness == pytest.approx(0.3)
    assert Gates.from_stream({}).min_sharpness is None


def test_exposure_gate() -> None:
    gates = Gates()
    assert exposure_ok(grey(FRAME), gates)
    assert not exposure_ok(grey(np.zeros_like(FRAME)), gates)
    assert not exposure_ok(grey(np.full_like(FRAME, 255)), gates)


def test_motion_percent() -> None:
    small = small_grey(grey(FRAME))
    assert motion_percent(None, small) == 0.0
    assert motion_percent(small, small) == 0.0
    assert motion_percent(small, small + 50) == pytest.approx(100.0)


def test_box_gates() -> None:
    assert box_inside(BOX, 64, 48, 3)
    assert not box_inside((0.0, 8.0, 30.0, 28.0), 64, 48, 3)
    assert box_big_enough(BOX, 64, 48, 0.02)
    assert not box_big_enough((10.0, 8.0, 12.0, 10.0), 64, 48, 0.02)


@pytest.mark.parametrize(
    ("frame", "box", "gates", "reason"),
    [
        (np.zeros((48, 64, 3), np.uint8), BOX, {}, BAD_EXPOSURE),
        (FRAME, (0.0, 8.0, 30.0, 28.0), {}, CUT_OFF),
        (FRAME, (10.0, 8.0, 12.0, 10.0), {}, TOO_SMALL),
        (FRAME, BOX, {"min_sharpness": 1.0}, BLURRY),
    ],
)
def test_infer_skips_with_reason(frame, box, gates, reason) -> None:
    det = gated(FakeFinder([box], [0.9]), **gates)
    result = det.infer(frame, None)
    assert result.label == BAD
    assert result.defect_type == reason
    assert result.defect_type in SKIPPED
    assert det.scorer.seen == []


def test_infer_skips_moving_frame() -> None:
    det = gated(FakeFinder([BOX], [0.9]))
    assert det.infer(FRAME, None).label == GOOD
    moved = np.full_like(FRAME, 200)
    assert det.infer(moved, None).defect_type == MOVING
    assert det.infer(moved, None).label == GOOD


# --- Inspector over several frames -------------------------------------------


class SequenceDetector:
    def __init__(self, results: list[DefectResult]) -> None:
        self.results = list(results)

    def infer(self, crop_bgr: np.ndarray, brick: str | None) -> DefectResult:
        return self.results.pop(0)

    def set_device(self, device: str) -> bool:
        return True


def result(score: float, defect_type: str | None = None) -> DefectResult:
    label = BAD if defect_type or score >= THRESHOLD else GOOD
    return DefectResult(
        label=label,
        score=score,
        threshold=THRESHOLD,
        defect_type=defect_type,
        latency_ms=1.0,
    )


def inspector(results: list[DefectResult], frames: int, sleeps: list):
    return Inspector(
        lambda: FRAME,
        SequenceDetector(results),
        InspectSettings(frames=frames, frame_interval_s=0.2),
        sleep=sleeps.append,
    )


def test_inspector_takes_highest_judged_score() -> None:
    sleeps: list = []
    insp = inspector(
        [result(0.5), result(THRESHOLD + 1), result(1.0, MOVING)], 3, sleeps
    )
    out = insp.inspect(None)
    assert out.label == BAD
    assert out.score == THRESHOLD + 1
    assert sleeps == [0.2, 0.2]
    assert insp.last_result is out


def test_inspector_ignores_skipped_frames() -> None:
    insp = inspector(
        [result(THRESHOLD, NO_BRICK), result(0.5), result(THRESHOLD, CUT_OFF)],
        3,
        [],
    )
    out = insp.inspect(None)
    assert out.label == GOOD
    assert out.score == 0.5


def test_inspector_all_skipped_is_bad() -> None:
    insp = inspector(
        [result(THRESHOLD, NO_BRICK), result(THRESHOLD, MOVING)], 2, []
    )
    out = insp.inspect(None)
    assert out.label == BAD
    assert out.defect_type == MOVING


def test_inspector_single_frame_unchanged() -> None:
    sleeps: list = []
    insp = inspector([result(THRESHOLD, NO_BRICK)], 1, sleeps)
    out = insp.inspect(None)
    assert out.defect_type == NO_BRICK
    assert sleeps == []


def test_settings_read_frames() -> None:
    raw = {"inspect": {"frames": 5, "frame_interval_s": 0.05}}
    s = InspectSettings.from_config(raw)
    assert (s.frames, s.frame_interval_s) == (5, 0.05)


def test_detector_frames_win_over_settings() -> None:
    det = SequenceDetector([result(0.5), result(1.0)])
    det.frames = 2
    insp = Inspector(
        lambda: FRAME, det, InspectSettings(frames=1), sleep=lambda s: None
    )
    assert insp.inspect(None).score == 1.0
