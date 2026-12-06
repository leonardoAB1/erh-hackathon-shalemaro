import pytest

from shalemaro.detect.cell_parts import NoFrameError
from shalemaro.detect.multicam import MultiInspector, severity
from shalemaro.detect.result import BAD, GOOD, NO_BRICK, DefectResult
from shalemaro.models import Kind, ModelError, ModelSpec, Registry, Task


class FakeInspector:
    def __init__(self, score, threshold=1.0, frame=True, brick="red_short"):
        self.score, self.threshold, self.frame = score, threshold, frame
        self.brick = brick
        self.devices = []
        self.last_crop = None
        self.last_confidence = 0.9
        self.settings = None

    def identify(self):
        return self.brick

    def inspect(self, brick):
        if not self.frame:
            raise NoFrameError("none")
        label = BAD if self.score >= self.threshold else GOOD
        return DefectResult(label, self.score, self.threshold, brick)

    def set_device(self, device):
        self.devices.append(device)
        return True


def test_worst_view_decides_and_keeps_every_score():
    multi = MultiInspector(
        {
            "inspect": FakeInspector(0.5),
            "gripper": FakeInspector(4.0, threshold=3.0),
        }
    )
    result = multi.inspect("red_short")
    assert result.label == BAD
    assert result.camera == "gripper"
    assert result.views == {"inspect": (0.5, 1.0), "gripper": (4.0, 3.0)}
    assert "gripper 4.00/3.00" in result.views_text()


def test_all_good_is_good():
    multi = MultiInspector(
        {"inspect": FakeInspector(0.2), "gripper": FakeInspector(0.9)}
    )
    assert multi.inspect(None).label == GOOD


def test_camera_without_frame_is_skipped():
    multi = MultiInspector(
        {
            "inspect": FakeInspector(0.2),
            "gripper": FakeInspector(9, frame=False),
        }
    )
    result = multi.inspect(None)
    assert set(result.views) == {"inspect"}


def test_no_frame_at_all_raises():
    multi = MultiInspector({"inspect": FakeInspector(0.2, frame=False)})
    with pytest.raises(NoFrameError):
        multi.inspect(None)


def test_identify_and_device_use_the_first_camera():
    first, second = FakeInspector(0.1, brick="blue_short"), FakeInspector(0.1)
    multi = MultiInspector({"inspect": first, "gripper": second})
    assert multi.identify() == "blue_short"
    assert multi.set_device("NPU")
    assert first.devices == ["NPU"] and second.devices == []


def test_severity_is_relative_to_the_threshold():
    low = DefectResult(GOOD, 0.9, 1.0)
    high = DefectResult(BAD, 3.3, 3.0)
    assert severity(high) > severity(low)


def test_registry_builds_a_candidate_without_activating_it():
    specs = [
        ModelSpec(Task.ANOMALY, "a", Kind.OPENVINO),
        ModelSpec(Task.ANOMALY, "b", Kind.OPENVINO, options={"camera": "x"}),
    ]
    registry = Registry(
        {Task.ANOMALY: specs},
        {Task.ANOMALY: "a"},
        {Kind.OPENVINO: lambda spec: spec.options.get("camera")},
    )
    assert registry.build(Task.ANOMALY, "b") == "x"
    assert registry.active(Task.ANOMALY).name == "a"
    assert registry.cached(Task.ANOMALY) is None
    with pytest.raises(ModelError):
        registry.build(Task.ANOMALY, "missing")


class NoModelInspector(FakeInspector):
    def inspect(self, brick):
        raise LookupError(f"no IR for {brick!r}")


def test_extra_camera_without_a_model_is_skipped():
    multi = MultiInspector(
        {"inspect": FakeInspector(0.2), "gripper": NoModelInspector(0)}
    )
    result = multi.inspect("blue_long")
    assert result.label == GOOD
    assert result.views == {"inspect": (0.2, 1.0)}


def test_inspect_camera_without_a_model_still_raises():
    multi = MultiInspector(
        {"inspect": NoModelInspector(0), "gripper": FakeInspector(0.2)}
    )
    with pytest.raises(LookupError):
        multi.inspect("blue_long")


class UnjudgedInspector(FakeInspector):
    def inspect(self, brick):
        return DefectResult(
            BAD, self.threshold, self.threshold, brick, defect_type=NO_BRICK
        )


def test_unjudged_view_does_not_outrank_a_judged_good_view():
    multi = MultiInspector(
        {"inspect": FakeInspector(0.2), "gripper": UnjudgedInspector(0)}
    )
    result = multi.inspect("red_short")
    assert result.label == GOOD
    assert result.camera == "inspect"


def test_judged_bad_view_still_wins_over_unjudged():
    multi = MultiInspector(
        {
            "inspect": UnjudgedInspector(0),
            "gripper": FakeInspector(4.0, threshold=3.0),
        }
    )
    assert multi.inspect(None).camera == "gripper"


def test_only_unjudged_views_stay_bad():
    multi = MultiInspector(
        {"inspect": UnjudgedInspector(0), "gripper": UnjudgedInspector(0)}
    )
    result = multi.inspect(None)
    assert result.label == BAD
    assert result.defect_type == NO_BRICK
