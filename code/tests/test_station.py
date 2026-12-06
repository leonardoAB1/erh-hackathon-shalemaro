import numpy as np

from shalemaro.config import load
from shalemaro.contracts import FailReason, Strategy
from shalemaro.fsm import RunState, Step
from shalemaro.orchestrator import Orchestrator, Survey
from shalemaro.policy.fake_arm import FakeArm
from shalemaro.policy.joints import GripperSettings
from shalemaro.skills import DONE, FakeSkill
from shalemaro.station import (
    StationCell,
    StudioSettings,
    UnavailableSkill,
    grasp_probe,
    paste_crop,
)

GRIPPER_EMPTY = 3.0


class FakeSession:
    def __init__(self, gripper: float) -> None:
        self.gripper = gripper
        self.closed = 0
        self.connected = True

    def joints(self) -> dict[str, float]:
        return {"gripper.pos": self.gripper}

    def close(self) -> None:
        self.closed += 1


def cell(gripper: float) -> StationCell:
    station = StationCell.__new__(StationCell)
    station.session = FakeSession(gripper)
    station.gripper_empty = GRIPPER_EMPTY
    return station


def test_studio_settings_from_station_toml() -> None:
    settings = StudioSettings.from_config(load().raw)
    assert settings.project == "erh-2026"
    assert settings.pick_device in ("CPU", "GPU", "NPU")


def test_studio_settings_without_section_mean_ik_only() -> None:
    settings = StudioSettings.from_config({})
    assert settings.pick_model is None


def test_holding_block_reads_the_gripper() -> None:
    assert cell(20.0).holding_block()
    assert not cell(1.0).holding_block()


def test_emergency_stop_closes_the_session() -> None:
    station = cell(20.0)
    station.emergency_stop()
    assert station.session.closed == 1


def test_paste_crop_into_roi() -> None:
    class Settings:
        roi = (2, 1, 3, 2)

    class Inspector:
        settings = Settings()

    frame = np.zeros((5, 6, 3), np.uint8)
    out = paste_crop(frame, np.full((2, 3, 3), 9, np.uint8), Inspector())
    assert out[1:3, 2:5].min() == 9
    assert frame.max() == 0


def test_untaught_home_holds_with_the_reason() -> None:
    class Cell:
        def survey(self) -> Survey:
            from shalemaro.contracts import Block, Pose

            pose = Pose("world", 0, 0, 0)
            return Survey(
                {1: pose, 2: pose}, pose, [Block("b", pose, "red_short")]
            )

        def holding_block(self) -> bool:
            return True

        def identify(self) -> str:
            return "red_short"

        def inspect(self, brick):  # noqa: ANN001, ANN201
            from shalemaro.detect.result import DefectResult

            return DefectResult("good", 0.1, 0.5, brick=brick)

        def emergency_stop(self) -> None:
            pass

    why = "pose 'home' is a placeholder"
    orchestrator = Orchestrator(
        load(),
        Cell(),
        {
            Step.PICK: (None, FakeSkill("ik_pick", Strategy.IK)),
            Step.PLACE: (None, FakeSkill("ik_place", Strategy.IK)),
            Step.HOME: (None, UnavailableSkill("taught_home", why)),
        },
    )
    orchestrator.command("step")
    for _ in range(200):
        orchestrator.tick()
        if orchestrator.run_state is not RunState.RUNNING:
            break
    assert orchestrator.run_state is RunState.HELD
    failures = [e for e in orchestrator.events if e.reason is FailReason.ERROR]
    assert failures and failures[0].step is Step.HOME
    assert DONE.state.value == "done"


def test_camera_pose_saved_only_when_it_moves() -> None:
    station = cell(20.0)
    station._saved_cam = None
    pose = np.eye(4)
    assert station._moved(pose)
    station._saved_cam = pose
    assert not station._moved(pose)
    moved = pose.copy()
    moved[0, 3] = 0.01
    assert station._moved(moved)


class FakeStudio:
    """Just enough of a Studio session for ``ActPolicySkill.prepare``."""

    def __init__(self) -> None:
        self.loads: list[tuple] = []

    def model(self) -> None:
        return None

    def load_model(self, *args: object) -> str:
        self.loads.append(args)
        return "pending"


def test_station_factories_build_each_kind(monkeypatch, tmp_path) -> None:  # noqa: ANN001
    import shalemaro.policy.studio as studio
    from shalemaro.models import Kind, ModelSpec, Task
    from shalemaro.station import model_factories

    monkeypatch.setattr(
        studio,
        "list_models",
        lambda project, host: [{"id": "m1", "name": "ACT"}],
    )
    session = FakeStudio()
    loads: dict = {}
    settings = StudioSettings.from_config(load().raw)
    factories = model_factories(settings, session, "p", load().raw, None, loads)
    skill = factories[Kind.STUDIO](
        ModelSpec(Task.PICK, "ACT", Kind.STUDIO, "NPU")
    )
    assert (skill.model_id, skill.device) == ("m1", "NPU")
    assert loads[Task.PICK] == "pending"
    assert session.loads[0][2] == "NPU"
    detector = factories[Kind.OPENVINO](
        ModelSpec(
            Task.ANOMALY,
            "patchcore-gripper",
            Kind.OPENVINO,
            "GPU",
            {"model": "patchcore", "camera": "gripper", "models_dir": tmp_path},
        )
    )
    assert (detector.model, detector.camera) == ("patchcore", "gripper")
    assert detector.device == "GPU"


def test_brick_without_a_model_is_unsure_not_a_fault() -> None:
    from shalemaro.detect.anomalib_ov import ModelNotFoundError

    class Inspector:
        def inspect(self, brick: str | None) -> None:
            raise ModelNotFoundError(f"no model for {brick}")

    station = cell(20.0)
    station.inspector = Inspector()
    result = station.inspect("purple_long")
    assert result.brick == "purple_long"
    assert result.margin() == 0.0
    assert not result.model


def test_station_toml_names_a_default_brick() -> None:
    from shalemaro.detect.cell_parts import InspectSettings

    assert InspectSettings.from_config(load().raw).default_brick


def test_reset_reconnects_only_a_closed_session() -> None:
    calls: list[str] = []
    station = cell(20.0)
    station.reconnect = lambda: calls.append("reconnect")
    station.reset()
    assert calls == []
    station.emergency_stop()
    station.session.connected = False
    station.reset()
    assert calls == ["reconnect"]


def test_grasp_probe_reads_the_jaws() -> None:
    arm = FakeArm()
    probe = grasp_probe(arm, GripperSettings(open=40.0, empty=3.0))
    arm.joints["gripper.pos"] = 15.0
    assert probe() is True
    arm.joints["gripper.pos"] = 1.0
    assert probe() is False
    arm.joints["gripper.pos"] = 40.0
    assert probe() is False
