"""Studio bridge: protocol, session, learned skill and arm, all offline."""

import json
from pathlib import Path

import pytest

from shalemaro.contracts import FailReason, Strategy
from shalemaro.fsm import Step
from shalemaro.policy.arm import JOINTS
from shalemaro.policy.studio import (
    BusyError,
    StudioSession,
    decode_observation,
    emergency_stop,
    encode_command,
    encode_observation,
    environment_draft,
    find_named,
    list_environments,
    list_models,
    model_control,
)
from shalemaro.policy.studio_arm import StudioArm
from shalemaro.policy.studio_skill import (
    ActPolicySkill,
    DivergeWatch,
    PoseReached,
    StallWatch,
    load_pose,
    parse_pose,
)
from shalemaro.skills import CycleContext, SkillState

PROJECT = "7b073838-99d3-42ff-9018-4e901eb047fc"
MODEL = "11111111-2222-3333-4444-555555555555"
INSPECT = {name: 10.0 * index for index, name in enumerate(JOINTS)}
TICK_S = 0.05


class FakeTransport:
    """Records what is sent; the test delivers what Studio would send."""

    def __init__(self) -> None:
        self.url = ""
        self.sent: list[dict] = []
        self.closed = False

    def open(self, url, on_message, on_close) -> None:
        self.url, self.on_message, self.on_close = url, on_message, on_close

    def send(self, text: str) -> None:
        self.sent.append(json.loads(text))

    def close(self) -> None:
        self.closed = True


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def connect(clock: Clock | None = None) -> tuple[StudioSession, FakeTransport]:
    transport = FakeTransport()
    session = StudioSession(transport=lambda: transport, clock=clock or Clock())
    session.connect(PROJECT)
    state(transport)
    return session, transport


def state(transport: FakeTransport, control=None, model=None) -> None:
    data = {"session_id": "s", "control": control, "model": model}
    transport.on_message(json.dumps({"type": "state", "data": data}))


def ack_all(transport: FakeTransport, ok: bool = True) -> None:
    for command in transport.sent:
        error = None if ok else {"message": "no", "error_code": "refused"}
        message = {
            "type": "ack",
            "request_id": command["request_id"],
            "ok": ok,
            "error": error,
            "result": None,
        }
        transport.on_message(json.dumps(message))


def observe(
    transport: FakeTransport,
    joints: dict[str, float],
    action: dict[str, float] | None = None,
    stamp: float = 1.0,
) -> None:
    header = {
        "type": "observation",
        "timestamp": stamp,
        "state": joints,
        "action": action if action is not None else joints,
        "frames": [],
    }
    transport.on_message(encode_observation(header, []))


# --- protocol ---------------------------------------------------------------


def test_command_encoding_matches_studio() -> None:
    text = encode_command("set_control", "r1", control=model_control("pick"))
    data = json.loads(text)
    assert data["command"] == "set_control"
    assert data["request_id"] == "r1"
    assert data["control"] == {
        "type": "model",
        "task": "pick",
        "hz": 30.0,
        "execution": {"mode": "sync", "request_threshold": 0.5},
        "grace_s": 3.0,
    }
    hold = json.loads(encode_command("set_control", "r2", control=None))
    assert hold["control"] is None


def test_observation_decodes_bytes_built_like_studio() -> None:
    # Studio: len(header).to_bytes(4, "big") + header + jpegs, in order
    header = {
        "type": "observation",
        "timestamp": 12.5,
        "state": {"gripper.pos": 3.0},
        "action": {"gripper.pos": 4.0},
        "frames": [
            {"key": "overhead", "timestamp": 12.4, "size": 3},
            {"key": "inspect", "timestamp": 12.5, "size": 2},
        ],
    }
    encoded = json.dumps(header).encode()
    data = len(encoded).to_bytes(4, "big") + encoded + b"abc" + b"de"
    observation = decode_observation(data, received=7.0)
    assert observation.timestamp == 12.5
    assert observation.state == {"gripper.pos": 3.0}
    assert observation.action == {"gripper.pos": 4.0}
    assert observation.frames == {"overhead": b"abc", "inspect": b"de"}
    assert observation.frame_timestamps["inspect"] == 12.5
    assert observation.received == 7.0
    with pytest.raises(ValueError):
        decode_observation(data[:-1])


def test_session_url_acks_and_state() -> None:
    session, transport = connect()
    assert transport.url == (
        f"ws://localhost:7860/api/projects/{PROJECT}/runtime/ws?hz=20"
    )
    assert session.connected
    loading = session.load_model(MODEL, device="NPU")
    sent = transport.sent[-1]
    assert sent["command"] == "load_model"
    assert sent["backend"] == "openvino"
    assert sent["device"] == "NPU"
    assert not loading.done
    ack_all(transport)
    assert loading.done and loading.ok
    refused = session.set_control(None)
    transport.sent = transport.sent[-1:]
    ack_all(transport, ok=False)
    assert refused.failed
    assert refused.error_text == "refused: no"


def test_session_keeps_errors_statuses_and_closes_pending() -> None:
    session, transport = connect()
    transport.on_message(
        json.dumps(
            {
                "type": "status",
                "component": "control",
                "state": "failed",
                "error": "boom",
            }
        )
    )
    transport.on_message(
        json.dumps(
            {
                "type": "error",
                "component": "environment",
                "message": "lost",
                "error_code": "device_lost",
                "session_alive": True,
            }
        )
    )
    assert session.statuses["control"]["state"] == "failed"
    assert [e.component for e in session.errors] == ["control", "environment"]
    pending = session.hold()
    transport.on_close("gone")
    assert pending.failed
    assert not session.connected


def test_environment_draft_and_rest_helpers() -> None:
    saved = {
        "id": "e1",
        "name": "Cell",
        "robots": [
            {
                "robot_id": "r1",
                "tele_operator": {"type": "robot", "robot_id": "r2"},
            }
        ],
        "cameras": [{"camera_id": "c1"}],
    }
    draft = environment_draft(saved, leader=False)
    assert draft["robots"][0]["tele_operator"] == {"type": "none"}
    assert draft["cameras"] == [{"camera_id": "c1"}]
    assert environment_draft(saved)["robots"][0]["tele_operator"]["type"] == (
        "robot"
    )

    urls = []

    def fetch(url: str) -> list:
        urls.append(url)
        return [saved]

    assert find_named(list_environments("p", fetch=fetch), "Cell") == saved
    list_models("p", fetch=fetch)
    assert urls == [
        "http://localhost:7860/api/projects/p/environments",
        "http://localhost:7860/api/projects/p/models",
    ]
    with pytest.raises(LookupError):
        find_named([saved], "missing")


# --- poses ------------------------------------------------------------------


def test_parse_pose_forms(tmp_path: Path) -> None:
    values = [1, 2, 3, 4, 5, 6]
    as_list = parse_pose({"joints": values})
    assert as_list == dict(zip(JOINTS, map(float, values), strict=True))
    assert parse_pose({"shoulder_pan": 1.5, "tolerance": 3}) == {
        "shoulder_pan.pos": 1.5
    }
    assert parse_pose({"joints": [1, 2]}) is None
    assert parse_pose("nope") is None

    placeholder = tmp_path / "placeholder.toml"
    placeholder.write_text(
        "[poses.inspect]\nplaceholder = true\nshoulder_pan = 1\n"
    )
    assert load_pose("inspect", placeholder) is None
    taught = tmp_path / "taught.toml"
    taught.write_text("[poses.inspect]\nshoulder_pan = 1\ngripper = 2\n")
    assert load_pose("inspect", taught) == {
        "shoulder_pan.pos": 1.0,
        "gripper.pos": 2.0,
    }

    config = tmp_path / "station.toml"
    config.write_text('[poses.inspect]\n"gripper.pos" = 7.0\n')
    assert load_pose("inspect", config) == {"gripper.pos": 7.0}
    assert load_pose("home", config) is None
    assert load_pose("inspect", tmp_path / "missing.toml") is None


def test_watches() -> None:
    reached = PoseReached({"shoulder_pan.pos": 0.0}, tolerance=1, hold_s=1)
    assert not reached.update({"shoulder_pan.pos": 0.5}, 0.0)
    assert reached.update({"shoulder_pan.pos": 0.5}, 1.0)
    assert not reached.update({"shoulder_pan.pos": 5.0}, 2.0)

    stall = StallWatch(tolerance=1, window_s=2)
    stall.reset(0.0)
    assert not stall.update({"gripper.pos": 0.0}, 0.0)
    assert not stall.update({"gripper.pos": 5.0}, 1.5)
    assert not stall.update({"gripper.pos": 5.2}, 3.0)
    assert stall.update({"gripper.pos": 5.2}, 3.6)

    diverge = DivergeWatch(limit=10, ticks=2)
    assert not diverge.update({"gripper.pos": 0.0}, {"gripper.pos": 20.0})
    assert not diverge.update({"gripper.pos": 0.0}, {"gripper.pos": 1.0})
    assert not diverge.update({"gripper.pos": 0.0}, {"gripper.pos": 20.0})
    assert diverge.update({"gripper.pos": 0.0}, {"gripper.pos": 20.0})


# --- ActPolicySkill ---------------------------------------------------------


def make_skill(**kwargs) -> tuple[ActPolicySkill, FakeTransport, Clock]:
    clock = Clock()
    session, transport = connect(clock)
    state(
        transport,
        model={"model_id": MODEL, "backend": "openvino", "device": "GPU"},
    )
    skill = ActPolicySkill(
        session,
        MODEL,
        name="act_pick",
        device="GPU",
        done=PoseReached(INSPECT, tolerance=2.0, hold_s=0.2),
        grace_s=1.0,
        stall=StallWatch(tolerance=0.5, window_s=2.0),
        diverge=DivergeWatch(limit=30.0, ticks=3),
        clock=clock,
        **kwargs,
    )
    return skill, transport, clock


def advance(
    skill: ActPolicySkill,
    transport: FakeTransport,
    clock: Clock,
    joints: dict[str, float],
    action: dict[str, float] | None = None,
    seconds: float = TICK_S,
):
    clock.now += seconds
    observe(transport, joints, action, stamp=clock.now)
    return skill.poll()


def moving(step: int) -> dict[str, float]:
    return {name: float(step) for name in JOINTS}


def test_skill_identity_and_start_sends_model_control() -> None:
    skill, transport, _clock = make_skill(task="pick the brick")
    assert skill.strategy is Strategy.LEARNED
    assert skill.device == "GPU"
    skill.start(CycleContext(Step.PICK))
    sent = transport.sent[-1]
    assert sent["command"] == "set_control"
    assert sent["control"]["type"] == "model"
    assert sent["control"]["task"] == "pick the brick"
    assert not any(c["command"] == "load_model" for c in transport.sent)


def test_skill_never_loads_during_a_run() -> None:
    skill, transport, _clock = make_skill()
    state(transport, model={"model_id": "other", "device": "GPU"})
    skill.start(CycleContext(Step.PICK))
    assert not any(c["command"] == "load_model" for c in transport.sent)
    status = skill.poll()
    assert status.reason is FailReason.ERROR
    assert "not loaded" in status.detail


def test_loads_refused_while_a_control_drives_the_arm() -> None:
    session, transport = connect()
    session.load_model(MODEL)  # idle: allowed
    session.set_control(model_control())
    with pytest.raises(BusyError):
        session.load_model(MODEL)
    with pytest.raises(BusyError):
        session.load_environment({"robots": []})
    session.hold()
    session.load_model(MODEL)  # held by us, before Studio's state says so
    state(transport, control={"type": "model"})  # someone else drives it
    ack_all(transport)
    with pytest.raises(BusyError):
        session.load_model(MODEL)


def test_skill_done_at_inspect_pose_holds() -> None:
    skill, transport, clock = make_skill()
    skill.start(CycleContext(Step.PICK))
    ack_all(transport)
    for step in range(5):
        status = advance(skill, transport, clock, moving(step))
        assert status.state is SkillState.RUNNING
    status = advance(skill, transport, clock, INSPECT)
    assert status.state is SkillState.RUNNING
    status = advance(skill, transport, clock, INSPECT, seconds=0.3)
    assert status.state is SkillState.DONE
    assert transport.sent[-1] == {
        "command": "set_control",
        "request_id": transport.sent[-1]["request_id"],
        "control": None,
    }


def test_skill_stall() -> None:
    skill, transport, clock = make_skill()
    skill.start(CycleContext(Step.PICK))
    ack_all(transport)
    still = moving(0)
    status = advance(skill, transport, clock, still)
    for _ in range(80):
        status = advance(skill, transport, clock, still)
        if status.state is not SkillState.RUNNING:
            break
    assert status.state is SkillState.FAILED
    assert status.reason is FailReason.STALL
    assert transport.sent[-1]["control"] is None


def test_skill_diverging_only_after_grace() -> None:
    skill, transport, clock = make_skill()
    skill.start(CycleContext(Step.PICK))
    ack_all(transport)
    far = {name: 100.0 for name in JOINTS}
    for step in range(5):  # within grace: the gap is expected
        status = advance(skill, transport, clock, moving(step), far)
        assert status.state is SkillState.RUNNING
    clock.now += 1.0
    statuses = [
        advance(skill, transport, clock, moving(step), far)
        for step in range(5, 8)
    ]
    assert statuses[-1].state is SkillState.FAILED
    assert statuses[-1].reason is FailReason.DIVERGING


def test_skill_error_message_and_refused_command() -> None:
    skill, transport, clock = make_skill()
    skill.start(CycleContext(Step.PICK))
    ack_all(transport)
    advance(skill, transport, clock, moving(0))
    transport.on_message(
        json.dumps(
            {
                "type": "error",
                "component": "model",
                "message": "inference failed",
                "error_code": "internal_error",
                "session_alive": True,
            }
        )
    )
    status = skill.poll()
    assert status.state is SkillState.FAILED
    assert status.reason is FailReason.ERROR
    assert "inference failed" in status.detail

    skill.start(CycleContext(Step.PICK))
    transport.sent = transport.sent[-1:]
    ack_all(transport, ok=False)
    status = skill.poll()
    assert status.reason is FailReason.ERROR
    assert "refused" in status.detail


def test_skill_ignores_camera_status_but_not_follower() -> None:
    skill, transport, clock = make_skill()
    skill.start(CycleContext(Step.PICK))
    ack_all(transport)
    message = {"type": "status", "state": "failed", "error": "unplugged"}
    transport.on_message(json.dumps({**message, "component": "environment/x"}))
    assert advance(skill, transport, clock, moving(0)).state is (
        SkillState.RUNNING
    )
    follower = {**message, "component": "environment/follower"}
    transport.on_message(json.dumps(follower))
    assert skill.poll().reason is FailReason.ERROR


def test_skill_cancel_sends_null_control_once() -> None:
    skill, transport, _clock = make_skill()
    skill.start(CycleContext(Step.PICK))
    before = len(transport.sent)
    skill.cancel()
    skill.cancel()
    assert len(transport.sent) == before + 1
    assert transport.sent[-1]["command"] == "set_control"
    assert transport.sent[-1]["control"] is None
    assert skill.poll().reason is FailReason.CANCELLED


# --- StudioArm and e-stop ---------------------------------------------------


def test_arm_send_targets_switches_control_once() -> None:
    session, transport = connect()
    arm = StudioArm(session, hz=40.0, max_step=0.5)
    assert arm.read_joints() is None
    observe(transport, INSPECT)
    assert arm.read_joints() == INSPECT

    arm.send_targets({"gripper.pos": 12})
    first, second = transport.sent[-2:]
    assert first["command"] == "set_control"
    assert first["control"] == {"type": "targets", "hz": 40.0, "max_step": 0.5}
    assert second["command"] == "set_targets"
    assert second["targets"] == {"gripper.pos": 12.0}

    arm.send_targets({"elbow_flex.pos": 1})
    assert transport.sent[-1]["command"] == "set_targets"
    assert transport.sent[-2]["command"] == "set_targets"

    with pytest.raises(ValueError):
        arm.send_targets({"elbow": 1})

    arm.hold()
    assert transport.sent[-1]["control"] is None
    state(transport, control={"type": "targets"})  # stale state after hold
    arm.send_targets({"gripper.pos": 0})
    assert transport.sent[-2]["command"] == "set_control"


def test_emergency_stop_closes_at_once_and_keeps_torque() -> None:
    session, transport = connect()
    session.load_model(MODEL)  # a slow command still waiting for its ack
    before = len(transport.sent)
    emergency_stop(session)
    assert transport.closed
    assert len(transport.sent) == before  # nothing queued, no torque off
    emergency_stop(StudioSession(transport=FakeTransport))  # not connected


def test_release_torque_is_explicit() -> None:
    session, transport = connect()
    session.release_torque()
    assert transport.sent[-1]["command"] == "release_torque"


def test_reconnect_after_close_drops_the_old_state() -> None:
    session, transport = connect()
    state(transport, model={"model_id": "m"})
    observe(transport, {"gripper.pos": 5.0})
    session.close()
    transport.on_close("closed by us")
    assert not session.connected
    session.connect(PROJECT)
    assert not session.connected
    assert session.joints() is None
    assert session.model() is None
    state(transport)
    assert session.connected
