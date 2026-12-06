import json
from dataclasses import dataclass, field

import pytest

from shalemaro.config import DEFAULT_CONFIG, load, parse
from shalemaro.contracts import (
    Block,
    FailReason,
    Pose,
    StationRole,
    StationStatus,
    Strategy,
    StrategyMode,
    Verdict,
    to_jsonable,
)
from shalemaro.detect.result import BAD, GOOD, DefectResult
from shalemaro.fsm import Mode, RunState, Step
from shalemaro.orchestrator import CycleRecord, Orchestrator, Survey
from shalemaro.skills import (
    DONE,
    GRASPED,
    HANDOVER,
    FakeSkill,
    Handover,
    failed,
)

GOOD_TAG = 1
BAD_TAG = 2
DEFECT_TAG = 9
THRESHOLD = 0.5
MAX_TICKS = 500


def block(n: int = 0, in_demo_area: bool = True) -> Block:
    return Block(
        f"b{n}", Pose("world", 0.1, 0.2, 0.0), "red_short", in_demo_area
    )


@dataclass
class FakeCell:
    blocks: list[Block] = field(default_factory=lambda: [block()])
    tags: dict[int, Pose] = field(
        default_factory=lambda: {
            GOOD_TAG: Pose("world", 0.3, 0.0, 0.0),
            BAD_TAG: Pose("world", -0.3, 0.0, 0.0),
        }
    )
    holding: list[bool] = field(default_factory=lambda: [True])
    scores: list[float] = field(default_factory=lambda: [0.1])
    defect_type: str | None = None
    stopped: int = 0
    surveys: int = 0
    inspections: int = 0
    raise_on_inspect: bool = False

    def survey(self) -> Survey:
        self.surveys += 1
        return Survey(
            dict(self.tags), Pose("world", 0, 0, 0), list(self.blocks)
        )

    def holding_block(self) -> bool:
        return self.holding.pop(0) if len(self.holding) > 1 else self.holding[0]

    def identify(self) -> str | None:
        return "red_short"

    def inspect(self, brick: str | None) -> DefectResult:
        if self.raise_on_inspect:
            raise RuntimeError("camera lost")
        index = min(self.inspections, len(self.scores) - 1)
        self.inspections += 1
        score = self.scores[index]
        return DefectResult(
            GOOD if score < THRESHOLD else BAD,
            score,
            THRESHOLD,
            brick=brick,
            defect_type=self.defect_type if score >= THRESHOLD else None,
            model="patchcore",
            device="NPU",
            latency_ms=12.0,
        )

    def emergency_stop(self) -> None:
        self.stopped += 1


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 0.05
        return self.now


@dataclass
class Rig:
    orch: Orchestrator
    cell: FakeCell
    pick: FakeSkill
    pick_ik: FakeSkill
    place: FakeSkill
    home: FakeSkill
    cycles: list[CycleRecord]

    def run(self, until=None, ticks: int = MAX_TICKS) -> None:  # noqa: ANN001
        for _ in range(ticks):
            if until is not None and until(self.orch):
                return
            if until is None and self.orch.run_state is not RunState.RUNNING:
                return
            self.orch.tick()
        if until is not None:
            raise AssertionError("condition not reached")


def make_rig(
    cell: FakeCell | None = None,
    pick_outcomes: list | None = None,
    pick_ik_outcomes: list | None = None,
    place_outcomes: list | None = None,
    config_text: dict | None = None,
) -> Rig:
    cell = cell or FakeCell()
    config = load() if config_text is None else parse(config_text)
    pick = FakeSkill("act_pick", outcomes=pick_outcomes or [DONE], ticks=2)
    pick_ik = FakeSkill(
        "ik_pick", Strategy.IK, outcomes=pick_ik_outcomes or [DONE], ticks=2
    )
    place = FakeSkill(
        "ik_place", Strategy.IK, outcomes=place_outcomes or [DONE]
    )
    home = FakeSkill("home", Strategy.TAUGHT)
    cycles: list[CycleRecord] = []
    orch = Orchestrator(
        config,
        cell,
        {
            Step.PICK: (pick, pick_ik),
            Step.PLACE: (None, place),
            Step.HOME: (None, home),
        },
        clock=Clock(),
        on_cycle=cycles.append,
    )
    return Rig(orch, cell, pick, pick_ik, place, home, cycles)


def test_default_config_loads() -> None:
    config = load(DEFAULT_CONFIG)
    roles = {s.role for s in config.stations}
    assert StationRole.GOOD_TRAY in roles
    assert StationRole.OPERATOR in roles


def test_config_rejects_a_tag_on_two_stations() -> None:
    data = _config_dict()
    data["station"][4]["tag"] = data["station"][3]["tag"]
    with pytest.raises(ValueError, match="tag"):
        parse(data)


def test_good_block_one_cycle_in_step_mode() -> None:
    rig = make_rig()
    assert rig.orch.command("step") == (True, "")
    rig.run()
    assert rig.orch.run_state is RunState.IDLE
    assert rig.orch.counts == {"good": 1}
    assert rig.orch.stations["good"].count == 1
    assert rig.place.last_ctx.station.id == "good"
    assert rig.pick_ik.starts == 0
    [record] = rig.cycles
    assert record.view.verdict is Verdict.GOOD
    assert record.pick_strategy == Strategy.LEARNED.value


def test_bad_block_goes_to_the_bad_tray() -> None:
    rig = make_rig(FakeCell(scores=[0.9]))
    rig.orch.command("step")
    rig.run()
    assert rig.orch.counts == {"bad": 1}
    assert rig.place.last_ctx.station.id == "bad"


def test_bad_block_with_a_defect_tray_goes_there() -> None:
    data = _config_dict()
    data["station"].append(
        {
            "id": "stud",
            "role": "defect_tray",
            "label": "Missing stud",
            "locator": "tag",
            "camera": "overhead",
            "tag": DEFECT_TAG,
            "defect_type": "missing_stud",
        }
    )
    cell = FakeCell(scores=[0.9], defect_type="missing_stud")
    cell.tags[DEFECT_TAG] = Pose("world", 0, 0.3, 0)
    rig = make_rig(cell, config_text=data)
    rig.orch.command("step")
    rig.run()
    assert rig.place.last_ctx.station.id == "stud"


def test_auto_mode_runs_until_the_area_is_empty() -> None:
    cell = FakeCell()
    rig = make_rig(cell)
    original = rig.place.start

    def place_and_take(ctx):  # noqa: ANN001, ANN202
        cell.blocks.pop(0)
        original(ctx)

    cell.blocks = [block(0), block(1)]
    rig.place.start = place_and_take
    rig.orch.command("start")
    rig.run()
    assert rig.orch.run_state is RunState.IDLE
    assert rig.orch.cause == "Pick area empty"
    assert len(rig.cycles) == 2


def test_learned_pick_failure_falls_back_to_ik() -> None:
    rig = make_rig(pick_outcomes=[failed(FailReason.NO_GRASP)])
    rig.orch.command("step")
    rig.run()
    assert rig.pick_ik.starts == 1
    assert rig.cycles[0].pick_strategy == Strategy.IK.value
    assert rig.cycles[0].fallbacks == 1
    fallbacks = [e for e in rig.orch.events if e.kind == "fallback"]
    assert fallbacks[0].reason is FailReason.NO_GRASP


def test_after_repeated_learned_failures_fallback_goes_first() -> None:
    rig = make_rig(pick_outcomes=[failed(FailReason.STALL)])
    rig.orch.supervisor.fallback_after = 1
    rig.orch.command("step")
    rig.run()
    rig.orch.command("step")
    rig.run()
    assert rig.pick.starts == 1
    assert rig.pick_ik.starts == 2


def test_block_outside_demo_area_skips_learned() -> None:
    rig = make_rig(FakeCell(blocks=[block(in_demo_area=False)]))
    rig.orch.command("step")
    rig.run()
    assert rig.pick.starts == 0
    assert rig.pick_ik.starts == 1


def test_classical_only_mode_never_runs_learned() -> None:
    rig = make_rig()
    rig.orch.command(
        "set_strategy", step="pick", mode=StrategyMode.CLASSICAL_ONLY
    )
    rig.orch.command("step")
    rig.run()
    assert rig.pick.starts == 0


def test_timeout_fails_a_skill() -> None:
    rig = make_rig()
    rig.pick.ticks = MAX_TICKS
    rig.orch.supervisor.chains[Step.PICK].timeout_s = 0.2
    rig.orch.command("step")
    rig.run()
    assert rig.pick.cancels == 1
    assert rig.pick_ik.starts == 1


def learned_pick_running(orch: Orchestrator) -> bool:
    current = orch.supervisor.current
    return current is not None and current.name == "act_pick"


def test_take_over_mid_pick_completes_the_cycle() -> None:
    rig = make_rig()
    rig.pick.ticks = MAX_TICKS
    rig.orch.command("step")
    rig.run(until=learned_pick_running)
    assert rig.orch.command("take_over") == (True, "")
    # The fallback starts at once, not on the next tick.
    assert rig.pick.cancels == 1
    assert rig.pick_ik.starts == 1
    assert rig.orch.supervisor.current is rig.pick_ik
    rig.run()
    assert rig.orch.run_state is RunState.IDLE
    assert len(rig.cycles) == 1
    assert rig.cycles[0].fallbacks == 1
    assert rig.cycles[0].pick_strategy == Strategy.IK.value
    fallbacks = [e for e in rig.orch.events if e.kind == "fallback"]
    assert fallbacks[-1].reason is FailReason.TAKE_OVER
    assert "falling back to ik_pick" in fallbacks[-1].text


def test_take_over_hands_over_status_and_grasp() -> None:
    rig = make_rig()
    rig.pick.ticks = MAX_TICKS
    rig.orch.supervisor.grasp_probe = lambda: True
    rig.orch.command("step")
    rig.run(until=learned_pick_running)
    rig.orch.command("take_over")
    extras = rig.pick_ik.last_ctx.extras
    assert extras[GRASPED] is True
    handover: Handover = extras[HANDOVER]
    assert handover.skill == "act_pick"
    assert handover.status.reason is FailReason.TAKE_OVER
    assert handover.grasped is True


def test_take_over_refused_without_a_learned_skill() -> None:
    rig = make_rig()
    ok, why = rig.orch.command("take_over")
    assert not ok and why
    rig.pick.ticks = MAX_TICKS
    rig.pick_ik.ticks = MAX_TICKS
    rig.orch.command("step")
    rig.run(until=learned_pick_running)
    assert rig.orch.command("take_over")[0]
    # IK drives now: nothing left to take over.
    ok, why = rig.orch.command("take_over")
    assert not ok and why
    assert rig.pick_ik.starts == 1


def test_monitor_hands_the_step_to_ik_in_the_same_tick() -> None:
    rig = make_rig()
    rig.pick.ticks = MAX_TICKS

    def near_limit(ctx, skill, elapsed):  # noqa: ANN001, ANN202
        if skill.strategy is Strategy.LEARNED:
            return FailReason.JOINT_LIMIT
        return None

    rig.orch.supervisor.monitors.append(near_limit)
    rig.orch.command("step")
    rig.run(until=lambda o: rig.pick.starts == 1)
    rig.orch.tick()
    assert rig.pick.cancels == 1
    assert rig.orch.supervisor.current is rig.pick_ik
    rig.run()
    assert rig.cycles[0].fallbacks == 1
    fallbacks = [e for e in rig.orch.events if e.kind == "fallback"]
    assert fallbacks[-1].reason is FailReason.JOINT_LIMIT


def test_missed_grasps_resurvey_then_hold() -> None:
    rig = make_rig(FakeCell(holding=[False]))
    rig.orch.command("step")
    rig.run()
    assert rig.orch.run_state is RunState.HELD
    assert "grasp" in rig.orch.cause
    assert rig.cell.surveys == 3
    assert any(a.id == "no_grasp" for a in rig.orch.alarms.values())


def test_missing_tray_holds_and_resume_resurveys() -> None:
    cell = FakeCell()
    del cell.tags[GOOD_TAG]
    rig = make_rig(cell)
    rig.orch.command("step")
    rig.run()
    assert rig.orch.run_state is RunState.HELD
    assert rig.orch.stations["good"].status is StationStatus.MISSING
    assert f"tag {GOOD_TAG}" in rig.orch.cause
    cell.tags[GOOD_TAG] = Pose("world", 0.3, 0, 0)
    rig.orch.command("resume")
    rig.run()
    assert rig.orch.counts == {"good": 1}


def test_unsure_relooks_then_asks_in_step_mode() -> None:
    rig = make_rig(FakeCell(scores=[0.51, 0.52]))
    rig.orch.command("step")
    rig.run(until=lambda o: o.question is not None)
    assert rig.cell.inspections == 2
    assert rig.orch.snapshot().question.camera == "inspect"
    assert rig.orch.command("answer", answer="good") == (True, "")
    rig.run()
    assert rig.place.last_ctx.station.id == "good"
    assert rig.cycles[0].asked


def test_unsure_in_auto_mode_follows_the_rule() -> None:
    cell = FakeCell(scores=[0.51])
    rig = make_rig(cell)
    original = rig.place.start

    def place_and_take(ctx):  # noqa: ANN001, ANN202
        cell.blocks.clear()
        original(ctx)

    rig.place.start = place_and_take
    rig.orch.command("start")
    rig.run()
    assert rig.place.last_ctx.station.id == "bad"
    assert rig.orch.question is None


def test_pause_cancels_and_resume_restarts_the_step() -> None:
    rig = make_rig()
    rig.pick.ticks = 20
    rig.orch.command("step")
    rig.run(until=lambda o: o.step is Step.PICK)
    assert rig.orch.command("pause") == (True, "")
    rig.orch.tick()
    assert rig.orch.run_state is RunState.HELD
    assert rig.pick.cancels == 1
    assert rig.orch.command("pause")[0] is False
    rig.orch.command("resume")
    assert rig.pick.starts == 2
    rig.run()
    assert rig.orch.counts == {"good": 1}


def test_stop_mid_place_goes_home() -> None:
    rig = make_rig()
    rig.place.ticks = 20
    rig.orch.command("step")
    rig.run(until=lambda o: o.step is Step.PLACE)
    rig.orch.command("stop")
    assert rig.place.cancels == 1
    rig.run(until=lambda o: o.run_state is RunState.STOPPED)
    assert rig.home.starts == 1
    assert rig.orch.command("reset") == (True, "")
    assert rig.orch.run_state is RunState.IDLE


@pytest.mark.parametrize(
    "step", [Step.SURVEY, Step.PICK, Step.INSPECT, Step.PLACE, Step.HOME]
)
def test_estop_from_any_step_aborts(step: Step) -> None:
    rig = make_rig()
    for skill in (rig.pick, rig.place, rig.home):
        skill.ticks = 10
    rig.orch.command("step")
    rig.run(until=lambda o: o.step is step)
    assert rig.orch.command("estop") == (True, "")
    assert rig.orch.run_state is RunState.ABORTED
    assert rig.cell.stopped == 1
    assert not rig.orch.supervisor.busy
    assert rig.orch.command("start")[0] is False
    rig.orch.command("reset")
    assert rig.orch.run_state is RunState.IDLE


class ResettableCell(FakeCell):
    def __init__(self, fail: bool = False) -> None:
        super().__init__()
        self.fail = fail
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1
        if self.fail:
            raise RuntimeError("Studio is not reachable")


def test_reset_after_estop_reconnects_the_cell() -> None:
    cell = ResettableCell()
    rig = make_rig(cell)
    rig.orch.command("estop")
    rig.orch.command("reset")
    assert cell.resets == 1
    assert rig.orch.run_state is RunState.IDLE


def test_failed_reconnect_keeps_the_run_aborted() -> None:
    cell = ResettableCell(fail=True)
    rig = make_rig(cell)
    rig.orch.command("estop")
    rig.orch.command("reset")
    assert rig.orch.run_state is RunState.ABORTED
    assert "not reachable" in rig.orch.cause
    assert rig.orch.alarms["reset"].active
    cell.fail = False
    rig.orch.command("reset")
    assert rig.orch.run_state is RunState.IDLE


def test_estop_while_held_and_idle() -> None:
    for state_setup in ("idle", "held"):
        rig = make_rig(FakeCell(holding=[False]))
        if state_setup == "held":
            rig.orch.command("step")
            rig.run()
        assert rig.orch.command("estop") == (True, "")
        assert rig.orch.run_state is RunState.ABORTED


def test_device_error_faults_the_run() -> None:
    rig = make_rig(FakeCell(raise_on_inspect=True))
    rig.orch.command("step")
    rig.run()
    assert rig.orch.run_state is RunState.FAULTED
    assert "camera lost" in rig.orch.cause
    alarm = next(iter(rig.orch.alarms.values()))
    assert alarm.priority == "1"


def test_alarms_leave_once_inactive_and_acked() -> None:
    cell = FakeCell()
    del cell.tags[BAD_TAG]
    rig = make_rig(cell)
    rig.orch.command("step")
    rig.run()
    assert len(rig.orch.alarms) == 1
    cell.tags[BAD_TAG] = Pose("world", 0, 0, 0)
    rig.orch.command("resume")
    assert len(rig.orch.alarms) == 1
    rig.orch.command("ack")
    assert rig.orch.alarms == {}


def test_bind_tag_swaps_roles() -> None:
    rig = make_rig(FakeCell(scores=[0.9]))
    rig.orch.command("bind_tag", tag=GOOD_TAG, role="bad_tray")
    rig.orch.command("bind_tag", tag=BAD_TAG, role="good_tray")
    rig.orch.command("step")
    rig.run()
    assert rig.place.last_ctx.station.tag == GOOD_TAG


def test_commands_refused_say_why() -> None:
    rig = make_rig()
    ok, why = rig.orch.command("resume")
    assert not ok and why
    assert rig.orch.command("fly")[0] is False


def test_snapshot_is_json() -> None:
    rig = make_rig()
    rig.orch.command("step")
    rig.run(until=lambda o: o.step is Step.PLACE)
    data = to_jsonable(rig.orch.snapshot())
    text = json.dumps(data)
    assert data["run_state"] == "running"
    assert data["step"] == "place"
    stations = {s["id"]: s for s in data["stations"]}
    assert stations["good"]["icon"] == "circle-check"
    assert stations["inspect"]["status"] == "done"
    assert stations["good"]["status"] == "active"
    assert "version" in text


def test_timing_reports_perception_and_motion() -> None:
    timings: list[tuple] = []
    rig = make_rig()
    rig.orch.on_timing = lambda *row: timings.append(row)
    rig.orch.command("step")
    rig.run()
    models = {row[0] for row in timings}
    assert {"survey", "patchcore", "act_pick", "ik_place"} <= models
    assert ("patchcore", "NPU", "", 12.0) in timings


def test_mode_is_reported() -> None:
    rig = make_rig()
    rig.orch.command("start")
    assert rig.orch.snapshot().mode is Mode.AUTO


def _config_dict() -> dict:
    import tomllib

    return tomllib.loads(DEFAULT_CONFIG.read_text())
