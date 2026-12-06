from dataclasses import dataclass, field
from pathlib import Path

import pytest

from shalemaro.config import load
from shalemaro.contracts import Strategy, to_jsonable
from shalemaro.fsm import RunState, Step
from shalemaro.models import (
    FALLBACK_TASKS,
    Kind,
    ModelError,
    ModelSpec,
    Registry,
    RegistryDetector,
    Task,
    parse_models,
)
from shalemaro.orchestrator import Orchestrator
from shalemaro.skills import FakeSkill
from tests.test_orchestrator import Clock, FakeCell

PICK_A = "act"
PICK_B = "smolvla"


@dataclass
class Detector:
    name: str
    device: str
    cpu_only: bool = False
    released: int = 0

    def set_device(self, device: str) -> bool:
        if self.cpu_only and device != "CPU":
            return False
        self.device = device
        return True

    def infer(self, crop, brick):  # noqa: ANN001, ANN201
        return (self.name, self.device, brick)

    def release(self) -> None:
        self.released += 1


@dataclass
class Builds:
    specs: list[ModelSpec] = field(default_factory=list)

    def skill(self, spec: ModelSpec) -> FakeSkill:
        self.specs.append(spec)
        return FakeSkill(spec.name, Strategy.LEARNED, spec.device)

    def detector(self, spec: ModelSpec) -> Detector:
        self.specs.append(spec)
        return Detector(spec.name, spec.device, spec.kind is Kind.FUSION)


def registry(builds: Builds) -> Registry:
    candidates = {
        Task.PICK: [
            ModelSpec(Task.PICK, PICK_A, Kind.STUDIO, "GPU"),
            ModelSpec(Task.PICK, PICK_B, Kind.STUDIO, "NPU"),
            ModelSpec(Task.PICK, "ik", Kind.IK),
        ],
        Task.ANOMALY: [
            ModelSpec(Task.ANOMALY, "patchcore", Kind.OPENVINO, "NPU"),
            ModelSpec(Task.ANOMALY, "fusion", Kind.FUSION, "CPU"),
        ],
    }
    return Registry(
        candidates,
        {Task.PICK: PICK_A, Task.ANOMALY: "patchcore"},
        {
            Kind.STUDIO: builds.skill,
            Kind.OPENVINO: builds.detector,
            Kind.FUSION: builds.detector,
        },
    )


def test_models_build_only_when_needed_and_are_cached() -> None:
    builds = Builds()
    reg = registry(builds)
    assert builds.specs == []
    assert not reg.loaded(Task.PICK)
    first = reg.get(Task.PICK)
    assert reg.get(Task.PICK) is first
    assert [s.name for s in builds.specs] == [PICK_A]
    assert reg.loaded(Task.PICK)


def test_swap_releases_the_old_model() -> None:
    builds = Builds()
    reg = registry(builds)
    old = reg.get(Task.ANOMALY)
    reg.swap(Task.ANOMALY, "fusion")
    assert old.released == 1
    assert reg.cached(Task.ANOMALY) is None
    assert reg.get(Task.ANOMALY).name == "fusion"


def test_swap_to_ik_means_no_model() -> None:
    reg = registry(Builds())
    reg.swap(Task.PICK, "ik")
    assert not reg.is_learned(Task.PICK)
    assert reg.get(Task.PICK) is None


def test_swap_to_an_unknown_name_is_refused() -> None:
    reg = registry(Builds())
    with pytest.raises(ModelError, match="no candidate"):
        reg.swap(Task.PICK, "nope")
    assert reg.active(Task.PICK).name == PICK_A


def test_set_device_switches_a_detector_live() -> None:
    reg = registry(Builds())
    detector = reg.get(Task.ANOMALY)
    reg.set_device(Task.ANOMALY, "gpu")
    assert reg.cached(Task.ANOMALY) is detector
    assert detector.device == "GPU"
    assert reg.active(Task.ANOMALY).device == "GPU"


def test_set_device_rebuilds_a_policy() -> None:
    builds = Builds()
    reg = registry(builds)
    reg.get(Task.PICK)
    reg.set_device(Task.PICK, "CPU")
    assert reg.cached(Task.PICK) is None
    assert reg.get(Task.PICK).device == "CPU"


def test_set_device_refused_keeps_the_device() -> None:
    reg = registry(Builds())
    reg.swap(Task.ANOMALY, "fusion")
    reg.get(Task.ANOMALY)
    with pytest.raises(ModelError):
        reg.set_device(Task.ANOMALY, "NPU")
    assert reg.active(Task.ANOMALY).device == "CPU"
    with pytest.raises(ModelError):
        reg.set_device(Task.PICK, "TPU")


def test_a_failing_factory_reports_its_error() -> None:
    def broken(spec: ModelSpec) -> None:
        raise OSError("Studio is down")

    reg = Registry(
        {Task.PICK: [ModelSpec(Task.PICK, PICK_A, Kind.STUDIO)]},
        {Task.PICK: PICK_A},
        {Kind.STUDIO: broken},
    )
    with pytest.raises(ModelError, match="Studio is down"):
        reg.get(Task.PICK)
    view = reg.views()[0]
    assert "Studio is down" in view.error
    assert not view.loaded


def test_registry_detector_follows_swaps() -> None:
    reg = registry(Builds())
    detector = RegistryDetector(reg)
    assert detector.infer(None, "red_short")[0] == "patchcore"
    reg.swap(Task.ANOMALY, "fusion")
    assert detector.name == "fusion"
    assert detector.infer(None, None)[0] == "fusion"
    assert not detector.set_device("NPU")


def test_views_are_json() -> None:
    views = to_jsonable(registry(Builds()).views())
    pick = views[0]
    assert pick["task"] == "pick"
    assert pick["active"] == PICK_A
    assert [c["name"] for c in pick["candidates"]] == [PICK_A, PICK_B, "ik"]


# --- config ---------------------------------------------------------------


def test_station_toml_lists_the_tasks() -> None:
    config = load()
    assert set(config.models) == set(Task)
    for task, specs in config.models.items():
        assert config.active_models[task] in {s.name for s in specs}
    place = config.models[Task.PLACE_GOOD]
    assert [s.kind for s in place] == [Kind.IK, Kind.CLASSICAL]
    # Sasank's depth pick and place_bin by default; IK takes over.
    assert config.active_models[Task.PICK] == "depth-pick"
    for task in (Task.PLACE_GOOD, Task.PLACE_BAD):
        assert config.active_models[task] == "place-bin"
    for task in FALLBACK_TASKS:
        assert config.active_models[task] == "ik"


def test_models_section_parses_options() -> None:
    raw = {
        "models": {
            "anomaly": {
                "active": "b",
                "candidates": [
                    {"name": "a", "kind": "openvino", "device": "npu"},
                    {
                        "name": "b",
                        "kind": "fusion",
                        "device": "CPU",
                        "config": "x.yaml",
                    },
                ],
            }
        }
    }
    candidates, active = parse_models(raw)
    assert active[Task.ANOMALY] == "b"
    assert candidates[Task.ANOMALY][0].device == "NPU"
    assert candidates[Task.ANOMALY][1].options == {"config": "x.yaml"}


def test_without_models_section_older_keys_decide() -> None:
    raw = {
        "studio": {"pick_model": "ACT", "pick_device": "npu"},
        "inspect": {"model": "anomalydino", "device": "GPU"},
    }
    candidates, active = parse_models(raw)
    assert active[Task.PICK] == "ACT"
    assert candidates[Task.PICK][0].device == "NPU"
    assert candidates[Task.PICK][-1].kind is Kind.IK
    assert active[Task.ANOMALY] == "anomalydino"
    assert active[Task.PLACE_GOOD] == "ik"


def test_without_any_section_pick_is_ik() -> None:
    candidates, active = parse_models({})
    assert active[Task.PICK] == "ik"
    assert candidates[Task.ANOMALY][0].kind is Kind.OPENVINO


def test_fusion_backend_derives_a_fusion_candidate() -> None:
    raw = {"inspect": {"backend": "fusion", "fusion_config": "f.yaml"}}
    candidates, active = parse_models(raw)
    assert active[Task.ANOMALY] == "fusion"
    assert candidates[Task.ANOMALY][0].options == {"config": "f.yaml"}


@pytest.mark.parametrize(
    "section",
    [
        {"candidates": []},
        {"active": "x", "candidates": [{"name": "a", "kind": "ik"}]},
        {"candidates": [{"name": "a", "kind": "ik"}] * 2},
        {"candidates": [{"name": "a", "kind": "studio", "device": "TPU"}]},
    ],
)
def test_bad_models_section_is_rejected(section: dict) -> None:
    with pytest.raises(ValueError):
        parse_models({"models": {"pick": section}})


# --- orchestrator -----------------------------------------------------------


def rig(builds: Builds) -> tuple[Orchestrator, FakeSkill]:
    pick_ik = FakeSkill("ik_pick", Strategy.IK, ticks=2)
    orch = Orchestrator(
        load(),
        FakeCell(),
        {
            Step.PICK: (None, pick_ik),
            Step.PLACE: (None, FakeSkill("ik_place", Strategy.IK)),
            Step.HOME: (None, FakeSkill("home", Strategy.TAUGHT)),
        },
        clock=Clock(),
        registry=registry(builds),
    )
    return orch, pick_ik


def run_until(orch: Orchestrator, done, ticks: int = 500) -> None:  # noqa: ANN001
    for _ in range(ticks):
        if done(orch):
            return
        orch.tick()
    raise AssertionError("condition not reached")


def test_run_uses_the_active_model() -> None:
    builds = Builds()
    orch, pick_ik = rig(builds)
    orch.command("step")
    run_until(orch, lambda o: o.run_state is RunState.IDLE)
    pick = orch.registry.cached(Task.PICK)
    assert pick.starts == 1
    assert pick_ik.starts == 0


def test_swap_command_changes_the_next_pick() -> None:
    builds = Builds()
    orch, _ = rig(builds)
    ok, why = orch.command("swap_model", task="pick", model=PICK_B)
    assert ok, why
    assert orch.registry.cached(Task.PICK).name == PICK_B
    orch.command("step")
    run_until(orch, lambda o: o.run_state is RunState.IDLE)
    assert orch.registry.cached(Task.PICK).starts == 1
    views = {v.task: v for v in orch.snapshot().models}
    assert views["pick"].active == PICK_B
    assert views["pick"].loaded


def test_swap_command_refused_mid_step() -> None:
    orch, _ = rig(Builds())
    orch.command("step")
    run_until(orch, lambda o: o.step is Step.PICK and o.supervisor.busy)
    ok, why = orch.command("swap_model", task="pick", model=PICK_B)
    assert not ok
    assert why
    assert orch.registry.active(Task.PICK).name == PICK_A


def test_swap_to_ik_runs_the_classical_pick() -> None:
    orch, pick_ik = rig(Builds())
    assert orch.command("swap_model", task="pick", model="ik")[0]
    orch.command("step")
    run_until(orch, lambda o: o.run_state is RunState.IDLE)
    assert pick_ik.starts == 1


def test_set_device_reaches_the_registry() -> None:
    orch, _ = rig(Builds())
    ok, _why = orch.command("set_device", model="pick", device="CPU")
    assert ok
    assert orch.registry.active(Task.PICK).device == "CPU"
    ok, why = orch.command("set_device", model="pick", device="TPU")
    assert not ok
    assert "TPU" in why


def test_fake_mode_shows_models(tmp_path: Path) -> None:
    from shalemaro.hmi.fake import build_fake

    orch, cell, _ = build_fake(load(), tmp_path, seed=1)
    assert cell.registry is orch.registry
    tasks = {v.task for v in orch.snapshot().models}
    assert tasks == {t.value for t in Task}
    assert orch.command("swap_model", task="anomaly", model="fusion")[0]
    result = cell.inspect("red_short")
    assert (result.model, result.device) == ("fusion", "CPU")
    assert not orch.command("set_device", model="anomaly", device="NPU")[0]


def test_registry_detector_frames_from_active_option() -> None:
    from shalemaro.models import Registry, RegistryDetector, parse_models

    raw = {
        "models": {
            "anomaly": {
                "active": "fusion",
                "candidates": [
                    {"name": "patchcore", "kind": "openvino", "device": "GPU"},
                    {
                        "name": "fusion",
                        "kind": "fusion",
                        "device": "CPU",
                        "frames": 5,
                    },
                ],
            }
        }
    }
    candidates, active = parse_models(raw)
    registry = Registry(candidates, active, {})
    detector = RegistryDetector(registry)
    assert detector.frames == 5
    registry.swap("anomaly", "patchcore")
    assert detector.frames is None
