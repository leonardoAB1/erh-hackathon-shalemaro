"""Which model solves each task, swappable from the HMI.

Every task of the cell (pick, place on the good tray, place on the bad
tray, anomaly detection, and the classical skill that takes over a pick
or a place) has candidates: models that solve it, declared in
``station.toml`` under ``[models.<task>]``. One candidate is active. The
operator swaps it, or moves it to another device, between cycles.

A model is built only when it is first needed (``get``) and cached until
it is swapped or released. How a model is built depends on its kind
(``studio``, ``openvino``, ``fusion``, ``classical``, ``ik``) and comes
from factories
the caller injects: the station supplies the real ones, the laptop demo
fakes. This module imports nothing heavy.

The CPU runs the logic; models run where their spec says (GPU or NPU
mostly). An ``ik`` candidate means no learned model: the step uses its
classical fallback. A ``classical`` candidate is a classical skill with no
model either (depth pick, place bin): it runs on the CPU in place of the
learned skill, or as the takeover fallback (``pick_fallback``,
``place_fallback``).
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

from shalemaro.contracts import ModelCandidate, ModelView


class Task(StrEnum):
    PICK = "pick"
    PLACE_GOOD = "place_good"
    PLACE_BAD = "place_bad"
    ANOMALY = "anomaly"
    PICK_FALLBACK = "pick_fallback"
    """The classical skill a pick falls back to, or that takes it over."""
    PLACE_FALLBACK = "place_fallback"
    """The classical skill a place (either tray) falls back to."""


class Kind(StrEnum):
    STUDIO = "studio"
    """A Studio policy (ACT, SmolVLA), loaded in the runtime session."""
    OPENVINO = "openvino"
    """Anomalib IR per brick, ``detect.anomalib_ov.OpenVinoDetector``."""
    FUSION = "fusion"
    """YOLO and an Anomalib checkpoint, ``detect.fusion.FusionDetector``."""
    CLASSICAL = "classical"
    """A classical skill picked by name (``policy.classical_skills``)."""
    IK = "ik"
    """No learned model: the classical skill does the step."""


CPU_KINDS = (Kind.IK, Kind.CLASSICAL)
"""Kinds with no model to offload: they run on the CPU only."""
FALLBACK_TASKS = (Task.PICK_FALLBACK, Task.PLACE_FALLBACK)


DEVICES = ("CPU", "GPU", "NPU")
MODELS_SECTION = "models"
STUDIO_SECTION = "studio"
INSPECT_SECTION = "inspect"
IK_NAME = "ik"
FUSION_NAME = "fusion"
DEFAULT_MODEL_DEVICE = "GPU"
DEFAULT_INSPECT_MODEL = "patchcore"
DEFAULT_INSPECT_DEVICE = "NPU"
SPEC_KEYS = ("name", "kind", "device", "start_pose")
INSPECT_OPTIONS = ("precision", "default_brick")
FUSION_OPTIONS = {
    "fusion_config": "config",
    "fusion_stream": "stream",
    "fusion_python": "python",
    "fusion_backend": "backend",
}


@dataclass(frozen=True)
class ModelSpec:
    task: Task
    name: str
    kind: Kind
    device: str = "CPU"
    options: dict[str, Any] = field(default_factory=dict, compare=False)
    """Kind-specific settings: Studio task prompt, IR precision, fusion
    config path, ..."""
    start_pose: str = field(default="", compare=False)
    """The ``[poses.<name>]`` a motion skill starts from; empty for the
    ``[cycle] start_pose`` default."""


Factory = Callable[[ModelSpec], Any]
"""Builds the model of a spec. May raise; the error reaches the operator."""


class ModelError(RuntimeError):
    """A model cannot be swapped, moved or built; the message says why."""


def _ik(task: Task) -> ModelSpec:
    return ModelSpec(task, IK_NAME, Kind.IK, "CPU")


def _spec(task: Task, item: dict) -> ModelSpec:
    kind = Kind(item.get("kind", Kind.STUDIO))
    device = str(item.get("device", "CPU" if kind in CPU_KINDS else ""))
    device = (device or DEFAULT_MODEL_DEVICE).upper()
    if device not in DEVICES:
        raise ValueError(f"[models.{task}] {item['name']}: device {device}")
    options = {k: v for k, v in item.items() if k not in SPEC_KEYS}
    start_pose = str(item.get("start_pose", ""))
    return ModelSpec(task, str(item["name"]), kind, device, options, start_pose)


def _derived(raw: dict) -> tuple[dict[Task, list[ModelSpec]], dict]:
    """Candidates from the older ``[studio]`` and ``[inspect]`` keys."""
    studio = raw.get(STUDIO_SECTION, {})
    inspect = raw.get(INSPECT_SECTION, {})
    pick = [_ik(Task.PICK)]
    if studio.get("pick_model"):
        learned = ModelSpec(
            Task.PICK,
            str(studio["pick_model"]),
            Kind.STUDIO,
            str(studio.get("pick_device", DEFAULT_MODEL_DEVICE)).upper(),
        )
        pick.insert(0, learned)
    if inspect.get("backend") == Kind.FUSION:
        options = {
            new: inspect[old]
            for old, new in FUSION_OPTIONS.items()
            if old in inspect
        }
        anomaly = ModelSpec(
            Task.ANOMALY, FUSION_NAME, Kind.FUSION, "CPU", options
        )
    else:
        anomaly = ModelSpec(
            Task.ANOMALY,
            str(inspect.get("model", DEFAULT_INSPECT_MODEL)),
            Kind.OPENVINO,
            str(inspect.get("device", DEFAULT_INSPECT_DEVICE)).upper(),
            {k: inspect[k] for k in INSPECT_OPTIONS if k in inspect},
        )
    candidates = {
        Task.PICK: pick,
        Task.PLACE_GOOD: [_ik(Task.PLACE_GOOD)],
        Task.PLACE_BAD: [_ik(Task.PLACE_BAD)],
        Task.ANOMALY: [anomaly],
        Task.PICK_FALLBACK: [_ik(Task.PICK_FALLBACK)],
        Task.PLACE_FALLBACK: [_ik(Task.PLACE_FALLBACK)],
    }
    return candidates, {t: c[0].name for t, c in candidates.items()}


def parse_models(
    raw: dict,
) -> tuple[dict[Task, list[ModelSpec]], dict[Task, str]]:
    """Candidates and the active name per task, from the whole
    ``station.toml`` dict. A task missing from ``[models]`` falls back to
    the older ``[studio] pick_model`` and ``[inspect]`` keys, or to IK."""
    candidates, active = _derived(raw)
    for key, section in raw.get(MODELS_SECTION, {}).items():
        task = Task(key)
        specs = [_spec(task, item) for item in section.get("candidates", [])]
        if not specs:
            raise ValueError(f"[models.{task}] has no candidates")
        names = [s.name for s in specs]
        if len(names) != len(set(names)):
            raise ValueError(f"[models.{task}] repeats a candidate name")
        chosen = str(section.get("active", names[0]))
        if chosen not in names:
            raise ValueError(f"[models.{task}] active {chosen!r} not listed")
        candidates[task] = specs
        active[task] = chosen
    return candidates, active


class Registry:
    """The candidates per task, the active one, and the built models."""

    def __init__(
        self,
        candidates: dict[Task, list[ModelSpec]],
        active: dict[Task, str],
        factories: dict[Kind, Factory],
    ) -> None:
        self._candidates = {
            task: {spec.name: spec for spec in specs}
            for task, specs in candidates.items()
        }
        self._active = dict(active)
        self._factories = dict(factories)
        self._built: dict[Task, Any] = {}
        self.errors: dict[Task, str] = {}
        """The last build error per task, shown next to the selector."""

    @classmethod
    def from_config(
        cls, raw: dict, factories: dict[Kind, Factory]
    ) -> "Registry":
        return cls(*parse_models(raw), factories)

    def tasks(self) -> list[Task]:
        return list(self._candidates)

    def candidates(self, task: Task | str) -> list[ModelSpec]:
        return list(self._candidates[Task(task)].values())

    def active(self, task: Task | str) -> ModelSpec:
        task = Task(task)
        return self._candidates[task][self._active[task]]

    def is_learned(self, task: Task | str) -> bool:
        """Whether the active candidate is built: anything but ``ik``. A
        ``classical`` skill counts: it replaces the station's own."""
        return self.active(task).kind is not Kind.IK

    def loaded(self, task: Task | str) -> bool:
        """Built, and for a Studio policy also loaded in the session."""
        model = self._built.get(Task(task))
        if model is None:
            return False
        check = getattr(model, "loaded", None)
        return bool(check()) if callable(check) else True

    def cached(self, task: Task | str) -> Any:
        """The built model, or None; never builds."""
        return self._built.get(Task(task))

    def get(self, task: Task | str) -> Any:
        """The active model of the task, built on first use. None for IK.

        Raises:
            ModelError: the factory failed; the old model stays released.
        """
        task = Task(task)
        if task in self._built:
            return self._built[task]
        spec = self.active(task)
        if spec.kind is Kind.IK:
            return None
        factory = self._factories.get(spec.kind)
        if factory is None:
            raise ModelError(f"{spec.name}: no {spec.kind} models here")
        try:
            model = factory(spec)
        except Exception as error:  # noqa: BLE001 - shown to the operator
            self.errors[task] = f"{spec.name}: {error}"
            raise ModelError(self.errors[task]) from error
        self.errors.pop(task, None)
        self._built[task] = model
        return model

    def build(self, task: Task | str, name: str) -> Any:
        """A candidate built on its own, not the active one, not cached:
        for example a second camera's detector.

        Raises:
            ModelError: no such candidate, or its factory failed.
        """
        spec = self._candidates[Task(task)].get(name)
        if spec is None or spec.kind is Kind.IK:
            raise ModelError(f"no {task} model {name!r} to build")
        factory = self._factories.get(spec.kind)
        if factory is None:
            raise ModelError(f"{name}: no {spec.kind} models here")
        try:
            return factory(spec)
        except Exception as error:  # noqa: BLE001 - shown to the operator
            raise ModelError(f"{name}: {error}") from error

    def release(self, task: Task | str) -> None:
        """Drop the built model; it is built again when next needed."""
        model = self._built.pop(Task(task), None)
        close = getattr(model, "release", None)
        if callable(close):
            close()

    def swap(self, task: Task | str, name: str) -> ModelSpec:
        """Make ``name`` the active candidate. Call only between cycles:
        the old model is released at once."""
        task = Task(task)
        if name not in self._candidates[task]:
            known = ", ".join(self._candidates[task])
            raise ModelError(f"{task}: no candidate {name!r} ({known})")
        if name != self._active[task]:
            self.release(task)
            self._active[task] = name
            self.errors.pop(task, None)
        return self.active(task)

    def set_device(self, task: Task | str, device: str) -> ModelSpec:
        """Run the active model on ``device``. A built model that switches
        live (a detector) keeps running; any other is built again."""
        task = Task(task)
        device = device.upper()
        spec = self.active(task)
        cpu_only = spec.kind in CPU_KINDS
        if device not in DEVICES or (cpu_only and device != "CPU"):
            raise ModelError(f"{spec.name} cannot run on {device}")
        model = self._built.get(task)
        switch = getattr(model, "set_device", None)
        if model is not None and callable(switch):
            if not switch(device):
                raise ModelError(f"{spec.name} cannot run on {device}")
        elif model is not None:
            self.release(task)
        moved = replace(spec, device=device)
        self._candidates[task][spec.name] = moved
        return moved

    def views(self, scoreboard: Any = None) -> list[ModelView]:
        """What the HMI shows per task, with each candidate's score."""

        def candidate(task: Task, s: ModelSpec) -> ModelCandidate:
            if scoreboard is None:
                return ModelCandidate(s.name, s.kind.value, s.device)
            score = scoreboard.score(task.value, s.name)
            return ModelCandidate(
                s.name,
                s.kind.value,
                s.device,
                score.tries,
                score.wins,
                score.mean_s,
            )

        return [
            ModelView(
                task=task.value,
                active=self._active[task],
                device=self.active(task).device,
                kind=self.active(task).kind.value,
                loaded=self.loaded(task),
                error=self.errors.get(task, ""),
                candidates=[candidate(task, s) for s in self.candidates(task)],
            )
            for task in self.tasks()
        ]


class RegistryDetector:
    """The active anomaly model as the inspector's ``Detector``.

    Builds it on the first inspection, so a swap takes effect at the next
    block without touching the inspector.
    """

    def __init__(self, registry: Registry, task: Task = Task.ANOMALY):
        self.registry = registry
        self.task = task

    @property
    def name(self) -> str:
        return self.registry.active(self.task).name

    @property
    def device(self) -> str:
        return self.registry.active(self.task).device

    @property
    def frames(self) -> int | None:
        """Frames per inspection of the active model (its ``frames``
        option), None for the ``[inspect]`` default."""
        frames = self.registry.active(self.task).options.get("frames")
        return None if frames is None else int(frames)

    def infer(self, crop_bgr: Any, brick: str | None) -> Any:
        return self.registry.get(self.task).infer(crop_bgr, brick)

    def set_device(self, device: str) -> bool:
        try:
            self.registry.set_device(self.task, device)
        except ModelError:
            return False
        return True
