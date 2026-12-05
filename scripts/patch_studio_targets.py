"""Let a Physical AI Studio session move the arm to joint targets.

Studio drives the follower with teleoperation or a model only. The classical
skills (taught poses, IK) need to send joint targets, so this patch adds,
in Studio's runtime session:

- a ``targets`` control, ``{"type": "targets", "hz": 50, "max_step": 1.0}``
  for ``set_control``. It starts by holding where the arm is, then moves
  towards the latest targets, at most ``max_step`` (robot units) per joint
  per tick
- the ``set_targets`` command, ``{"targets": {"shoulder_pan.pos": 10.0}}``,
  served by the targets control while it runs. Joints left out keep their
  target
- the ``release_torque`` command, served by the follower's robot worker:
  torque off on every servo and no more actions, so the arm goes limp. It
  stays limp until the environment is loaded again (or reloaded), which
  connects the follower afresh with torque on

Run on the station, with any Python, while Studio's backend is stopped or
before restarting it:

    python3 scripts/patch_studio_targets.py ~/physical-ai-studio
    python3 scripts/patch_studio_targets.py ~/physical-ai-studio --revert

Safe to run again. The patched files are tracked in Studio's git checkout:
each original is kept as ``<file>.orig`` and ``--revert`` puts it back and
deletes the new control file. Revert before updating Studio. Takes effect
after Studio's backend restarts.
"""

import argparse
import shutil
import sys
from pathlib import Path

MARKER = "# shalemaro targets patch"
SRC = "application/backend/src"
SCHEMAS = f"{SRC}/schemas/runtime_session.py"
CONTROLS = f"{SRC}/runtime_session/controls/__init__.py"
WORKER = f"{SRC}/workers/robot_worker.py"
TARGETS = f"{SRC}/runtime_session/controls/targets.py"

OLD_UNION = (
    "ControlConfig = Annotated[\n"
    "    TeleopControlConfig | ModelControlConfig | AutopilotControlConfig,"
    ' Field(discriminator="type")\n'
    "]\n"
)
NEW_UNION = (
    f'''class TargetsControlConfig(BaseModel):  {MARKER}
    """Move the follower towards the latest ``set_targets``, a bounded step per tick."""

    type: Literal["targets"] = "targets"
    hz: float = Field(50, gt=0, le=500, description="How often the command steps towards the targets")
    max_step: float = Field(1.0, gt=0, description="Most a joint's command moves per tick, in the robot's units")


class SetTargetsCommand(BaseModel):  {MARKER}
    """Joint targets for the running targets control, by feature name; joints left out keep theirs."""

    command: Literal["set_targets"] = "set_targets"
    request_id: str
    targets: dict[str, float]


'''
    "ControlConfig = Annotated[\n"
    "    TeleopControlConfig | ModelControlConfig | AutopilotControlConfig"
    f' | TargetsControlConfig,  {MARKER}\n'
    '    Field(discriminator="type"),\n'
    "]\n"
)

OLD_BUILD = "    if not isinstance(config, TeleopControlConfig):\n"
NEW_BUILD = (
    f"""    from schemas.runtime_session import TargetsControlConfig  {MARKER}

    if isinstance(config, TargetsControlConfig):  {MARKER}
        from runtime_session.controls.targets import TargetsControl  {MARKER}

        return TargetsControl(store, config, bus)  {MARKER}
"""
    + OLD_BUILD
)

OLD_YIELD = "                    yield driver\n"
NEW_YIELD = (
    "                    _shalemaro_serve_release(self, driver)"
    f"  {MARKER}\n" + OLD_YIELD
)
OLD_ACTION = (
    "            action = None if self.observe_only"
    " else self._store.read(ACTION)\n"
)
NEW_ACTION = (
    "            released = getattr(self, '_shalemaro_released', False)"
    f"  {MARKER}\n"
    "            action = None if self.observe_only or released"
    " else self._store.read(ACTION)\n"
)
NEW_RELEASE = f'''

def _shalemaro_serve_release(worker, driver) -> None:  # noqa: ANN001  {MARKER}
    """Serve ``release_torque`` on the session's bus: torque off, no more actions.

    The handler runs on this worker's loop between ticks, so it never talks to the
    servos while a tick does. The arm stays limp until the environment is loaded again.
    """
    from runtime_session.bus import command_key  # noqa: PLC0415
    from schemas.runtime_session import CommandDone  # noqa: PLC0415

    if worker._bus is None or worker.observe_only:
        return

    def release(_command: dict) -> CommandDone:
        worker._shalemaro_released = True
        if hasattr(driver, "torque_on_disconnect"):
            driver.torque_on_disconnect = False  # do not re-hold when disconnecting
        driver.set_torque(enabled=False)
        logger.warning("Robot worker {{}}: torque released on request", worker.name)
        return CommandDone()

    worker._bus.serve(command_key("release_torque"), dict, release)
'''

TARGETS_CONTROL = f'''"""Move the follower towards joint targets, a bounded step per tick.  {MARKER}

Added by shalemaro's scripts/patch_studio_targets.py. The control starts by
holding where the follower is. ``set_targets`` sets the joints it moves
towards; every tick the command moves at most ``max_step`` towards them and is
written as the action, due now, so the robot worker sends it as it is.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np

from runtime_session.controls.base import Commands, Control
from runtime_session.store import ACTION, STATE
from schemas.runtime_session import CommandDone, SetTargetsCommand

if TYPE_CHECKING:
    from runtime_session.bus import Bus
    from runtime_session.store import Store
    from schemas.runtime_session import TargetsControlConfig


class TargetsControl(Control):
    def __init__(self, store: Store, config: TargetsControlConfig, bus: Bus | None = None) -> None:
        super().__init__(store, config, name="TargetsControl", hz=config.hz, bus=bus)
        self.max_step = config.max_step
        self.names = store.spec.joint_names
        self.command: np.ndarray | None = None
        self.targets: np.ndarray | None = None

    def on_start(self) -> None:
        state = self.store.read(STATE)
        self.command = None if state is None else state.value.astype(np.float64)
        self.targets = None

    def commands(self) -> Commands:
        return {{"set_targets": (SetTargetsCommand, self.set_targets)}}

    def set_targets(self, command: SetTargetsCommand) -> CommandDone:
        unknown = sorted(set(command.targets) - set(self.names))
        if unknown:
            raise ValueError(f"Unknown joints {{unknown}}; this follower has {{list(self.names)}}")
        base = self.targets if self.targets is not None else self.command
        if base is None:
            state = self.store.read(STATE)
            if state is None:
                raise ValueError("The follower has not been measured yet")
            base = state.value.astype(np.float64)
        targets = base.copy()
        for index, name in enumerate(self.names):
            if name in command.targets:
                targets[index] = command.targets[name]
        self.targets = targets
        return CommandDone()

    def on_tick(self) -> None:
        if self.command is None:
            state = self.store.read(STATE)
            if state is None:
                return
            self.command = state.value.astype(np.float64)
        if self.targets is None:
            return  # the session's hold stays in the action
        step = np.clip(self.targets - self.command, -self.max_step, self.max_step)
        self.command = self.command + step
        self.store.write(ACTION, self.command, timestamp=time.monotonic())
'''

EDITS: dict[str, list[tuple[str, str]]] = {
    SCHEMAS: [(OLD_UNION, NEW_UNION)],
    CONTROLS: [(OLD_BUILD, NEW_BUILD)],
    WORKER: [(OLD_YIELD, NEW_YIELD), (OLD_ACTION, NEW_ACTION)],
}
APPEND: dict[str, str] = {WORKER: NEW_RELEASE}


def orig(path: Path) -> Path:
    return path.with_name(path.name + ".orig")


def apply(studio: Path) -> list[str]:
    """Patch every file not patched yet. Checks every file before writing
    any, so a changed Studio is left untouched.

    Raises:
        SystemExit: A file is missing or its code changed.
    """
    todo = {}
    for name, edits in EDITS.items():
        path = studio / name
        if not path.exists():
            sys.exit(f"Not found: {path}")
        text = path.read_text()
        if MARKER in text:
            continue
        for old, _new in edits:
            if text.count(old) != 1:
                sys.exit(f"Studio's code changed in {path}, patch not applied")
        todo[path] = text

    done = []
    for path, text in todo.items():
        shutil.copy2(path, orig(path))
        name = str(path.relative_to(studio))
        for old, new in EDITS[name]:
            text = text.replace(old, new)
        if name in APPEND:
            text = text.rstrip("\n") + APPEND[name]
        path.write_text(text, newline="\n")
        done.append(name)
    targets = studio / TARGETS
    if not targets.exists():
        targets.write_text(TARGETS_CONTROL, newline="\n")
        done.append(TARGETS)
    return done


def revert(studio: Path) -> list[str]:
    """Put every original back and delete the new control file."""
    done = []
    for name in EDITS:
        path = studio / name
        if path.exists() and MARKER in path.read_text() and orig(path).exists():
            shutil.copy2(orig(path), path)
            orig(path).unlink()
            done.append(name)
    targets = studio / TARGETS
    if targets.exists() and MARKER in targets.read_text():
        targets.unlink()
        done.append(TARGETS)
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studio_dir", type=Path)
    parser.add_argument("--revert", action="store_true")
    args = parser.parse_args()
    studio = args.studio_dir.expanduser()

    if args.revert:
        done = revert(studio)
        print("Reverted " + ", ".join(done) if done else "Nothing to revert")
        return
    done = apply(studio)
    print("Patched " + ", ".join(done) if done else "Already patched")


if __name__ == "__main__":
    main()
