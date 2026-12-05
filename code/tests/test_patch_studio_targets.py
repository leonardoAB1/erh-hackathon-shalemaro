"""scripts/patch_studio_targets.py on a minimal copy of Studio's snippets."""

import ast
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/patch_studio_targets.py"

# Only the lines the patch anchors on, as Studio (erh2026) has them.
SCHEMAS = """from typing import Annotated, Literal

from pydantic import BaseModel, Field


class TeleopControlConfig(BaseModel):
    type: Literal["teleop"] = "teleop"


class ModelControlConfig(BaseModel):
    type: Literal["model"] = "model"


class AutopilotControlConfig(BaseModel):
    type: Literal["autopilot"] = "autopilot"


ControlConfig = Annotated[
    TeleopControlConfig | ModelControlConfig | AutopilotControlConfig,"""
SCHEMAS += """ Field(discriminator="type")
]


class CommandDone(BaseModel):
    pass
"""
CONTROLS = """def build_control(config, store, leader, bus=None):
    if not isinstance(config, TeleopControlConfig):
        raise ValueError(f"A {config.type} control is not started this way")
    return TeleopControl(store, leader, config, bus)
"""
WORKER = """from loguru import logger


class RobotWorker:
    async def lifecycle(self):
        try:
            if True:
                try:
                    yield driver
                finally:
                    driver.disconnect()
        finally:
            pass

    async def _drive(self, context):
        while True:
            action = None if self.observe_only else self._store.read(ACTION)
"""


@pytest.fixture
def patch():
    spec = importlib.util.spec_from_file_location("patch_targets", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def studio(tmp_path: Path, patch) -> Path:
    for name, text in (
        (patch.SCHEMAS, SCHEMAS),
        (patch.CONTROLS, CONTROLS),
        (patch.WORKER, WORKER),
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return tmp_path


def snapshot(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): p.read_text()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_apply_is_idempotent_and_parses(studio: Path, patch) -> None:
    original = snapshot(studio)
    done = patch.apply(studio)
    assert set(done) == {
        patch.SCHEMAS,
        patch.CONTROLS,
        patch.WORKER,
        patch.TARGETS,
    }
    patched = snapshot(studio)
    for name in (patch.SCHEMAS, patch.CONTROLS, patch.WORKER, patch.TARGETS):
        ast.parse(patched[name])
        assert patch.MARKER in patched[name]
    schemas = patched[patch.SCHEMAS]
    assert "| TargetsControlConfig," in schemas
    assert "class SetTargetsCommand" in schemas
    assert "TargetsControl(store, config, bus)" in patched[patch.CONTROLS]
    assert '"release_torque"' in patched[patch.WORKER]
    assert "_shalemaro_released" in patched[patch.WORKER]
    for name, text in original.items():
        assert patched[name + ".orig"] == text

    assert patch.apply(studio) == []
    assert snapshot(studio) == patched


def test_revert_restores_studio(studio: Path, patch) -> None:
    original = snapshot(studio)
    patch.apply(studio)
    assert len(patch.revert(studio)) == 4
    assert snapshot(studio) == original
    assert patch.revert(studio) == []


def test_changed_studio_is_left_alone(studio: Path, patch) -> None:
    worker = studio / patch.WORKER
    worker.write_text(worker.read_text().replace("yield driver", "yield it"))
    before = snapshot(studio)
    with pytest.raises(SystemExit):
        patch.apply(studio)
    assert snapshot(studio) == before
