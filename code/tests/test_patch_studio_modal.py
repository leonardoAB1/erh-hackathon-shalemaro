"""scripts/patch_studio_modal.py on a minimal copy of Studio's modal_app."""

import ast
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/patch_studio_modal.py"

# Only the lines the patch anchors on, as Studio (erh2026) has them.
MODAL_APP = """import os

import modal

app = modal.App(os.environ.get("PHYSICALAI_MODAL_APP", "physicalai-trainer"))
volume = modal.Volume.from_name(
    os.environ.get("PHYSICALAI_MODAL_VOLUME", "physicalai-training"), \
create_if_missing=True
)
image = modal.Image.from_registry(
    "trainer:main",
)
secret_name = os.environ.get("PHYSICALAI_MODAL_SECRET")
"""


def load():
    spec = importlib.util.spec_from_file_location("patch_modal", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def studio(tmp_path: Path) -> Path:
    path = tmp_path / load().MODAL_APP
    path.parent.mkdir(parents=True)
    path.write_text(MODAL_APP)
    return tmp_path


def test_apply_bakes_the_names_into_the_image(studio: Path) -> None:
    patch = load()
    assert patch.apply(studio)
    text = (studio / patch.MODAL_APP).read_text()
    ast.parse(text)
    assert ").env(_deploy_env)" in text
    assert 'secret_name = _deploy_env["PHYSICALAI_MODAL_SECRET"]' in text
    assert not patch.apply(studio)


def test_revert_restores_the_original(studio: Path) -> None:
    patch = load()
    patch.apply(studio)
    assert patch.revert(studio)
    assert (studio / patch.MODAL_APP).read_text() == MODAL_APP
    assert not patch.revert(studio)


def test_a_hand_applied_fix_counts_as_patched(studio: Path) -> None:
    patch = load()
    patch.apply(studio)
    path = studio / patch.MODAL_APP
    path.write_text(path.read_text().replace(patch.MARKER + "\n", ""))
    assert not patch.apply(studio)


def test_a_changed_studio_is_left_alone(studio: Path) -> None:
    patch = load()
    path = studio / patch.MODAL_APP
    path.write_text(MODAL_APP.replace("secret_name", "the_secret"))
    with pytest.raises(SystemExit):
        patch.apply(studio)
    assert "the_secret" in path.read_text()
