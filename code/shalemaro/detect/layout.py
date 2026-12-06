"""Where the Anomalib checkpoints and the exported OpenVINO IR live.

The checkpoints come from the ``lego-t1-dataset`` runs (Hugging Face
``shalemaro-erh/shalemaro-data``)::

    <runs>/<camera folder>/<Model folder>/<brick>_block/v0/weights/
        lightning/model.ckpt

The export writes one IR per camera, model, brick and precision::

    <models>/<camera>/<model>/<brick>/<PRECISION>/model.xml, model.bin,
        metadata.json, model.json

The IR stays out of git: a PatchCore IR is about 128 MB at FP32, so it
lives in the data folder (``~/shalemaro-data`` on the station) next to the
recordings and is backed up with them.
"""

import os
from pathlib import Path

from shalemaro.bench.paths import DATA_DIR_ENV, REPO_ROOT

BRICKS = (
    "baby_blue_long",
    "blue_short",
    "green_long",
    "green_short",
    "pink_long",
    "red_long",
    "red_short",
    "yellow_short",
)
BRICK_FOLDER_SUFFIX = "_block"

CAMERA_FOLDERS = {"inspect": "inspect_camera", "gripper": "gripper"}
"""Our camera name to the folder name in the dataset and the runs."""

MODEL_FOLDERS = {"patchcore": "Patchcore", "anomalydino": "AnomalyDINO"}
"""Our model name to the folder Anomalib wrote the runs to."""

PRECISIONS = ("FP32", "FP16", "INT8")
DEFAULT_MODEL = "patchcore"
DEFAULT_PRECISION = "FP16"
DEFAULT_RUN_VERSION = "v0"
LATEST_RUN = "latest"
"""Anomalib's link to the newest run of a brick. ``find_checkpoints``
prefers it: the v0 AnomalyDINO runs used background masking, which cannot
be exported."""

MODELS_SUBDIR = Path("models") / "anomalib"
XML_FILE = "model.xml"
BIN_FILE = "model.bin"
METADATA_FILE = "metadata.json"
CARD_FILE = "model.json"
CHECKPOINT_PARTS = ("weights", "lightning", "model.ckpt")


def brick_from_folder(folder: str) -> str:
    """``red_short_block`` -> ``red_short``."""
    return folder.removesuffix(BRICK_FOLDER_SUFFIX)


def folder_from_brick(brick: str) -> str:
    """``red_short`` -> ``red_short_block``."""
    return f"{brick_from_folder(brick)}{BRICK_FOLDER_SUFFIX}"


def camera_folder(camera: str) -> str:
    if camera not in CAMERA_FOLDERS:
        raise ValueError(
            f"unknown camera {camera!r}, expected one of "
            f"{sorted(CAMERA_FOLDERS)}"
        )
    return CAMERA_FOLDERS[camera]


def model_folder(model: str) -> str:
    if model not in MODEL_FOLDERS:
        raise ValueError(
            f"unknown model {model!r}, expected one of {sorted(MODEL_FOLDERS)}"
        )
    return MODEL_FOLDERS[model]


def check_precision(precision: str) -> str:
    upper = precision.upper()
    if upper not in PRECISIONS:
        raise ValueError(
            f"unknown precision {precision!r}, expected one of {PRECISIONS}"
        )
    return upper


def default_models_dir() -> Path:
    """``<data>/models/anomalib``; data is SHALEMARO_DATA_DIR or ``data/``."""
    base = Path(os.environ.get(DATA_DIR_ENV, REPO_ROOT / "data"))
    return base / MODELS_SUBDIR


def ir_dir(
    models_dir: Path,
    camera: str,
    model: str,
    brick: str,
    precision: str,
) -> Path:
    """Folder of one exported IR."""
    camera_folder(camera)
    model_folder(model)
    return (
        Path(models_dir)
        / camera
        / model
        / brick_from_folder(brick)
        / check_precision(precision)
    )


def checkpoint_path(
    runs_dir: Path,
    camera: str,
    model: str,
    brick: str,
    version: str = DEFAULT_RUN_VERSION,
) -> Path:
    return (
        Path(runs_dir)
        / camera_folder(camera)
        / model_folder(model)
        / folder_from_brick(brick)
        / version
        / Path(*CHECKPOINT_PARTS)
    )


def find_checkpoints(
    runs_dir: Path,
    camera: str,
    model: str,
    version: str | None = None,
) -> dict[str, Path]:
    """Every trained brick for a camera and model, brick -> checkpoint.

    Without a version, each brick's ``latest`` run, else its v0 run."""
    root = Path(runs_dir) / camera_folder(camera) / model_folder(model)
    found: dict[str, Path] = {}
    if not root.is_dir():
        return found
    for brick_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        versions = [version] if version else [LATEST_RUN, DEFAULT_RUN_VERSION]
        for run in versions:
            ckpt = brick_dir / run / Path(*CHECKPOINT_PARTS)
            if ckpt.is_file():
                found[brick_from_folder(brick_dir.name)] = ckpt
                break
    return found


def exported_bricks(
    models_dir: Path, camera: str, model: str, precision: str
) -> list[str]:
    """Bricks with an IR for this camera, model and precision."""
    root = Path(models_dir) / camera / model
    if not root.is_dir():
        return []
    precision = check_precision(precision)
    return sorted(
        p.name for p in root.iterdir() if (p / precision / XML_FILE).is_file()
    )
