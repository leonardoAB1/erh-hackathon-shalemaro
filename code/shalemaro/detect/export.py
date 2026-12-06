"""Export the Anomalib checkpoints of ``lego-t1-dataset`` to OpenVINO IR.

Runs in Anomalib's environment (``~/anomalib-env`` on the station, which
has anomalib, torch, nncf and onnxscript). From ``code/`` of a checkout::

    PYTHONPATH=. ~/anomalib-env/bin/python -m shalemaro.detect.export \\
        --runs ~/shalemaro-data/lego-t1-dataset/runs \\
        --out ~/shalemaro-data/models/anomalib \\
        --camera inspect --model patchcore --precisions FP32 FP16 INT8

Every IR lands in ``<out>/<camera>/<model>/<brick>/<PRECISION>/`` (see
``layout``) with a ``metadata.json``: the raw threshold and min/max of
Anomalib's post-processor, the input size and where it came from.

Precisions use Anomalib's compression: FP32 is none, FP16 is
``CompressionType.FP16`` and INT8 is ``CompressionType.INT8`` (weights to
INT8, compute in float). With ``--dataset`` INT8 becomes
``CompressionType.INT8_PTQ``, full post-training quantisation calibrated on
the brick's ``train/good`` crops.
"""

import argparse
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from shalemaro.detect.layout import (
    BIN_FILE,
    BRICKS,
    DEFAULT_MODEL,
    METADATA_FILE,
    MODEL_FOLDERS,
    PRECISIONS,
    XML_FILE,
    camera_folder,
    check_precision,
    find_checkpoints,
    folder_from_brick,
    ir_dir,
)

DEFAULT_INPUT_SIZE = (256, 256)
"""When the checkpoint names no resize (PatchCore's default)."""
ANOMALIB_OV_SUBDIR = Path("weights") / "openvino"
"""Where Anomalib's ``to_openvino`` writes under its export root."""
POST_PROCESSOR_KEYS = {
    "image_threshold": "post_processor._image_threshold",
    "pixel_threshold": "post_processor._pixel_threshold",
    "image_min": "post_processor.image_min",
    "image_max": "post_processor.image_max",
    "pixel_min": "post_processor.pixel_min",
    "pixel_max": "post_processor.pixel_max",
}
MODEL_CLASSES = {"patchcore": "Patchcore", "anomalydino": "AnomalyDINO"}
"""Our model name to the class in ``anomalib.models``."""
RESIZE_CLASS = "Resize"
NORMAL_DIR = "train/good"
PTQ_BATCH_SIZE = 8


def compression_for(precision: str, has_dataset: bool) -> str | None:
    """Member name of Anomalib's ``CompressionType`` for a precision, or
    None for no compression."""
    precision = check_precision(precision)
    if precision == "FP32":
        return None
    if precision == "FP16":
        return "FP16"
    return "INT8_PTQ" if has_dataset else "INT8"


def resize_from_config(config: dict | None) -> tuple[int, int] | None:
    """The Resize size in Anomalib's saved pre-processor config."""
    if not config:
        return None
    stack = [config]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if str(node.get("class_path", "")).endswith(RESIZE_CLASS):
                size = node.get("init_args", {}).get("size")
                if isinstance(size, int):
                    return size, size
                if isinstance(size, list | tuple) and len(size) == 2:
                    return int(size[0]), int(size[1])
            stack.extend(node.values())
        elif isinstance(node, list | tuple):
            stack.extend(node)
    return None


def as_float(value: Any) -> float:
    """A tensor, array or number as a Python float (NaN stays NaN)."""
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def post_processor_stats(state_dict: dict) -> dict[str, float]:
    return {
        name: as_float(state_dict[key])
        for name, key in POST_PROCESSOR_KEYS.items()
        if key in state_dict
    }


def metadata_for(
    checkpoint: dict,
    *,
    camera: str,
    model: str,
    brick: str,
    precision: str,
    compression: str | None,
    source: Path,
    input_size: tuple[int, int],
    anomalib_version: str,
) -> dict:
    """What the detector needs next to the IR, and where it came from."""
    stats = post_processor_stats(checkpoint.get("state_dict", {}))
    return {
        "camera": camera,
        "model": model,
        "brick": brick,
        "precision": precision,
        "compression": compression,
        "input_size": list(input_size),
        "input_format": "RGB float 0..1, NCHW",
        "normalised": True,
        "normalised_threshold": 0.5,
        **stats,
        "hyper_parameters": {
            k: str(v)
            for k, v in (checkpoint.get("hyper_parameters") or {}).items()
        },
        "source_checkpoint": str(source),
        "anomalib_version": anomalib_version,
        "exported_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def ptq_datamodule(
    dataset_dir: Path, camera: str, brick: str, input_size: tuple[int, int]
) -> Any:
    """The brick's crops, resized to the model input, for INT8 PTQ."""
    from anomalib.data import Folder
    from torchvision.transforms.v2 import Resize

    root = Path(dataset_dir) / camera_folder(camera) / folder_from_brick(brick)
    return Folder(
        name=brick,
        root=root,
        normal_dir=NORMAL_DIR,
        train_batch_size=PTQ_BATCH_SIZE,
        eval_batch_size=PTQ_BATCH_SIZE,
        augmentations=Resize(list(input_size)),
    )


def export_one(
    checkpoint_path: Path,
    out_dir: Path,
    *,
    camera: str,
    model: str,
    brick: str,
    precision: str,
    dataset_dir: Path | None = None,
) -> Path:
    """Exports one checkpoint to ``out_dir/model.xml`` plus metadata."""
    import anomalib
    import anomalib.models
    import torch
    from anomalib.deploy import CompressionType

    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    input_size = (
        resize_from_config(checkpoint.get("anomalib_pre_processor_config"))
        or DEFAULT_INPUT_SIZE
    )
    compression = compression_for(precision, dataset_dir is not None)
    model_class = getattr(anomalib.models, MODEL_CLASSES[model])
    lightning = model_class.load_from_checkpoint(
        checkpoint_path, map_location="cpu"
    )
    lightning.eval()
    datamodule = None
    if compression == "INT8_PTQ":
        datamodule = ptq_datamodule(dataset_dir, camera, brick, input_size)
        datamodule.setup()
    with tempfile.TemporaryDirectory() as tmp:
        written = lightning.to_openvino(
            export_root=Path(tmp),
            model_file_name=XML_FILE.removesuffix(".xml"),
            input_size=input_size,
            compression_type=(
                CompressionType[compression] if compression else None
            ),
            datamodule=datamodule,
        )
        source = Path(written).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in (XML_FILE, BIN_FILE):
            shutil.move(str(source / name), out_dir / name)
    metadata = metadata_for(
        checkpoint,
        camera=camera,
        model=model,
        brick=brick,
        precision=precision,
        compression=compression,
        source=checkpoint_path,
        input_size=input_size,
        anomalib_version=anomalib.__version__,
    )
    (out_dir / METADATA_FILE).write_text(
        json.dumps(metadata, indent=2) + "\n", newline="\n"
    )
    return out_dir / XML_FILE


def plan(
    runs_dir: Path,
    out_dir: Path,
    camera: str,
    model: str,
    bricks: list[str] | None,
    precisions: list[str],
    version: str | None = None,
) -> list[tuple[str, str, Path, Path]]:
    """(brick, precision, checkpoint, IR folder) for every export to do.

    Without a version, each brick's latest run (see ``find_checkpoints``).
    """
    found = find_checkpoints(runs_dir, camera, model, version)
    wanted = bricks or sorted(found)
    missing = [b for b in wanted if b not in found]
    if missing:
        raise FileNotFoundError(
            f"no {model} checkpoint for {missing} under {runs_dir}"
        )
    return [
        (
            brick,
            check_precision(precision),
            found[brick],
            ir_dir(out_dir, camera, model, brick, precision),
        )
        for brick in wanted
        for precision in precisions
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--camera", default="inspect")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, choices=sorted(MODEL_FOLDERS)
    )
    parser.add_argument(
        "--bricks", nargs="*", help=f"default: all trained ({BRICKS})"
    )
    parser.add_argument("--precisions", nargs="+", default=list(PRECISIONS))
    parser.add_argument(
        "--dataset",
        type=Path,
        help="lego-t1-dataset folder: makes INT8 a full PTQ on train/good",
    )
    parser.add_argument(
        "--version",
        help="run folder, e.g. v0 (default: latest, else v0)",
    )
    parser.add_argument(
        "--skip-existing", action="store_true", help="keep IR already there"
    )
    args = parser.parse_args(argv)
    jobs = plan(
        args.runs,
        args.out,
        args.camera,
        args.model,
        args.bricks,
        args.precisions,
        args.version,
    )
    for brick, precision, checkpoint, folder in jobs:
        if args.skip_existing and (folder / XML_FILE).is_file():
            print(f"skip {brick} {precision}: {folder}")
            continue
        print(f"export {brick} {precision} -> {folder}", flush=True)
        try:
            export_one(
                checkpoint,
                folder,
                camera=args.camera,
                model=args.model,
                brick=brick,
                precision=precision,
                dataset_dir=args.dataset,
            )
        except Exception as error:  # noqa: BLE001 - go on with the others
            print(f"FAILED {brick} {precision}: {error}", flush=True)


if __name__ == "__main__":
    main()
