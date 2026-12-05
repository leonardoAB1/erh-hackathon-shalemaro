"""Train an Anomalib model on our crops plus chosen external cycles.

Same setup as the ``lego-t1-dataset`` runs (Anomalib ``Folder``, default
``Patchcore``, batch 8), but the training images come from several
sources. Nothing is copied: every run gets a tree of symlinks under
``runs-mixed/``, named ``<source>__<file>`` so each image keeps its source,
and is scored on each test source separately, never pooled.

External cycles used for training are left out of that source's test set,
so train and test never share a cycle. From ``code/`` on the station::

    PYTHONPATH=. ~/anomalib-env/bin/python -m shalemaro.detect.train_mixed \\
        --data ~/shalemaro-data --camera gripper --brick red_short \\
        --train ours quadcore:11,18 --test ours quadcore

``--train quadcore:11,18`` alone trains on their two cycles only. Results
are appended to ``runs-mixed/results.csv``; checkpoints stay in
``runs-mixed/<camera>/``, apart from the ours-only ``runs/``.
"""

import argparse
import csv
import shutil
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from shalemaro.detect.bench import auroc, f1_score
from shalemaro.detect.external import (
    DEFECT_REAL,
    MANIFEST_FILE,
    OURS,
    TEST_GOOD,
    TRAIN_GOOD,
    crop_dir,
    ensure_not_ours,
    parse_episodes,
    resolve_sources,
)

RUNS_MIXED = "runs-mixed"
RESULTS_FILE = "results.csv"
DEFECT_FAKE = "test/defect_fake"
SOURCE_SEPARATOR = "__"
CYCLE_SEPARATOR = ":"
IMAGE_GLOB = "*.png"
BATCH_SIZE = 8
NUM_WORKERS = 2
DECIMALS = 3
TREE_TRAIN = "train/good"
TREE_GOOD = "test/good"
TREE_BAD = "test/bad"
RESULT_FIELDS = (
    "camera",
    "brick",
    "model",
    "train",
    "train_images",
    "test_source",
    "test_good",
    "test_bad",
    "defects",
    "scored",
    "image_AUROC",
    "image_F1",
    "median_good",
    "median_bad",
    "fit_s",
)


@dataclass(frozen=True)
class SourceSpec:
    name: str
    cycles: frozenset[int] | None = None
    """External cycles to train on; None = all of that source's images."""

    @property
    def label(self) -> str:
        if self.cycles is None:
            return self.name
        return f"{self.name}{CYCLE_SEPARATOR}" + ",".join(
            str(c) for c in sorted(self.cycles)
        )


def parse_source(spec: str) -> SourceSpec:
    """``"ours"`` or ``"quadcore:11,18"`` (cycle ranges like ``3-5`` too)."""
    name, _, cycles = spec.partition(CYCLE_SEPARATOR)
    if name == OURS and cycles:
        raise ValueError("our dataset has no cycles to pick")
    return SourceSpec(name, frozenset(parse_episodes(cycles)) or None)


def manifest_paths(
    root: Path,
    camera: str,
    brick: str,
    split: str,
    cycles: Iterable[int] | None = None,
    exclude: Iterable[int] = (),
) -> list[Path]:
    """External crops of one brick and split, filtered by cycle."""
    keep = None if cycles is None else set(cycles)
    skip = set(exclude)
    with (root / MANIFEST_FILE).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return sorted(
        root / r["path"]
        for r in rows
        if r["camera"] == camera
        and r["brick"] == brick
        and r["split"] == split
        and (keep is None or int(r["cycle"]) in keep)
        and int(r["cycle"]) not in skip
    )


def our_paths(root: Path, camera: str, brick: str, split: str) -> list[Path]:
    return sorted(crop_dir(root, camera, brick, split).glob(IMAGE_GLOB))


def train_images(
    data_dir: Path, camera: str, brick: str, specs: Sequence[SourceSpec]
) -> list[tuple[str, Path]]:
    roots = {
        r.name: r.root
        for r in resolve_sources(data_dir, [s.name for s in specs])
    }
    images: list[tuple[str, Path]] = []
    for spec in specs:
        root = roots[spec.name]
        if spec.name == OURS:
            paths = our_paths(root, camera, brick, TRAIN_GOOD)
        else:
            # External good crops sit in train/good (anomaly set) and
            # test/good (episodes); the chosen cycles decide.
            paths = [
                p
                for split in (TRAIN_GOOD, TEST_GOOD)
                for p in manifest_paths(root, camera, brick, split, spec.cycles)
            ]
        images += [(spec.name, p) for p in paths]
    return images


def eval_set(
    data_dir: Path,
    camera: str,
    brick: str,
    source: str,
    train_cycles: Iterable[int] = (),
) -> tuple[list[Path], list[Path], str]:
    """(good, bad, kind of defects) of one test source."""
    (root,) = (r.root for r in resolve_sources(data_dir, [source]))
    if source == OURS:
        return (
            our_paths(root, camera, brick, TEST_GOOD),
            our_paths(root, camera, brick, DEFECT_FAKE),
            "fake",
        )
    good = [
        p
        for split in (TRAIN_GOOD, TEST_GOOD)
        for p in manifest_paths(
            root, camera, brick, split, exclude=train_cycles
        )
    ]
    bad = manifest_paths(root, camera, brick, DEFECT_REAL, exclude=train_cycles)
    return good, bad, "real"


def link_tree(dest: Path, groups: dict[str, list[tuple[str, Path]]]) -> Path:
    """A fresh folder of symlinks: ``dest/<group>/<source>__<file>``."""
    shutil.rmtree(dest, ignore_errors=True)
    for group, images in groups.items():
        folder = dest / group
        folder.mkdir(parents=True, exist_ok=True)
        for source, path in images:
            link = folder / f"{source}{SOURCE_SEPARATOR}{path.name}"
            if not link.exists():
                link.symlink_to(Path(path).resolve())
    return dest


def run_name(specs: Sequence[SourceSpec]) -> str:
    return (
        "+".join(s.label for s in specs)
        .replace(",", "_")
        .replace(CYCLE_SEPARATOR, "-")
    )


def train_and_score(
    data_dir: Path,
    camera: str,
    brick: str,
    train: Sequence[SourceSpec],
    test_sources: Sequence[str],
) -> list[dict]:
    from anomalib.data import Folder
    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    runs = Path(data_dir) / RUNS_MIXED
    ensure_not_ours(runs, data_dir)
    name = run_name(train)
    work = runs / "trees" / camera / brick / name
    images = train_images(data_dir, camera, brick, train)
    if not images:
        raise SystemExit(f"no training images for {brick} from {name}")
    trained_cycles = {
        s.name: s.cycles or frozenset() for s in train if s.name != OURS
    }
    tests = {
        source: eval_set(
            data_dir, camera, brick, source, trained_cycles.get(source, ())
        )
        for source in test_sources
    }
    model = Patchcore(visualizer=False)
    engine = Engine(
        default_root_dir=runs / camera / brick / name,
        logger=False,
        enable_progress_bar=False,
    )
    rows = []
    fitted = False
    fit_s = 0.0
    for source, (good, bad, kind) in tests.items():
        if not good or not bad:
            print(f"{source}: {len(good)} good, {len(bad)} bad, skipped")
            continue
        tree = link_tree(
            work / f"test-{source}",
            {
                TREE_TRAIN: images,
                TREE_GOOD: [(source, p) for p in good],
                TREE_BAD: [(source, p) for p in bad],
            },
        )
        data = Folder(
            name=f"{brick}-{name}",
            root=tree,
            normal_dir=TREE_TRAIN,
            normal_test_dir=TREE_GOOD,
            abnormal_dir=TREE_BAD,
            train_batch_size=BATCH_SIZE,
            eval_batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
        )
        if not fitted:
            start = time.perf_counter()
            engine.fit(model=model, datamodule=data)
            fit_s = time.perf_counter() - start
            fitted = True
        data.setup()
        predictions = engine.predict(
            model=model, dataloaders=data.test_dataloader()
        )
        scored = score_predictions(predictions or [])
        rows.append(
            {
                "camera": camera,
                "brick": brick,
                "model": "patchcore",
                "train": name,
                "train_images": len(images),
                "test_source": source,
                "test_good": len(good),
                "test_bad": len(bad),
                "defects": kind,
                **scored,
                "fit_s": round(fit_s, 1),
            }
        )
        print(rows[-1], flush=True)
    append_results(runs / RESULTS_FILE, rows)
    return rows


def flat(values: Any) -> list[float]:
    return [float(v) for v in values.reshape(-1).tolist()]


def score_predictions(batches: Iterable[Any]) -> dict:
    """AUROC, F1 and median scores from Anomalib prediction batches.

    Computed here from every image's score and label rather than with
    ``Engine.test``, whose metrics stay empty on a second datamodule.
    """
    labels: list[bool] = []
    scores: list[float] = []
    predicted: list[bool] = []
    for batch in batches:
        labels += [bool(v) for v in flat(batch.gt_label)]
        scores += flat(batch.pred_score)
        predicted += [bool(v) for v in flat(batch.pred_label)]
    good = [s for s, bad in zip(scores, labels, strict=True) if not bad]
    bad = [s for s, is_bad in zip(scores, labels, strict=True) if is_bad]
    area = auroc(labels, scores) if labels else None
    return {
        "scored": len(labels),
        "image_AUROC": None if area is None else round(area, DECIMALS),
        "image_F1": round(f1_score(labels, predicted), DECIMALS)
        if labels
        else None,
        "median_good": round(float(np.median(good)), DECIMALS)
        if good
        else None,
        "median_bad": round(float(np.median(bad)), DECIMALS) if bad else None,
    }


def append_results(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="\n") as handle:
        writer = csv.DictWriter(handle, RESULT_FIELDS, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--camera", default="gripper")
    parser.add_argument("--brick", required=True)
    parser.add_argument(
        "--train",
        nargs="+",
        default=[OURS],
        help="sources to train on: ours, quadcore, quadcore:11,18",
    )
    parser.add_argument("--test", nargs="+", default=[OURS])
    args = parser.parse_args(argv)
    train_and_score(
        args.data,
        args.camera,
        args.brick,
        [parse_source(s) for s in args.train],
        args.test,
    )


if __name__ == "__main__":
    main()
