"""Mixed-source training: image selection and the symlink tree, offline."""

import csv
from pathlib import Path

import pytest

from shalemaro.detect.external import (
    DEFECT_REAL,
    MANIFEST_FIELDS,
    MANIFEST_FILE,
    OUR_DATASET,
    OURS,
    QUADCORE,
    TEST_GOOD,
    TRAIN_GOOD,
    crop_dir,
    external_root,
)
from shalemaro.detect.train_mixed import (
    DEFECT_FAKE,
    SourceSpec,
    eval_set,
    link_tree,
    parse_source,
    run_name,
    train_images,
)

CAMERA = "gripper"
BRICK = "red_short"


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"png")
    return path


@pytest.fixture
def data(tmp_path: Path) -> Path:
    ours = tmp_path / OUR_DATASET
    for split, n in ((TRAIN_GOOD, 3), (TEST_GOOD, 2), (DEFECT_FAKE, 2)):
        for i in range(n):
            touch(crop_dir(ours, CAMERA, BRICK, split) / f"o{i}.png")
    root = external_root(tmp_path, QUADCORE)
    rows = []
    for cycle, split in (
        (11, TEST_GOOD),
        (18, TEST_GOOD),
        (25, TEST_GOOD),
        (4, DEFECT_REAL),
        (15, DEFECT_REAL),
    ):
        path = touch(crop_dir(root, CAMERA, BRICK, split) / f"c{cycle}.png")
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "source": QUADCORE,
                "importer": "quadcore-episodes",
                "origin": "x",
                "cycle": cycle,
                "camera": CAMERA,
                "brick": BRICK,
                "split": split,
            }
        )
    with (root / MANIFEST_FILE).open("w", newline="\n") as handle:
        writer = csv.DictWriter(handle, MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path


def test_parse_source() -> None:
    assert parse_source(OURS) == SourceSpec(OURS)
    assert parse_source("quadcore:11,18") == SourceSpec(
        QUADCORE, frozenset({11, 18})
    )
    with pytest.raises(ValueError):
        parse_source("ours:1")
    name = run_name([SourceSpec(OURS), parse_source("quadcore:18,11")])
    assert name == "ours+quadcore-11_18"


def test_train_images_keep_their_source(data: Path) -> None:
    specs = [SourceSpec(OURS), parse_source("quadcore:11,18")]
    images = train_images(data, CAMERA, BRICK, specs)
    assert [s for s, _ in images] == [OURS] * 3 + [QUADCORE] * 2
    assert {p.name for s, p in images if s == QUADCORE} == {
        "c11.png",
        "c18.png",
    }
    only_ours = train_images(data, CAMERA, BRICK, [SourceSpec(OURS)])
    assert {s for s, _ in only_ours} == {OURS}


def test_trained_cycles_stay_out_of_the_test(data: Path) -> None:
    good, bad, kind = eval_set(data, CAMERA, BRICK, QUADCORE, {11, 18})
    assert [p.name for p in good] == ["c25.png"]
    assert sorted(p.name for p in bad) == ["c15.png", "c4.png"]
    assert kind == "real"
    good, bad, kind = eval_set(data, CAMERA, BRICK, OURS)
    assert (len(good), len(bad), kind) == (2, 2, "fake")


def test_link_tree_names_the_source(data: Path, tmp_path: Path) -> None:
    images = train_images(data, CAMERA, BRICK, [parse_source("quadcore:11")])
    tree = link_tree(tmp_path / "tree", {"train/good": images})
    (link,) = (tree / "train/good").iterdir()
    assert link.name == "quadcore__c11.png"
    assert link.is_symlink() and link.resolve() == images[0][1].resolve()
    link_tree(tmp_path / "tree", {"train/good": []})
    assert list((tmp_path / "tree" / "train/good").iterdir()) == []


def test_score_predictions() -> None:
    import numpy as np

    from shalemaro.detect.train_mixed import score_predictions

    class Batch:
        def __init__(self, labels, scores, predicted):
            self.gt_label = np.array(labels)
            self.pred_score = np.array(scores)
            self.pred_label = np.array(predicted)

    out = score_predictions(
        [
            Batch([0, 0], [0.1, 0.4], [0, 0]),
            Batch([1, 1], [0.9, 0.3], [1, 0]),
        ]
    )
    assert out["scored"] == 4
    assert out["image_AUROC"] == 0.75
    assert out["image_F1"] == round(2 / 3, 3)
    assert out["median_good"] == 0.25 and out["median_bad"] == 0.6
    assert score_predictions([])["scored"] == 0
