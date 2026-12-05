"""External brick data: sources kept apart, frames converted to our crops.

The numpy-only tests run in CI; the cv2 ones skip there.
"""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from shalemaro.detect.bench import auroc, check_score_source, score_key
from shalemaro.detect.external import (
    DEFECT_REAL,
    LABELS_FILE,
    MANIFEST_FILE,
    OUR_DATASET,
    OURS,
    PROPOSED_FILE,
    QUADCORE,
    SOURCE_FILE,
    TEST_GOOD,
    TRAIN_GOOD,
    Label,
    crop_dir,
    cycle_of,
    ensure_not_ours,
    external_root,
    parse_episodes,
    parse_rois,
    propose,
    quadcore_split,
    read_labels,
    resolve_sources,
    still_frames,
    write_source_json,
)

FRAME_H, FRAME_W = 480, 640
CROP = 224
GREY = 128
DARK = 40


# --- sources stay apart ---------------------------------------------------


def test_default_sources_are_ours_only(tmp_path: Path) -> None:
    roots = resolve_sources(tmp_path)
    assert [(r.name, r.root) for r in roots] == [(OURS, tmp_path / OUR_DATASET)]


def test_combined_sources_keep_their_names(tmp_path: Path) -> None:
    roots = resolve_sources(tmp_path, [OURS, QUADCORE])
    assert [r.name for r in roots] == [OURS, QUADCORE]
    assert roots[1].root == tmp_path / "external" / QUADCORE
    assert roots[0].root != roots[1].root


@pytest.mark.parametrize("sources", [[], [OURS, OURS]])
def test_bad_source_lists_are_refused(tmp_path: Path, sources) -> None:
    with pytest.raises(ValueError):
        resolve_sources(tmp_path, sources)


@pytest.mark.parametrize("name", ["", OURS, "../lego-t1-dataset"])
def test_external_root_refuses_our_name(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        external_root(tmp_path, name)


def test_never_writes_into_our_dataset(tmp_path: Path) -> None:
    ours = tmp_path / OUR_DATASET
    with pytest.raises(ValueError):
        ensure_not_ours(ours, tmp_path)
    with pytest.raises(ValueError):
        ensure_not_ours(ours / "gripper" / "red_long_block", tmp_path)
    ensure_not_ours(external_root(tmp_path, QUADCORE), tmp_path)


def test_source_json_merges_repos(tmp_path: Path) -> None:
    write_source_json(tmp_path, {"source": QUADCORE, "repos": {"good": "a"}})
    write_source_json(tmp_path, {"repos": {"episodes": "b"}, "extra": 1})
    info = json.loads((tmp_path / SOURCE_FILE).read_text())
    assert info["repos"] == {"good": "a", "episodes": "b"}
    assert info["source"] == QUADCORE
    assert info["extra"] == 1
    assert "converted_utc" in info


def test_labels_and_cycles(tmp_path: Path) -> None:
    assert read_labels(tmp_path / LABELS_FILE) == {}
    path = tmp_path / LABELS_FILE
    path.write_text(
        json.dumps({"24": {"brick": "red_short", "defect": True}, "25": {}})
    )
    assert read_labels(path) == {
        24: Label("red_short", True),
        25: Label(None, False),
    }
    path.write_text(json.dumps({"1": {"brick": "cream_long"}}))
    with pytest.raises(ValueError):
        read_labels(path)
    assert [cycle_of(e) for e in (0, 3, 4, 98)] == [0, 0, 1, 24]


def test_propose_takes_the_majority() -> None:
    proposal = propose(
        {3: Counter({"red_long": 3, "red_short": 1}), 4: Counter({None: 2})}
    )
    assert proposal["3"]["brick"] == "red_long"
    assert proposal["3"]["share"] == 0.75
    assert proposal["4"]["brick"] is None


def test_crop_dir_uses_the_dataset_layout(tmp_path: Path) -> None:
    path = crop_dir(tmp_path, "inspect", "red_short", DEFECT_REAL)
    assert path == tmp_path / "inspect_camera" / "red_short_block" / (
        "test/defect_real"
    )


# --- small parsers --------------------------------------------------------


def test_parse_episodes() -> None:
    assert parse_episodes("0-3, 7,9-9") == {0, 1, 2, 3, 7, 9}
    assert parse_episodes("") == set()
    assert parse_episodes(None) == set()
    with pytest.raises(ValueError):
        parse_episodes("5-2")


def test_parse_rois() -> None:
    assert parse_rois(["inspect=1,2,3,4"]) == {"inspect": (1, 2, 3, 4)}
    with pytest.raises(ValueError):
        parse_rois(["inspect=1,2,3"])
    with pytest.raises(ValueError):
        parse_rois(["side=1,2,3,4"])


def test_quadcore_split() -> None:
    assert quadcore_split("train_good_rotate") == TRAIN_GOOD
    assert quadcore_split("test_good_show") == TEST_GOOD
    assert quadcore_split("other") is None


def test_sample_evenly() -> None:
    from shalemaro.detect.external import sample_evenly

    assert sample_evenly(0) == []
    assert sample_evenly(3) == [0, 1, 2]
    picks = sample_evenly(100)
    assert len(picks) == 16 and picks[0] == 0 and picks[-1] == 99


def test_still_frames_skips_fast_motion() -> None:
    joints = np.zeros((30, 6))
    joints[14:, 0] = np.arange(16) * 5.0  # fast from frame 14 on
    assert still_frames(joints, stride=7, max_deg_per_frame=1.5) == [0, 7]
    assert still_frames(np.zeros((0, 6))) == []
    assert still_frames(np.zeros((1, 6))) == [0]


# --- bench scores per source ----------------------------------------------


def test_auroc() -> None:
    assert auroc([False, False, True, True], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([False, True], [0.5, 0.5]) == 0.5
    assert auroc([True, True], [0.1, 0.2]) is None


def test_external_scores_need_a_source(tmp_path: Path) -> None:
    assert score_key("", "test_F1") == "test_F1"
    assert score_key(QUADCORE, "test_F1") == "quadcore_test_F1"
    check_score_source(tmp_path / OUR_DATASET, "test/defect_fake", "")
    check_score_source(None, DEFECT_REAL, "")
    with pytest.raises(SystemExit):
        check_score_source(external_root(tmp_path, QUADCORE), DEFECT_REAL, "")
    with pytest.raises(SystemExit):
        check_score_source(tmp_path / OUR_DATASET, DEFECT_REAL, "")
    check_score_source(external_root(tmp_path, QUADCORE), DEFECT_REAL, "q")


# --- frames to crops (cv2) ------------------------------------------------


def bgr(hue: float, sat: float, val: float) -> tuple[int, int, int]:
    cv2 = pytest.importorskip("cv2")
    pixel = np.uint8([[[round(hue) % 180, sat, val]]])
    return tuple(int(v) for v in cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0])


def frame_with(
    boxes: list[tuple[tuple[int, int, int, int], tuple[int, int, int]]],
) -> np.ndarray:
    frame = np.full((FRAME_H, FRAME_W, 3), DARK, np.uint8)
    for (x, y, w, h), colour in boxes:
        frame[y : y + h, x : x + w] = colour
    return frame


def green_frame() -> np.ndarray:
    return frame_with([((250, 150, 150, 94), bgr(40, 180, 120))])


def test_crop_frame_and_guess() -> None:
    pytest.importorskip("cv2")
    from shalemaro.detect.external import colour_fits, crop_frame, guess_brick

    crop = crop_frame(green_frame())
    assert crop.shape == (CROP, CROP, 3)
    assert (crop == GREY).all(axis=2).any()
    assert guess_brick(crop, "inspect") == "green_long"
    assert colour_fits(crop, "inspect", "green_long")
    assert not colour_fits(crop, "inspect", "red_short")
    assert crop_frame(frame_with([])) is None


def test_roi_ignores_a_bigger_plate() -> None:
    pytest.importorskip("cv2")
    from shalemaro.detect.external import crop_frame, guess_brick

    plate = ((0, 380, 640, 100), bgr(16, 245, 200))  # big yellow plate
    brick = ((250, 100, 150, 94), bgr(40, 180, 120))
    frame = frame_with([plate, brick])
    assert guess_brick(crop_frame(frame), "inspect") == "yellow_short"
    found = crop_frame(frame, roi=(150, 0, 350, 300))
    assert guess_brick(found, "inspect") == "green_long"


def make_anomaly_src(src: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    rows = ["path,camera,split,kind,label,episode,cycle,frame"]
    for camera in ("robot_camera", "realsense_side"):
        for folder, cycle in (
            ("train_good_rotate", 24),
            ("test_good_show", 34),
        ):
            (src / camera / folder).mkdir(parents=True)
            for name, frame in (("a", green_frame()), ("b", frame_with([]))):
                rel = f"{camera}/{folder}/{name}.png"
                cv2.imwrite(str(src / rel), frame)
                rows.append(f"{rel},{camera},x,rotate,good,0,{cycle},0")
    (src / MANIFEST_FILE).write_text("\n".join(rows) + "\n")


def manifest_rows(root: Path) -> list[dict]:
    with (root / MANIFEST_FILE).open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_unlabelled_cycles_go_to_review(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    from shalemaro.detect.external import import_quadcore_good

    src, data = tmp_path / "src", tmp_path / "data"
    make_anomaly_src(src)
    (data / OUR_DATASET).mkdir(parents=True)
    counts = import_quadcore_good(
        src, data, labels={}, cameras=("gripper", "inspect")
    )
    assert counts == {"review": 4, "no_brick": 4}
    root = external_root(data, QUADCORE)
    proposed = json.loads((root / PROPOSED_FILE).read_text())
    assert proposed["24"]["brick"] == "green_long"
    assert list(root.glob("review/quadcore-good/*.jpg"))
    assert not (root / "gripper").exists()
    assert list((data / OUR_DATASET).iterdir()) == []


def test_labelled_cycles_land_in_splits(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    from shalemaro.detect.external import import_quadcore_good

    src, data = tmp_path / "src", tmp_path / "data"
    make_anomaly_src(src)
    import_quadcore_good(src, data, labels={})  # review first
    labels = {24: Label("green_long"), 34: Label(None)}
    counts = import_quadcore_good(src, data, labels=labels)
    assert counts == {TRAIN_GOOD: 1, "not_our_kit": 1, "no_brick": 2}
    root = external_root(data, QUADCORE)
    assert (
        len(
            list(
                crop_dir(root, "gripper", "green_long", TRAIN_GOOD).glob(
                    "*.png"
                )
            )
        )
        == 1
    )
    assert not (root / "review").joinpath("quadcore-good").exists()
    rows = manifest_rows(root)
    assert {r["split"] for r in rows} == {TRAIN_GOOD}
    assert {r["source"] for r in rows} == {QUADCORE}
    assert not (root / PROPOSED_FILE).exists()
    assert (root / SOURCE_FILE).exists()


def test_wrong_colour_and_defects_in_good_set_are_dropped(
    tmp_path: Path,
) -> None:
    pytest.importorskip("cv2")
    from shalemaro.detect.external import import_quadcore_good

    src, data = tmp_path / "src", tmp_path / "data"
    make_anomaly_src(src)
    labels = {24: Label("red_short"), 34: Label("green_long", True)}
    counts = import_quadcore_good(src, data, labels=labels)
    assert counts == {
        "colour_mismatch": 1,
        "defect_in_good_set": 1,
        "no_brick": 2,
    }


def test_contact_sheet(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    from shalemaro.detect.external import contact_sheet

    cv2 = pytest.importorskip("cv2")
    crops = [np.full((CROP, CROP, 3), i, np.uint8) for i in range(40)]
    captions = [f"f{i}" for i in range(40)]
    path = contact_sheet(crops, tmp_path / "sheet.jpg", captions)
    assert path is not None and path.exists()
    assert cv2.imread(str(path)).shape == (800, 800, 3)
    assert contact_sheet([], tmp_path / "none.jpg") is None
