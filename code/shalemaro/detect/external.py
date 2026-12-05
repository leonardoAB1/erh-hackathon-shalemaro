"""Other teams' public brick data, converted to our crops, kept apart.

Teams at the same challenge published LeRobot recordings and Anomalib
images of a Duplo kit like ours. This module turns their frames into the
``lego-t1-dataset`` crop format (224 px, brick on flat grey) under our
brick names, so our detectors can be scored on real defects and, if it
helps, trained on more good images.

**Sources never mix on disk.** Our dataset is read only here. Each
external source has its own root, ``<data>/external/<source>/``, laid out
like ``lego-t1-dataset`` so ``bench`` and ``identify evaluate`` read it
unchanged, with a ``SOURCE.json`` (where it came from) and a
``manifest.csv`` (one row per crop). Combining sources happens only when a
caller asks for it with ``resolve_sources``, and its default is ours only.

**A person names the bricks.** Their kit is not exactly ours (their lime
brick is 2x2, ours 2x4) and ``identify`` cannot tell long from short on
another team's camera. Quad Core handle one brick per cycle of four
episodes, so labels are per cycle, in ``labels.json`` next to the data::

    {"24": {"brick": "red_short", "defect": false},
     "25": {"brick": null}}        # not a brick of our kit: skipped

A run puts the crops of every cycle without a label in
``review/<importer>/cycle_<n>/`` with a contact sheet, and writes
``labels.proposed.json`` with ``identify``'s majority guess per cycle. Check
the sheets, copy the right entries to ``labels.json`` and run again: only
labelled cycles land in the dataset splits. A crop whose colour does not
fit its label (a stray brick on the table) is dropped.

Run on the station, in ``~/anomalib-env``::

    python -m shalemaro.detect.external quadcore-good \\
        --src <so101_brick_anomaly snapshot> --data ~/shalemaro-data
    python -m shalemaro.detect.external quadcore-episodes \\
        --src <so101_pick_and_show snapshot> --data ~/shalemaro-data \\
        --episodes 0-144

``quadcore-good`` keeps their train/test split (by cycle). From the
episodes, a cycle labelled ``"defect": true`` goes to ``test/defect_real``
and any other to ``test/good``.

numpy at import; cv2, pyarrow and av inside the functions that use them.
"""

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from shalemaro.detect.cell_parts import (
    CROP_BACKGROUND,
    CROP_MARGIN,
    CROP_SIZE,
    Roi,
    crop_roi,
)
from shalemaro.detect.identify import (
    FAMILY_BRICKS,
    IDENTIFY_MIN_CONFIDENCE,
    identify_candidates,
    isolate_brick,
)
from shalemaro.detect.layout import BRICKS, camera_folder, folder_from_brick

OURS = "ours"
OUR_DATASET = "lego-t1-dataset"
"""Our own crops, under the data folder. Never written by this module."""
EXTERNAL_DIR = "external"
QUADCORE = "quadcore"
SOURCE_FILE = "SOURCE.json"
MANIFEST_FILE = "manifest.csv"
LABELS_FILE = "labels.json"
PROPOSED_FILE = "labels.proposed.json"
MANIFEST_FIELDS = (
    "path",
    "source",
    "importer",
    "origin",
    "cycle",
    "camera",
    "brick",
    "split",
)

TRAIN_GOOD = "train/good"
TEST_GOOD = "test/good"
DEFECT_REAL = "test/defect_real"
REVIEW_DIR = "review"
CONTACT_SHEET_SUFFIX = ".jpg"

QUADCORE_ANOMALY_REPO = "1clarkj/so101_brick_anomaly"
QUADCORE_EPISODES_REPO = "1clarkj/so101_pick_and_show"
QUADCORE_TEAM = "Quad Core"
QUADCORE_LICENSE = "apache-2.0"
QUADCORE_CAMERAS = {"robot_camera": "gripper", "realsense_side": "inspect"}
"""Their camera name to ours: the wrist camera matches our gripper camera;
their side RealSense stands in for our inspect camera (farther, cluttered:
the brick's hull takes in plates and cardboard, so it is off by default)."""
DEFAULT_CAMERAS = ("gripper",)
QUADCORE_SPLITS = {"train_good": TRAIN_GOOD, "test_good": TEST_GOOD}
"""Prefix of their folder (``train_good_rotate``) to our split."""
QUADCORE_INSPECT_TASKS = (
    "Show the block to the side camera",
    "Rotate the block in front of the side camera",
)
"""Episodes where the held brick faces the cameras."""
EPISODES_PER_CYCLE = 4
"""Quad Core episodes run place, pick, show, rotate, place, ... from episode
0 (a place). Show (4k+2) and rotate (4k+3) of one brick share cycle
k = episode // 4, as in their anomaly manifest (episode 98 is cycle 24)."""
IMPORTER_GOOD = "quadcore-good"
IMPORTER_EPISODES = "quadcore-episodes"

FRAME_STRIDE = 7
"""Every 7th frame (about 4 per second at 30 fps), as Quad Core sampled."""
MAX_DEG_PER_FRAME = 1.5
"""Skip frames where any joint moves faster: motion blur."""
SHEET_COLUMNS = 4
SHEET_MAX_TILES = 16
SHEET_TILE_PX = 200
"""Review sheets: 16 tiles sampled evenly over the cycle, big enough for a
person or a small vision model to judge size and spot a mark."""
CAPTION_PX = 22
CAPTION_SCALE = 0.5
CAPTION_X, CAPTION_Y = 4, 16
CAPTION_CHARS = 24
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
JPEG_QUALITY = 90
IMAGE_SUFFIX = ".png"
RANGE_SEPARATOR = "-"
ROI_VALUES = 4
LIST_SEPARATOR = ","
VOTE_DECIMALS = 2


@dataclass(frozen=True)
class SourceRoot:
    name: str
    root: Path


@dataclass(frozen=True)
class Label:
    brick: str | None
    """One of our bricks, or None: not in our kit, skip the cycle."""
    defect: bool = False


# --- sources -------------------------------------------------------------


def our_root(data_dir: Path) -> Path:
    return Path(data_dir) / OUR_DATASET


def external_root(data_dir: Path, source: str) -> Path:
    if not source or source == OURS or "/" in source or ".." in source:
        raise ValueError(f"not an external source name: {source!r}")
    return Path(data_dir) / EXTERNAL_DIR / source


def resolve_sources(
    data_dir: Path, sources: Sequence[str] = (OURS,)
) -> list[SourceRoot]:
    """The dataset root of each named source; ours only by default.

    Training or scoring on several sources walks these roots side by side:
    every image keeps the source it came from.
    """
    if not sources:
        raise ValueError("name at least one source")
    if len(set(sources)) != len(sources):
        raise ValueError(f"a source is named twice: {list(sources)}")
    return [
        SourceRoot(
            name,
            our_root(data_dir)
            if name == OURS
            else external_root(data_dir, name),
        )
        for name in sources
    ]


def ensure_not_ours(out: Path, data_dir: Path) -> None:
    """Refuse to write into our own dataset."""
    ours = our_root(data_dir).resolve()
    target = Path(out).resolve()
    if target == ours or ours in target.parents:
        raise ValueError(f"{out} is inside our own dataset {ours}")


def write_json(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="\n") as handle:
        json.dump(data, handle, indent=1, sort_keys=True)
        handle.write("\n")
    return path


def write_source_json(root: Path, info: dict) -> Path:
    """Merge ``info`` into the source's SOURCE.json (repos are merged)."""
    path = root / SOURCE_FILE
    old = json.loads(path.read_text()) if path.exists() else {}
    repos = {**old.get("repos", {}), **info.get("repos", {})}
    return write_json(
        path,
        {
            **old,
            **info,
            "repos": repos,
            "converted_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )


# --- labels --------------------------------------------------------------


def read_labels(path: Path) -> dict[int, Label]:
    """Cycle -> Label from ``labels.json``; empty when there is none."""
    if not Path(path).exists():
        return {}
    labels: dict[int, Label] = {}
    for cycle, entry in json.loads(Path(path).read_text()).items():
        brick = entry.get("brick")
        if brick is not None and brick not in BRICKS:
            raise ValueError(f"cycle {cycle}: {brick!r} is not one of ours")
        labels[int(cycle)] = Label(brick, bool(entry.get("defect", False)))
    return labels


def cycle_of(episode: int) -> int:
    return episode // EPISODES_PER_CYCLE


def family_of(brick: str) -> str:
    for family, bricks in FAMILY_BRICKS.items():
        if brick in bricks:
            return family
    raise ValueError(f"unknown brick {brick!r}")


def propose(votes: Mapping[int, Counter]) -> dict[str, dict]:
    """Majority guess per cycle, for a person to check."""
    proposal = {}
    for cycle, counter in sorted(votes.items()):
        total = sum(counter.values())
        brick, count = counter.most_common(1)[0] if total else (None, 0)
        proposal[str(cycle)] = {
            "brick": brick,
            "defect": False,
            "share": round(count / total, VOTE_DECIMALS) if total else 0.0,
            "crops": total,
        }
    return proposal


# --- frames to crops -----------------------------------------------------


def crop_frame(
    frame_bgr: np.ndarray, roi: Roi | None = None
) -> np.ndarray | None:
    """The brick as one of our dataset crops, or None.

    ``roi`` keeps the search to where the held brick is: in a cluttered
    view the largest saturated blob is otherwise a plate.
    """
    frame = crop_roi(frame_bgr, roi)
    return isolate_brick(frame, CROP_SIZE, CROP_BACKGROUND, CROP_MARGIN)


def guess_brick(
    crop: np.ndarray,
    camera: str,
    min_confidence: float = IDENTIFY_MIN_CONFIDENCE,
) -> str | None:
    candidates = identify_candidates(crop, camera)
    if not candidates or candidates[0][1] < min_confidence:
        return None
    return candidates[0][0]


def colour_fits(
    crop: np.ndarray,
    camera: str,
    brick: str,
    min_confidence: float = IDENTIFY_MIN_CONFIDENCE,
) -> bool:
    """The crop is clearly of the labelled brick's colour family.

    Long or short is the label's call, so the confidence of both bricks of
    a pair counts; a dim brown blob (cardboard, the brick out of view)
    stays below the threshold.
    """
    family = family_of(brick)
    confidence = sum(
        conf
        for found, conf in identify_candidates(crop, camera)
        if family_of(found) == family
    )
    return confidence >= min_confidence


def crop_dir(root: Path, camera: str, brick: str, split: str) -> Path:
    return root / camera_folder(camera) / folder_from_brick(brick) / split


def sample_evenly(count: int, most: int = SHEET_MAX_TILES) -> list[int]:
    if count <= 0:
        return []
    picks = np.linspace(0, count - 1, min(most, count)).round()
    return sorted({int(i) for i in picks})


def contact_sheet(
    crops: Sequence[np.ndarray],
    path: Path,
    captions: Sequence[str] | None = None,
) -> Path | None:
    """Up to SHEET_MAX_TILES crops, sampled evenly, captioned, in a grid."""
    import cv2

    tiles = []
    for i in sample_evenly(len(crops)):
        tile = cv2.resize(crops[i], (SHEET_TILE_PX, SHEET_TILE_PX))
        if captions is not None:
            cv2.rectangle(tile, (0, 0), (SHEET_TILE_PX, CAPTION_PX), BLACK, -1)
            cv2.putText(
                tile,
                captions[i],
                (CAPTION_X, CAPTION_Y),
                cv2.FONT_HERSHEY_SIMPLEX,
                CAPTION_SCALE,
                WHITE,
                1,
            )
        tiles.append(tile)
    if not tiles:
        return None
    blank = np.full_like(tiles[0], CROP_BACKGROUND)
    tiles += [blank] * (-len(tiles) % SHEET_COLUMNS)
    rows = [
        np.hstack(tiles[i : i + SHEET_COLUMNS])
        for i in range(0, len(tiles), SHEET_COLUMNS)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    )
    return path


class Importer:
    """Sorts one importer's crops into the source's splits or its review
    folder. A rerun first removes everything this importer wrote before,
    so changed labels leave no stale crops behind."""

    def __init__(
        self,
        root: Path,
        source: str,
        importer: str,
        labels: Mapping[int, Label],
        rois: Mapping[str, Roi] | None = None,
        allow_defects: bool = True,
    ) -> None:
        self.root = Path(root)
        self.source = source
        self.importer = importer
        self.labels = labels
        self.rois = rois or {}
        self.allow_defects = allow_defects
        self.rows: list[dict] = []
        self.kept_rows: list[dict] = []
        self.votes: dict[int, Counter] = defaultdict(Counter)
        self.sheets: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)
        self.captions: dict[tuple[int, str], list[str]] = defaultdict(list)
        self.counts: Counter = Counter()
        self._clear_previous()

    @property
    def review_root(self) -> Path:
        return self.root / REVIEW_DIR / self.importer

    def _clear_previous(self) -> None:
        manifest = self.root / MANIFEST_FILE
        if manifest.exists():
            with manifest.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    if row["importer"] == self.importer:
                        (self.root / row["path"]).unlink(missing_ok=True)
                    else:
                        self.kept_rows.append(row)
        shutil.rmtree(self.review_root, ignore_errors=True)

    def add(
        self,
        frame_bgr: np.ndarray,
        camera: str,
        cycle: int,
        good_split: str,
        origin: str,
        name: str,
    ) -> str | None:
        """Sort one frame; the split it went to, or None if dropped."""
        crop = crop_frame(frame_bgr, self.rois.get(camera))
        if crop is None:
            self.counts["no_brick"] += 1
            return None
        label = self.labels.get(cycle)
        if label is None:
            brick = guess_brick(crop, camera)
            self.votes[cycle][brick] += 1
            self.sheets[(cycle, camera)].append(crop)
            self.captions[(cycle, camera)].append(name[-CAPTION_CHARS:])
            split = f"{REVIEW_DIR}/{self.importer}/cycle_{cycle:03d}"
            folder = self.root / split / camera_folder(camera)
            self._write(crop, folder, name, origin, cycle, camera, brick, split)
            self.counts["review"] += 1
            return split
        if label.brick is None:
            self.counts["not_our_kit"] += 1
            return None
        if label.defect and not self.allow_defects:
            self.counts["defect_in_good_set"] += 1
            return None
        if not colour_fits(crop, camera, label.brick):
            self.counts["colour_mismatch"] += 1
            return None
        split = DEFECT_REAL if label.defect else good_split
        folder = crop_dir(self.root, camera, label.brick, split)
        self._write(
            crop, folder, name, origin, cycle, camera, label.brick, split
        )
        self.counts[split] += 1
        return split

    def _write(
        self,
        crop: np.ndarray,
        folder: Path,
        name: str,
        origin: str,
        cycle: int,
        camera: str,
        brick: str | None,
        split: str,
    ) -> None:
        import cv2

        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}{IMAGE_SUFFIX}"
        cv2.imwrite(str(path), crop)
        self.rows.append(
            {
                "path": path.relative_to(self.root).as_posix(),
                "source": self.source,
                "importer": self.importer,
                "origin": origin,
                "cycle": cycle,
                "camera": camera,
                "brick": brick or "",
                "split": split,
            }
        )

    def finish(self, source_info: dict) -> dict[str, int]:
        for (cycle, camera), crops in self.sheets.items():
            contact_sheet(
                crops,
                self.review_root
                / f"cycle_{cycle:03d}_{camera}{CONTACT_SHEET_SUFFIX}",
                self.captions[(cycle, camera)],
            )
        proposed = self.root / PROPOSED_FILE
        old = json.loads(proposed.read_text()) if proposed.exists() else {}
        new = propose(self.votes)
        merged = {k: v for k, v in old.items() if int(k) not in self.labels}
        if merged or new:
            write_json(proposed, {**merged, **new})
        else:
            proposed.unlink(missing_ok=True)  # every cycle has a label
        path = self.root / MANIFEST_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="\n") as handle:
            writer = csv.DictWriter(
                handle, MANIFEST_FIELDS, lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(self.kept_rows + self.rows)
        write_source_json(self.root, source_info)
        return dict(self.counts)


# --- small parsers -------------------------------------------------------


def parse_episodes(spec: str | None) -> set[int]:
    """``"0-3,7"`` -> ``{0, 1, 2, 3, 7}``; None or empty -> empty."""
    episodes: set[int] = set()
    for part in (spec or "").split(LIST_SEPARATOR):
        part = part.strip()
        if not part:
            continue
        if RANGE_SEPARATOR in part:
            low, high = (int(v) for v in part.split(RANGE_SEPARATOR, 1))
            if high < low:
                raise ValueError(f"empty episode range {part!r}")
            episodes.update(range(low, high + 1))
        else:
            episodes.add(int(part))
    return episodes


def parse_rois(specs: Iterable[str]) -> dict[str, Roi]:
    """``["inspect=10,20,300,200"]`` -> ``{"inspect": (10, 20, 300, 200)}``."""
    rois: dict[str, Roi] = {}
    for spec in specs:
        camera, _, box = spec.partition("=")
        values = tuple(int(v) for v in box.split(LIST_SEPARATOR))
        if len(values) != ROI_VALUES:
            raise ValueError(f"ROI needs x,y,w,h: {spec!r}")
        camera_folder(camera)
        rois[camera] = values  # type: ignore[assignment]
    return rois


def still_frames(
    joints: np.ndarray,
    stride: int = FRAME_STRIDE,
    max_deg_per_frame: float = MAX_DEG_PER_FRAME,
) -> list[int]:
    """Every ``stride``-th frame index where no joint moves too fast.

    ``joints`` is (frames, joints) in degrees. Speed is the largest change
    to the neighbouring frames.
    """
    joints = np.asarray(joints, dtype=np.float64)
    if len(joints) == 0:
        return []
    step = np.abs(np.diff(joints, axis=0)).max(axis=1)
    speed = np.zeros(len(joints))
    if len(step):
        speed[1:] = step
        speed[:-1] = np.maximum(speed[:-1], step)
    return [
        int(i)
        for i in range(0, len(joints), stride)
        if speed[i] <= max_deg_per_frame
    ]


def quadcore_split(folder: str) -> str | None:
    for prefix, split in QUADCORE_SPLITS.items():
        if folder.startswith(prefix):
            return split
    return None


def quadcore_info(**extra: object) -> dict:
    return {
        "source": QUADCORE,
        "team": QUADCORE_TEAM,
        "license": QUADCORE_LICENSE,
        "cameras": QUADCORE_CAMERAS,
        **extra,
    }


# --- Quad Core: good-only anomaly images ----------------------------------


def import_quadcore_good(
    src: Path,
    data_dir: Path,
    labels: Mapping[int, Label],
    rois: Mapping[str, Roi] | None = None,
    cameras: Sequence[str] = DEFAULT_CAMERAS,
) -> dict[str, int]:
    """``so101_brick_anomaly`` into ``external/quadcore``.

    The cycle of each image comes from their ``manifest.csv``.
    """
    import cv2

    root = external_root(data_dir, QUADCORE)
    ensure_not_ours(root, data_dir)
    importer = Importer(
        root, QUADCORE, IMPORTER_GOOD, labels, rois, allow_defects=False
    )
    with (Path(src) / MANIFEST_FILE).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        their_camera = row["camera"]
        if QUADCORE_CAMERAS.get(their_camera) not in cameras:
            continue
        folder, file_name = Path(row["path"]).parts[-2:]
        split = quadcore_split(folder)
        if split is None:
            continue
        frame = cv2.imread(str(Path(src) / row["path"]))
        if frame is None:
            importer.counts["unreadable"] += 1
            continue
        importer.add(
            frame,
            QUADCORE_CAMERAS[their_camera],
            int(row["cycle"]),
            split,
            origin=row["path"],
            name=f"{their_camera}_{folder}_{Path(file_name).stem}",
        )
    return importer.finish(quadcore_info(repos={"good": QUADCORE_ANOMALY_REPO}))


# --- Quad Core: episodes, with real defects --------------------------------


def lerobot_info(src: Path) -> dict:
    return json.loads((Path(src) / "meta" / "info.json").read_text())


def lerobot_episodes(src: Path) -> list[dict]:
    """One dict per episode from a LeRobot v3 ``meta/episodes``."""
    import pyarrow.parquet as pq

    files = sorted((Path(src) / "meta" / "episodes").glob("*/*.parquet"))
    episodes: list[dict] = []
    for path in files:
        episodes.extend(pq.read_table(path).to_pylist())
    return sorted(episodes, key=lambda e: e["episode_index"])


def episode_joints(src: Path, info: dict, episode: dict) -> np.ndarray:
    import pyarrow.parquet as pq

    path = Path(src) / info["data_path"].format(
        chunk_index=episode["data/chunk_index"],
        file_index=episode["data/file_index"],
    )
    table = pq.read_table(
        path,
        columns=["episode_index", "frame_index", "observation.state"],
        filters=[("episode_index", "=", episode["episode_index"])],
    ).to_pydict()
    order = np.argsort(table["frame_index"])
    return np.asarray(table["observation.state"], dtype=np.float64)[order]


def episode_frames(
    src: Path,
    info: dict,
    episode: dict,
    video_key: str,
    wanted: Iterable[int],
) -> Iterator[tuple[int, np.ndarray]]:
    """(frame index, BGR frame) for the wanted frames of one episode.

    LeRobot v3 packs many episodes into one video file; the episode starts
    at its ``from_timestamp``.
    """
    import av

    prefix = f"videos/{video_key}"
    path = Path(src) / info["video_path"].format(
        video_key=video_key,
        chunk_index=episode[f"{prefix}/chunk_index"],
        file_index=episode[f"{prefix}/file_index"],
    )
    start = float(episode[f"{prefix}/from_timestamp"])
    fps = float(info["fps"])
    wanted_set = set(wanted)
    last = max(wanted_set, default=-1)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        container.seek(int(start / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            index = int(round((float(frame.time) - start) * fps))
            if index > last:
                break
            if index in wanted_set:
                yield index, frame.to_ndarray(format="bgr24")


def import_quadcore_episodes(
    src: Path,
    data_dir: Path,
    episodes: set[int],
    labels: Mapping[int, Label],
    rois: Mapping[str, Roi] | None = None,
    cameras: Sequence[str] = DEFAULT_CAMERAS,
) -> dict[str, int]:
    """Crops of the show and rotate episodes of ``so101_pick_and_show``."""
    root = external_root(data_dir, QUADCORE)
    ensure_not_ours(root, data_dir)
    importer = Importer(root, QUADCORE, IMPORTER_EPISODES, labels, rois)
    info = lerobot_info(src)
    for episode in lerobot_episodes(src):
        index = episode["episode_index"]
        tasks = set(episode.get("tasks") or [])
        if index not in episodes or not tasks & set(QUADCORE_INSPECT_TASKS):
            continue
        cycle = cycle_of(index)
        label = labels.get(cycle)
        if label is not None and label.brick is None:
            continue  # not our kit: skip the decoding too
        importer.counts["episodes"] += 1
        wanted = still_frames(episode_joints(src, info, episode))
        for their_camera, camera in QUADCORE_CAMERAS.items():
            if camera not in cameras:
                continue
            key = f"observation.images.{their_camera}"
            for frame_index, frame in episode_frames(
                src, info, episode, key, wanted
            ):
                importer.add(
                    frame,
                    camera,
                    cycle,
                    TEST_GOOD,
                    origin=f"{QUADCORE_EPISODES_REPO}#{index}/{frame_index}",
                    name=f"episode_{index:03d}_{their_camera}_"
                    f"{frame_index:04d}",
                )
    return importer.finish(
        quadcore_info(repos={"episodes": QUADCORE_EPISODES_REPO})
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=[IMPORTER_GOOD, IMPORTER_EPISODES])
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="data folder that holds lego-t1-dataset/ and external/",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        help="cycle labels (default: external/quadcore/labels.json)",
    )
    parser.add_argument("--episodes", default="0-144")
    parser.add_argument(
        "--roi",
        action="append",
        default=[],
        metavar="CAMERA=X,Y,W,H",
        help="search window per camera (ours: inspect or gripper)",
    )
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=list(DEFAULT_CAMERAS),
        choices=sorted(set(QUADCORE_CAMERAS.values())),
        help="our camera names to import (their side camera is inspect)",
    )
    args = parser.parse_args(argv)
    labels_path = args.labels or (
        external_root(args.data, QUADCORE) / LABELS_FILE
    )
    labels = read_labels(labels_path)
    rois = parse_rois(args.roi)
    if args.action == IMPORTER_GOOD:
        counts = import_quadcore_good(
            args.src, args.data, labels, rois, args.cameras
        )
    else:
        counts = import_quadcore_episodes(
            args.src,
            args.data,
            parse_episodes(args.episodes),
            labels,
            rois,
            args.cameras,
        )
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
