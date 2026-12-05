"""Give each saved Studio episode its RealSense depth frames.

Reads Studio's recording events (``depth/recording_events.jsonl``, written by
scripts/patch_studio_events.py), finds each episode that was saved, matches
it to the dataset's episodes by order and length, and writes
``depth/<dataset>/episode_<index>_<serial>.npz`` with:

- ``depth``: uint16 (frames, height, width), millimetres
- ``frame_index``: the episode frame each depth frame belongs to
- ``monotonic_ns``: acquisition time on the station clock
- ``episode_start_ns``: when the episode started, to tell a re-recorded
  episode with the same index from one already linked

Runs with Studio's Python, which has pandas, after the session has ended
(Studio copies episodes into the dataset when the session closes):

    PYTHONPATH=code ~/physical-ai-studio/application/backend/.venv/bin/python \\
        -m shalemaro.perception.depth_link

With ``--watch`` it runs on its own (studio.sh starts it): whenever new
recording events appear and no Studio session is open, it links the new
episodes. Episodes already linked are skipped.
"""

import argparse
import asyncio
import glob
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shalemaro.perception.depth_recorder import EVENTS_FILE, depth_dir

NS = 1_000_000_000
# Studio sends the save event 1 to 3 s after an episode's last frame, so a
# recording runs longer than its episode by up to MAX_SAVE_DELAY_S, and
# shorter by at most LENGTH_TOLERANCE_S.
MAX_SAVE_DELAY_S = 4.0
LENGTH_TOLERANCE_S = 0.5
WATCH_INTERVAL_S = 20.0
SESSIONS_WS = "ws://localhost:7860/api/runtime/sessions/ws"
SESSIONS_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class SavedEpisode:
    dataset_id: str
    dataset: str
    start_ns: int
    end_ns: int
    fps: int

    @property
    def seconds(self) -> float:
        return (self.end_ns - self.start_ns) / NS


def saved_episodes(events: list[dict]) -> list[SavedEpisode]:
    """Episodes that were started and then saved, not discarded."""
    saved = []
    start = None
    for event in events:
        if event["is_recording"]:
            start = event
        elif start is not None:
            if event["episodes_recorded"] > start["episodes_recorded"]:
                saved.append(
                    SavedEpisode(
                        dataset_id=start["dataset_id"],
                        dataset=start["dataset"],
                        start_ns=start["monotonic_ns"],
                        end_ns=event["monotonic_ns"],
                        fps=start["fps"] or 30,
                    )
                )
            start = None
    return saved


def is_same_episode(episode_s: float, recorded_s: float) -> bool:
    """Whether a recording of recorded_s seconds holds this episode."""
    extra_s = recorded_s - episode_s
    return -LENGTH_TOLERANCE_S <= extra_s <= MAX_SAVE_DELAY_S


def is_linked(path: Path, episode: SavedEpisode) -> bool:
    """Whether path holds this exact recording, not an older one."""
    if not path.exists():
        return False
    with np.load(path) as data:
        if "episode_start_ns" not in data:
            return False
        return int(data["episode_start_ns"]) == episode.start_ns


def load_depth(serial_dir: Path, start_ns: int, end_ns: int) -> tuple:
    frames, times = [], []
    for path in sorted(serial_dir.glob("depth-*.npz")):
        data = np.load(path)
        keep = (data["monotonic_ns"] >= start_ns) & (
            data["monotonic_ns"] <= end_ns
        )
        if keep.any():
            frames.append(data["depth"][keep])
            times.append(data["monotonic_ns"][keep])
    if not frames:
        return None, None
    return np.concatenate(frames), np.concatenate(times)


def dataset_lengths(dataset_dir: Path) -> list[int]:
    import pandas as pd

    files = sorted(
        glob.glob(
            str(dataset_dir / "meta/episodes/**/*.parquet"), recursive=True
        )
    )
    episodes = pd.concat(pd.read_parquet(f) for f in files)
    return episodes.sort_values("episode_index")["length"].tolist()


def link(data_dir: Path) -> None:
    events_path = depth_dir() / EVENTS_FILE
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    by_dataset: dict[str, list[SavedEpisode]] = {}
    for episode in saved_episodes(events):
        by_dataset.setdefault(episode.dataset_id, []).append(episode)

    serials = [
        p for p in depth_dir().iterdir() if p.is_dir() and p.name.isdigit()
    ]
    for dataset_id, recorded in by_dataset.items():
        dataset_dir = data_dir / "studio" / "datasets" / dataset_id
        lengths = dataset_lengths(dataset_dir)
        # Episodes saved after the patch are the dataset's last ones.
        first = len(lengths) - len(recorded)
        out = depth_dir() / recorded[0].dataset
        out.mkdir(parents=True, exist_ok=True)
        for offset, episode in enumerate(recorded):
            index = first + offset
            if index < 0:
                continue
            done = [
                is_linked(out / f"episode_{index:03d}_{s.name}.npz", episode)
                for s in serials
            ]
            if serials and all(done):
                continue
            seconds = lengths[index] / episode.fps
            if not is_same_episode(seconds, episode.seconds):
                print(
                    f"{episode.dataset} episode {index}: {seconds:.1f} s in "
                    f"the dataset, {episode.seconds:.1f} s recorded, skipped"
                )
                continue
            for serial_dir in serials:
                depth, times = load_depth(
                    serial_dir, episode.start_ns, episode.end_ns
                )
                if depth is None:
                    continue
                frame_index = np.round(
                    (times - episode.start_ns) / NS * episode.fps
                ).astype(np.int64)
                # The save event comes a little after the last frame.
                inside = frame_index < lengths[index]
                depth, times = depth[inside], times[inside]
                frame_index = frame_index[inside]
                path = out / f"episode_{index:03d}_{serial_dir.name}.npz"
                np.savez_compressed(
                    path,
                    depth=depth,
                    frame_index=frame_index,
                    monotonic_ns=times,
                    episode_start_ns=np.int64(episode.start_ns),
                )
                print(f"{path.relative_to(depth_dir())}: {len(depth)} frames")


def is_session_open() -> bool:
    """Whether Studio has a runtime session open, from its read-only feed.

    Counts as open when Studio cannot be asked, so nothing is linked against
    a dataset that may still change.
    """
    import websockets

    async def ask() -> bool:
        async with websockets.connect(SESSIONS_WS) as ws:
            message = await asyncio.wait_for(ws.recv(), SESSIONS_TIMEOUT_S)
        return bool(json.loads(message)["sessions"])

    try:
        return asyncio.run(ask())
    except (OSError, TimeoutError, KeyError, ValueError):
        return True


def watch(data_dir: Path) -> None:
    events_path = depth_dir() / EVENTS_FILE
    linked_mtime = None
    print(f"Watching {events_path}")
    while True:
        try:
            mtime = events_path.stat().st_mtime_ns
        except FileNotFoundError:
            mtime = None
        if (
            mtime is not None
            and mtime != linked_mtime
            and not is_session_open()
        ):
            link(data_dir)
            linked_mtime = mtime
        time.sleep(WATCH_INTERVAL_S)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if args.watch:
        watch(depth_dir().parent)
    else:
        link(depth_dir().parent)


if __name__ == "__main__":
    main()
