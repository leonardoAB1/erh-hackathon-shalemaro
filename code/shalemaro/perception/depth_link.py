"""Give each saved Studio episode its RealSense depth frames.

Reads Studio's recording events (``depth/recording_events.jsonl``, written by
scripts/patch_studio_events.py), finds each episode that was saved, matches
it to the dataset's episodes by order and length, and writes
``depth/<dataset>/episode_<index>_<serial>.npz`` with:

- ``depth``: uint16 (frames, height, width), millimetres
- ``frame_index``: the episode frame each depth frame belongs to
- ``monotonic_ns``: acquisition time on the station clock

Runs with Studio's Python, which has pandas, after the session has ended
(Studio copies episodes into the dataset when the session closes):

    PYTHONPATH=code ~/physical-ai-studio/application/backend/.venv/bin/python \\
        -m shalemaro.perception.depth_link
"""

import argparse
import glob
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shalemaro.perception.depth_recorder import EVENTS_FILE, depth_dir

NS = 1_000_000_000
# An episode matches a recording when their lengths differ by at most this.
LENGTH_TOLERANCE_S = 1.0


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
            seconds = lengths[index] / episode.fps
            if abs(seconds - episode.seconds) > LENGTH_TOLERANCE_S:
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
                )
                print(f"{path.relative_to(depth_dir())}: {len(depth)} frames")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    link(depth_dir().parent)


if __name__ == "__main__":
    main()
