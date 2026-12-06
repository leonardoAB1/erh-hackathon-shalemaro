"""Record RealSense depth next to Physical AI Studio.

Studio streams aligned depth when a RealSense camera is set to output
``both``, but records only colour. This recorder attaches to Studio's camera
transport as an extra subscriber, takes the depth image of each frame and
writes it in compressed chunks to ``<data folder>/depth/<serial>/``.

When Studio logs recording events (scripts/patch_studio_events.py), depth is
saved only while an episode is being recorded; shalemaro.perception.depth_link
then gives each saved episode its frames. Without the events file, depth is
saved whenever Studio has the camera open.

Each chunk ``depth-<start>.npz`` holds:

- ``depth``: uint16 array (frames, height, width), millimetres
- ``monotonic_ns``: acquisition time on the station's monotonic clock, the
  same clock Studio stamps its frames with
- ``wall_ns``: wall clock time when the frame was received
- ``sequence``: the publisher's frame counter

Runs with Studio's Python, which has the capture transport:

    PYTHONPATH=code ~/physical-ai-studio/application/backend/.venv/bin/python \\
        -m shalemaro.perception.depth_recorder 243622060154 243622060230
"""

import argparse
import ctypes
import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from shalemaro.bench.paths import DATA_DIR_ENV, REPO_ROOT

DEFAULT_FPS = 5.0
CHUNK_SECONDS = 60.0
RETRY_SECONDS = 2.0
READ_TIMEOUT_S = 2.0
SERVICE = "physicalai/camera/RealSenseCamera/{serial}/frame"
EVENTS_FILE = "recording_events.jsonl"


def depth_dir() -> Path:
    base = Path(os.environ.get(DATA_DIR_ENV, REPO_ROOT / "data")).expanduser()
    return base / "depth"


@dataclass
class RecordingState:
    """Whether Studio is recording an episode, from its events file.

    Re-reads the file only when it changed. A missing file means Studio is
    not patched, and depth is recorded whenever the camera is open.
    """

    path: Path
    _mtime_ns: int = -1
    _recording: bool = True

    def is_recording(self) -> bool:
        try:
            mtime_ns = self.path.stat().st_mtime_ns
        except FileNotFoundError:
            return True
        if mtime_ns != self._mtime_ns:
            self._mtime_ns = mtime_ns
            last = self.path.read_text().strip().rsplit("\n", 1)[-1]
            self._recording = bool(last) and json.loads(last)["is_recording"]
        return self._recording


@dataclass
class ChunkWriter:
    """Collects depth frames and writes one compressed file per chunk."""

    folder: Path
    chunk_seconds: float = CHUNK_SECONDS
    _depth: list[np.ndarray] = field(default_factory=list)
    _monotonic_ns: list[int] = field(default_factory=list)
    _wall_ns: list[int] = field(default_factory=list)
    _sequence: list[int] = field(default_factory=list)
    _started_ns: int | None = None

    def add(
        self, depth: np.ndarray, monotonic_ns: int, wall_ns: int, sequence: int
    ) -> Path | None:
        """Adds a frame; returns the written file when a chunk completes."""
        if self._started_ns is None:
            self._started_ns = wall_ns
        self._depth.append(depth)
        self._monotonic_ns.append(monotonic_ns)
        self._wall_ns.append(wall_ns)
        self._sequence.append(sequence)
        if (wall_ns - self._started_ns) / 1e9 >= self.chunk_seconds:
            return self.flush()
        return None

    def flush(self) -> Path | None:
        if not self._depth:
            return None
        self.folder.mkdir(parents=True, exist_ok=True)
        start = datetime.fromtimestamp(self._wall_ns[0] / 1e9, UTC)
        path = self.folder / f"depth-{start:%Y%m%dT%H%M%S}Z.npz"
        np.savez_compressed(
            path,
            depth=np.stack(self._depth),
            monotonic_ns=np.array(self._monotonic_ns, dtype=np.int64),
            wall_ns=np.array(self._wall_ns, dtype=np.int64),
            sequence=np.array(self._sequence, dtype=np.int64),
        )
        self._depth.clear()
        self._monotonic_ns.clear()
        self._wall_ns.clear()
        self._sequence.clear()
        self._started_ns = None
        return path


def make_subscriber(serial: str):  # noqa: ANN201
    """SharedCamera subscriber that also keeps the depth part of each frame.

    Uses Studio's private transport decoder, pinned by the erh2026 branch.
    """
    from physicalai.capture.transport._header import (
        decode_depth,
        decode_header,
    )
    from physicalai.capture.transport._shared_camera import SharedCamera

    class DepthSharedCamera(SharedCamera):
        latest_depth = None
        latest_header = None

        def _decode_sample(self, sample):  # noqa: ANN001, ANN202
            header, frame = super()._decode_sample(sample)
            if header.depth_offset:
                slc = sample.payload()
                buf = (ctypes.c_uint8 * slc.number_of_elements).from_address(
                    slc.data_ptr
                )
                payload = memoryview(buf).toreadonly()
                self.latest_depth = decode_depth(
                    decode_header(payload), payload
                ).data
                self.latest_header = header
            return header, frame

    return DepthSharedCamera(service_name=SERVICE.format(serial=serial))


def record(serial: str, fps: float, stop: threading.Event) -> None:
    writer = ChunkWriter(depth_dir() / serial)
    state = RecordingState(depth_dir() / EVENTS_FILE)
    period = 1.0 / fps
    warned_no_depth = False
    last_error = ""
    while not stop.is_set():
        try:
            camera = make_subscriber(serial)
            camera.connect(timeout=RETRY_SECONDS)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as error:  # noqa: BLE001
            # Studio has this camera closed; wait for it to open again. The
            # transport can raise panic errors that are not an Exception.
            name = type(error).__name__
            if name != last_error:
                print(f"{serial}: waiting for Studio ({name})")
                last_error = name
            time.sleep(RETRY_SECONDS)
            continue
        last_error = ""
        print(f"{serial}: attached")
        last = 0.0
        try:
            while not stop.is_set():
                camera.read(timeout=READ_TIMEOUT_S)
                now = time.monotonic()
                if now - last < period:
                    continue
                if not state.is_recording():
                    writer.flush()
                    continue
                if camera.latest_depth is None:
                    if not warned_no_depth:
                        print(
                            f"{serial}: no depth, set output to both in Studio"
                        )
                        warned_no_depth = True
                    continue
                last = now
                header = camera.latest_header
                written = writer.add(
                    camera.latest_depth,
                    header.timestamp_ns,
                    time.time_ns(),
                    header.sequence,
                )
                if written:
                    print(f"{serial}: wrote {written.name}")
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as error:  # noqa: BLE001
            # Studio closed the camera; keep what we have and reattach.
            print(f"{serial}: detached ({type(error).__name__})")
        finally:
            writer.flush()
            camera.disconnect()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serials", nargs="+", help="RealSense serial numbers")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    args = parser.parse_args()

    stop = threading.Event()
    threads = [
        threading.Thread(target=record, args=(s, args.fps, stop), daemon=True)
        for s in args.serials
    ]
    for thread in threads:
        thread.start()
    print(f"Recording depth at {args.fps} fps to {depth_dir()}")
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(1)
    except KeyboardInterrupt:
        stop.set()
        for thread in threads:
            thread.join(timeout=5)


if __name__ == "__main__":
    main()
