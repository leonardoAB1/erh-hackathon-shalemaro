from pathlib import Path

import numpy as np
import pytest

from shalemaro.perception.cameras import (
    FakeCamera,
    VideoCamera,
    fake_cameras,
)

FRAMES = 6
RATE = 10.0
SIZE = (32, 24)


def write_clip(path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), RATE, SIZE
    )
    if not writer.isOpened():
        pytest.skip("no mp4 writer in this opencv build")
    for i in range(FRAMES):
        writer.write(np.full((SIZE[1], SIZE[0], 3), i * 40, np.uint8))
    writer.release()


def test_video_camera_follows_the_clock_and_loops(tmp_path: Path) -> None:
    clip = tmp_path / "overhead.mp4"
    write_clip(clip)
    now = [0.0]
    camera = VideoCamera("overhead", clip, clock=lambda: now[0])
    first = camera.latest()
    assert first is not None and first.shape[:2] == (SIZE[1], SIZE[0])
    now[0] = 3 / RATE
    later = camera.latest()
    assert later is not None and later.mean() > first.mean()
    now[0] = (FRAMES + 0.2) / RATE
    looped = camera.latest()
    assert looped is not None and looped.mean() < later.mean()


def test_fake_cameras_use_clips_where_present(tmp_path: Path) -> None:
    write_clip(tmp_path / "inspect.mp4")
    cameras = fake_cameras(tmp_path)
    assert isinstance(cameras["inspect"], VideoCamera)
    assert isinstance(cameras["overhead"], FakeCamera)


def test_fake_cameras_without_a_folder() -> None:
    cameras = fake_cameras()
    assert all(isinstance(c, FakeCamera) for c in cameras.values())
