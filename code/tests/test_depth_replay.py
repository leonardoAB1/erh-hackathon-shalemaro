import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from shalemaro.perception.depth_replay import (
    _rgb_frames,
    load_episodes,
    sample_indices,
)


def test_nonzero_episode_offset(tmp_path: Path) -> None:
    depth = tmp_path / "depth.npz"
    np.savez(depth, frame_index=np.array([2, 7]))
    manifest = tmp_path / "alignment.json"
    manifest.write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "episode_index": 32,
                        "cameras": {
                            "overhead cam": {
                                "video_path": "video.mp4",
                                "depth_path": depth.name,
                                "video_first_frame": 20,
                                "video_stop_frame_exclusive": 30,
                                "depth_sample_to_video_frame": [22, 27],
                            }
                        },
                    }
                ],
            }
        ),
        newline="\n",
    )
    (episode,) = load_episodes(manifest, tmp_path, selected=[32])
    assert episode.video == tmp_path / "video.mp4"
    assert episode.video_frames == (22, 27)
    assert sample_indices(episode).tolist() == [2, 7]
    np.savez(depth, frame_index=np.array([22, 27]))
    with pytest.raises(ValueError, match="indices disagree"):
        sample_indices(episode)


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg is optional outside replay",
)
def test_rgb_decoder_selects_absolute_frames(tmp_path: Path) -> None:
    video = tmp_path / "indices.mkv"
    frames = np.repeat(np.arange(8, dtype=np.uint8), 2 * 2 * 3)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "2x2",
            "-i",
            "pipe:0",
            "-c:v",
            "ffv1",
            "-threads",
            "1",
            str(video),
        ],
        input=frames.tobytes(),
        check=True,
    )
    selected = list(_rgb_frames(video, [2, 5, 7], 2, 2))
    assert [int(frame[0, 0, 0]) for frame in selected] == [2, 5, 7]
