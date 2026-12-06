"""Build an empty-table reference and replay aligned overhead RGB-D samples."""

import argparse
import json
import subprocess
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

from shalemaro.perception.depth_extract import (
    DEFAULT_HEIGHT_MM,
    DEFAULT_MIN_AREA,
    Candidate,
    Region,
    empty_reference,
    extract_candidates,
    tape_workspace,
)

CAMERA = "overhead cam"
REFERENCE_SAMPLES = 10
PREVIEW_FPS = 5
RGB_CHANNELS = 3
ROI_COLOR = (255, 220, 0)
CANDIDATE_COLOR = (0, 255, 255)
LINE_WIDTH = 2


@dataclass(frozen=True)
class Episode:
    index: int
    video: Path
    depth: Path
    first_frame: int
    stop_frame: int
    video_frames: tuple[int, ...]


def load_episodes(
    manifest: Path, data_root: Path, selected: list[int] | None = None
) -> list[Episode]:
    """Read overhead episode paths and absolute RGB frame indices."""
    data = json.loads(manifest.read_text(encoding="utf-8"))
    episodes = []
    for row in sorted(data["episodes"], key=lambda row: row["episode_index"]):
        index = row["episode_index"]
        if selected and index not in selected:
            continue
        camera = row["cameras"][CAMERA]
        if camera["depth_path"] is None:
            continue
        episodes.append(
            Episode(
                index=index,
                video=data_root / camera["video_path"],
                depth=data_root / camera["depth_path"],
                first_frame=camera["video_first_frame"],
                stop_frame=camera["video_stop_frame_exclusive"],
                video_frames=tuple(camera["depth_sample_to_video_frame"]),
            )
        )
    if not episodes or (
        selected and set(selected) != {e.index for e in episodes}
    ):
        raise ValueError("requested episode is missing overhead depth")
    return episodes


def sample_indices(episode: Episode) -> NDArray[np.int64]:
    """Read episode-local depth indices and verify their RGB alignment."""
    with np.load(episode.depth) as capture:
        indices = capture["frame_index"]
    expected = np.asarray(episode.video_frames)
    if (
        not len(expected)
        or indices.shape != expected.shape
        or not np.array_equal(episode.first_frame + indices, expected)
        or np.any(expected < episode.first_frame)
        or np.any(expected >= episode.stop_frame)
        or np.any(np.diff(expected) < 0)
    ):
        raise ValueError(
            f"depth/RGB indices disagree for episode {episode.index}"
        )
    return indices


def _selection(frames: list[int]) -> str:
    if len(frames) == 1:
        return f"eq(n,{frames[0]})"
    middle = len(frames) // 2
    lower = _selection(frames[:middle])
    upper = _selection(frames[middle:])
    return f"if(lt(n,{frames[middle]}),{lower},{upper})"


def _rgb_frames(
    video: Path, frames: list[int], height: int, width: int
) -> Iterator[NDArray[np.uint8]]:
    stream_json = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            str(video),
        ]
    )
    stream = json.loads(stream_json)["streams"][0]
    if (stream["height"], stream["width"]) != (height, width):
        raise ValueError(f"RGB and depth dimensions differ for {video}")
    # Selecting by decoded frame number avoids timestamp seek rounding.
    expression = _selection(frames)
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "2",
        "-i",
        str(video),
        "-map",
        "0:v:0",
        "-vf",
        f"select='{expression}'",
        "-fps_mode",
        "passthrough",
        "-threads",
        "1",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        try:
            assert decoder.stdout is not None
            size = height * width * RGB_CHANNELS
            for frame in frames:
                raw = decoder.stdout.read(size)
                if len(raw) != size:
                    raise ValueError(
                        f"could not decode RGB frame {frame}: {video}"
                    )
                yield np.frombuffer(raw, dtype=np.uint8).reshape(
                    height, width, 3
                )
            if decoder.wait():
                raise ValueError(f"RGB decoder failed for {video}")
        finally:
            if decoder.poll() is None:
                decoder.kill()


def _outline(
    image: NDArray[np.uint8], box: Region, color: tuple[int, int, int]
) -> None:
    ys, xs = box.slices(image.shape)
    top, bottom, left, right = ys.start, ys.stop, xs.start, xs.stop
    image[top : min(top + LINE_WIDTH, bottom), xs] = color
    image[max(top, bottom - LINE_WIDTH) : bottom, xs] = color
    image[ys, left : min(left + LINE_WIDTH, right)] = color
    image[ys, max(left, right - LINE_WIDTH) : right] = color


def _workspace_edge(workspace: NDArray[np.bool_]) -> NDArray[np.bool_]:
    padded = np.pad(workspace, LINE_WIDTH, constant_values=False)
    height, width = workspace.shape
    outer = LINE_WIDTH * 2
    interior = (
        padded[:height, LINE_WIDTH : LINE_WIDTH + width]
        & padded[outer : outer + height, LINE_WIDTH : LINE_WIDTH + width]
        & padded[LINE_WIDTH : LINE_WIDTH + height, :width]
        & padded[LINE_WIDTH : LINE_WIDTH + height, outer : outer + width]
    )
    return workspace & ~interior


def _overlay(
    rgb: NDArray[np.uint8],
    roi: Region,
    candidates: list[Candidate],
    tape_edge: NDArray[np.bool_] | None,
) -> NDArray[np.uint8]:
    image = rgb.copy()
    if tape_edge is None:
        _outline(image, roi, ROI_COLOR)
    else:
        image[tape_edge] = ROI_COLOR
    for candidate in candidates:
        _outline(image, candidate.box, CANDIDATE_COLOR)
    return image


def _write_replay(
    args: argparse.Namespace,
    directory: Path,
    episodes: list[Episode],
    reference: NDArray[np.uint16],
    roi: Region,
    workspace: NDArray[np.bool_] | None,
) -> None:
    height, width = reference.shape
    tape_edge = _workspace_edge(workspace) if workspace is not None else None
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(args.preview_fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(directory / "replay.mp4"),
    ]
    by_video: dict[Path, list[Episode]] = {}
    for episode in episodes:
        sample_indices(episode)
        by_video.setdefault(episode.video, []).append(episode)
    with (
        (directory / "detections.jsonl").open("w", newline="\n") as records,
        subprocess.Popen(command, stdin=subprocess.PIPE) as encoder,
    ):
        try:
            assert encoder.stdin is not None
            preview_frame = 0
            for video, video_episodes in by_video.items():
                absolute = sorted(
                    {n for e in video_episodes for n in e.video_frames}
                )
                decoder = _rgb_frames(video, absolute, height, width)
                rgb_by_frame = zip(absolute, decoder, strict=True)
                rgb_index, rgb = next(rgb_by_frame)
                try:
                    for episode in video_episodes:
                        with np.load(episode.depth) as capture:
                            depth = capture["depth"]
                        if depth.shape != (
                            len(episode.video_frames),
                            height,
                            width,
                        ):
                            raise ValueError(
                                f"wrong depth shape for episode {episode.index}"
                            )
                        for sample, index in enumerate(episode.video_frames):
                            while rgb_index < index:
                                rgb_index, rgb = next(rgb_by_frame)
                            if rgb_index != index:
                                raise ValueError(
                                    "overlapping RGB episode ranges"
                                )
                            candidates = extract_candidates(
                                depth[sample],
                                reference,
                                roi,
                                height_mm=args.height_mm,
                                min_area=args.min_area,
                                workspace=workspace,
                            )
                            record = {
                                "episode_index": episode.index,
                                "depth_sample": sample,
                                "rgb_frame": index,
                                "preview_frame": preview_frame,
                                "candidates": [asdict(c) for c in candidates],
                            }
                            records.write(json.dumps(record) + "\n")
                            encoder.stdin.write(
                                _overlay(
                                    rgb, roi, candidates, tape_edge
                                ).tobytes()
                            )
                            preview_frame += 1
                    # Exhaust the decoder so its exit status is checked.
                    for _ in rgb_by_frame:
                        pass
                finally:
                    decoder.close()
            encoder.stdin.close()
            if encoder.wait():
                raise ValueError("could not encode the replay")
        finally:
            if encoder.poll() is None:
                encoder.kill()


def _write_reference(args: argparse.Namespace) -> None:
    with np.load(args.depth_file) as capture:
        frames = capture["depth"]
    if len(set(args.samples)) != REFERENCE_SAMPLES or any(
        index < 0 or index >= len(frames) for index in args.samples
    ):
        raise ValueError("choose ten distinct depth samples from the recording")
    reference = empty_reference(frames[args.samples])
    metadata = {}
    if args.tape_corners:
        corners = np.asarray(args.tape_corners, dtype=np.int64).reshape(-1, 2)
        roi, _ = tape_workspace(reference.shape, corners)
        metadata["tape_corners"] = corners
    else:
        roi = Region(*args.roi)
        roi.slices(reference.shape)
    with args.output.open("xb") as output:
        np.savez_compressed(
            output,
            depth=reference,
            roi=(roi.x, roi.y, roi.width, roi.height),
            samples=args.samples,
            **metadata,
        )


def _replay(args: argparse.Namespace) -> None:
    episodes = load_episodes(args.manifest, args.data_root, args.episode)
    workspace = None
    with np.load(args.reference) as baseline:
        reference = baseline["depth"]
        roi = Region(*(args.roi if args.roi else baseline["roi"].tolist()))
        if "tape_corners" in baseline:
            _, workspace = tape_workspace(
                reference.shape, baseline["tape_corners"]
            )
    roi.slices(reference.shape)
    if args.preview_fps <= 0:
        raise ValueError("preview FPS must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        directory = Path(staging) / "replay"
        directory.mkdir()
        _write_replay(args, directory, episodes, reference, roi, workspace)
        directory.rename(args.output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    reference = sub.add_parser(
        "reference", help="combine ten empty-table frames"
    )
    reference.add_argument("depth_file", type=Path)
    reference.add_argument("output", type=Path)
    reference.add_argument(
        "--samples", type=int, nargs=REFERENCE_SAMPLES, required=True
    )
    boundary = reference.add_mutually_exclusive_group(required=True)
    boundary.add_argument(
        "--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H")
    )
    boundary.add_argument(
        "--tape-corners",
        type=int,
        nargs=8,
        metavar=("X1", "Y1", "X2", "Y2", "X3", "Y3", "X4", "Y4"),
        help="tape corner coordinates in clockwise or counterclockwise order",
    )
    replay = sub.add_parser("replay", help="annotate mapped RGB frames")
    replay.add_argument("manifest", type=Path)
    replay.add_argument("reference", type=Path)
    replay.add_argument("output", type=Path)
    replay.add_argument("--data-root", type=Path, required=True)
    replay.add_argument("--episode", action="append", type=int)
    replay.add_argument(
        "--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H")
    )
    replay.add_argument("--height-mm", type=int, default=DEFAULT_HEIGHT_MM)
    replay.add_argument("--min-area", type=int, default=DEFAULT_MIN_AREA)
    replay.add_argument("--preview-fps", type=int, default=PREVIEW_FPS)
    args = parser.parse_args()
    try:
        if args.command == "reference":
            _write_reference(args)
        else:
            _replay(args)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
