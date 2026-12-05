"""Make Physical AI Studio's camera publisher send RealSense depth.

Studio's publisher worker encodes only the colour frame, so depth never
reaches the frame transport even when a camera's output is set to "both".
This patch reads colour and aligned depth together when the camera streams
depth and passes the depth into the transport payload, where
shalemaro.perception.depth_recorder picks it up.

Run with Studio's Python (setup_station.sh does this):

    ~/physical-ai-studio/application/backend/.venv/bin/python \\
        scripts/patch_studio_depth.py

Safe to run again; keeps the original as _publisher_worker.py.orig.
--revert puts the original back.
"""

import argparse
import shutil
import sys
from pathlib import Path

MARKER = "# shalemaro depth patch"

OLD_READ = "                frame = _read_live_frame(current_camera)\n"
NEW_READ = (
    "                frame, depth_frame = _read_live_frames(current_camera)"
    f"  {MARKER}\n"
)
OLD_ENCODE = (
    "            header, payload_bytes = encode_frame("
    "frame, current_camera.color_mode, fps=current_fps)\n"
)
NEW_ENCODE = (
    "            header, payload_bytes = encode_frame(\n"
    "                frame, current_camera.color_mode, depth_frame,"
    f" fps=current_fps  {MARKER}\n"
    "            )\n"
)
OLD_CLASS = "class _PublisherState:\n"
NEW_FUNC = f'''def _read_live_frames(camera: Camera) -> tuple[Frame, Frame | None]:  {MARKER}
    """Read the live frame, plus aligned depth when the camera streams it."""
    if getattr(camera, "_enable_depth", False):
        return camera.read_rgbd()
    return _read_live_frame(camera), None


class _PublisherState:
'''


def worker_path() -> Path:
    from physicalai.capture.transport import _publisher_worker

    return Path(_publisher_worker.__file__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revert", action="store_true")
    args = parser.parse_args()

    path = worker_path()
    original = path.with_name(path.name + ".orig")
    text = path.read_text()

    if args.revert:
        if original.exists():
            shutil.copy2(original, path)
            print(f"Reverted {path}")
        else:
            print("Nothing to revert")
        return

    if MARKER in text:
        print(f"Already patched: {path}")
        return

    for snippet in (OLD_READ, OLD_ENCODE, OLD_CLASS):
        if text.count(snippet) != 1:
            sys.exit(
                f"Studio's publisher changed, patch not applied: {snippet!r}"
            )

    shutil.copy2(path, original)
    text = (
        text.replace(OLD_READ, NEW_READ)
        .replace(OLD_ENCODE, NEW_ENCODE)
        .replace(OLD_CLASS, NEW_FUNC)
    )
    path.write_text(text)
    print(f"Patched {path}")


if __name__ == "__main__":
    main()
