"""Make Physical AI Studio log when episodes start, save and discard.

Studio keeps no episode start and end times. This patch appends every
recording state change, stamped with the station's monotonic clock, to
``~/shalemaro-data/depth/recording_events.jsonl``. The depth recorder uses it
to record only during episodes, and shalemaro.perception.depth_link to give
each saved episode its depth frames.

The patched file is tracked in Studio's git checkout, so revert before
updating Studio (setup_station.sh does both):

    python3 scripts/patch_studio_events.py ~/physical-ai-studio
    python3 scripts/patch_studio_events.py ~/physical-ai-studio --revert

Takes effect after Studio's backend restarts.
"""

import argparse
import shutil
import sys
from pathlib import Path

MARKER = "# shalemaro events patch"
SESSION = "application/backend/src/runtime_session/session.py"

OLD_HOOK = (
    "    def _on_recording(self, status: RecordingStatus) -> None:\n"
    '        """The dataset worker owns its recording state;'
    ' show whatever it last announced."""\n'
)
NEW_HOOK = OLD_HOOK + (
    f"        _shalemaro_log_recording(self._dataset.value, status)  {MARKER}\n"
)
NEW_FUNC = f'''

def _shalemaro_log_recording(recording, status) -> None:  # noqa: ANN001  {MARKER}
    """Append a recording state change for the shalemaro depth recorder."""
    import json  # noqa: PLC0415
    import os  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    try:
        base = os.environ.get("SHALEMARO_DATA_DIR", str(Path.home() / "shalemaro-data"))
        folder = Path(base) / "depth"
        folder.mkdir(parents=True, exist_ok=True)
        event = {{
            "monotonic_ns": time.monotonic_ns(),
            "wall_ns": time.time_ns(),
            "is_recording": status.is_recording,
            "episodes_recorded": status.episodes_recorded,
            "episode_id": status.episode_id,
            "error": status.error,
            "dataset_id": str(recording.dataset.id) if recording else None,
            "dataset": recording.dataset.name if recording else None,
            "fps": recording.fps if recording else None,
        }}
        with (folder / "recording_events.jsonl").open("a") as handle:
            handle.write(json.dumps(event) + "\\n")
    except Exception:  # noqa: BLE001
        # Logging for the depth recorder must never break Studio's recording.
        pass
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studio_dir", type=Path)
    parser.add_argument("--revert", action="store_true")
    args = parser.parse_args()

    path = args.studio_dir.expanduser() / SESSION
    original = path.with_name(path.name + ".orig")
    if not path.exists():
        sys.exit(f"Not found: {path}")
    text = path.read_text()

    if args.revert:
        if MARKER in text and original.exists():
            shutil.copy2(original, path)
            print(f"Reverted {path}")
        else:
            print("Nothing to revert")
        return

    if MARKER in text:
        print(f"Already patched: {path}")
        return
    if text.count(OLD_HOOK) != 1 or "\nimport time\n" not in text:
        sys.exit("Studio's session code changed, patch not applied")

    shutil.copy2(path, original)
    path.write_text(text.replace(OLD_HOOK, NEW_HOOK).rstrip("\n") + NEW_FUNC)
    print(f"Patched {path}")


if __name__ == "__main__":
    main()
