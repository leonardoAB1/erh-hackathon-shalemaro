"""Make Studio's Modal trainer deploy the same way it runs remotely.

Studio's ``trainer/modal_app.py`` reads its app, volume and secret names
from the environment when the module is imported. At deploy time the
optional ``PHYSICALAI_MODAL_SECRET`` is set, but inside the container it
is not, so the function's dependencies differ and Modal rejects the deploy.
This patch bakes those settings into the image environment, so the module
evaluates identically in both places.

Run on the station, with any Python:

    python3 scripts/patch_studio_modal.py ~/physical-ai-studio
    python3 scripts/patch_studio_modal.py ~/physical-ai-studio --revert

Safe to run again. The original is kept as ``modal_app.py.orig`` and
``--revert`` puts it back. Revert before updating Studio.
"""

import argparse
import shutil
import sys
from pathlib import Path

MARKER = "# shalemaro modal patch"
MODAL_APP = "application/backend/src/trainer/modal_app.py"
APPLIED = "_deploy_env = {"
"""The station was fixed by hand before this script: same code, no marker."""

OLD_NAMES = """app = modal.App(os.environ.get("PHYSICALAI_MODAL_APP", "physicalai-trainer"))
volume = modal.Volume.from_name(
    os.environ.get("PHYSICALAI_MODAL_VOLUME", "physicalai-training"), create_if_missing=True
)
"""
NEW_NAMES = f"""{MARKER}
# Deploy-time settings. They are baked into the image environment below so this module
# evaluates identically inside the container; otherwise e.g. the optional secret is
# present at deploy time but absent remotely, and Modal rejects the dependency mismatch.
_deploy_env = {{
    "PHYSICALAI_MODAL_APP": os.environ.get("PHYSICALAI_MODAL_APP", "physicalai-trainer"),
    "PHYSICALAI_MODAL_VOLUME": os.environ.get("PHYSICALAI_MODAL_VOLUME", "physicalai-training"),
    "PHYSICALAI_MODAL_SECRET": os.environ.get("PHYSICALAI_MODAL_SECRET", ""),
}}

app = modal.App(_deploy_env["PHYSICALAI_MODAL_APP"])
volume = modal.Volume.from_name(_deploy_env["PHYSICALAI_MODAL_VOLUME"], create_if_missing=True)
"""
OLD_SECRET = """)
secret_name = os.environ.get("PHYSICALAI_MODAL_SECRET")
"""
NEW_SECRET = """).env(_deploy_env)
secret_name = _deploy_env["PHYSICALAI_MODAL_SECRET"]
"""
EDITS = [(OLD_NAMES, NEW_NAMES), (OLD_SECRET, NEW_SECRET)]


def orig(path: Path) -> Path:
    return path.with_name(path.name + ".orig")


def apply(studio: Path) -> bool:
    """Patch ``modal_app.py``; False when it is patched already.

    Raises:
        SystemExit: The file is missing or its code changed.
    """
    path = studio / MODAL_APP
    if not path.exists():
        sys.exit(f"Not found: {path}")
    text = path.read_text()
    if MARKER in text or APPLIED in text:
        return False
    for old, _new in EDITS:
        if text.count(old) != 1:
            sys.exit(f"Studio's code changed in {path}, patch not applied")
    shutil.copy2(path, orig(path))
    for old, new in EDITS:
        text = text.replace(old, new)
    path.write_text(text, newline="\n")
    return True


def revert(studio: Path) -> bool:
    """Put the original back; False when there is nothing to revert."""
    path = studio / MODAL_APP
    if not (path.exists() and orig(path).exists()):
        return False
    if APPLIED not in path.read_text():
        return False
    shutil.copy2(orig(path), path)
    orig(path).unlink()
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studio_dir", type=Path)
    parser.add_argument("--revert", action="store_true")
    args = parser.parse_args()
    studio = args.studio_dir.expanduser()

    if args.revert:
        print(f"Reverted {MODAL_APP}" if revert(studio) else "Nothing to revert")
        return
    print(f"Patched {MODAL_APP}" if apply(studio) else "Already patched")


if __name__ == "__main__":
    main()
