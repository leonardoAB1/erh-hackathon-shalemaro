"""Stop the SmolVLA arm jitter: let Studio scale the start noise.

SmolVLA starts each action chunk from random noise and removes it step by
step. Our models leave some of it in, so the arm shakes. This patch adds a
``scale`` option to Studio's noise preprocessor, then sets it in each given
model's OpenVINO manifest (0 = no noise: smooth and repeatable).

Run with Studio's Python (setup_station.sh does the patch part):

    PY=~/physical-ai-studio/application/backend/.venv/bin/python
    $PY scripts/patch_studio_noise.py                      # patch only
    $PY scripts/patch_studio_noise.py <model folder> ...   # + scale 0
    $PY scripts/patch_studio_noise.py <model folder> --scale 0.3

A model folder is ~/shalemaro-data/studio/models/<id>. Reload the model in
Studio afterwards. Safe to run again; keeps the original as noise.py.orig.
--revert puts the original back.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

MARKER = "# shalemaro noise patch"

OLD_INIT = (
    "    def __init__(self, shape: Sequence[int], seed: int | None = None)"
    " -> None:\n"
)
NEW_INIT = (
    "    def __init__(  " + MARKER + "\n"
    "        self, shape: Sequence[int], seed: int | None = None,"
    " scale: float = 1.0\n"
    "    ) -> None:\n"
)
OLD_RNG = "        self._rng = np.random.default_rng(seed)\n"
NEW_RNG = OLD_RNG + "        self._scale = float(scale)\n"
OLD_RETURN = "        return {**inputs, NOISE: noise}\n"
NEW_RETURN = "        noise *= np.float32(self._scale)\n" + OLD_RETURN


def noise_path() -> Path:
    from physicalai.inference.preprocessors import noise

    return Path(noise.__file__)


def patch(revert: bool) -> None:
    path = noise_path()
    original = path.with_name(path.name + ".orig")
    if revert:
        if original.exists():
            shutil.copy2(original, path)
            print(f"Reverted {path}")
        return
    text = path.read_text()
    if MARKER in text or "self._scale" in text:
        print(f"Already patched: {path}")
        return
    for snippet in (OLD_INIT, OLD_RNG, OLD_RETURN):
        if text.count(snippet) != 1:
            sys.exit(f"Studio's noise.py changed, not patched: {snippet!r}")
    shutil.copy2(path, original)
    text = (
        text.replace(OLD_INIT, NEW_INIT)
        .replace(OLD_RNG, NEW_RNG)
        .replace(OLD_RETURN, NEW_RETURN)
    )
    path.write_text(text)
    print(f"Patched {path}")


def set_scale(model: Path, scale: float) -> None:
    manifest = model.expanduser() / "exports/openvino/manifest.json"
    m = json.loads(manifest.read_text())
    steps = [s for s in m["model"]["preprocessors"] if s["type"] == "noise"]
    if not steps:
        sys.exit(f"{manifest}: no noise step (not a SmolVLA model?)")
    for s in steps:
        s["scale"] = scale
    manifest.write_text(json.dumps(m, indent=2))
    print(f"{manifest}: noise scale {scale}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", type=Path)
    parser.add_argument("--scale", type=float, default=0.0)
    parser.add_argument("--revert", action="store_true")
    args = parser.parse_args()
    patch(args.revert)
    if not args.revert:
        for model in args.models:
            set_scale(model, args.scale)


if __name__ == "__main__":
    main()
