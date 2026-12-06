"""The four localisation methods. M4 is left out of this round."""
from __future__ import annotations

import importlib

NAMES = ("m1", "m2", "m3", "m5")


def get(name: str):
    key = name.lower()
    if key == "m4":
        raise SystemExit("M4 is not in this round.")
    if key not in NAMES:
        raise SystemExit(f"Unknown method {name!r}. Use one of: {', '.join(NAMES)}.")
    return importlib.import_module(f"methods.{key}")
