"""Where the monitoring logs live."""

import os
from pathlib import Path

DATA_DIR_ENV = "SHALEMARO_DATA_DIR"
REPO_ROOT = Path(__file__).resolve().parents[3]


def data_dir() -> Path:
    """The data root: SHALEMARO_DATA_DIR, else `data/` in this checkout."""
    return Path(os.environ.get(DATA_DIR_ENV, REPO_ROOT / "data")).expanduser()


def monitor_dir() -> Path:
    """Folder for all monitoring logs, created on first use.

    Defaults to `data/monitor` in this checkout. Set SHALEMARO_DATA_DIR to
    share one folder across worktrees.
    """
    folder = data_dir() / "monitor"
    folder.mkdir(parents=True, exist_ok=True)
    return folder
