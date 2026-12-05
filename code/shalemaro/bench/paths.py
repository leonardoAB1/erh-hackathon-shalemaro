"""Where the monitoring logs live."""

import os
from pathlib import Path

DATA_DIR_ENV = "SHALEMARO_DATA_DIR"
REPO_ROOT = Path(__file__).resolve().parents[3]


def monitor_dir() -> Path:
    """Folder for all monitoring logs, created on first use.

    Defaults to `data/monitor` in this checkout. Set SHALEMARO_DATA_DIR to
    share one folder across worktrees.
    """
    base = Path(os.environ.get(DATA_DIR_ENV, REPO_ROOT / "data"))
    folder = base / "monitor"
    folder.mkdir(parents=True, exist_ok=True)
    return folder
