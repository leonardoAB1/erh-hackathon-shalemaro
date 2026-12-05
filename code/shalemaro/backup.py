"""Back up the station's data folder to a private Hugging Face dataset.

The data folder holds everything worth keeping: Studio's datasets, models and
database (`studio/`), the monitoring logs (`monitor/`) and the system log
(`system/`, exported from the journal before each upload). It lives at
SHALEMARO_DATA_DIR, `~/shalemaro-data` on the station.

    pixi run backup            # upload every 10 minutes until stopped
    pixi run backup --once     # upload once
    pixi run restore           # download the backup into the data folder

The dataset is SHALEMARO_HF_REPO, by default `<your HF user>/shalemaro-data`.
Unchanged files are not uploaded again; deleted files stay in the backup.
"""

import argparse
import gzip
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from shalemaro.bench.paths import DATA_DIR_ENV, REPO_ROOT

REPO_ENV = "SHALEMARO_HF_REPO"
REPO_NAME = "shalemaro-data"
REPO_TYPE = "dataset"
DEFAULT_INTERVAL_S = 600
SYSTEM_DIR = "system"
CURSOR_FILE = ".journal-cursor"
# On the first export, how far back to start; later exports continue from
# the cursor, so each file holds only the entries since the last round.
FIRST_EXPORT_SINCE = "-24h"
CURSOR_PREFIX = b"-- cursor: "
# Regenerable or machine-specific: caches, partial downloads, live locks.
IGNORE_PATTERNS = [
    "studio/cache/**",
    "**/.cache/**",
    "**/*.lock",
    "**/*.tmp",
    "**/__pycache__/**",
    f"**/{CURSOR_FILE}",
]


class HubApi(Protocol):
    def whoami(self) -> dict: ...

    def create_repo(self, repo_id: str, **kwargs: object) -> object: ...

    def upload_folder(self, **kwargs: object) -> object: ...


def data_dir() -> Path:
    return Path(os.environ.get(DATA_DIR_ENV, REPO_ROOT / "data")).expanduser()


def repo_id(api: HubApi) -> str:
    configured = os.environ.get(REPO_ENV)
    if configured:
        return configured
    return f"{api.whoami()['name']}/{REPO_NAME}"


def export_journal(
    folder: Path,
    run: Callable[[list[str]], bytes] = lambda cmd: (
        subprocess.run(cmd, check=True, capture_output=True).stdout
    ),
) -> Path | None:
    """Writes the journal entries since the last export to a .log.gz file.

    Returns the new file, or None when there was nothing new.
    """
    system = folder / SYSTEM_DIR
    system.mkdir(parents=True, exist_ok=True)
    cursor = system / CURSOR_FILE
    cmd = ["journalctl", "--output=short-iso", "--no-pager"]
    is_first = not cursor.exists()
    if is_first:
        # journalctl refuses --since together with --cursor-file, so the
        # first export prints the cursor and stores it here.
        cmd += [f"--since={FIRST_EXPORT_SINCE}", "--show-cursor"]
    else:
        cmd.append(f"--cursor-file={cursor}")
    text = run(cmd)
    if is_first:
        lines = text.rstrip(b"\n").split(b"\n")
        if lines and lines[-1].startswith(CURSOR_PREFIX):
            cursor.write_bytes(lines[-1].removeprefix(CURSOR_PREFIX))
            text = b"\n".join(lines[:-1]) + b"\n"
    if not text.strip():
        return None
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = system / f"journal-{stamp}.log.gz"
    with gzip.open(out, "wb") as handle:
        handle.write(text)
    return out


def back_up_once(api: HubApi, repo: str, folder: Path) -> None:
    api.create_repo(repo, repo_type=REPO_TYPE, private=True, exist_ok=True)
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    api.upload_folder(
        repo_id=repo,
        repo_type=REPO_TYPE,
        folder_path=folder,
        ignore_patterns=IGNORE_PATTERNS,
        commit_message=f"backup {stamp}",
    )


def main() -> None:
    from huggingface_hub import HfApi, snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["backup", "restore"])
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=int, default=DEFAULT_INTERVAL_S)
    args = parser.parse_args()

    api = HfApi()
    folder = data_dir()
    folder.mkdir(parents=True, exist_ok=True)

    if args.command == "restore":
        repo = repo_id(api)
        snapshot_download(repo, repo_type=REPO_TYPE, local_dir=folder)
        print(f"Restored {repo} into {folder}")
        return

    print(f"Backing up {folder} every {args.interval} s")
    while True:
        try:
            # Resolved each round, so a login made later is picked up.
            repo = repo_id(api)
            if shutil.which("journalctl"):
                export_journal(folder)
            back_up_once(api, repo, folder)
            print(f"{datetime.now(UTC):%H:%M:%S} backup to {repo} done")
        except Exception as error:  # noqa: BLE001
            # A dropped connection must not end the backup loop.
            print(f"{datetime.now(UTC):%H:%M:%S} backup failed: {error}")
        if args.once:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
