"""Per-step inference timing, appended to `steps.csv` in the monitor folder.

with step("anomaly", device="NPU", precision="FP16"):
    result = model(image)
"""

import csv
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from shalemaro.bench.paths import monitor_dir

STEPS_FILE = "steps.csv"
STEP_COLUMNS = ["time_utc", "model", "device", "precision", "duration_ms"]
MS_PER_S = 1e3


def append_row(path: Path, columns: list[str], row: dict) -> None:
    """Appends one row, writing the header when the file is new.

    A file with other columns, written by an older version, is renamed with
    a timestamp so old rows stay readable and new rows get a fresh header.
    """
    if path.exists():
        with path.open(newline="") as handle:
            header = next(csv.reader(handle), [])
        if header != columns:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            path.rename(path.with_name(f"{path.stem}-{stamp}{path.suffix}"))
    is_new = not path.exists()
    with path.open("a", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


@contextmanager
def step(
    model: str,
    device: str,
    precision: str = "",
    out_dir: Path | None = None,
) -> Iterator[None]:
    """Times the block and logs it, also when the block raises."""
    started_utc = datetime.now(UTC).isoformat(timespec="milliseconds")
    start = time.perf_counter()
    try:
        yield
    finally:
        duration_ms = (time.perf_counter() - start) * MS_PER_S
        folder = out_dir or monitor_dir()
        append_row(
            folder / STEPS_FILE,
            STEP_COLUMNS,
            {
                "time_utc": started_utc,
                "model": model,
                "device": device,
                "precision": precision,
                "duration_ms": round(duration_ms, 3),
            },
        )
