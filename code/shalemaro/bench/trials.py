"""Per-block trial log, appended to `trials.csv` in the monitor folder.

One row per block the cell handled: where it lay, what it really was, what
the detector said, where it ended up. For a defective block, the defect type
it really has and the type the cell named (`unknown` when it matched no
known type).
"""

from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

from shalemaro.bench.paths import monitor_dir
from shalemaro.bench.timing import append_row

TRIALS_FILE = "trials.csv"
GOOD = "good"
BAD = "bad"
UNKNOWN_TYPE = "unknown"
OPERATOR_NOTE = "operator"
"""``Trial.note`` word of a truth the operator gave on the HMI."""


@dataclass
class Trial:
    layout: str
    truth: str
    verdict: str
    bowl: str
    grasp_attempts: int
    start_utc: datetime
    end_utc: datetime
    true_type: str = ""
    predicted_type: str = ""
    note: str = ""


def log_trial(trial: Trial, out_dir: Path | None = None) -> None:
    for name, value in (
        ("truth", trial.truth),
        ("verdict", trial.verdict),
        ("bowl", trial.bowl),
    ):
        if value not in (GOOD, BAD):
            raise ValueError(f"{name} must be {GOOD!r} or {BAD!r}: {value!r}")
    row = asdict(trial)
    row["start_utc"] = trial.start_utc.isoformat(timespec="milliseconds")
    row["end_utc"] = trial.end_utc.isoformat(timespec="milliseconds")
    columns = [f.name for f in fields(Trial)]
    append_row((out_dir or monitor_dir()) / TRIALS_FILE, columns, row)
