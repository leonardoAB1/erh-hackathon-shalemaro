"""What each block really was, for the trial log behind the success rate.

The truth comes from ``--truth`` (a batch of one kind), ``truth.txt`` in
the monitor folder (read every cycle), or the operator's good/bad buttons
on the HMI for the last finished block (``set_truth``). Each makes one row
in ``trials.csv``; the operator's row for a block overrides an earlier
row for it (same ``start_utc``) when the metrics are read.
"""

from collections.abc import Callable
from pathlib import Path

from shalemaro.bench.trials import BAD, GOOD, OPERATOR_NOTE, Trial, log_trial
from shalemaro.config import CellConfig
from shalemaro.orchestrator import BOWLS, CycleRecord, TruthLog, log_cycle

TRUTH_FILE = "truth.txt"
"""In the monitor folder: ``good`` or ``bad``, the kind of block now in
the pick area. Overrides ``--truth``; anything else means unknown."""
LAYOUT = "station"
"""``Trial.layout`` of the HMI's trials."""


def read_truth(folder: Path, default: str | None) -> str | None:
    """``good`` or ``bad`` from ``truth.txt`` in ``folder``, else
    ``default``."""
    path = folder / TRUTH_FILE
    if not path.is_file():
        return default
    text = path.read_text().strip().lower()
    return text if text in (GOOD, BAD) else None


def trial_from_cycle(
    record: CycleRecord,
    config: CellConfig,
    truth: str | None,
    true_type: str = "",
) -> Trial | None:
    """The trial row of a finished cycle, or None when the truth or the
    bowl is unknown."""
    view = record.view
    roles = {station.id: station.role for station in config.stations}
    bowl = BOWLS.get(roles.get(view.target_station or ""))
    if truth not in (GOOD, BAD) or bowl is None:
        return None
    verdict = view.verdict.value if view.verdict else bowl
    return Trial(
        layout=LAYOUT,
        truth=truth,
        verdict=verdict if verdict in (GOOD, BAD) else bowl,
        bowl=bowl,
        grasp_attempts=view.grasp_attempts,
        start_utc=record.start_utc,
        end_utc=record.end_utc,
        true_type=true_type,
        predicted_type=view.defect_type or "",
        note="asked" if record.asked else "",
    )


def cycle_logger(
    folder: Path, config: CellConfig | None = None, truth: str | None = None
) -> Callable[[CycleRecord], None]:
    """Logs each cycle and, with ``config`` and a known truth, its trial."""

    def log(record: CycleRecord) -> None:
        log_cycle(record, folder)
        if config is None:
            return
        trial = trial_from_cycle(record, config, read_truth(folder, truth))
        if trial is not None:
            log_trial(trial, folder)

    return log


def truth_logger(folder: Path, config: CellConfig) -> TruthLog:
    """Logs the operator's truth for a finished cycle as a trial."""

    def log(record: CycleRecord, truth: str, true_type: str) -> bool:
        trial = trial_from_cycle(record, config, truth, true_type)
        if trial is None:
            return False
        notes = [n for n in (trial.note, OPERATOR_NOTE) if n]
        trial.note = " ".join(notes)
        log_trial(trial, folder)
        return True

    return log
