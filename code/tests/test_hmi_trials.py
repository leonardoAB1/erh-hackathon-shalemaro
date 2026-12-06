import csv
from datetime import UTC, datetime
from pathlib import Path

from shalemaro.bench.trials import TRIALS_FILE
from shalemaro.config import load
from shalemaro.contracts import BlockView, Verdict
from shalemaro.hmi.metrics import read_success
from shalemaro.hmi.truth import (
    TRUTH_FILE,
    TruthFile,
    cycle_logger,
    read_truth,
)
from shalemaro.orchestrator import CYCLES_FILE, CycleRecord

START = datetime(2026, 12, 6, 10, 0, tzinfo=UTC)
END = datetime(2026, 12, 6, 10, 1, tzinfo=UTC)


def record(verdict: Verdict, station: str, asked: bool = False) -> CycleRecord:
    view = BlockView(
        0, "red_short", 0.6, 0.5, verdict, None, station, grasp_attempts=1
    )
    return CycleRecord(START, END, 1, view, asked, "learned", "ik", 0, 60.0)


def trials(folder: Path) -> list[dict]:
    path = folder / TRIALS_FILE
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_known_truth_logs_a_trial_and_fills_success(tmp_path: Path) -> None:
    log = cycle_logger(tmp_path, load(), "bad")
    log(record(Verdict.BAD, "bad"))
    log(record(Verdict.GOOD, "good"))
    rows = trials(tmp_path)
    assert [(r["truth"], r["bowl"]) for r in rows] == [
        ("bad", "bad"),
        ("bad", "good"),
    ]
    assert (tmp_path / CYCLES_FILE).exists()
    assert read_success(tmp_path) == 0.5


def test_unknown_truth_logs_the_cycle_only(tmp_path: Path) -> None:
    cycle_logger(tmp_path, load())(record(Verdict.GOOD, "good"))
    assert (tmp_path / CYCLES_FILE).exists()
    assert trials(tmp_path) == []
    assert read_success(tmp_path) is None


def test_truth_file_overrides_the_flag(tmp_path: Path) -> None:
    (tmp_path / TRUTH_FILE).write_text("good\n")
    assert read_truth(tmp_path, "bad") == "good"
    (tmp_path / TRUTH_FILE).write_text("none")
    assert read_truth(tmp_path, "bad") is None
    (tmp_path / TRUTH_FILE).unlink()
    assert read_truth(tmp_path, "bad") == "bad"


def test_asked_block_is_noted(tmp_path: Path) -> None:
    cycle_logger(tmp_path, load(), "good")(
        record(Verdict.GOOD, "good", asked=True)
    )
    assert trials(tmp_path)[0]["note"] == "asked"


def test_block_not_placed_in_a_bowl_is_no_trial(tmp_path: Path) -> None:
    cycle_logger(tmp_path, load(), "good")(record(Verdict.GOOD, "inspect"))
    assert trials(tmp_path) == []


MAX_TICKS = 20000


def run_one_block(orchestrator) -> None:  # noqa: ANN001
    from shalemaro.fsm import RunState

    ok, why = orchestrator.command("step")
    assert ok, why
    for _ in range(MAX_TICKS):
        orchestrator.tick()
        if orchestrator.question is not None:
            orchestrator.command("answer", answer="bad")
        if orchestrator.run_state is not RunState.RUNNING:
            break


def test_set_truth_writes_the_truth_file(tmp_path: Path) -> None:
    from shalemaro.hmi.fake import build_fake

    orchestrator, _cell, metrics = build_fake(load(), tmp_path, seed=3)
    assert orchestrator.snapshot().truth is None
    assert orchestrator.command("set_truth", truth="maybe")[0] is False
    ok, why = orchestrator.command("set_truth", truth="bad")
    assert ok, why
    assert (tmp_path / TRUTH_FILE).read_bytes() == b"bad\n"
    assert read_truth(tmp_path, None) == "bad"
    assert orchestrator.snapshot().truth == "bad"
    run_one_block(orchestrator)
    rows = trials(tmp_path)
    assert [r["truth"] for r in rows] == ["bad"]
    assert metrics.read().trials == 1


def test_unknown_truth_overrides_the_flag(tmp_path: Path) -> None:
    truth = TruthFile(tmp_path, "good")
    assert truth.get() == "good"
    truth.set(None)
    assert truth.get() is None
    truth.set("good")
    assert truth.get() == "good"
