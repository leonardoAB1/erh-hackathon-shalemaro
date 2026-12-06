import csv
from datetime import UTC, datetime
from pathlib import Path

from shalemaro.bench.trials import TRIALS_FILE
from shalemaro.config import load
from shalemaro.contracts import BlockView, Verdict
from shalemaro.hmi.metrics import read_success
from shalemaro.hmi.truth import TRUTH_FILE, cycle_logger, read_truth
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


def finish_one_block(folder: Path):  # noqa: ANN201
    from shalemaro.fsm import RunState
    from shalemaro.hmi.fake import build_fake

    orchestrator, _cell, metrics = build_fake(load(), folder, seed=3)
    ok, why = orchestrator.command("step")
    assert ok, why
    for _ in range(MAX_TICKS):
        orchestrator.tick()
        if orchestrator.question is not None:
            orchestrator.command("answer", answer="bad")
        if orchestrator.run_state is not RunState.RUNNING:
            break
    assert orchestrator.last_block is not None
    return orchestrator, metrics


def test_set_truth_logs_the_last_block(tmp_path: Path) -> None:
    orchestrator, metrics = finish_one_block(tmp_path)
    assert orchestrator.command("set_truth", truth="maybe")[0] is False
    ok, why = orchestrator.command("set_truth", truth="bad", true_type="crack")
    assert ok, why
    last = orchestrator.snapshot().last_block
    assert (last.truth, last.true_type) == ("bad", "crack")
    rows = trials(tmp_path)
    assert len(rows) == 1
    assert rows[0]["true_type"] == "crack"
    assert "operator" in rows[0]["note"]
    ok, why = orchestrator.command("set_truth", truth="good")
    assert ok, why
    read = metrics.read()
    assert read.trials == 1
    assert read.success_rate == (1.0 if last.bowl == "good" else 0.0)


def test_set_truth_before_any_block(tmp_path: Path) -> None:
    from shalemaro.hmi.fake import build_fake

    orchestrator, _cell, _metrics = build_fake(load(), tmp_path, seed=1)
    ok, why = orchestrator.command("set_truth", truth="good")
    assert not ok
    assert why
