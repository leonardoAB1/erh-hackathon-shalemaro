"""The model scoreboard and the stall window per strategy."""

from pathlib import Path

import pytest

from shalemaro.bench.scoreboard import Scoreboard
from shalemaro.contracts import FailReason, Strategy
from shalemaro.fsm import Step
from shalemaro.policy.fake_arm import FakeArm
from shalemaro.policy.monitors import stall_monitor
from shalemaro.skills import CycleContext, FakeSkill

TICK_S = 0.1


def test_record_counts_wins_reasons_and_mean_time() -> None:
    board = Scoreboard()
    board.record("pick", "depth-pick", True, 4.0, "")
    board.record("pick", "depth-pick", True, 6.0, "")
    board.record("pick", "depth-pick", False, 3.0, "stall")
    score = board.score("pick", "depth-pick")
    assert (score.tries, score.wins) == (3, 2)
    assert score.mean_s == pytest.approx(5.0)
    assert score.reasons == {"stall": 1}
    assert score.summary() == "2/3 won, mean 5.0 s"


def test_best_prefers_a_steady_record_over_one_lucky_try() -> None:
    board = Scoreboard()
    board.record("pick", "lucky", True, 1.0, "")
    for _ in range(9):
        board.record("pick", "steady", True, 5.0, "")
    board.record("pick", "steady", False, 5.0, "timeout")
    names = ["ACT", "lucky", "steady"]
    assert board.best("pick", names) == "steady"
    assert board.best("place_good", names) is None


def test_scores_survive_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "scores.json"
    Scoreboard(path).record("pick", "ACT", False, 2.0, "stall")
    again = Scoreboard(path)
    assert again.score("pick", "ACT").tries == 1
    again.reset()
    assert Scoreboard(path).score("pick", "ACT").tries == 0


def test_a_broken_scores_file_starts_empty(tmp_path: Path) -> None:
    path = tmp_path / "scores.json"
    path.write_text("not json")
    assert Scoreboard(path).score("pick", "ACT").tries == 0


def stalls_at(strategy: Strategy) -> int | None:
    """Tick at which a frozen arm is a stall for a skill of ``strategy``."""
    monitor = stall_monitor(
        FakeArm(frozen=True), window_s=1.0, learned_window_s=2.0
    )
    skill = FakeSkill("x", strategy=strategy)
    ctx = CycleContext(Step.PICK)
    for tick in range(50):
        if monitor(ctx, skill, tick * TICK_S) is FailReason.STALL:
            return tick
    return None


def test_learned_skills_get_the_longer_stall_window() -> None:
    classical = stalls_at(Strategy.IK)
    learned = stalls_at(Strategy.LEARNED)
    assert classical is not None and learned is not None
    assert learned > classical


def test_the_market_gives_a_failing_model_up_for_an_untried_one() -> None:
    board = Scoreboard()
    names = ["ACT", "depth-pick", "ik"]
    assert board.market_pick("pick", names, "ACT") == "ACT"
    board.record("pick", "ACT", False, 3.0, "stall")
    assert board.market_pick("pick", names, "ACT") == "depth-pick"
    board.record("pick", "depth-pick", True, 5.0, "")
    assert board.market_pick("pick", names, "depth-pick") == "depth-pick"
