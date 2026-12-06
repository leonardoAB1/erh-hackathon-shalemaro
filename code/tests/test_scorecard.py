import pytest

from shalemaro.bench.scorecard import (
    CRITERION_POINTS,
    EFFICIENCY,
    TARGETS,
    TASK,
    TOTAL_POINTS,
    Target,
    scale,
    score,
)

HALF = 0.5


def criterion(card, name: str):  # noqa: ANN001, ANN201
    return next(c for c in card.criteria if c.criterion == name)


def test_scale_is_clamped_and_linear() -> None:
    assert scale(95.0, 95.0, 50.0) == 1.0
    assert scale(100.0, 95.0, 50.0) == 1.0
    assert scale(40.0, 95.0, 50.0) == 0.0
    assert scale(72.5, 95.0, 50.0) == pytest.approx(HALF)


def test_lower_is_better() -> None:
    assert scale(0.0, 0.0, 20.0) == 1.0
    assert scale(10.0, 0.0, 20.0) == pytest.approx(HALF)
    assert scale(30.0, 0.0, 20.0) == 0.0


def test_criterion_is_the_mean_of_measured_kpis() -> None:
    targets = (
        Target("a", "A", TASK, "%", 100.0, 0.0),
        Target("b", "B", TASK, "s", 10.0, 30.0),
        Target("c", "C", TASK, "%", 100.0, 0.0),
    )
    card = score({"a": 100.0, "b": 20.0, "c": None}, targets)
    task = criterion(card, TASK)
    assert task.score == pytest.approx(0.75 * CRITERION_POINTS)
    assert [k.points for k in task.kpis] == [1.0, pytest.approx(HALF), None]
    assert card.measured == 2
    assert card.of == len(targets)


def test_unmeasured_criterion_has_no_score() -> None:
    card = score({"success_pct": 95.0})
    assert criterion(card, TASK).score == pytest.approx(CRITERION_POINTS)
    assert criterion(card, EFFICIENCY).score is None
    assert card.total == pytest.approx(CRITERION_POINTS)
    assert card.measured == 1


def test_nothing_measured() -> None:
    card = score({})
    assert card.total is None
    assert card.measured == 0
    assert all(c.score is None for c in card.criteria)


def test_all_at_target_is_full_marks() -> None:
    card = score({t.key: t.target for t in TARGETS})
    assert card.total == pytest.approx(TOTAL_POINTS)
    assert card.measured == card.of == len(TARGETS)
