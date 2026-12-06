"""Which model works best per task: tries, successes and time.

Every finished attempt of a motion skill is recorded under its task and
model name. The ranking uses the Laplace success rate, ``(wins + 1) /
(tries + 2)``, so one lucky try does not beat nine out of ten; the mean
time of the successes breaks ties. Kept in ``model_scores.json`` in the
data folder, so it survives restarts and is backed up with the rest.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from shalemaro.bench.paths import data_dir

SCORES_FILE = "model_scores.json"


@dataclass
class Score:
    tries: int = 0
    wins: int = 0
    win_s: float = 0.0
    """Total time of the successful tries."""
    reasons: dict[str, int] = field(default_factory=dict)
    """Failures by reason (stall, timeout, error, ...)."""

    @property
    def rate(self) -> float:
        """Laplace success rate: 0.5 with no tries."""
        return (self.wins + 1) / (self.tries + 2)

    @property
    def mean_s(self) -> float | None:
        return self.win_s / self.wins if self.wins else None

    def summary(self) -> str:
        """``3/5 won, mean 4.2 s`` for the event log."""
        mean = f", mean {self.mean_s:.1f} s" if self.mean_s else ""
        return f"{self.wins}/{self.tries} won{mean}"


def default_path() -> Path:
    return data_dir() / SCORES_FILE


class Scoreboard:
    """Scores per (task, model); ``path`` None keeps them in memory."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.scores: dict[str, dict[str, Score]] = {}
        if path is not None and path.exists():
            try:
                raw = json.loads(path.read_text())
                self.scores = {
                    task: {name: Score(**s) for name, s in models.items()}
                    for task, models in raw.items()
                }
            except (OSError, ValueError, TypeError):
                self.scores = {}

    def score(self, task: str, model: str) -> Score:
        return self.scores.get(task, {}).get(model, Score())

    def record(
        self, task: str, model: str, ok: bool, duration_s: float, reason: str
    ) -> Score:
        score = self.scores.setdefault(task, {}).setdefault(model, Score())
        score.tries += 1
        if ok:
            score.wins += 1
            score.win_s += duration_s
        else:
            score.reasons[reason] = score.reasons.get(reason, 0) + 1
        self._save()
        return score

    def best(self, task: str, names: list[str]) -> str | None:
        """The best of ``names`` that has been tried, or None."""
        tried = [n for n in names if self.score(task, n).tries > 0]
        if not tried:
            return None

        def key(name: str) -> tuple[float, float]:
            score = self.score(task, name)
            mean = score.mean_s
            return (-score.rate, mean if mean is not None else float("inf"))

        return min(tried, key=key)

    def market_pick(self, task: str, names: list[str], active: str) -> str:
        """The model the market runs next: the best rate, counting an
        untried model at even odds, so a failing model gives way to one
        not tried yet. The active one stays unless another is strictly
        better, so equal records do not swap back and forth."""
        best = active
        for name in names:
            if self.score(task, name).rate > self.score(task, best).rate:
                best = name
        return best

    def reset(self) -> None:
        self.scores = {}
        self._save()

    def _save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = {
                task: {name: asdict(s) for name, s in models.items()}
                for task, models in self.scores.items()
            }
            self.path.write_text(json.dumps(data, indent=1), newline="\n")
        except OSError:
            pass  # the scores must never stop the cell
