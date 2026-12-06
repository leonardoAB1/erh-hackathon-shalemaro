"""Read val and test metrics from every run and write one comparison figure.

    .venv/bin/python detection/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RUNS, ROOT


def collect() -> list[tuple[str, dict]]:
    found = []
    if not RUNS.is_dir():
        return found
    for path in RUNS.glob("*/*/*/*/metrics.json"):
        split = path.parent.name
        run = path.parent.parent.name
        method = path.parent.parent.parent.name
        camera = path.parent.parent.parent.parent.name
        if split not in ("val", "test") or run.startswith(".") or method.startswith("."):
            continue
        found.append((f"{camera}/{method}/{run}/{split}", json.loads(path.read_text(encoding="utf-8"))))
    found.sort(key=lambda item: (item[0].rsplit("/", 1)[0], item[0].endswith("/test")))
    return found


def main() -> None:
    runs = collect()
    figures = ROOT / "results" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    if not runs:
        print("No val/ or test/ metrics under results/runs yet.")
        return
    letters = list("ABCDEF")
    lines = ["| run | F1 | AP50 | " + " | ".join(letters) + " |",
             "|---|---:|---:|" + "---:|" * len(letters)]
    for name, report in runs:
        overall = report["overall"]
        cells = []
        for letter in letters:
            cell = report.get("by_condition", {}).get(letter)
            cells.append("" if cell is None else f"{cell['f1']:.3f}")
        lines.append(
            f"| {name} | {overall['f1']:.3f} | {overall['ap50']:.3f} | " + " | ".join(cells) + " |"
        )
    table = "\n".join(lines) + "\n"
    (figures / "comparison.md").write_text(table, encoding="utf-8")
    print(table)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"Wrote {figures / 'comparison.md'}. matplotlib is not installed, so no chart was drawn.")
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.8 / max(len(runs), 1)
    for index, (name, report) in enumerate(runs):
        heights = [
            report.get("by_condition", {}).get(letter, {}).get("f1", 0) for letter in letters
        ]
        positions = [i + index * width for i in range(len(letters))]
        ax.bar(positions, heights, width=width, label=name)
    ax.set_xticks([i + width * (len(runs) - 1) / 2 for i in range(len(letters))])
    ax.set_xticklabels(letters)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "f1_by_condition.png", dpi=120)
    print(f"Wrote {figures / 'comparison.md'} and {figures / 'f1_by_condition.png'}")


if __name__ == "__main__":
    main()
