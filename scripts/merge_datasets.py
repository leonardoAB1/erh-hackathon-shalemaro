"""Merge two Studio datasets into a new one, with one task text for all.

Run with Studio's python (needs lerobot, pandas):
    $PY merge_datasets.py <dataset id A> <dataset id B> <new name>
The new dataset shows up in Studio (it is added to Studio's database).
"""

import shutil
import sqlite3
import sys
import tempfile
import uuid
from pathlib import Path

import pandas as pd
from lerobot.datasets.aggregate import aggregate_datasets

DATA = Path.home() / "shalemaro-data/studio"
TASK = "pick up the lego brick"
PROJECT = "dd36f70d-5e0e-4b7a-8b61-e088cbd4d7b7"
ENVIRONMENT = "e1180af0-15de-4590-a46e-4599be866cc8"


def relabel(src: Path, dst: Path) -> Path:
    """Copy a dataset and set every episode's task text to TASK."""
    shutil.copytree(src, dst)
    tasks = pd.read_parquet(dst / "meta/tasks.parquet")
    tasks.index = pd.Index([TASK] * len(tasks), name="task")
    tasks.iloc[:1].to_parquet(dst / "meta/tasks.parquet")
    for f in (dst / "meta/episodes").rglob("*.parquet"):
        e = pd.read_parquet(f)
        e["tasks"] = [[TASK]] * len(e)
        e.to_parquet(f, index=False)
    return dst


def main(a: str, b: str, name: str) -> None:
    tmp = Path(tempfile.mkdtemp())
    roots = [relabel(DATA / "datasets" / i, tmp / i) for i in (a, b)]
    new_id = str(uuid.uuid4())
    out = DATA / "datasets" / new_id
    aggregate_datasets(
        [a, b], name, roots=roots, aggr_root=out, concatenate_videos=False
    )
    shutil.rmtree(tmp)
    db = sqlite3.connect(DATA / "data/physicalai.db")
    db.execute(
        "insert into datasets (id, project_id, environment_id, name, path,"
        " default_task) values (?, ?, ?, ?, ?, ?)",
        (new_id, PROJECT, ENVIRONMENT, name, str(out), TASK),
    )
    db.commit()
    print("new dataset", name, new_id)


if __name__ == "__main__":
    main(*sys.argv[1:4])
