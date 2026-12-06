from pathlib import Path

import numpy as np

from shalemaro.bench.policies import (
    IrResult,
    export_dir,
    markdown_table,
    model_rows,
    policy_irs,
    precision_of,
    random_input,
    static_shape,
)
from shalemaro.config import load
from shalemaro.station import StudioSettings


def make_export(root: Path, model_id: str, names: list[str]) -> Path:
    folder = export_dir(model_id, root)
    folder.mkdir(parents=True)
    for name in names:
        (folder / name).write_text("<net/>")
    return folder


def test_policy_irs_skip_tokenizers(tmp_path: Path) -> None:
    folder = make_export(
        tmp_path, "m1", ["smolvla.xml", "tokenizer.xml", "smolvla.bin"]
    )
    assert [x.name for x in policy_irs(folder)] == ["smolvla.xml"]
    assert policy_irs(tmp_path / "missing") == []


def test_dynamic_dims_become_one() -> None:
    assert static_shape([None, 3, -1, 224]) == [1, 3, 1, 224]


def test_random_input_keeps_ids_in_range() -> None:
    rng = np.random.default_rng(0)
    ids = random_input([None, 8], np.dtype(np.int64), rng)
    assert ids.shape == (1, 8) and not ids.any()
    image = random_input([1, 3, 4, 4], np.dtype(np.float32), rng)
    assert image.dtype == np.float32 and 0 <= image.min() <= image.max() < 1


def test_precision_from_the_name() -> None:
    assert precision_of(Path("act_fp16.xml")) == "FP16"
    assert precision_of(Path("act.xml")) == "FP32"


def test_model_rows_name_their_exports(tmp_path: Path) -> None:
    make_export(tmp_path, "a1", ["act.xml"])
    rows = model_rows(
        [
            {"id": "a1", "name": "ACT", "policy": "act"},
            {"id": "s1", "name": "smolvla-ft", "policy": "smolvla"},
        ],
        tmp_path,
    )
    assert rows[0].endswith("act.xml")
    assert rows[1].endswith("no OpenVINO export")


def test_markdown_table_shows_failures() -> None:
    table = markdown_table(
        [
            IrResult("ACT", "act", "GPU", "FP32", 4.2, 5.0, 1.3),
            IrResult("ACT", "act", "NPU", "FP32", None, None, None, "no op"),
        ]
    )
    lines = table.splitlines()
    assert lines[2] == "| ACT | act | GPU | FP32 | 4.2 | 5.0 | 1.3 |"
    assert "failed: no op" in lines[3]


def test_station_uses_the_act_pick_model() -> None:
    settings = StudioSettings.from_config(load().raw)
    assert settings.pick_model == "ACT"
