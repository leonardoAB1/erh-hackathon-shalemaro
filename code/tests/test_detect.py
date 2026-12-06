"""Detector bridge: layout, export paths, maths, cards, identify, detector.

The numpy-only tests run in CI; cv2 and openvino ones skip there.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from shalemaro.detect import bench, export, layout
from shalemaro.detect.anomalib_ov import (
    NORMALISED_THRESHOLD,
    box_from_map,
    device_available,
    named_outputs,
    normalise,
)
from shalemaro.detect.cell_parts import InspectSettings, crop_roi
from shalemaro.detect.result import BAD, GOOD, DefectResult

CROP = 224
GREY = 128


# --- layout and export paths ----------------------------------------------


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def test_brick_names_round_trip() -> None:
    assert layout.brick_from_folder("red_short_block") == "red_short"
    assert layout.folder_from_brick("red_short") == "red_short_block"
    assert layout.folder_from_brick("red_short_block") == "red_short_block"


def test_ir_dir_layout(tmp_path: Path) -> None:
    folder = layout.ir_dir(tmp_path, "inspect", "patchcore", "red_long", "fp16")
    assert folder == tmp_path / "inspect/patchcore/red_long/FP16"


@pytest.mark.parametrize(
    ("camera", "model", "precision"),
    [
        ("side", "patchcore", "FP16"),
        ("inspect", "padim", "FP16"),
        ("inspect", "patchcore", "INT4"),
    ],
)
def test_ir_dir_rejects_unknown(
    tmp_path: Path, camera: str, model: str, precision: str
) -> None:
    with pytest.raises(ValueError):
        layout.ir_dir(tmp_path, camera, model, "red_long", precision)


def test_checkpoint_path_matches_runs_tree(tmp_path: Path) -> None:
    path = layout.checkpoint_path(tmp_path, "inspect", "patchcore", "pink_long")
    assert path == (
        tmp_path / "inspect_camera/Patchcore/pink_long_block/v0"
        "/weights/lightning/model.ckpt"
    )


def test_find_checkpoints_and_plan(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for brick in ("red_long", "blue_short"):
        touch(layout.checkpoint_path(runs, "inspect", "patchcore", brick))
    (runs / "inspect_camera/Patchcore/empty_block/v0").mkdir(parents=True)
    found = layout.find_checkpoints(runs, "inspect", "patchcore")
    assert sorted(found) == ["blue_short", "red_long"]

    jobs = export.plan(
        runs, tmp_path / "out", "inspect", "patchcore", None, ["FP16", "int8"]
    )
    assert [(b, p) for b, p, _, _ in jobs] == [
        ("blue_short", "FP16"),
        ("blue_short", "INT8"),
        ("red_long", "FP16"),
        ("red_long", "INT8"),
    ]
    assert jobs[0][3] == tmp_path / "out/inspect/patchcore/blue_short/FP16"
    with pytest.raises(FileNotFoundError):
        export.plan(runs, tmp_path, "inspect", "patchcore", ["pink"], ["FP32"])


def test_find_checkpoints_prefers_latest_run(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    old = layout.checkpoint_path(runs, "inspect", "anomalydino", "red_long")
    new = layout.checkpoint_path(
        runs, "inspect", "anomalydino", "red_long", layout.LATEST_RUN
    )
    only_v0 = layout.checkpoint_path(
        runs, "inspect", "anomalydino", "pink_long"
    )
    for path in (old, new, only_v0):
        touch(path)
    found = layout.find_checkpoints(runs, "inspect", "anomalydino")
    assert found == {"red_long": new, "pink_long": only_v0}
    pinned = layout.find_checkpoints(runs, "inspect", "anomalydino", "v0")
    assert pinned["red_long"] == old


def test_exported_bricks(tmp_path: Path) -> None:
    for brick, precision in (("red_long", "FP16"), ("pink_long", "FP32")):
        folder = layout.ir_dir(
            tmp_path, "inspect", "patchcore", brick, precision
        )
        touch(folder / layout.XML_FILE)
    assert layout.exported_bricks(tmp_path, "inspect", "patchcore", "FP16") == [
        "red_long"
    ]
    assert (
        layout.exported_bricks(tmp_path, "gripper", "patchcore", "FP16") == []
    )


def test_compression_per_precision() -> None:
    assert export.compression_for("FP32", False) is None
    assert export.compression_for("fp16", True) == "FP16"
    assert export.compression_for("INT8", False) == "INT8"
    assert export.compression_for("INT8", True) == "INT8_PTQ"


def test_resize_from_checkpoint_config() -> None:
    config = {
        "transform": {
            "class_path": "torchvision.transforms.v2.Compose",
            "init_args": {
                "transforms": [
                    {
                        "class_path": "torchvision.transforms.v2.Resize",
                        "init_args": {"size": [252, 252]},
                    },
                    {"class_path": "torchvision.transforms.v2.Normalize"},
                ]
            },
        }
    }
    assert export.resize_from_config(config) == (252, 252)
    assert export.resize_from_config({}) is None
    assert export.resize_from_config(None) is None


def test_metadata_from_checkpoint() -> None:
    checkpoint = {
        "state_dict": {
            "post_processor._image_threshold": np.float32(74.9),
            "post_processor._pixel_threshold": float("nan"),
            "post_processor.image_min": 48.5,
            "post_processor.image_max": 75.7,
        },
        "hyper_parameters": {"backbone": "wide_resnet50_2"},
    }
    meta = export.metadata_for(
        checkpoint,
        camera="inspect",
        model="patchcore",
        brick="red_short",
        precision="FP16",
        compression="FP16",
        source=Path("model.ckpt"),
        input_size=(256, 256),
        anomalib_version="2.8.0",
    )
    assert meta["image_threshold"] == pytest.approx(74.9, abs=1e-4)
    assert math.isnan(meta["pixel_threshold"])
    assert meta["input_size"] == [256, 256]
    assert meta["normalised"] is True
    assert meta["hyper_parameters"]["backbone"] == "wide_resnet50_2"


# --- threshold and normalisation maths -------------------------------------


def test_normalise_puts_threshold_at_half() -> None:
    assert normalise(70.0, 70.0, 50.0, 80.0) == pytest.approx(0.5)
    assert normalise(80.0, 70.0, 50.0, 80.0) == pytest.approx(0.5 + 10 / 30)
    assert normalise(1000.0, 70.0, 50.0, 80.0) == pytest.approx(1.0)
    assert normalise(0.0, 70.0, 50.0, 80.0) == pytest.approx(0.0)


def test_normalise_nan_threshold_and_zero_span() -> None:
    assert normalise(65.0, math.nan, 50.0, 80.0) == pytest.approx(0.5)
    flat = normalise(np.array([1.0, 2.0, 3.0]), 2.0, 5.0, 5.0)
    assert flat.tolist() == [0.0, 0.5, 1.0]


def test_box_from_map() -> None:
    amap = np.zeros((20, 30), np.float32)
    amap[5:8, 10:14] = 0.9
    assert box_from_map(amap, NORMALISED_THRESHOLD) == (10, 5, 4, 3)
    weak = np.zeros((20, 30), np.float32)
    weak[2, 3] = 0.3
    assert box_from_map(weak, NORMALISED_THRESHOLD) == (3, 2, 1, 1)
    assert box_from_map(np.zeros((4, 4)), NORMALISED_THRESHOLD) is None


class FakePort:
    def __init__(self, *names: str) -> None:
        self.names = set(names)

    def get_names(self) -> set[str]:
        return self.names


def test_named_outputs_from_ports_and_dicts() -> None:
    result = {FakePort("pred_score", "score"): np.array([0.7])}
    outputs = named_outputs(result)
    assert set(outputs) == {"pred_score", "score"}
    assert named_outputs({"anomaly_map": [1, 2]})["anomaly_map"].tolist() == [
        1,
        2,
    ]


def test_device_available() -> None:
    available = ["CPU", "GPU.0", "GPU.1", "NPU"]
    assert device_available("GPU", available)
    assert device_available("GPU.1", available)
    assert device_available("AUTO", ["CPU"])
    assert not device_available("NPU", ["CPU", "GPU"])


# --- model cards --------------------------------------------------------


def latency(device: str, p50: float, precision: str = "FP16") -> dict:
    return {
        "device": device,
        "precision": precision,
        "input_size": [256, 256],
        "p50_ms": p50,
    }


def test_update_card_keeps_one_entry_per_device(tmp_path: Path) -> None:
    common = dict(
        camera="inspect",
        model="patchcore",
        brick="red_short",
        precision="FP16",
        input_size=(256, 256),
    )
    card = bench.update_card(
        {}, metrics={"image_F1": 0.5}, latency=latency("CPU", 90.0), **common
    )
    card = bench.update_card(
        card, metrics={}, latency=latency("NPU", 20.0), **common
    )
    card = bench.update_card(
        card, metrics={}, latency=latency("CPU", 80.0), **common
    )
    assert [e["device"] for e in card["latency"]] == ["NPU", "CPU"]
    assert card["latency"][1]["p50_ms"] == 80.0
    assert card["device"] == "NPU"
    assert card["latency_ms"] == 20.0
    assert card["metrics"] == {"image_F1": 0.5}
    assert card["input_size"] == [256, 256]
    assert card["data"]["train"] == "inspect_camera/red_short_block/train/good"

    path = tmp_path / layout.CARD_FILE
    bench.write_card(path, card)
    assert bench.read_card(path) == json.loads(json.dumps(card))
    assert b"\r\n" not in path.read_bytes()
    assert bench.read_card(tmp_path / "missing.json") == {}


def test_results_metrics(tmp_path: Path) -> None:
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "camera,brick,model,defects,image_AUROC,image_F1,fit_s\n"
        "inspect_camera,red_short_block,patchcore,fake,1.0,0.5,17.0\n"
        "gripper,red_short_block,patchcore,fake,0.8,0.75,39.5\n"
    )
    assert bench.results_metrics(
        csv_path, "inspect", "patchcore", "red_short"
    ) == {"image_AUROC": 1.0, "image_F1": 0.5, "fit_s": 17.0}
    assert bench.results_metrics(csv_path, "inspect", "anomalydino", "x") == {}
    assert bench.results_metrics(None, "inspect", "patchcore", "x") == {}


def test_latency_stats_and_f1() -> None:
    stats = bench.latency_stats([10.0, 20.0, 30.0, 40.0])
    assert stats["runs"] == 4
    assert stats["mean_ms"] == 25.0
    assert stats["p50_ms"] == 25.0
    assert stats["min_ms"] == 10.0
    assert bench.f1_score([True, True, False], [True, False, False]) == (
        pytest.approx(2 / 3)
    )
    assert bench.f1_score([False], [False]) == 0.0


# --- inspector settings ----------------------------------------------------


def test_inspect_settings_from_station_toml() -> None:
    settings = InspectSettings.from_config(
        {
            "inspect": {
                "roi": [10, 20, 300, 200],
                "device": "GPU",
                "default_brick": "red_short",
                "future_key": 1,
            }
        }
    )
    assert settings.roi == (10, 20, 300, 200)
    assert settings.device == "GPU"
    assert settings.default_brick == "red_short"
    assert settings.precision == layout.DEFAULT_PRECISION
    assert settings.extra == {"future_key": 1}
    assert InspectSettings.from_config({}).roi is None


def test_station_toml_has_inspect_section() -> None:
    from shalemaro.config import DEFAULT_CONFIG, load

    settings = InspectSettings.from_config(load(DEFAULT_CONFIG).raw)
    assert settings.precision in layout.PRECISIONS


def test_crop_roi_clips_to_frame() -> None:
    frame = np.arange(10 * 12 * 3, dtype=np.uint8).reshape(10, 12, 3)
    assert crop_roi(frame, None) is frame
    assert crop_roi(frame, (8, 6, 10, 10)).shape == (4, 4, 3)
    with pytest.raises(ValueError):
        crop_roi(frame, (20, 20, 5, 5))


# --- identify on synthetic bricks (cv2) ----------------------------------


def bgr(hue: float, sat: float, val: float) -> tuple[int, int, int]:
    cv2 = pytest.importorskip("cv2")
    pixel = np.uint8([[[round(hue) % 180, sat, val]]])
    return tuple(int(v) for v in cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0])


def brick_image(
    hue: float, sat: float, val: float, width: int, height: int
) -> np.ndarray:
    image = np.full((CROP, CROP, 3), GREY, np.uint8)
    x0, y0 = (CROP - width) // 2, (CROP - height) // 2
    image[y0 : y0 + height, x0 : x0 + width] = bgr(hue, sat, val)
    return image


@pytest.mark.parametrize(
    ("brick", "hsv", "size"),
    [
        ("pink_long", (167, 130, 140), (150, 94)),
        ("yellow_short", (16, 245, 145), (120, 100)),
        ("green_long", (40, 180, 120), (150, 94)),
        ("green_short", (77, 215, 95), (120, 100)),
        ("red_long", (1, 252, 105), (160, 100)),
        ("red_short", (0, 245, 100), (120, 100)),
        ("baby_blue_long", (99, 250, 117), (178, 100)),
    ],
)
def test_identify_synthetic_bricks(
    brick: str, hsv: tuple[int, int, int], size: tuple[int, int]
) -> None:
    pytest.importorskip("cv2")
    from shalemaro.detect.identify import identify_brick

    found, confidence = identify_brick(brick_image(*hsv, *size), "inspect")
    assert found == brick
    assert 0.0 < confidence <= 1.0


def test_identify_rejects_empty_and_skin() -> None:
    pytest.importorskip("cv2")
    from shalemaro.detect.identify import identify_brick

    empty = np.full((CROP, CROP, 3), GREY, np.uint8)
    assert identify_brick(empty) == (None, 0.0)
    skin = brick_image(17, 78, 100, 120, 100)
    assert identify_brick(skin) == (None, 0.0)


def test_isolate_brick_keeps_unsaturated_marks() -> None:
    pytest.importorskip("cv2")
    from shalemaro.detect.identify import isolate_brick

    image = np.full((300, 400, 3), 30, np.uint8)
    image[100:200, 100:250] = bgr(0, 250, 120)
    image[140:160, 150:200] = 230  # a white mark on the brick
    out = isolate_brick(image, CROP, GREY, 0.2)
    assert out.shape == (CROP, CROP, 3)
    assert (out == GREY).all(axis=2).any()
    assert (out > 200).all(axis=2).any()


# --- DefectResult from model outputs (cv2) --------------------------------


def test_to_result_from_normalised_outputs() -> None:
    pytest.importorskip("cv2")
    from shalemaro.detect.anomalib_ov import to_result

    amap = np.zeros((1, 1, 32, 32), np.float32)
    amap[0, 0, 8:16, 4:12] = 0.9
    result = to_result(
        {"pred_score": np.array([0.8]), "anomaly_map": amap},
        {},
        (64, 64),
        brick="red_short",
        model="anomalib-patchcore",
        device="NPU",
        precision="FP16",
    )
    assert isinstance(result, DefectResult)
    assert result.label == BAD
    assert result.threshold == NORMALISED_THRESHOLD
    assert result.defect_type == "unknown"
    assert result.mask.shape == (64, 64)
    x, y, w, h = result.box
    assert 6 <= x <= 10 and 14 <= y <= 18 and w >= 14 and h >= 14


def test_to_result_normalises_raw_outputs() -> None:
    pytest.importorskip("cv2")
    from shalemaro.detect.anomalib_ov import to_result

    metadata = {
        "normalised": False,
        "image_threshold": 70.0,
        "image_min": 50.0,
        "image_max": 80.0,
        "pixel_threshold": math.nan,
        "pixel_min": 0.0,
        "pixel_max": 10.0,
    }
    raw = {
        "pred_score": np.array([60.0]),
        "anomaly_map": np.full((1, 1, 8, 8), 5.0, np.float32),
    }
    result = to_result(raw, metadata, (8, 8))
    assert result.label == GOOD
    assert result.score == pytest.approx(0.5 - 10 / 30)
    assert result.box is None
    assert np.allclose(result.mask, 0.5)


# --- detector on a fake OpenVINO core (cv2) ---------------------------------


class FakeModel:
    def __init__(self) -> None:
        self.inputs = [self]
        self.shape = None

    def get_any_name(self) -> str:
        return "input"

    def get_partial_shape(self) -> list[int]:
        return [-1, 3, 256, 256]

    def reshape(self, shapes: dict) -> None:
        self.shape = shapes["input"]


class FakeCompiled:
    def __init__(self, device: str, score: float) -> None:
        self.device = device
        self.score = score
        self.seen: list[tuple] = []

    def __call__(self, inputs: dict) -> dict:
        tensor = inputs["input"]
        self.seen.append(tensor.shape)
        height, width = tensor.shape[2:]
        return {
            "pred_score": np.array([self.score], np.float32),
            "anomaly_map": np.full((1, 1, height, width), 0.2, np.float32),
        }


class FakeCore:
    def __init__(self, devices: list[str], score: float = 0.2) -> None:
        self.available_devices = devices
        self.score = score
        self.compiled: list[FakeCompiled] = []
        self.fail_on: set[str] = set()

    def read_model(self, path: str) -> FakeModel:
        return FakeModel()

    def compile_model(self, model: FakeModel, device: str) -> FakeCompiled:
        if device in self.fail_on:
            raise RuntimeError(f"cannot compile on {device}")
        compiled = FakeCompiled(device, self.score)
        self.compiled.append(compiled)
        return compiled


def export_fake(models_dir: Path, brick: str, precision: str) -> None:
    folder = layout.ir_dir(models_dir, "inspect", "patchcore", brick, precision)
    touch(folder / layout.XML_FILE)
    (folder / layout.METADATA_FILE).write_text(
        json.dumps({"input_size": [64, 48]})
    )


def make_detector(tmp_path: Path, **kwargs):
    pytest.importorskip("cv2")
    from shalemaro.detect.anomalib_ov import OpenVinoDetector

    core = FakeCore(["CPU", "GPU", "NPU"])
    export_fake(tmp_path, "red_short", "FP16")
    export_fake(tmp_path, "pink_long", "FP32")
    detector = OpenVinoDetector(tmp_path, device="NPU", core=core, **kwargs)
    return detector, core


def test_detector_infers_with_static_shape(tmp_path: Path) -> None:
    detector, core = make_detector(tmp_path)
    crop = np.full((100, 120, 3), GREY, np.uint8)
    result = detector.infer(crop, "red_short_block")
    assert result.label == GOOD
    assert result.brick == "red_short"
    assert result.device == "NPU"
    assert result.precision == "FP16"
    assert result.model == "anomalib-patchcore"
    assert result.latency_ms is not None and result.latency_ms >= 0
    assert result.mask.shape == (100, 120)
    assert core.compiled[0].seen == [(1, 3, 64, 48)]
    assert detector.load("red_short").model.shape == [1, 3, 64, 48]


def test_detector_falls_back_to_another_precision(tmp_path: Path) -> None:
    detector, _ = make_detector(tmp_path)
    result = detector.infer(np.zeros((32, 32, 3), np.uint8), "pink_long")
    assert result.precision == "FP32"
    assert detector.available_bricks() == ["pink_long", "red_short"]


def test_unknown_brick_uses_default_or_raises(tmp_path: Path) -> None:
    from shalemaro.detect.anomalib_ov import ModelNotFoundError

    detector, _ = make_detector(tmp_path)
    with pytest.raises(ModelNotFoundError, match="no default brick"):
        detector.infer(np.zeros((32, 32, 3), np.uint8), "green_long")
    with pytest.raises(ModelNotFoundError):
        detector.infer(np.zeros((32, 32, 3), np.uint8), None)

    fallback, _ = make_detector(tmp_path, default_brick="red_short")
    result = fallback.infer(np.zeros((32, 32, 3), np.uint8), None)
    assert result.brick == "red_short"


def test_set_device_recompiles_loaded_models(tmp_path: Path) -> None:
    detector, core = make_detector(tmp_path)
    crop = np.zeros((32, 32, 3), np.uint8)
    detector.infer(crop, "red_short")
    assert detector.set_device("GPU")
    assert detector.device == "GPU"
    assert detector.load("red_short").compiled.device == "GPU"
    assert detector.infer(crop, "red_short").device == "GPU"

    assert not detector.set_device("TPU")
    core.fail_on.add("CPU")
    assert not detector.set_device("CPU")
    assert detector.device == "GPU"
    assert detector.load("red_short").compiled.device == "GPU"


def test_inspector_identifies_and_inspects(tmp_path: Path) -> None:
    from shalemaro.detect.cell_parts import Inspector, NoFrameError

    detector, _ = make_detector(tmp_path)
    frame = np.full((480, 640, 3), GREY, np.uint8)
    frame[200:300, 300:420] = bgr(0, 245, 100)
    frames = [frame]
    settings = InspectSettings(roi=(250, 150, 224, 224))
    inspector = Inspector(lambda: frames[0], detector, settings)
    assert inspector.identify() == "red_short"
    assert inspector.last_confidence > settings.min_confidence
    assert inspector.last_crop.shape == (224, 224, 3)
    result = inspector.inspect("red_short")
    assert result is inspector.last_result
    assert inspector.set_device("CPU")

    frames[0] = None
    with pytest.raises(NoFrameError):
        inspector.identify()


def test_draw_heatmap_marks_bad_box() -> None:
    pytest.importorskip("cv2")
    from shalemaro.detect.anomalib_ov import draw_heatmap

    crop = np.full((64, 64, 3), GREY, np.uint8)
    mask = np.zeros((64, 64), np.float32)
    mask[10:20, 10:20] = 1.0
    result = DefectResult(
        label=BAD, score=0.9, threshold=0.5, mask=mask, box=(10, 10, 10, 10)
    )
    out = draw_heatmap(crop, result)
    assert out.shape == crop.shape
    assert not np.array_equal(out, crop)
    assert tuple(out[10, 15]) == (0, 0, 255)


# --- a real OpenVINO model ------------------------------------------------


def test_openvino_detector_runs_a_tiny_ir(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    ov = pytest.importorskip("openvino")
    from openvino import opset13 as ops

    from shalemaro.detect.anomalib_ov import OpenVinoDetector

    image = ops.parameter([-1, 3, 16, 16], np.float32, name="input")
    amap = ops.reduce_mean(image, [1], keep_dims=True)
    amap.output(0).get_tensor().set_names({"anomaly_map"})
    score = ops.reduce_max(amap, [1, 2, 3], keep_dims=False)
    score.output(0).get_tensor().set_names({"pred_score"})
    model = ov.Model([score, amap], [image], "tiny")
    folder = layout.ir_dir(
        tmp_path, "inspect", "patchcore", "red_short", "FP32"
    )
    folder.mkdir(parents=True)
    ov.save_model(model, folder / layout.XML_FILE)

    detector = OpenVinoDetector(tmp_path, device="CPU", precision="FP32")
    white = np.full((40, 40, 3), 255, np.uint8)
    result = detector.infer(white, "red_short")
    assert result.label == BAD
    assert result.score == pytest.approx(1.0)
    assert result.mask.shape == (40, 40)
    assert detector.set_device("CPU")
    black = detector.infer(np.zeros((40, 40, 3), np.uint8), "red_short")
    assert black.label == GOOD
