"""The fusion worker over a real pipe, with a fake detector."""

import io
import sys
from pathlib import Path

import numpy as np
import pytest

from shalemaro.detect import cell_parts
from shalemaro.detect.cell_parts import InspectSettings
from shalemaro.detect.fusion_worker import (
    FusionWorkerDetector,
    WorkerError,
    encode,
    frame_from,
    frame_header,
    payload_size,
    read_message,
    result_dict,
    result_from,
    serve,
)
from shalemaro.detect.result import BAD, GOOD, DefectResult

TESTS = str(Path(__file__).resolve().parent)
FRAME = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
BAD_SUM = 10_000
"""The fake calls a frame bad when its pixels add up to more."""
FAKE = "test_fusion_worker:fake_detector"
BROKEN = "test_fusion_worker:broken_detector"
FAST_TIMEOUT_S = 30.0


class FakeDetector:
    def infer(self, frame: np.ndarray, brick: str | None) -> DefectResult:
        if brick == "boom":
            raise ValueError("boom")
        total = float(frame.sum())
        return DefectResult(
            label=BAD if total > BAD_SUM else GOOD,
            score=total,
            threshold=float(BAD_SUM),
            brick=brick,
            box=(1, 2, 3, 4),
            model="fake",
            latency_ms=1.0,
        )


def fake_detector(config: str, stream: str) -> FakeDetector:
    return FakeDetector()


def broken_detector(config: str, stream: str) -> FakeDetector:
    raise FileNotFoundError(config)


def worker(factory: str = FAKE) -> FusionWorkerDetector:
    return FusionWorkerDetector(
        sys.executable,
        "fusion.yaml",
        factory=factory,
        pythonpath=[TESTS],
        start_timeout=FAST_TIMEOUT_S,
        infer_timeout=FAST_TIMEOUT_S,
    )


def test_frame_round_trip() -> None:
    header = frame_header(FRAME, "red_short")
    assert payload_size(header) == FRAME.nbytes
    assert np.array_equal(frame_from(header, FRAME.tobytes()), FRAME)


def test_result_round_trip() -> None:
    result = FakeDetector().infer(FRAME, "blue_long")
    back = result_from(result_dict(result))
    assert back.label == result.label
    assert back.box == (1, 2, 3, 4)
    assert back.brick == "blue_long"


def test_serve_in_memory() -> None:
    request = encode(frame_header(FRAME, None), FRAME.tobytes())
    out = io.BytesIO()
    serve(FakeDetector(), io.BytesIO(request), out)
    out.seek(0)
    assert read_message(out)["ready"]
    answer = read_message(out)
    assert answer["ok"]
    assert answer["result"]["score"] == float(FRAME.sum())


def test_worker_process_good_and_bad() -> None:
    det = worker()
    try:
        good = det.infer(FRAME, "red_short")
        assert good.label == GOOD
        assert good.brick == "red_short"
        bright = np.full((40, 40, 3), 200, dtype=np.uint8)
        assert det.infer(bright, None).label == BAD
    finally:
        det.release()
    assert det.proc is None


def test_worker_reports_errors_and_keeps_going() -> None:
    det = worker()
    try:
        with pytest.raises(WorkerError, match="boom"):
            det.infer(FRAME, "boom")
        assert det.infer(FRAME, None).label == GOOD
    finally:
        det.release()


def test_worker_load_failure() -> None:
    det = worker(BROKEN)
    with pytest.raises(WorkerError, match="load"):
        det.infer(FRAME, None)
    assert det.proc is None


def test_worker_restarts_after_exit() -> None:
    det = worker()
    try:
        det.infer(FRAME, None)
        first = det.proc
        first.kill()
        first.wait()
        assert det.infer(FRAME, None).label == GOOD
        assert det.proc is not first
    finally:
        det.release()


def test_cpu_only() -> None:
    det = worker()
    assert det.set_device("cpu")
    assert not det.set_device("GPU")


def test_fusion_python_selects_worker() -> None:
    settings = InspectSettings(
        fusion_config="fusion.yaml", fusion_python=sys.executable
    )
    det = cell_parts.fusion_detector(settings)
    assert isinstance(det, FusionWorkerDetector)
    assert det.proc is None
