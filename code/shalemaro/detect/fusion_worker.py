"""The fusion detector in its own Python, behind a pipe.

The HMI runs in Studio's Python, which has neither Anomalib nor
ultralytics, and installing them there would change Studio's own
packages. So the fusion detector runs in a worker process started with the
Anomalib environment's Python (``~/anomalib-env/bin/python``), and the HMI
talks to it over the worker's stdin and stdout.

Every message is a 4-byte big-endian length and a JSON header; a request
is followed by the frame's raw bytes. The worker answers once with
``ready`` after loading, then once per frame with the result or the error.
Anything the models print goes to stderr, so it never mixes with the
answers.

``[[models.anomaly.candidates]]`` in ``station.toml``::

    kind = "fusion"
    config = "~/shalemaro-data/models/marina/fusion.yaml"
    python = "~/anomalib-env/bin/python"  # omit to run in this process
"""

import argparse
import importlib
import json
import os
import select
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from shalemaro.detect.result import DefectResult

CODE_DIR = Path(__file__).resolve().parents[2]
HEADER = struct.Struct(">I")
START_TIMEOUT_S = 180.0
"""Loading YOLO and AnomalyDINO takes about 3 s on the station; the first
start after boot also loads torch from disk."""
INFER_TIMEOUT_S = 10.0
DEFAULT_STREAM = "inspection"
RESULT_FIELDS = (
    "label",
    "score",
    "threshold",
    "brick",
    "camera",
    "defect_type",
    "box",
    "model",
    "device",
    "precision",
    "latency_ms",
)
DEVICE = "CPU"


class WorkerError(RuntimeError):
    """The worker did not start, died, timed out or reported an error."""


# --- messages ---------------------------------------------------------------


def encode(header: dict, payload: bytes = b"") -> bytes:
    body = json.dumps(header).encode()
    return HEADER.pack(len(body)) + body + payload


def frame_header(frame: np.ndarray, brick: str | None) -> dict:
    return {
        "brick": brick,
        "shape": list(frame.shape),
        "dtype": str(frame.dtype),
    }


def frame_from(header: dict, payload: bytes) -> np.ndarray:
    return np.frombuffer(payload, dtype=header["dtype"]).reshape(
        header["shape"]
    )


def payload_size(header: dict) -> int:
    return int(np.prod(header["shape"])) * np.dtype(header["dtype"]).itemsize


def result_dict(result: DefectResult) -> dict:
    out = {k: getattr(result, k) for k in RESULT_FIELDS}
    out["box"] = list(result.box) if result.box is not None else None
    return out


def result_from(data: dict) -> DefectResult:
    fields = {k: data.get(k) for k in RESULT_FIELDS if k in data}
    if fields.get("box") is not None:
        fields["box"] = tuple(int(v) for v in fields["box"])
    return DefectResult(**fields)


def read_exact(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if data is None or len(data) != size:
        raise EOFError("pipe closed")
    return data


def read_message(stream: BinaryIO) -> dict:
    (size,) = HEADER.unpack(read_exact(stream, HEADER.size))
    return json.loads(read_exact(stream, size))


# --- worker side --------------------------------------------------------------


def serve(detector: Any, fin: BinaryIO, fout: BinaryIO) -> None:
    """Answer frames until stdin closes."""
    fout.write(encode({"ok": True, "ready": True}))
    fout.flush()
    while True:
        try:
            header = read_message(fin)
        except EOFError:
            return
        payload = read_exact(fin, payload_size(header))
        try:
            frame = frame_from(header, payload)
            result = detector.infer(frame, header.get("brick"))
            answer = {"ok": True, "result": result_dict(result)}
        except Exception as err:  # the HMI shows it to the operator
            answer = {"ok": False, "error": f"{type(err).__name__}: {err}"}
        fout.write(encode(answer))
        fout.flush()


def build(
    factory: str | None,
    config: str,
    stream: str,
    backend: str | None = None,
) -> Any:
    if factory:
        module, name = factory.split(":")
        return getattr(importlib.import_module(module), name)(config, stream)
    from shalemaro.detect.fusion import FusionDetector

    return FusionDetector.from_config(Path(config), stream, backend=backend)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--stream", default=DEFAULT_STREAM)
    parser.add_argument("--backend", help="openvino or torch")
    parser.add_argument(
        "--factory", help="module:function building the detector (tests)"
    )
    args = parser.parse_args(argv)
    # Answers go to the real stdout; any print of the models to stderr.
    out = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    try:
        detector = build(args.factory, args.config, args.stream, args.backend)
    except Exception as err:
        out.write(encode({"ok": False, "error": f"load: {err}"}))
        out.flush()
        raise
    serve(detector, sys.stdin.buffer, out)


# --- HMI side -----------------------------------------------------------------


class FusionWorkerDetector:
    """The cell's ``Detector``, served by a worker in another Python."""

    def __init__(
        self,
        python: str,
        config: str,
        stream: str = DEFAULT_STREAM,
        factory: str | None = None,
        pythonpath: list[str] | None = None,
        backend: str | None = None,
        start_timeout: float = START_TIMEOUT_S,
        infer_timeout: float = INFER_TIMEOUT_S,
    ) -> None:
        self.python = str(Path(python).expanduser())
        self.config = str(Path(config).expanduser())
        self.stream = stream
        self.factory = factory
        self.backend = backend
        self.pythonpath = [str(CODE_DIR), *(pythonpath or [])]
        self.start_timeout = start_timeout
        self.infer_timeout = infer_timeout
        self.device = DEVICE
        self.proc: subprocess.Popen | None = None

    def _command(self) -> list[str]:
        cmd = [
            self.python,
            "-m",
            "shalemaro.detect.fusion_worker",
            "--config",
            self.config,
            "--stream",
            self.stream,
        ]
        if self.factory:
            cmd += ["--factory", self.factory]
        if self.backend:
            cmd += ["--backend", self.backend]
        return cmd

    def start(self) -> None:
        """Start the worker and wait until its models are loaded."""
        if self.proc is not None and self.proc.poll() is None:
            return
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(self.pythonpath)
        self.proc = subprocess.Popen(
            self._command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=CODE_DIR,
            env=env,
        )
        answer = self._read(self.start_timeout)
        if not answer.get("ready"):
            self.close()
            raise WorkerError(answer.get("error", "worker did not start"))

    def _read_exact(self, size: int, deadline: float) -> bytes:
        assert self.proc is not None and self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        chunks: list[bytes] = []
        left = size
        while left:
            wait = deadline - time.monotonic()
            if wait <= 0 or not select.select([fd], [], [], wait)[0]:
                raise WorkerError("fusion worker timed out")
            chunk = os.read(fd, left)
            if not chunk:
                raise WorkerError("fusion worker exited")
            chunks.append(chunk)
            left -= len(chunk)
        return b"".join(chunks)

    def _read(self, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        try:
            (size,) = HEADER.unpack(self._read_exact(HEADER.size, deadline))
            return json.loads(self._read_exact(size, deadline))
        except WorkerError:
            self.close()
            raise

    def infer(self, crop_bgr: np.ndarray, brick: str | None) -> DefectResult:
        self.start()
        assert self.proc is not None and self.proc.stdin is not None
        frame = np.ascontiguousarray(crop_bgr)
        try:
            self.proc.stdin.write(
                encode(frame_header(frame, brick), frame.tobytes())
            )
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as err:
            self.close()
            raise WorkerError(f"fusion worker gone: {err}") from err
        answer = self._read(self.infer_timeout)
        if not answer.get("ok"):
            raise WorkerError(answer.get("error", "fusion worker failed"))
        return result_from(answer["result"])

    def set_device(self, device: str) -> bool:
        """CPU only, like ``FusionDetector``."""
        return device.upper() == DEVICE

    def release(self) -> None:
        """Stop the worker; the registry calls this on a swap."""
        self.close()

    def close(self) -> None:
        if self.proc is None:
            return
        proc, self.proc = self.proc, None
        if proc.stdin is not None:
            proc.stdin.close()
        try:
            proc.wait(timeout=INFER_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()


if __name__ == "__main__":
    main()
