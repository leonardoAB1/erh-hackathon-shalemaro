"""List the project's Studio policies and bench their OpenVINO exports.

Read only: it asks Studio's REST API for the models and opens the IR files
Studio exported, but never starts a session, so the arm does not move.

From ``code/`` on the station, with Studio's Python::

    PYTHONPATH=. ~/physical-ai-studio/application/backend/.venv/bin/python \\
        -m shalemaro.bench.policies list
    PYTHONPATH=. ~/physical-ai-studio/application/backend/.venv/bin/python \\
        -m shalemaro.bench.policies bench --model ACT

``bench`` compiles every IR of a model's ``exports/openvino`` folder on
each device OpenVINO sees, feeds random inputs of the IR's own shapes,
logs every timed run to ``steps.csv`` and prints a markdown table for
``documentation/architecture.md``. Policy IRs are the network only, so the
number is the latency of one forward pass, not of a whole control step.
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from shalemaro.bench.timing import step
from shalemaro.config import DEFAULT_CONFIG, load
from shalemaro.policy.studio import find_named, list_models, list_projects
from shalemaro.station import StudioSettings

STUDIO_MODELS = Path.home() / "shalemaro-data" / "studio" / "models"
EXPORT_SUBDIR = Path("exports") / "openvino"
SKIPPED_PREFIXES = ("tokenizer", "detokenizer")
"""Tokenizer IRs need the openvino-tokenizers extension and are not the
policy network."""
DEFAULT_DEVICES = ("CPU", "GPU", "NPU")
DEFAULT_RUNS = 30
DEFAULT_WARMUP = 3
DYNAMIC_DIM = 1
"""Size given to a dynamic dimension (batch, sequence) when benching."""
MS_PER_S = 1e3
P50 = 50
P95 = 95
DECIMALS = 1
RANDOM_SEED = 0


@dataclass
class IrResult:
    model: str
    ir: str
    device: str
    precision: str
    p50_ms: float | None
    p95_ms: float | None
    compile_s: float | None
    error: str = ""


def export_dir(model_id: str, models_root: Path = STUDIO_MODELS) -> Path:
    return models_root / model_id / EXPORT_SUBDIR


def policy_irs(folder: Path) -> list[Path]:
    """The policy IRs of an export folder, tokenizers left out."""
    if not folder.is_dir():
        return []
    return sorted(
        xml
        for xml in folder.glob("*.xml")
        if not xml.name.startswith(SKIPPED_PREFIXES)
    )


def static_shape(dims: list[int | None]) -> list[int]:
    """A concrete shape: dynamic dimensions become ``DYNAMIC_DIM``."""
    return [DYNAMIC_DIM if d is None or d < 0 else d for d in dims]


def random_input(
    dims: list[int | None], dtype: np.dtype, rng: np.random.Generator
) -> np.ndarray:
    """Random floats in 0..1, or zeros for integer and boolean inputs
    (token ids, masks), so indices stay in range."""
    shape = static_shape(dims)
    if np.issubdtype(dtype, np.floating):
        return rng.random(shape).astype(dtype)
    return np.zeros(shape, dtype=dtype)


def precision_of(xml: Path) -> str:
    """FP16 when the weights file says so in its name, else FP32 (Studio
    exports FP32 unless told otherwise)."""
    return "FP16" if "fp16" in xml.stem.lower() else "FP32"


def percentile(samples: list[float], q: int) -> float:
    return round(float(np.percentile(samples, q)), DECIMALS)


def bench_ir(
    core: Any,
    xml: Path,
    device: str,
    model_name: str,
    runs: int = DEFAULT_RUNS,
    warmup: int = DEFAULT_WARMUP,
    steps_dir: Path | None = None,
) -> IrResult:
    """Compile time and latency of one IR on one device; an error (a
    device that cannot run an op) is returned, not raised."""
    precision = precision_of(xml)
    result = IrResult(model_name, xml.stem, device, precision, None, None, None)
    try:
        model = core.read_model(str(xml))
        shapes = {}
        for port in model.inputs:
            dims = [
                d.get_length() if d.is_static else None
                for d in port.get_partial_shape()
            ]
            shapes[port.get_any_name()] = static_shape(dims)
        model.reshape(shapes)
        start = time.perf_counter()
        compiled = core.compile_model(model, device)
        compile_s = time.perf_counter() - start
        rng = np.random.default_rng(RANDOM_SEED)
        inputs = {
            port.get_any_name(): random_input(
                shapes[port.get_any_name()],
                port.get_element_type().to_dtype(),
                rng,
            )
            for port in model.inputs
        }
        for _ in range(warmup):
            compiled(inputs)
        samples = []
        step_name = f"{model_name}/{xml.stem}"
        for _ in range(runs):
            with step(step_name, device, precision, out_dir=steps_dir):
                began = time.perf_counter()
                compiled(inputs)
                samples.append((time.perf_counter() - began) * MS_PER_S)
    except Exception as error:  # noqa: BLE001 - any device failure is data
        result.error = str(error).splitlines()[0][:120]
        return result
    result.p50_ms = percentile(samples, P50)
    result.p95_ms = percentile(samples, P95)
    result.compile_s = round(compile_s, DECIMALS)
    return result


def markdown_table(results: list[IrResult]) -> str:
    lines = [
        "| Model | IR | Device | Precision | p50 ms | p95 ms | Compile s |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        if r.error:
            cells = ["failed: " + r.error, "", ""]
        else:
            cells = [str(r.p50_ms), str(r.p95_ms), str(r.compile_s)]
        row = [r.model, r.ir, r.device, r.precision, *cells]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def model_rows(
    models: list[dict[str, Any]], models_root: Path = STUDIO_MODELS
) -> list[str]:
    """One line per model: name, policy, id and its exported IRs."""
    rows = []
    for m in models:
        irs = policy_irs(export_dir(str(m.get("id")), models_root))
        names = ", ".join(x.name for x in irs) or "no OpenVINO export"
        rows.append(
            f"{m.get('name')}  ({m.get('policy')}, {m.get('id')}): {names}"
        )
    return rows


def project_models(settings: StudioSettings) -> list[dict[str, Any]]:
    project = find_named(list_projects(settings.host), settings.project)
    return list_models(str(project["id"]), settings.host)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("list", "bench"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model", help="name or id; default: every model")
    parser.add_argument("--models-root", type=Path, default=STUDIO_MODELS)
    parser.add_argument("--devices", nargs="+", default=DEFAULT_DEVICES)
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    args = parser.parse_args(argv)

    settings = StudioSettings.from_config(load(args.config).raw)
    models = project_models(settings)
    if args.model:
        models = [find_named(models, args.model)]
    if args.command == "list":
        print("\n".join(model_rows(models, args.models_root)))
        return

    import openvino as ov

    core = ov.Core()
    devices = [d for d in args.devices if d in core.available_devices]
    results = []
    for m in models:
        for xml in policy_irs(export_dir(str(m["id"]), args.models_root)):
            for device in devices:
                results.append(
                    bench_ir(
                        core,
                        xml,
                        device,
                        str(m["name"]),
                        args.runs,
                        args.warmup,
                    )
                )
    print(markdown_table(results))


if __name__ == "__main__":
    main()
