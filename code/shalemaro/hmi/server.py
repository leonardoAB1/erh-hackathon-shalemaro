"""The operator HMI's backend: one asyncio process with FastAPI.

- ticks the orchestrator at ``TICK_HZ``
- ``/ws``: snapshots at ``SNAPSHOT_HZ``, metrics at ``METRICS_HZ``, and
  operator commands, each answered with an ack
- ``/stream/{camera}``: MJPEG, downscaled, encoded only while watched
- ``/api/snapshot``, ``/api/metrics``, ``/api/cameras``: JSON
- ``/api/weekend``: the weekend story from the logs (``bench/weekend.py``),
  built in a thread and cached
- ``/``: the HMI page built into ``web/dist``, or a minimal page without it

Messages on ``/ws``, server to client::

    {"type": "snapshot", "data": <contracts.Snapshot>}
    {"type": "metrics", "data": <contracts.Metrics>}
    {"type": "ack", "id": <id>, "ok": true|false, "why": "<reason>"}

client to server::

    {"type": "command", "id": <id>, "name": "<fsm.Command>", "args": {}}

The orchestrator is only touched from the event loop, so it needs no lock.
"""

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from shalemaro.contracts import DeviceHealth, Health, Metrics, to_jsonable
from shalemaro.hmi.metrics import finish
from shalemaro.orchestrator import Orchestrator
from shalemaro.perception.cameras import CameraSource, apply_overlays

TICK_HZ = 20.0
SNAPSHOT_HZ = 10.0
METRICS_HZ = 1.0
STREAM_FPS = 15.0
STREAM_WIDTH = 480
JPEG_QUALITY = 75
NO_SIGNAL_SIZE = (STREAM_WIDTH, 360)
NO_SIGNAL_SHADE = 32
LABEL_SCALE = 0.6
LABEL_THICKNESS = 1
LABEL_ORIGIN = (8, 22)
LABEL_SHADOW = (0, 0, 0)
LABEL_COLOUR = (255, 255, 255)
LABEL_SHADOW_PX = 2
BOUNDARY = "frame"
MIN_CAMERA_FPS = 1.0
"""A camera slower than this is reported as Check."""
DEFAULT_STATIC_DIR = Path(__file__).resolve().parent / "web" / "dist"


class MetricsReader(Protocol):
    def read(self) -> Metrics: ...


class WeekendReader(Protocol):
    def get(self) -> str:
        """The weekend JSON as text."""
        ...


def camera_health(cameras: dict[str, CameraSource]) -> list[DeviceHealth]:
    devices = []
    for name, camera in cameras.items():
        fps = camera.fps
        error = getattr(camera, "error", "")
        if camera.latest() is None:
            health, text = Health.FAILURE, error or "no frames"
        elif fps < MIN_CAMERA_FPS:
            health, text = Health.CHECK, error or "stalled"
        else:
            health, text = Health.OK, f"{fps:.0f} fps"
        devices.append(DeviceHealth(f"camera:{name}", health, text))
    return devices


def message(kind: str, data: Any) -> str:
    return json.dumps({"type": kind, "data": to_jsonable(data)})


def run_command(orchestrator: Orchestrator, msg: dict) -> dict:
    """Applies a ``command`` message; returns the ack."""
    name = msg.get("name", "")
    args = msg.get("args") or {}
    try:
        if not isinstance(args, dict):
            raise TypeError("args must be an object")
        ok, why = orchestrator.command(str(name), **args)
    except (TypeError, ValueError, KeyError) as error:
        ok, why = False, f"Bad command: {error}"
    return {"type": "ack", "id": msg.get("id"), "ok": ok, "why": why}


def jpeg_frame(
    name: str,
    camera: CameraSource,
    width: int = STREAM_WIDTH,
    quality: int = JPEG_QUALITY,
) -> bytes:
    """The camera's latest frame with its overlays, downscaled, as JPEG."""
    import cv2

    frame = camera.latest()
    if frame is None:
        w, h = NO_SIGNAL_SIZE
        frame = np.full((h, w, 3), NO_SIGNAL_SHADE, np.uint8)
        text = f"{name}: no signal"
    else:
        frame = apply_overlays(name, np.array(frame, copy=True))
        text = f"{name}  {time.strftime('%H:%M:%S')}  {camera.fps:.0f} fps"
    height, current = frame.shape[:2]
    if current != width:
        size = (width, round(height * width / current))
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        frame,
        text,
        LABEL_ORIGIN,
        font,
        LABEL_SCALE,
        LABEL_SHADOW,
        LABEL_THICKNESS + LABEL_SHADOW_PX,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        LABEL_ORIGIN,
        font,
        LABEL_SCALE,
        LABEL_COLOUR,
        LABEL_THICKNESS,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def mjpeg_part(jpeg: bytes) -> bytes:
    head = (
        f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
        f"Content-Length: {len(jpeg)}\r\n\r\n"
    )
    return head.encode() + jpeg + b"\r\n"


PLACEHOLDER = """<!doctype html>
<html><head><meta charset="utf-8"><title>shalemaro HMI</title>
<style>
body{font:14px sans-serif;background:#222;color:#ddd;margin:1rem}
button{min-height:2rem;margin:.2rem}#stop{background:#c00;color:#fff}
img{width:32%;margin-right:1%}pre{font-size:12px;max-height:50vh;
overflow:auto;background:#111;padding:.5rem}
</style></head><body>
<p>The web app is not built (<code>pixi run hmi-build</code>). Placeholder:
<b id="state">connecting</b></p>
<div id="cmds"></div>
<div>__STREAMS__</div>
<pre id="snap"></pre>
<script>
const ws = new WebSocket(`ws://${location.host}/ws`);
let n = 0;
const send = (name, args = {}) =>
  ws.send(JSON.stringify({type: "command", id: ++n, name, args}));
for (const c of ["start","step","pause","resume","stop","reset","ack"]) {
  const b = document.createElement("button");
  b.textContent = c; b.onclick = () => send(c);
  document.getElementById("cmds").append(b);
}
const stop = document.createElement("button");
stop.id = "stop"; stop.textContent = "STOP (Esc)";
stop.onclick = () => send("estop");
document.getElementById("cmds").append(stop);
addEventListener("keydown", e => { if (e.key === "Escape") send("estop"); });
ws.onmessage = e => {
  const m = JSON.parse(e.data);
  if (m.type === "snapshot") {
    const s = m.data;
    document.getElementById("state").textContent =
      `${s.run_state} ${s.step ?? ""} ${s.cause}`;
    document.getElementById("snap").textContent =
      JSON.stringify(s, null, 1);
  } else if (m.type === "ack" && !m.ok) { alert(m.why); }
};
</script></body></html>
"""


def create_app(
    orchestrator: Orchestrator,
    cameras: dict[str, CameraSource],
    metrics_source: MetricsReader,
    static_dir: Path | None = DEFAULT_STATIC_DIR,
    extra_devices: Callable[[], list[DeviceHealth]] | None = None,
    tick_hz: float = TICK_HZ,
    weekend: WeekendReader | None = None,
) -> Any:
    """The FastAPI app. Starts ticking the orchestrator on startup and
    sends an emergency stop on shutdown (Ctrl+C)."""
    from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse, Response, StreamingResponse
    from fastapi.staticfiles import StaticFiles

    class PageFiles(StaticFiles):
        """The built page. HTML is revalidated on every load, so a browser
        never keeps an old page that points at an old bundle; the hashed
        assets it names may still be cached."""

        def file_response(
            self, full_path: Any, *args: Any, **kwargs: Any
        ) -> Any:
            response = super().file_response(full_path, *args, **kwargs)
            if str(full_path).endswith(".html"):
                response.headers["Cache-Control"] = "no-cache"
            return response

    state: dict[str, Metrics] = {"metrics": Metrics()}

    def devices() -> list[DeviceHealth]:
        found = camera_health(cameras)
        if extra_devices is not None:
            found += extra_devices()
        return found

    async def tick_loop() -> None:
        period = 1.0 / tick_hz
        while True:
            try:
                orchestrator.tick()
            except Exception as error:  # noqa: BLE001 - keep ticking
                print(f"tick: {error}")
            await asyncio.sleep(period)

    async def metrics_loop() -> None:
        period = 1.0 / METRICS_HZ
        while True:
            try:
                metrics = await asyncio.to_thread(metrics_source.read)
                registry = orchestrator.registry
                if registry is not None:
                    finish(metrics, registry.views(orchestrator.scoreboard))
            except Exception as error:  # noqa: BLE001 - keep the HMI up
                print(f"metrics: {error}")
                metrics = state["metrics"]
            state["metrics"] = metrics
            orchestrator.metrics = metrics
            orchestrator.devices = devices()
            await asyncio.sleep(period)

    @contextlib.asynccontextmanager
    async def lifespan(_app: Any) -> AsyncIterator[None]:
        tasks = [
            asyncio.create_task(tick_loop()),
            asyncio.create_task(metrics_loop()),
        ]
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            orchestrator.command("estop")

    app = FastAPI(title="shalemaro HMI", lifespan=lifespan)

    @app.get("/api/snapshot")
    def api_snapshot() -> Any:
        return to_jsonable(orchestrator.snapshot())

    @app.get("/api/metrics")
    def api_metrics() -> Any:
        return to_jsonable(state["metrics"])

    @app.get("/api/cameras")
    def api_cameras() -> Any:
        return [
            {"name": name, "fps": round(cam.fps, 1)}
            for name, cam in cameras.items()
        ]

    @app.get("/api/weekend")
    async def api_weekend() -> Any:
        if weekend is None:
            from shalemaro.bench.weekend import empty

            text = json.dumps(await asyncio.to_thread(empty))
        else:
            text = await asyncio.to_thread(weekend.get)
        return Response(text, media_type="application/json")

    @app.get("/stream/{camera}")
    async def stream(camera: str, frames: int = 0) -> Any:
        """MJPEG; ``frames`` > 0 ends the stream after that many."""
        if camera not in cameras:
            raise HTTPException(404, f"No camera {camera!r}")
        source = cameras[camera]

        async def parts() -> AsyncIterator[bytes]:
            period = 1.0 / STREAM_FPS
            sent = 0
            while frames <= 0 or sent < frames:
                started = time.monotonic()
                jpeg = await asyncio.to_thread(jpeg_frame, camera, source)
                yield mjpeg_part(jpeg)
                sent += 1
                left = period - (time.monotonic() - started)
                await asyncio.sleep(max(left, 0.0))

        return StreamingResponse(
            parts(),
            media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
            headers={"Cache-Control": "no-store"},
        )

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        await socket.accept()
        lock = asyncio.Lock()

        async def send(text: str) -> None:
            async with lock:
                await socket.send_text(text)

        async def snapshots() -> None:
            period = 1.0 / SNAPSHOT_HZ
            ticks_per_metrics = round(SNAPSHOT_HZ / METRICS_HZ)
            count = 0
            while True:
                if count % ticks_per_metrics == 0:
                    await send(message("metrics", state["metrics"]))
                await send(message("snapshot", orchestrator.snapshot()))
                count += 1
                await asyncio.sleep(period)

        sender = asyncio.create_task(snapshots())
        try:
            while True:
                try:
                    msg = json.loads(await socket.receive_text())
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict) or msg.get("type") != "command":
                    continue
                await send(json.dumps(run_command(orchestrator, msg)))
                await send(message("snapshot", orchestrator.snapshot()))
        except WebSocketDisconnect:
            pass
        finally:
            sender.cancel()

    index = static_dir / "index.html" if static_dir else None
    if index is not None and index.exists():
        app.mount("/", PageFiles(directory=static_dir, html=True), "web")
    else:
        streams = "".join(
            f'<img src="/stream/{name}" alt="{name}">' for name in cameras
        )
        page = PLACEHOLDER.replace("__STREAMS__", streams)

        @app.get("/", response_class=HTMLResponse)
        def placeholder() -> str:
            return page

    return app
