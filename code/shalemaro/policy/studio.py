"""Client of Physical AI Studio's runtime session websocket.

Studio owns the robot and the cameras on the station. A runtime session
(``ws://localhost:7860/api/projects/<project>/runtime/ws?hz=20``) claims them
for as long as its socket is open, so the HMI holds one session for the whole
run and everything that moves the arm goes through it.

The protocol, as Studio's ``api/runtime_ws.py`` and
``schemas/runtime_session.py`` (branch erh2026) define it:

- Client to server: one JSON command per text message,
  ``{"command": ..., "request_id": ..., ...}``. Studio serves them one at a
  time, in order, and answers each with an ``ack``
  ``{"type": "ack", "request_id", "ok", "error", "result"}``. A command
  sent right after another therefore runs after it, without waiting.
- Server to client, text: ``state`` (the whole ``SessionState``, on every
  change), ``status`` (``{component, state, error}`` per part and device) and
  ``error`` (``{component, message, error_code, session_alive}``).
- Server to client, binary, at ``hz``: ``[u32 big-endian header length]``
  ``[header JSON][JPEG bytes]``. The header is ``{type: "observation",
  timestamp, state, action, frames: [{key, timestamp, size}]}``, with
  ``state`` and ``action`` as ``{"shoulder_pan.pos": value, ...}`` and the
  JPEGs concatenated in the order of ``frames``. Timestamps are the
  station's ``time.monotonic()``.

The session runs the socket on a background thread with its own asyncio loop.
Every public method returns at once: commands return a ``Pending`` that
fills in when the ack arrives, and the latest state, statuses and observation
are kept for anyone to read.

The encoding lives in pure functions and the socket behind ``Transport``, so
tests run offline with a fake transport and without ``websockets``.
"""

import itertools
import json
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

DEFAULT_HOST = "localhost:7860"
DEFAULT_HZ = 20.0
DEFAULT_BACKEND = "openvino"
DEFAULT_DEVICE = "CPU"
HEADER_LENGTH_BYTES = 4
REST_TIMEOUT_S = 5.0

MODEL_HZ = 30.0
"""Studio's default rate for taking an action from a model's queue."""
MODEL_GRACE_S = 3.0
"""Studio's default: on start the follower closes the gap to the model's
first actions over this long instead of jumping."""
REQUEST_THRESHOLD = 0.5
TARGETS_HZ = 50.0
TARGETS_MAX_STEP = 1.0
"""Most a joint target moves per tick of the targets control, in the
robot's units. At 50 Hz, 1.0 is 50 units per second."""

FAILED = "failed"
COMMAND_RELEASE_TORQUE = "release_torque"


# --- protocol: pure functions ----------------------------------------------


def encode_command(command: str, request_id: str, **fields: Any) -> str:
    """One command as Studio reads it."""
    return json.dumps({"command": command, "request_id": request_id, **fields})


def model_control(
    task: str = "",
    hz: float = MODEL_HZ,
    mode: str = "sync",
    request_threshold: float = REQUEST_THRESHOLD,
    grace_s: float = MODEL_GRACE_S,
) -> dict[str, Any]:
    """``ModelControlConfig``: drive the follower with the loaded model.

    ``task`` is the prompt for a policy that takes one (a VLA); ACT ignores
    it. ``mode`` is ``sync`` or ``async`` chunk inference.
    """
    return {
        "type": "model",
        "task": task,
        "hz": hz,
        "execution": {"mode": mode, "request_threshold": request_threshold},
        "grace_s": grace_s,
    }


def targets_control(
    hz: float = TARGETS_HZ, max_step: float = TARGETS_MAX_STEP
) -> dict[str, Any]:
    """``TargetsControlConfig``, added by scripts/patch_studio_targets.py:
    move towards the latest ``set_targets``, ``max_step`` per tick."""
    return {"type": "targets", "hz": hz, "max_step": max_step}


def environment_draft(
    environment: dict[str, Any], leader: bool = True
) -> dict[str, Any]:
    """An ``EnvironmentDraft`` from a saved environment, as the REST API
    lists it. ``leader=False`` leaves the leader arm out, so the session
    does not need it connected."""
    robots = []
    for robot in environment.get("robots", []):
        teleop = robot.get("tele_operator") or {"type": "none"}
        if not leader:
            teleop = {"type": "none"}
        robots.append({"robot_id": robot["robot_id"], "tele_operator": teleop})
    cameras = [
        {"camera_id": camera["camera_id"]}
        for camera in environment.get("cameras", [])
    ]
    return {
        "id": environment.get("id"),
        "name": environment.get("name", "Unsaved environment"),
        "robots": robots,
        "cameras": cameras,
    }


@dataclass(frozen=True)
class Observation:
    """One binary observation message."""

    timestamp: float
    """Station ``time.monotonic()`` of the newest sample in it."""
    state: dict[str, float] | None
    """Measured joints, ``{"shoulder_pan.pos": value, ...}``."""
    action: dict[str, float] | None
    """The latest commanded joints."""
    frames: dict[str, bytes] = field(default_factory=dict)
    """JPEG per camera key, only the frames new since the last message."""
    frame_timestamps: dict[str, float] = field(default_factory=dict)
    received: float = 0.0
    """Local ``time.monotonic()`` when it arrived."""


def encode_observation(header: dict[str, Any], jpegs: list[bytes]) -> bytes:
    """What Studio's ``observation_message`` sends; for tests and replay."""
    encoded = json.dumps(header).encode()
    return (
        len(encoded).to_bytes(HEADER_LENGTH_BYTES, "big")
        + encoded
        + b"".join(jpegs)
    )


def decode_observation(data: bytes, received: float = 0.0) -> Observation:
    """Parse a binary observation message.

    Raises:
        ValueError: The message is truncated or not an observation.
    """
    if len(data) < HEADER_LENGTH_BYTES:
        raise ValueError("Observation shorter than its length prefix")
    length = int.from_bytes(data[:HEADER_LENGTH_BYTES], "big")
    body_start = HEADER_LENGTH_BYTES + length
    if len(data) < body_start:
        raise ValueError("Observation header truncated")
    header = json.loads(data[HEADER_LENGTH_BYTES:body_start])
    if header.get("type") != "observation":
        raise ValueError(f"Not an observation: {header.get('type')!r}")
    frames: dict[str, bytes] = {}
    stamps: dict[str, float] = {}
    offset = body_start
    for frame in header.get("frames", []):
        end = offset + int(frame["size"])
        if end > len(data):
            raise ValueError(f"Frame {frame['key']!r} truncated")
        frames[frame["key"]] = data[offset:end]
        stamps[frame["key"]] = float(frame["timestamp"])
        offset = end
    return Observation(
        timestamp=float(header["timestamp"]),
        state=header.get("state"),
        action=header.get("action"),
        frames=frames,
        frame_timestamps=stamps,
        received=received,
    )


# --- transport --------------------------------------------------------------


class Transport(Protocol):
    """A websocket, as the session needs it.

    ``open`` returns at once; ``on_message`` gets every text (``str``) and
    binary (``bytes``) message, and ``on_close`` the reason once the socket
    ends, both on the transport's own thread. ``send`` must be safe from any
    thread and must not block.
    """

    def open(
        self,
        url: str,
        on_message: Callable[[str | bytes], None],
        on_close: Callable[[str], None],
    ) -> None: ...

    def send(self, text: str) -> None: ...

    def close(self) -> None: ...


class WebsocketTransport:
    """The real socket: ``websockets`` on a background thread with its own
    asyncio loop. Studio's venv has ``websockets``; the import waits until
    ``open`` so tests and CI do not need it.

    Messages sent before the socket is open wait in a queue and go out in
    order once it is. ``close`` does not queue: it closes the socket at once.
    """

    def __init__(self) -> None:
        self._loop: Any = None
        self._queue: Any = None
        self._socket: Any = None
        self._closing = False
        self._thread: threading.Thread | None = None

    def open(
        self,
        url: str,
        on_message: Callable[[str | bytes], None],
        on_close: Callable[[str], None],
    ) -> None:
        import asyncio

        import websockets

        self._loop = asyncio.new_event_loop()
        self._queue = asyncio.Queue()

        async def send_all(socket: Any) -> None:
            while True:
                await socket.send(await self._queue.get())

        async def run() -> None:
            reason = "closed"
            try:
                async with websockets.connect(url, max_size=None) as socket:
                    self._socket = socket
                    if self._closing:
                        await socket.close()
                    sender = asyncio.create_task(send_all(socket))
                    try:
                        async for message in socket:
                            on_message(message)
                    finally:
                        sender.cancel()
            except Exception as error:
                reason = f"{type(error).__name__}: {error}"
            finally:
                on_close(reason)

        def main() -> None:
            try:
                self._loop.run_until_complete(run())
            finally:
                self._loop.close()

        self._thread = threading.Thread(
            target=main, name="studio-session", daemon=True
        )
        self._thread.start()

    def _put(self, text: str | None) -> None:
        if self._loop is None:
            raise ConnectionError("Studio session socket is not open")
        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, text)
        except RuntimeError as error:  # the loop has ended
            raise ConnectionError("Studio session socket closed") from error

    def send(self, text: str) -> None:
        self._put(text)

    def close(self) -> None:
        import asyncio

        self._closing = True
        loop = self._loop
        if loop is None:
            return

        def close_now() -> None:
            if self._socket is not None:
                asyncio.ensure_future(self._socket.close())

        try:
            loop.call_soon_threadsafe(close_now)
        except RuntimeError:  # the loop has ended: already closed
            pass


# --- session ----------------------------------------------------------------


class BusyError(RuntimeError):
    """A load was asked for while a control drives the arm."""


@dataclass
class Pending:
    """A command sent to Studio; filled in when its ack arrives."""

    command: str
    request_id: str
    sent: float
    done: bool = False
    ok: bool = False
    error: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    _event: threading.Event = field(default_factory=threading.Event)

    @property
    def failed(self) -> bool:
        return self.done and not self.ok

    @property
    def error_text(self) -> str:
        if not self.error:
            return ""
        return f"{self.error.get('error_code')}: {self.error.get('message')}"

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the ack; for scripts, never in the control loop."""
        return self._event.wait(timeout)

    def _resolve(self, message: dict[str, Any]) -> None:
        self.ok = bool(message.get("ok"))
        self.error = message.get("error")
        self.result = message.get("result")
        self.done = True
        self._event.set()


@dataclass(frozen=True)
class SessionError:
    """An ``error`` message, or a part's ``failed`` status."""

    component: str
    message: str
    error_code: str
    session_alive: bool
    received: float


class StudioSession:
    """One Studio runtime session, used from any thread without blocking.

    It claims the robot and cameras while connected, so the Studio UI must
    not hold a session on the same robot at the same time.
    """

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        transport: Callable[[], Transport] = WebsocketTransport,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.host = host
        self._transport_factory = transport
        self._transport: Transport | None = None
        self._clock = clock
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._pending: dict[str, Pending] = {}
        self.project_id: str | None = None
        self.state: dict[str, Any] | None = None
        """The latest ``SessionState``."""
        self.statuses: dict[str, dict[str, Any]] = {}
        """The latest ``status`` per component path."""
        self.errors: list[SessionError] = []
        """Every error so far, oldest first; skills remember a length."""
        self.observation: Observation | None = None
        self.closed_reason: str | None = None
        self.bad_messages = 0
        self._commanded: dict[str, Any] | None = None
        self._holding: Pending | None = None

    # -- connection

    def url(self, project_id: str, hz: float = DEFAULT_HZ) -> str:
        return (
            f"ws://{self.host}/api/projects/{project_id}/runtime/ws?hz={hz:g}"
        )

    def connect(self, project_id: str, hz: float = DEFAULT_HZ) -> None:
        """Open the session. Returns at once; ``connected`` turns true with
        Studio's first ``state`` message. Also reopens a closed session:
        what the old one reported is dropped."""
        self.project_id = project_id
        self.closed_reason = None
        self.state = None
        self.statuses = {}
        self.observation = None
        self._commanded = None
        self._holding = None
        self._transport = self._transport_factory()
        self._transport.open(
            self.url(project_id, hz), self._on_message, self._on_close
        )

    @property
    def connected(self) -> bool:
        return self.state is not None and self.closed_reason is None

    def close(self) -> None:
        """End the session at once, whatever commands are queued: Studio
        stops the control and unloads everything, and the SO-101 follower
        keeps its torque on and holds where it is."""
        if self._transport is not None:
            self._transport.close()

    def driving(self) -> bool:
        """Whether a control drives the arm, or was asked to."""
        if self._commanded is not None:
            return True
        holding = self._holding
        if holding is not None and not holding.done:
            return False  # held by us; Studio's state has not caught up
        return self.control() is not None

    def _require_idle(self, command: str) -> None:
        if self.driving():
            raise BusyError(
                f"{command} only while the arm is held: Studio runs one "
                "command at a time, and a load would delay every stop"
            )

    # -- commands

    def send(self, command: str, **fields: Any) -> Pending:
        """Send any command; the ack fills in the returned ``Pending``."""
        if self._transport is None:
            raise ConnectionError("Not connected to Studio")
        request_id = f"shalemaro-{next(self._ids)}"
        pending = Pending(command, request_id, self._clock())
        with self._lock:
            self._pending[request_id] = pending
        self._transport.send(encode_command(command, request_id, **fields))
        return pending

    def load_environment(
        self, environment: dict[str, Any], unload_incompatible: bool = False
    ) -> Pending:
        """``environment`` is an ``EnvironmentDraft``; see
        ``environment_draft`` to make one from a saved environment. Only
        while idle (raises ``BusyError`` while a control drives the arm)."""
        self._require_idle("load_environment")
        return self.send(
            "load_environment",
            environment=environment,
            unload_incompatible=unload_incompatible,
        )

    def unload_environment(self) -> Pending:
        self._require_idle("unload_environment")
        return self.send("unload_environment")

    def load_model(
        self,
        model_id: str,
        backend: str = DEFAULT_BACKEND,
        device: str = DEFAULT_DEVICE,
        variant: str = "original",
    ) -> Pending:
        """Load one of a model's exports on ``device`` (CPU, GPU, NPU or
        auto). Takes seconds and holds Studio's session meanwhile, so only
        while idle, before the run: raises ``BusyError`` while a control
        drives the arm."""
        self._require_idle("load_model")
        return self.send(
            "load_model",
            model_id=model_id,
            backend=backend,
            device=device,
            variant=variant,
        )

    def set_control(self, control: dict[str, Any] | None) -> Pending:
        """Switch what drives the follower; ``None`` holds it where it is."""
        pending = self.send("set_control", control=control)
        self._commanded = control
        self._holding = pending if control is None else None
        return pending

    def hold(self) -> Pending:
        return self.set_control(None)

    def set_targets(self, targets: dict[str, float]) -> Pending:
        """Joint targets for the targets control (patched Studio only)."""
        return self.send("set_targets", targets=targets)

    def release_torque(self) -> Pending:
        """Torque off on the follower (patched Studio only).

        Not part of the emergency stop, and only on an explicit request: a
        limp SO-101 falls under gravity onto the table, with whatever it
        holds. Park the arm low or keep a hand under it first. It stays
        limp until the environment is loaded again.
        """
        return self.send(COMMAND_RELEASE_TORQUE)

    # -- what Studio reported

    def joints(self) -> dict[str, float] | None:
        observation = self.observation
        return None if observation is None else observation.state

    def action(self) -> dict[str, float] | None:
        observation = self.observation
        return None if observation is None else observation.action

    def control(self) -> dict[str, Any] | None:
        """The running control's config, as Studio last reported it."""
        return None if self.state is None else self.state.get("control")

    def model(self) -> dict[str, Any] | None:
        """The loaded model: ``model_id``, ``backend``, ``device``, ..."""
        return None if self.state is None else self.state.get("model")

    def pending(self) -> list[Pending]:
        with self._lock:
            return list(self._pending.values())

    # -- transport callbacks, on the transport's thread

    def _on_message(self, message: str | bytes) -> None:
        now = self._clock()
        try:
            if isinstance(message, bytes):
                self.observation = decode_observation(message, received=now)
                return
            data = json.loads(message)
        except (ValueError, KeyError, TypeError):
            self.bad_messages += 1
            return
        kind = data.get("type")
        if kind == "ack":
            with self._lock:
                pending = self._pending.pop(data.get("request_id", ""), None)
            if pending is not None:
                pending._resolve(data)
        elif kind == "state":
            self.state = data.get("data")
        elif kind == "status":
            component = data.get("component", "")
            self.statuses[component] = data
            if data.get("state") == FAILED:
                self._error(
                    component, data.get("error") or "failed", FAILED, True, now
                )
        elif kind == "error":
            self._error(
                data.get("component", ""),
                data.get("message", ""),
                data.get("error_code", ""),
                bool(data.get("session_alive", True)),
                now,
            )
        else:
            self.bad_messages += 1

    def _error(
        self,
        component: str,
        message: str,
        code: str,
        alive: bool,
        now: float,
    ) -> None:
        error = SessionError(component, message, code, alive, now)
        with self._lock:
            self.errors.append(error)

    def _on_close(self, reason: str) -> None:
        self.closed_reason = reason
        with self._lock:
            pending, self._pending = list(self._pending.values()), {}
        for command in pending:
            command._resolve(
                {
                    "ok": False,
                    "error": {"error_code": "closed", "message": reason},
                }
            )


def emergency_stop(session: StudioSession) -> None:
    """Stop the arm now: close the session socket. Never blocks or waits.

    Closing does not queue behind commands already sent. Studio tears the
    session down: it stops the running control and disconnects the
    follower, whose SO-101 driver holds the measured position with torque
    on. The arm stops where it is and stays up.

    Torque is deliberately left on: a limp SO-101 falls onto the table.
    ``StudioSession.release_torque`` is a separate, explicit step on a live
    session.

    Studio's teardown waits for a session command already running, so a
    ``load_model`` or ``load_environment`` in progress delays it; that is
    why loads are refused while a control drives the arm. The arm's power
    switch is the last resort.
    """
    session.close()


# --- REST: projects, environments, models -----------------------------------


def _get_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=REST_TIMEOUT_S) as response:
        return json.load(response)


Fetch = Callable[[str], Any]


def list_projects(host: str = DEFAULT_HOST, fetch: Fetch = _get_json) -> list:
    """``GET /api/projects``: ``[{id, name, datasets, ...}]``."""
    return fetch(f"http://{host}/api/projects")


def list_environments(
    project_id: str, host: str = DEFAULT_HOST, fetch: Fetch = _get_json
) -> list:
    """``GET /api/projects/<id>/environments``: saved environments,
    ``[{id, name, robots: [{robot_id, tele_operator}], cameras:
    [{camera_id}]}]``."""
    return fetch(f"http://{host}/api/projects/{project_id}/environments")


def list_models(
    project_id: str, host: str = DEFAULT_HOST, fetch: Fetch = _get_json
) -> list:
    """``GET /api/projects/<id>/models``: ``[{id, name, policy,
    available_backends, version, ...}]``."""
    return fetch(f"http://{host}/api/projects/{project_id}/models")


def find_named(items: list[dict[str, Any]], name: str) -> dict[str, Any]:
    """The item with this ``name``, or the one whose ``id`` it is.

    Raises:
        LookupError: None, or several, match.
    """
    found = [i for i in items if name in (i.get("name"), str(i.get("id")))]
    if len(found) != 1:
        names = ", ".join(str(i.get("name")) for i in items)
        raise LookupError(f"{len(found)} match {name!r}; there are: {names}")
    return found[0]
