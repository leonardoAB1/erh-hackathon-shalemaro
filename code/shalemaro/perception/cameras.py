"""The cell's cameras as a source of the latest BGR frame.

``StudioCamera`` is an extra reader of Physical AI Studio's shared-memory
camera service, so the HMI, tags, depth and the detector share the frames
Studio already captures, without fighting it for the device. ``FakeCamera``
draws a moving picture for tests and the laptop demo mode. ``VideoCamera``
loops a recorded clip, so the demo mode shows the real cell.

Overlays draw on a stream before it is sent: perception registers one per
camera (tags, block outlines, the anomaly heatmap) with ``add_overlay``.
"""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

OVERHEAD = "overhead"
INSPECT = "inspect"
GRIPPER = "gripper"
CAMERA_NAMES = (OVERHEAD, INSPECT, GRIPPER)

OVERHEAD_SERIAL = "243622060230"
INSPECT_SERIAL = "243622060154"
GRIPPER_INDEX = "10"
"""Studio names a USB camera's service by its ``index`` in the camera's
fingerprint (``project_cameras`` table). It can change when the camera is
plugged into another port."""
REALSENSE_SERVICE = "physicalai/camera/RealSenseCamera/{serial}/frame"
UVC_SERVICE = "physicalai/camera/UVCCamera/{index}/frame"
REALSENSE_PREFIX = REALSENSE_SERVICE.split("{", 1)[0]

STUDIO_SERVICES: dict[str, str] = {
    OVERHEAD: REALSENSE_SERVICE.format(serial=OVERHEAD_SERIAL),
    INSPECT: REALSENSE_SERVICE.format(serial=INSPECT_SERIAL),
    GRIPPER: UVC_SERVICE.format(index=GRIPPER_INDEX),
}

FAKE_SIZES: dict[str, tuple[int, int]] = {
    OVERHEAD: (640, 480),
    INSPECT: (640, 480),
    GRIPPER: (800, 600),
}
"""Width and height, as Studio records them."""
FAKE_FPS = 15.0
FAKE_SPEED_PX_S = 120.0
FAKE_BOX_PX = 60
FAKE_GRID_PX = 40
FAKE_BACKGROUND = 48
FAKE_GRID_SHADE = 72
FAKE_BOX_BGR = (40, 90, 220)
STUDIO_FPS = 30.0
RETRY_S = 2.0
READ_TIMEOUT_S = 2.0
FPS_SMOOTHING = 0.1

Frame = np.ndarray
Overlay = Callable[[Frame], Frame]


class CameraSource(Protocol):
    name: str

    @property
    def fps(self) -> float:
        """Frames per second the source delivers now; 0 when stalled."""

    def latest(self) -> Frame | None:
        """The newest BGR frame, None when the camera has none yet."""


_overlays: dict[str, list[Overlay]] = {}
_overlay_lock = threading.Lock()


def add_overlay(camera: str, overlay: Overlay) -> None:
    """Draw ``overlay`` on every streamed frame of ``camera``.

    The overlay gets a writable copy and returns the frame to send.
    """
    with _overlay_lock:
        _overlays.setdefault(camera, []).append(overlay)


def remove_overlay(camera: str, overlay: Overlay) -> None:
    with _overlay_lock:
        if overlay in _overlays.get(camera, []):
            _overlays[camera].remove(overlay)


def clear_overlays() -> None:
    with _overlay_lock:
        _overlays.clear()


def apply_overlays(camera: str, frame: Frame) -> Frame:
    with _overlay_lock:
        overlays = list(_overlays.get(camera, []))
    for overlay in overlays:
        frame = overlay(frame)
    return frame


@dataclass
class FakeCamera:
    """A grid with a box that bounces around, so a stream visibly moves.

    The name and the clock are drawn by the server's overlay step when
    OpenCV is there; the picture itself needs only numpy.
    """

    name: str
    width: int = 0
    height: int = 0
    fps: float = FAKE_FPS
    clock: Callable[[], float] = time.monotonic
    _grid: Frame | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        default_w, default_h = FAKE_SIZES.get(self.name, FAKE_SIZES[OVERHEAD])
        self.width = self.width or default_w
        self.height = self.height or default_h
        grid = np.full((self.height, self.width, 3), FAKE_BACKGROUND, np.uint8)
        grid[::FAKE_GRID_PX, :] = FAKE_GRID_SHADE
        grid[:, ::FAKE_GRID_PX] = FAKE_GRID_SHADE
        self._grid = grid

    def latest(self) -> Frame:
        assert self._grid is not None
        frame = self._grid.copy()
        t = self.clock()
        travel = t * FAKE_SPEED_PX_S
        x = _bounce(travel, self.width - FAKE_BOX_PX)
        y = _bounce(travel * 0.7, self.height - FAKE_BOX_PX)
        frame[y : y + FAKE_BOX_PX, x : x + FAKE_BOX_PX] = FAKE_BOX_BGR
        return frame


def _bounce(travel: float, span: int) -> int:
    if span <= 0:
        return 0
    phase = int(travel) % (2 * span)
    return phase if phase < span else 2 * span - phase


@dataclass
class StudioCamera:
    """Reads one camera from Studio's shared-memory transport.

    A background thread attaches as an extra subscriber, keeps the newest
    frame and re-attaches whenever Studio closes and reopens the camera.
    Needs Studio's Python (``physicalai``, ``iceoryx2``). While attached it
    keeps Studio's publisher for this camera open.
    """

    name: str
    service: str
    _latest: Frame | None = field(default=None, repr=False)
    _fps: float = 0.0
    _last_frame_t: float = 0.0
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None
    error: str = ""

    @property
    def fps(self) -> float:
        if time.monotonic() - self._last_frame_t > READ_TIMEOUT_S:
            return 0.0
        return self._fps

    def latest(self) -> Frame | None:
        return self._latest

    def start(self) -> "StudioCamera":
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name=f"camera-{self.name}", daemon=True
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        from physicalai.capture import ColorMode, SharedCamera

        while not self._stop.is_set():
            camera = SharedCamera(
                service_name=self.service, color_mode=ColorMode.BGR
            )
            try:
                camera.connect(timeout=RETRY_S)
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as error:  # noqa: BLE001
                # Studio has the camera closed. The transport can raise
                # panic errors that are not an Exception.
                self.error = f"waiting for Studio ({type(error).__name__})"
                time.sleep(RETRY_S)
                continue
            self.error = ""
            try:
                while not self._stop.is_set():
                    frame = camera.read(timeout=READ_TIMEOUT_S)
                    self._store(np.asarray(frame.data))
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as error:  # noqa: BLE001
                self.error = f"lost ({type(error).__name__})"
            finally:
                try:
                    camera.disconnect()
                except BaseException:  # noqa: BLE001, S110
                    pass

    def _store(self, frame: Frame) -> None:
        now = time.monotonic()
        if self._last_frame_t:
            period = now - self._last_frame_t
            if period > 0:
                rate = 1.0 / period
                self._fps += FPS_SMOOTHING * (rate - self._fps)
        self._last_frame_t = now
        self._latest = frame


@dataclass
class VideoCamera:
    """Loops a recorded clip on the wall clock.

    Every camera picks its frame from the same clock, so clips cut from
    one recording stay in step with each other.
    """

    name: str
    path: Path
    clock: Callable[[], float] = time.monotonic
    _capture: object = field(default=None, repr=False)
    _index: int = field(default=-1, repr=False)
    _frame: Frame | None = field(default=None, repr=False)
    _rate: float = field(default=0.0, repr=False)
    _count: int = field(default=0, repr=False)
    _start: float = field(default=0.0, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        import cv2

        capture = cv2.VideoCapture(str(self.path))
        if not capture.isOpened():
            raise ValueError(f"cannot open video {self.path}")
        self._capture = capture
        self._rate = capture.get(cv2.CAP_PROP_FPS) or FAKE_FPS
        self._count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self._start = self.clock()

    @property
    def fps(self) -> float:
        return self._rate

    def latest(self) -> Frame | None:
        import cv2

        elapsed = self.clock() - self._start
        target = int(elapsed * self._rate)
        if self._count > 0:
            target %= self._count
        with self._lock:
            capture = self._capture
            if target < self._index:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._index = -1
            while self._index < target:
                ok, frame = capture.read()
                if not ok:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self._index = -1
                    self._start = self.clock()
                    break
                self._index += 1
                self._frame = frame
            return self._frame


VIDEO_SUFFIX = ".mp4"


def fake_cameras(videos: Path | None = None) -> dict[str, CameraSource]:
    """Synthetic cameras, or ``<videos>/<camera>.mp4`` looped where that
    file exists."""
    cameras: dict[str, CameraSource] = {}
    for name in CAMERA_NAMES:
        clip = videos / f"{name}{VIDEO_SUFFIX}" if videos else None
        if clip is not None and clip.is_file():
            cameras[name] = VideoCamera(name, clip)
        else:
            cameras[name] = FakeCamera(name)
    return cameras


SERIAL_KEY = "serial"


def camera_serial(section: dict | None, name: str, default: str) -> str:
    """A RealSense serial from ``[cameras.<name>] serial`` in station.toml,
    else ``default``."""
    table = (section or {}).get(name)
    if isinstance(table, dict) and SERIAL_KEY in table:
        return str(table[SERIAL_KEY])
    return default


def studio_services(section: dict | None) -> dict[str, str]:
    """Camera name to Studio service, from the ``[cameras]`` table.

    A string value names the service (``gripper = "..."``). A table
    (``[cameras.overhead]``) holds that camera's ``serial`` and
    intrinsics; a serial on a RealSense camera names its service.
    """
    services = dict(STUDIO_SERVICES)
    for name, value in (section or {}).items():
        if isinstance(value, str):
            services[name] = value
        elif (
            isinstance(value, dict)
            and SERIAL_KEY in value
            and services.get(name, "").startswith(REALSENSE_PREFIX)
        ):
            services[name] = REALSENSE_SERVICE.format(serial=value[SERIAL_KEY])
    return services


def studio_cameras(
    services: dict[str, str] | None = None,
) -> dict[str, CameraSource]:
    """Starts a reader per camera. ``services`` overrides the defaults;
    from station.toml, pass ``studio_services(raw["cameras"])``."""
    chosen = {**STUDIO_SERVICES, **(services or {})}
    return {
        name: StudioCamera(name, service).start()
        for name, service in chosen.items()
    }
