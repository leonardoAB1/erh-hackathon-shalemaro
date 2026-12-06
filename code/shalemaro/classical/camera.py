"""Aligned colour + depth frames from the overhead RealSense.

``studio`` reads Studio's shared camera feed, so Studio keeps the camera
open and nothing is interrupted. ``direct`` opens the camera with
pyrealsense2 and needs Studio to have it closed.
"""

import time

import numpy as np

OVERHEAD_SERIAL = "243622060230"
WIDTH, HEIGHT, FPS = 640, 480, 30
CONNECT_TIMEOUT_S = 5.0
READ_TIMEOUT_S = 2.0
WARMUP_FRAMES = 15
MAX_READS = 60


class Overhead:
    """Context manager yielding ``(rgb, depth_mm)`` with ``grab()``."""

    def __init__(self, source: str = "studio", serial: str = OVERHEAD_SERIAL):
        self.source, self.serial = source, serial
        self._cam = None
        self._pipe = None
        self._align = None

    def __enter__(self) -> "Overhead":
        if self.source == "studio":
            from shalemaro.perception.depth_recorder import make_subscriber

            self._cam = make_subscriber(self.serial)
            self._cam.connect(timeout=CONNECT_TIMEOUT_S)
        else:
            import pyrealsense2 as rs

            cfg = rs.config()
            cfg.enable_device(self.serial)
            cfg.enable_stream(
                rs.stream.color, WIDTH, HEIGHT, rs.format.rgb8, FPS
            )
            cfg.enable_stream(
                rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS
            )
            self._pipe = rs.pipeline()
            self._pipe.start(cfg)
            self._align = rs.align(rs.stream.color)
            for _ in range(WARMUP_FRAMES):
                self._pipe.wait_for_frames()
        return self

    def grab(self) -> tuple[np.ndarray, np.ndarray]:
        """Newest frame as ``(rgb uint8 HxWx3, depth uint16 HxW in mm)``.

        Raises:
            TimeoutError: If no frame with depth arrives.
        """
        if self._cam is not None:
            start = time.monotonic()
            for _ in range(MAX_READS):
                frame = self._cam.read(timeout=READ_TIMEOUT_S)
                depth = self._cam.latest_depth
                if depth is not None and self._cam.latest_header is not None:
                    return np.asarray(frame.data), np.asarray(depth)
                if time.monotonic() - start > CONNECT_TIMEOUT_S:
                    break
            msg = "no depth from Studio; is the camera output set to both?"
            raise TimeoutError(msg)
        frames = self._align.process(self._pipe.wait_for_frames())
        rgb = np.asanyarray(frames.get_color_frame().get_data()).copy()
        depth = np.asanyarray(frames.get_depth_frame().get_data()).copy()
        return rgb, depth

    def __exit__(self, *exc: object) -> None:
        if self._cam is not None:
            self._cam.disconnect()
        if self._pipe is not None:
            self._pipe.stop()
