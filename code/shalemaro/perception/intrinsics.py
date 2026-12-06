"""Pinhole intrinsics of the cell's cameras.

Studio's frame transport (``physicalai.capture.transport._header``,
protocol 2 on the erh2026 branch) carries size, sequence, timestamp, fps
and the depth offset, but no intrinsics. So they come, in order, from:

1. a frame header that has ``fx fy cx cy`` attributes (a later protocol),
2. ``[cameras.<name>.intrinsics]`` in ``station.toml``,
3. ``D415_640X480``, a nominal RealSense D415 colour stream at 640x480.

Read the real values once on the station with
``rs-enumerate-devices -c`` (camera not in use) and put them in config.
Depth recorded by Studio is aligned to colour, so the colour intrinsics
deproject the depth too.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from shalemaro.config import CellConfig

MM_PER_M = 1000.0
HEADER_FIELDS = ("fx", "fy", "cx", "cy")


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    dist: tuple[float, ...] = field(default_factory=tuple)
    """OpenCV distortion coefficients; empty means none."""
    source: str = "default"
    """Where the values came from: header, config or default."""

    def matrix(self) -> NDArray[np.float64]:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0, 0, 1.0]]
        )

    def dist_coeffs(self) -> NDArray[np.float64]:
        return np.asarray(self.dist, dtype=float)

    def deproject(self, u: float, v: float, z_m: float) -> NDArray[np.float64]:
        """Camera-frame point (metres) of pixel (u, v) at depth ``z_m``."""
        return np.array(
            [(u - self.cx) * z_m / self.fx, (v - self.cy) * z_m / self.fy, z_m]
        )

    def ray(self, u: float, v: float) -> NDArray[np.float64]:
        """Camera-frame direction through pixel (u, v), with z = 1."""
        return self.deproject(u, v, 1.0)

    def project(self, point: NDArray[np.float64]) -> tuple[float, float]:
        x, y, z = point
        return self.fx * x / z + self.cx, self.fy * y / z + self.cy


D415_WIDTH = 640
D415_HEIGHT = 480
D415_FOCAL_PX = 613.0
"""Nominal D415 colour focal length at 640x480 (about 69 x 42 deg FOV
scaled to 4:3). Replace it with the camera's own values."""

D415_640X480 = Intrinsics(
    fx=D415_FOCAL_PX,
    fy=D415_FOCAL_PX,
    cx=D415_WIDTH / 2,
    cy=D415_HEIGHT / 2,
    width=D415_WIDTH,
    height=D415_HEIGHT,
)


def from_header(header: Any) -> Intrinsics | None:
    """Intrinsics from a frame header, None when it has none (Studio
    protocol 2 has none)."""
    if header is None or not all(hasattr(header, f) for f in HEADER_FIELDS):
        return None
    return Intrinsics(
        fx=float(header.fx),
        fy=float(header.fy),
        cx=float(header.cx),
        cy=float(header.cy),
        width=int(header.width),
        height=int(header.height),
        source="header",
    )


def from_config(config: CellConfig, camera: str) -> Intrinsics | None:
    data = config.raw.get("cameras", {}).get(camera, {}).get("intrinsics")
    if not data:
        return None
    return Intrinsics(
        fx=float(data["fx"]),
        fy=float(data["fy"]),
        cx=float(data["cx"]),
        cy=float(data["cy"]),
        width=int(data.get("width", D415_WIDTH)),
        height=int(data.get("height", D415_HEIGHT)),
        dist=tuple(float(d) for d in data.get("dist", ())),
        source="config",
    )


def load_intrinsics(
    config: CellConfig, camera: str = "overhead", header: Any = None
) -> Intrinsics:
    """Header first, then config, then the nominal D415."""
    return from_header(header) or from_config(config, camera) or D415_640X480
