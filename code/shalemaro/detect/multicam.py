"""Inspect the held brick on several cameras; the worst view decides.

``MultiInspector`` has the ``Inspector`` signatures, so the cell uses it
as is. Every camera has its own ``Inspector`` (frame source, ROI and
detector). ``inspect`` runs them all and returns the result of the camera
furthest above its threshold: one bad view makes the brick bad, the same
``max`` rule as the fusion inspector. Each camera's score and threshold
are kept in ``DefectResult.views``. A camera without a frame, or an
extra camera without a model for the brick, is skipped.

A view the detector could not judge (``defect_type`` in ``SKIPPED``)
only decides when no camera judged the brick.

``identify`` uses the first camera (the inspect camera). Its detector
is the HMI's active anomaly model; each extra camera keeps the
candidate named for it in ``station.toml``.

``[inspect.extra_cameras]`` in ``station.toml`` maps more cameras to
their stream of ``fusion.yaml``::

    [inspect.extra_cameras]
    gripper = "wrist"
    overhead = "top"
"""

from typing import Any

import numpy as np

from shalemaro.detect.cell_parts import NoFrameError
from shalemaro.detect.result import SKIPPED, DefectResult

EXTRA_CAMERAS = "extra_cameras"


def severity(result: DefectResult) -> float:
    """How far above its threshold a score lies, relative to it."""
    scale = abs(result.threshold) or 1.0
    return (result.score - result.threshold) / scale


class MultiInspector:
    def __init__(self, inspectors: dict[str, Any]) -> None:
        if not inspectors:
            raise ValueError("no camera to inspect with")
        self.inspectors = dict(inspectors)
        self.primary = next(iter(self.inspectors.values()))
        self.last_result: DefectResult | None = None

    @property
    def settings(self) -> Any:
        return self.primary.settings

    @property
    def last_crop(self) -> np.ndarray | None:
        return self.primary.last_crop

    @property
    def last_confidence(self) -> float:
        return self.primary.last_confidence

    def identify(self) -> str | None:
        return self.primary.identify()

    def inspect(self, brick: str | None) -> DefectResult:
        results: dict[str, DefectResult] = {}
        for camera, inspector in self.inspectors.items():
            try:
                result = inspector.inspect(brick)
            except NoFrameError:
                continue
            except LookupError:
                # No model for this brick on this camera (ModelNotFoundError
                # is a LookupError): judge with the other cameras. The
                # inspect camera's own error still stops the inspection.
                if inspector is self.primary:
                    raise
                continue
            result.camera = camera
            results[camera] = result
        if not results:
            raise NoFrameError("no frame from any inspect camera")
        # A view the detector could not judge (no brick, blur, ...) has
        # score == threshold: it must not outrank a judged good view. With
        # no judged view, the unjudged result stands (labelled bad).
        judged = [r for r in results.values() if r.defect_type not in SKIPPED]
        worst = max(judged or list(results.values()), key=severity)
        worst.views = {
            camera: (r.score, r.threshold) for camera, r in results.items()
        }
        self.last_result = worst
        return worst

    def set_device(self, device: str) -> bool:
        """Move the first camera's detector, the one the HMI swaps. The
        extra cameras keep the device of their model candidate."""
        return self.primary.set_device(device)
