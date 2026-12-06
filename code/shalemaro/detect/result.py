"""The one result the detector hands to the policy layer.

No policy reads raw detector output (AGENTS.md): every detector turns its
output into a ``DefectResult``.
"""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

GOOD = "good"
BAD = "bad"

# ``defect_type`` of a frame the detector could not judge. Such a result is
# labelled bad, so a single-frame caller never passes an unseen brick; the
# multi-frame Inspector skips it and decides on the judged frames.
NO_BRICK = "no_brick"
BAD_EXPOSURE = "bad_exposure"
MOVING = "moving"
CUT_OFF = "cut_off"
TOO_SMALL = "too_small"
BLURRY = "blurry"
SKIPPED = frozenset(
    {NO_BRICK, BAD_EXPOSURE, MOVING, CUT_OFF, TOO_SMALL, BLURRY}
)


@dataclass
class DefectResult:
    label: str
    """``good`` or ``bad``, from comparing ``score`` with ``threshold``."""
    score: float
    threshold: float
    brick: str | None = None
    camera: str = "inspect"
    defect_type: str | None = None
    """Kind of defect for a bad block, ``unknown`` if none matched."""
    mask: np.ndarray | None = field(default=None, repr=False)
    """Anomaly map or binary mask, same size as the crop."""
    box: tuple[int, int, int, int] | None = None
    """x, y, width, height of the defect region in the crop."""
    model: str = ""
    device: str = ""
    precision: str = ""
    latency_ms: float | None = None
    views: dict[str, tuple[float, float]] = field(default_factory=dict)
    """Score and threshold per camera, when several cameras inspected."""

    def __post_init__(self) -> None:
        if self.label not in (GOOD, BAD):
            raise ValueError(f"label must be {GOOD!r} or {BAD!r}")

    def views_text(self) -> str:
        """``inspect 1.20/3.00, gripper 0.80/3.00``; empty for one camera."""
        return ", ".join(
            f"{camera} {score:.2f}/{threshold:.2f}"
            for camera, (score, threshold) in self.views.items()
        )

    def margin(self) -> float:
        """Distance of the score from the threshold."""
        return abs(self.score - self.threshold)


class Detector(Protocol):
    """What the inspector needs from any anomaly model: ``OpenVinoDetector``,
    ``FusionDetector`` and ``models.RegistryDetector`` all fit."""

    device: str

    def infer(self, crop_bgr: np.ndarray, brick: str | None) -> DefectResult:
        """One crop of the held block to a structured result."""

    def set_device(self, device: str) -> bool:
        """Move to CPU, GPU or NPU; False if this model cannot run there."""
