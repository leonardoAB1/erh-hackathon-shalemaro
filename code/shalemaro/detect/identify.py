"""Which brick is held: colour family from HSV, then long or short.

Two steps, both on the brick's mask in the crop:

1. **Colour family** from the circular mean hue of the mask, in bands that
   hold for both cameras. Red and pink share hues; pink is far less
   saturated.
2. **Long or short** inside the two families that have both (red:
   ``red_long``/``red_short``; blue: ``baby_blue_long``/``blue_short``),
   from the mask's aspect ratio together with the hue and saturation,
   which differ slightly between the two bricks of a pair. Each camera
   sees the brick from its own side (the gripper camera looks at a long
   brick end on), so the pair profiles are calibrated per camera on the
   ``train/good`` crops of ``lego-t1-dataset`` (``calibrate``).

``identify_brick`` returns ``(None, 0.0)`` when no saturated brick is in
view or its colour fits no family. numpy and cv2 only; cv2 is imported
inside the functions so CI can import this module without it.
"""

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shalemaro.detect.layout import (
    BRICKS,
    brick_from_folder,
    camera_folder,
)

FG_SAT_MIN = 60
"""Brick pixels are saturated; the grey background and the gripper are
not."""
FG_VAL_MIN = 30
"""Very dark pixels have a meaningless hue."""
OPEN_KERNEL_PX = 5
"""Opening that removes speckle before the largest blob is taken."""
MIN_AREA_FRACTION = 0.02
"""A blob smaller than this share of the crop is not a brick."""

HUE_FULL_CIRCLE = 180.0
"""OpenCV stores hue as 0..179 (degrees / 2)."""
RED_HUE_LOW = 155.0
RED_HUE_HIGH = 8.0
"""Red wraps around zero: hue >= RED_HUE_LOW or hue < RED_HUE_HIGH."""
YELLOW_HUE_HIGH = 28.0
LIME_HUE_HIGH = 60.0
TEAL_HUE_HIGH = 92.0
BLUE_HUE_HIGH = 130.0
PINK_SAT_MAX = 146.0
"""In the red hues, a median saturation below this is the pink brick."""
BRICK_SAT_MIN = 80.0
"""A median saturation below this is skin, wood or cardboard."""
YELLOW_VAL_MIN = 115.0
"""Yellow plastic is bright; skin and wood are dim orange in the same
hues."""
HUE_BAND_MARGIN = 6.0
"""Hue distance to the band edge at which colour confidence is full."""
IDENTIFY_MIN_CONFIDENCE = 0.5
"""Below this the Inspector treats the brick as unknown."""

PAIR_FEATURES = ("aspect", "hue", "saturation")
STD_FLOOR = (0.05, 0.3, 3.0)
"""Smallest spread per pair feature, so a tight training set does not make
one feature dominate."""

RED = "red"
PINK = "pink"
YELLOW = "yellow"
LIME = "lime"
TEAL = "teal"
BLUE = "blue"

FAMILY_BRICKS: dict[str, tuple[str, ...]] = {
    RED: ("red_long", "red_short"),
    PINK: ("pink_long",),
    YELLOW: ("yellow_short",),
    LIME: ("green_long",),
    TEAL: ("green_short",),
    BLUE: ("baby_blue_long", "blue_short"),
}

PairProfile = dict[str, tuple[tuple[float, ...], tuple[float, ...]]]
"""Brick -> (mean, std) of PAIR_FEATURES."""

# Calibrated with ``python -m shalemaro.detect.identify calibrate`` on the
# train/good crops of lego-t1-dataset (45 per brick and camera; pink_long
# on the inspect camera has 20).
PAIR_PROFILES: dict[str, PairProfile] = {
    "inspect": {
        "red_long": (
            (1.595, 1.404, 252.622),
            (0.139, 0.216, 1.61),
        ),
        "red_short": (
            (1.195, 0.541, 245.333),
            (0.15, 0.394, 8.764),
        ),
        "baby_blue_long": (
            (1.775, 98.979, 249.756),
            (0.069, 0.353, 2.396),
        ),
        "blue_short": (
            (1.825, 101.723, 252.889),
            (0.654, 0.966, 5.462),
        ),
    },
    "gripper": {
        "red_long": (
            (1.057, -7.242, 188.267),
            (0.025, 0.526, 5.264),
        ),
        "red_short": (
            (1.065, -8.195, 161.911),
            (0.024, 0.664, 4.304),
        ),
        "baby_blue_long": (
            (1.107, 103.305, 211.244),
            (0.038, 0.648, 2.396),
        ),
        "blue_short": (
            (1.72, 106.276, 180.756),
            (0.269, 2.994, 19.248),
        ),
    },
}


@dataclass
class BrickFeatures:
    aspect: float
    """Long over short side of the mask's minimum-area rectangle."""
    hue: float
    """Circular mean hue of the mask, OpenCV units (0..180)."""
    saturation: float
    value: float
    area_fraction: float
    mask: np.ndarray

    def pair_vector(self) -> np.ndarray:
        hue = self.hue
        if hue >= RED_HUE_LOW:
            hue -= HUE_FULL_CIRCLE  # red wraps: keep it continuous at 0
        return np.array([self.aspect, hue, self.saturation])


def brick_mask(crop_bgr: np.ndarray) -> np.ndarray | None:
    """The largest saturated blob, as a bool mask, or None."""
    import cv2

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    fg = ((hsv[..., 1] >= FG_SAT_MIN) & (hsv[..., 2] >= FG_VAL_MIN)).astype(
        np.uint8
    )
    kernel = np.ones((OPEN_KERNEL_PX, OPEN_KERNEL_PX), np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if count <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = labels == largest
    if mask.mean() < MIN_AREA_FRACTION:
        return None
    return mask


def circular_mean_hue(hues: np.ndarray) -> float:
    angles = hues.astype(np.float64) * (2 * math.pi / HUE_FULL_CIRCLE)
    mean = math.atan2(np.sin(angles).mean(), np.cos(angles).mean())
    return (mean * HUE_FULL_CIRCLE / (2 * math.pi)) % HUE_FULL_CIRCLE


def brick_features(crop_bgr: np.ndarray) -> BrickFeatures | None:
    import cv2

    mask = brick_mask(crop_bgr)
    if mask is None:
        return None
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contour = max(contours, key=cv2.contourArea)
    _, (width, height), _ = cv2.minAreaRect(contour)
    short = max(1.0, min(width, height))
    return BrickFeatures(
        aspect=max(width, height) / short,
        hue=circular_mean_hue(hsv[..., 0][mask]),
        saturation=float(np.median(hsv[..., 1][mask])),
        value=float(np.median(hsv[..., 2][mask])),
        area_fraction=float(mask.mean()),
        mask=mask,
    )


def hue_bands() -> list[tuple[str, float, float]]:
    """(family, low, high) for the families without a wrap."""
    return [
        (YELLOW, RED_HUE_HIGH, YELLOW_HUE_HIGH),
        (LIME, YELLOW_HUE_HIGH, LIME_HUE_HIGH),
        (TEAL, LIME_HUE_HIGH, TEAL_HUE_HIGH),
        (BLUE, TEAL_HUE_HIGH, BLUE_HUE_HIGH),
    ]


def colour_family(
    hue: float, saturation: float, value: float
) -> tuple[str | None, float]:
    """Family and a confidence from the distance to the band edges."""
    if saturation < BRICK_SAT_MIN:
        return None, 0.0
    if hue >= RED_HUE_LOW or hue < RED_HUE_HIGH:
        unwrapped = hue - HUE_FULL_CIRCLE if hue >= RED_HUE_LOW else hue
        edge = min(
            unwrapped - (RED_HUE_LOW - HUE_FULL_CIRCLE),
            RED_HUE_HIGH - unwrapped,
        )
        family = PINK if saturation < PINK_SAT_MAX else RED
        return family, min(1.0, edge / HUE_BAND_MARGIN)
    for family, low, high in hue_bands():
        if low <= hue < high:
            if family == YELLOW and value < YELLOW_VAL_MIN:
                return None, 0.0
            edge = min(hue - low, high - hue)
            return family, min(1.0, edge / HUE_BAND_MARGIN)
    return None, 0.0


def pair_posteriors(
    vector: np.ndarray, profiles: PairProfile, bricks: Iterable[str]
) -> dict[str, float]:
    """Posterior per brick of a pair under a diagonal Gaussian each."""
    log_likelihoods = {}
    for brick in bricks:
        mean, std = profiles[brick]
        std_arr = np.maximum(np.asarray(std), STD_FLOOR)
        z = (vector - np.asarray(mean)) / std_arr
        log_likelihoods[brick] = float(
            -0.5 * (z**2).sum() - np.log(std_arr).sum()
        )
    peak = max(log_likelihoods.values())
    weights = {b: math.exp(v - peak) for b, v in log_likelihoods.items()}
    total = sum(weights.values())
    return {b: w / total for b, w in weights.items()}


def identify_candidates(
    crop_bgr: np.ndarray,
    camera: str = "inspect",
    profiles: Mapping[str, PairProfile] | None = None,
) -> list[tuple[str, float]]:
    """Every brick the crop may be, most likely first, with confidence.

    One entry for a single-brick family, two for a pair. Empty when no
    brick is seen.
    """
    features = brick_features(crop_bgr)
    if features is None:
        return []
    family, colour_conf = colour_family(
        features.hue, features.saturation, features.value
    )
    if family is None:
        return []
    bricks = FAMILY_BRICKS[family]
    if len(bricks) == 1:
        return [(bricks[0], colour_conf)]
    profile = (profiles or PAIR_PROFILES).get(camera, {})
    if not all(b in profile for b in bricks):
        return [(b, colour_conf / len(bricks)) for b in bricks]
    posteriors = pair_posteriors(features.pair_vector(), profile, bricks)
    ranked = sorted(posteriors.items(), key=lambda item: -item[1])
    return [(b, colour_conf * p) for b, p in ranked]


def identify_brick(
    crop_bgr: np.ndarray,
    camera: str = "inspect",
    profiles: Mapping[str, PairProfile] | None = None,
) -> tuple[str | None, float]:
    """The brick in the crop and a confidence in 0..1, or (None, 0.0)."""
    candidates = identify_candidates(crop_bgr, camera, profiles)
    if not candidates:
        return None, 0.0
    return candidates[0]


def isolate_brick(
    crop_bgr: np.ndarray,
    size: int,
    background: int,
    margin: float,
) -> np.ndarray | None:
    """The brick on a flat grey background, square and resized, as in the
    ``lego-t1-dataset`` crops the Anomalib models were trained on."""
    import cv2

    mask = brick_mask(crop_bgr)
    if mask is None:
        return None
    # Keep everything inside the brick's convex hull: a defect such as a
    # white mark is unsaturated and would otherwise be greyed out.
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    hull = cv2.convexHull(np.concatenate(contours))
    filled = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(filled, hull, 1)
    mask = filled.astype(bool)
    out = np.full_like(crop_bgr, background)
    out[mask] = crop_bgr[mask]
    ys, xs = np.nonzero(mask)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + margin)
    half = int(math.ceil(side / 2))
    pad = cv2.copyMakeBorder(
        out,
        half,
        half,
        half,
        half,
        cv2.BORDER_CONSTANT,
        value=(background,) * 3,
    )
    x0, y0 = int(round(cx)), int(round(cy))
    square = pad[y0 : y0 + 2 * half, x0 : x0 + 2 * half]
    return cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)


# --- calibration and evaluation on the dataset crops -----------------------

SPLITS = ("train/good", "test/good", "test/defect_fake")
IMAGE_GLOB = "*.png"


def load_split(
    dataset_dir: Path, camera: str, split: str
) -> dict[str, list[np.ndarray]]:
    import cv2

    root = Path(dataset_dir) / camera_folder(camera)
    images: dict[str, list[np.ndarray]] = {}
    for brick_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted((brick_dir / split).glob(IMAGE_GLOB))
        images[brick_from_folder(brick_dir.name)] = [
            cv2.imread(str(f)) for f in files
        ]
    return images


def calibrate(dataset_dir: Path, cameras: Iterable[str]) -> dict:
    """Pair profiles per camera from the train/good crops."""
    profiles: dict[str, PairProfile] = {}
    for camera in cameras:
        images = load_split(dataset_dir, camera, SPLITS[0])
        profile: PairProfile = {}
        for bricks in FAMILY_BRICKS.values():
            if len(bricks) < 2:
                continue
            for brick in bricks:
                vectors = [
                    f.pair_vector()
                    for f in map(brick_features, images.get(brick, []))
                    if f is not None
                ]
                if not vectors:
                    continue
                stack = np.stack(vectors)
                profile[brick] = (
                    tuple(round(float(v), 3) for v in stack.mean(0)),
                    tuple(round(float(v), 3) for v in stack.std(0)),
                )
        profiles[camera] = profile
    return profiles


def evaluate(
    dataset_dir: Path,
    camera: str,
    splits: Iterable[str] = SPLITS,
    profiles: Mapping[str, PairProfile] | None = None,
) -> dict[str, dict[str, int]]:
    """Correct, unknown and total per split."""
    report: dict[str, dict[str, int]] = {}
    for split in splits:
        counts = {"correct": 0, "unknown": 0, "wrong": 0, "total": 0}
        confusions: dict[str, int] = {}
        for brick, crops in load_split(dataset_dir, camera, split).items():
            for crop in crops:
                found, _ = identify_brick(crop, camera, profiles)
                counts["total"] += 1
                if found is None:
                    counts["unknown"] += 1
                elif found == brick:
                    counts["correct"] += 1
                else:
                    counts["wrong"] += 1
                    key = f"{brick}->{found}"
                    confusions[key] = confusions.get(key, 0) + 1
        report[split] = {**counts, **confusions}
    return report


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["calibrate", "evaluate"])
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="lego-t1-dataset folder with inspect_camera/ and gripper/",
    )
    parser.add_argument("--cameras", nargs="+", default=["inspect", "gripper"])
    parser.add_argument(
        "--profiles",
        type=Path,
        help="JSON of pair profiles to evaluate instead of the built-in",
    )
    args = parser.parse_args(argv)
    if args.action == "calibrate":
        print(json.dumps(calibrate(args.dataset, args.cameras), indent=1))
        return
    profiles = None
    if args.profiles:
        profiles = json.loads(args.profiles.read_text())
    for camera in args.cameras:
        for split, counts in evaluate(
            args.dataset, camera, profiles=profiles
        ).items():
            print(camera, split, counts)


if __name__ == "__main__":
    main()


__all__ = [
    "BRICKS",
    "identify_brick",
    "identify_candidates",
    "isolate_brick",
]
