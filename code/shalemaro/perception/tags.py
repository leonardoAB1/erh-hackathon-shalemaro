"""AprilTag detection and pose in the camera frame.

Uses OpenCV's ``aruco`` module (conda-forge ``opencv``). The tag frame
follows OpenCV: origin at the tag centre, x to the right and y up as the
tag is printed, z out of the paper towards the camera. A tag lying on the
table therefore has z up.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from shalemaro.perception.frames import Transform, make_transform
from shalemaro.perception.intrinsics import MM_PER_M, Intrinsics

DEFAULT_FAMILY = "tag36h11"
FAMILY_DICTS = {
    "tag16h5": "DICT_APRILTAG_16h5",
    "tag25h9": "DICT_APRILTAG_25h9",
    "tag36h10": "DICT_APRILTAG_36h10",
    "tag36h11": "DICT_APRILTAG_36h11",
}
DEPTH_WINDOW_PX = 2
"""Half size of the window whose median depth checks the tag centre."""
MIN_DEPTH_SAMPLES = 3
CORNERS = 4


@dataclass(frozen=True)
class TagDetection:
    id: int
    corners_px: NDArray[np.float64]
    """(4, 2) in OpenCV order: top left, top right, bottom right, bottom
    left of the printed tag."""
    T_cam_tag: Transform
    reprojection_px: float
    """RMS reprojection error of the corners: lower is better."""
    pnp_z_m: float
    """Camera z of the centre from the tag's printed size alone."""
    depth_z_m: float | None = None
    """Camera z of the centre from the depth image, if valid there."""

    @property
    def center_px(self) -> tuple[float, float]:
        u, v = self.corners_px.mean(axis=0)
        return float(u), float(v)

    @property
    def depth_error_m(self) -> float | None:
        """PnP z minus depth z: a wrong ``tag_size_m`` shows up here."""
        if self.depth_z_m is None:
            return None
        return self.pnp_z_m - self.depth_z_m


def dictionary_name(family: str) -> str:
    """OpenCV dictionary name for a family such as ``tag36h11``."""
    if family.startswith("DICT_"):
        return family
    try:
        return FAMILY_DICTS[family.lower()]
    except KeyError:
        raise ValueError(f"unknown tag family {family!r}") from None


def tag_object_points(size_m: float) -> NDArray[np.float64]:
    """Corner coordinates in the tag frame, in OpenCV corner order."""
    half = size_m / 2
    return np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ]
    )


def depth_at(depth_mm: NDArray[np.uint16], u: float, v: float) -> float | None:
    """Median valid depth (metres) in a small window, None if too few."""
    rows, cols = depth_mm.shape
    x, y = int(round(u)), int(round(v))
    window = depth_mm[
        max(y - DEPTH_WINDOW_PX, 0) : min(y + DEPTH_WINDOW_PX + 1, rows),
        max(x - DEPTH_WINDOW_PX, 0) : min(x + DEPTH_WINDOW_PX + 1, cols),
    ]
    valid = window[window > 0]
    if len(valid) < MIN_DEPTH_SAMPLES:
        return None
    return float(np.median(valid)) / MM_PER_M


def _pick_solution(
    rvecs: tuple, tvecs: tuple, up_cam: ArrayLike | None
) -> tuple[NDArray, NDArray]:
    import cv2

    if up_cam is None or len(rvecs) == 1:
        return rvecs[0], tvecs[0]
    up = np.asarray(up_cam, dtype=float)
    alignment = [float(cv2.Rodrigues(r)[0][:, 2] @ up) for r in rvecs]
    best = int(np.argmax(alignment))
    return rvecs[best], tvecs[best]


def _gray(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    import cv2

    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def detect_tags(
    image: NDArray[np.uint8],
    intrinsics: Intrinsics,
    *,
    family: str = DEFAULT_FAMILY,
    size_m: float,
    depth_mm: NDArray[np.uint16] | None = None,
    use_depth: bool = True,
    up_cam: ArrayLike | None = None,
) -> list[TagDetection]:
    """Find tags in a BGR or grey image and estimate each one's pose.

    A small tag seen at an angle has two poses that fit its corners about
    equally well (IPPE returns both). With ``up_cam``, the table's up
    direction in the camera frame, the pose whose z axis is closer to it
    wins, which suits tags lying on the table or on a tray; otherwise the
    one with the lower reprojection error.

    With aligned depth, the depth at the tag centre is recorded and, when
    ``use_depth``, rescales the PnP translation along its viewing ray so
    the tag sits at the measured depth. That removes the error of a
    misprinted or misconfigured tag size; rotation is unchanged.
    """
    import cv2

    dictionary = cv2.aruco.getPredefinedDictionary(
        getattr(cv2.aruco, dictionary_name(family))
    )
    detector = cv2.aruco.ArucoDetector(
        dictionary, cv2.aruco.DetectorParameters()
    )
    corners, ids, _ = detector.detectMarkers(_gray(image))
    if ids is None:
        return []
    object_points = tag_object_points(size_m)
    camera = intrinsics.matrix()
    dist = intrinsics.dist_coeffs()
    found = []
    for tag_id, tag_corners in zip(ids.ravel(), corners, strict=True):
        image_points = tag_corners.reshape(CORNERS, 2).astype(float)
        count, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            object_points,
            image_points,
            camera,
            dist,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if not count:
            continue
        rvec, tvec = _pick_solution(rvecs, tvecs, up_cam)
        projected, _ = cv2.projectPoints(
            object_points, rvec, tvec, camera, dist
        )
        error = projected.reshape(CORNERS, 2) - image_points
        rotation, _ = cv2.Rodrigues(rvec)
        translation = tvec.ravel()
        pnp_z = float(translation[2])
        depth_z = None
        if depth_mm is not None:
            u, v = image_points.mean(axis=0)
            depth_z = depth_at(depth_mm, u, v)
            if use_depth and depth_z is not None and pnp_z > 0:
                translation = translation * (depth_z / pnp_z)
        found.append(
            TagDetection(
                id=int(tag_id),
                corners_px=image_points,
                T_cam_tag=make_transform(rotation, translation),
                reprojection_px=float(np.sqrt((error**2).sum(1).mean())),
                pnp_z_m=pnp_z,
                depth_z_m=depth_z,
            )
        )
    return sorted(found, key=lambda tag: tag.id)
