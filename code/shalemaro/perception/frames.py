"""Rigid transforms between the cell's frames.

A transform is a 4x4 homogeneous matrix named ``T_<to>_<from>``: it maps a
point given in ``<from>`` into ``<to>``, so ``T_world_cam @ p_cam`` is the
point in ``world`` and ``T_a_b @ T_b_c`` gives ``T_a_c``. Frames are listed
in ``shalemaro.contracts.Pose``.
"""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from shalemaro.contracts import Pose

Transform = NDArray[np.float64]
"""A 4x4 homogeneous rigid transform."""

HOMOGENEOUS = 4
SPATIAL = 3
MIN_KABSCH_POINTS = 3


def make_transform(
    rotation: ArrayLike | None = None, translation: ArrayLike | None = None
) -> Transform:
    """Build a transform from a 3x3 rotation and a 3-vector."""
    out = np.eye(HOMOGENEOUS)
    if rotation is not None:
        out[:SPATIAL, :SPATIAL] = np.asarray(rotation, dtype=float)
    if translation is not None:
        out[:SPATIAL, SPATIAL] = np.asarray(translation, dtype=float).ravel()
    return out


def rot_z(yaw: float) -> NDArray[np.float64]:
    """3x3 rotation about z by ``yaw`` radians."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def invert(transform: Transform) -> Transform:
    """``T_b_a`` from ``T_a_b``, using the rigid structure."""
    rotation = transform[:SPATIAL, :SPATIAL]
    translation = transform[:SPATIAL, SPATIAL]
    return make_transform(rotation.T, -rotation.T @ translation)


def compose(*transforms: Transform) -> Transform:
    """Chain transforms left to right: ``compose(T_a_b, T_b_c) = T_a_c``."""
    out = np.eye(HOMOGENEOUS)
    for transform in transforms:
        out = out @ transform
    return out


def apply(transform: Transform, points: ArrayLike) -> NDArray[np.float64]:
    """Map one point (3,) or many points (N, 3) through ``transform``."""
    array = np.asarray(points, dtype=float)
    flat = array.reshape(-1, SPATIAL)
    mapped = flat @ transform[:SPATIAL, :SPATIAL].T
    mapped += transform[:SPATIAL, SPATIAL]
    return mapped.reshape(array.shape)


def yaw_of(transform: Transform) -> float:
    """Heading of the transform's x axis about the parent's z axis."""
    return math.atan2(transform[1, 0], transform[0, 0])


def pose_to_matrix(pose: Pose) -> Transform:
    """``T_<pose.frame>_<object>`` for a flat-lying object."""
    return make_transform(rot_z(pose.yaw), (pose.x, pose.y, pose.z))


def matrix_to_pose(transform: Transform, frame: str) -> Pose:
    """The position and yaw of ``transform``, expressed in ``frame``."""
    x, y, z = transform[:SPATIAL, SPATIAL]
    return Pose(frame, float(x), float(y), float(z), yaw_of(transform))


def kabsch(src_points: ArrayLike, dst_points: ArrayLike) -> Transform:
    """Rigid transform ``T`` with ``dst ~ T @ src``, least squares.

    Needs at least 3 non-collinear pairs. The reflection guard keeps the
    result a proper rotation (determinant +1).
    """
    src = np.asarray(src_points, dtype=float).reshape(-1, SPATIAL)
    dst = np.asarray(dst_points, dtype=float).reshape(-1, SPATIAL)
    if src.shape != dst.shape or len(src) < MIN_KABSCH_POINTS:
        raise ValueError("kabsch needs matching sets of at least 3 points")
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    covariance = (src - src_mean).T @ (dst - dst_mean)
    u, singular, vt = np.linalg.svd(covariance)
    if singular[1] <= np.finfo(float).eps * max(singular[0], 1.0):
        raise ValueError("kabsch points are collinear")
    sign = 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0
    correction = np.diag([1.0, 1.0, sign])
    rotation = vt.T @ correction @ u.T
    return make_transform(rotation, dst_mean - rotation @ src_mean)


def residuals(
    transform: Transform, src_points: ArrayLike, dst_points: ArrayLike
) -> NDArray[np.float64]:
    """Distance of each mapped source point from its destination."""
    mapped = apply(transform, np.asarray(src_points, dtype=float))
    return np.linalg.norm(mapped - np.asarray(dst_points, dtype=float), axis=-1)
