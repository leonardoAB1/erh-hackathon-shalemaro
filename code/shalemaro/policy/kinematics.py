"""Forward and inverse kinematics of the SO-101 from its URDF, numpy only.

The chain runs from ``base_link`` to ``gripper_frame_link``, the point
between the jaws. Angles are URDF radians; ``policy.joints`` maps them to
the robot's own units.

IK solves for a gripper position with the jaws pointing straight down and
the wrist rolled to a yaw, by damped least squares from several seeds,
inside the joint limits.
"""

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

URDF_PATH = Path(__file__).resolve().parent / "urdf" / "so101.urdf"
BASE_LINK = "base_link"
TIP_LINK = "gripper_frame_link"
ARM_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

APPROACH_AXIS = 2
"""Column of the tip rotation that points along the jaws, out of the
gripper (the tip frame's z axis)."""
JAW_AXIS = 0
"""Column of the tip rotation across the jaws: the block's yaw lines up
with it."""
DOWN = np.array([0.0, 0.0, -1.0])

IK_MAX_ITERS = 200
IK_DAMPING = 0.05
"""Damping of the least-squares step; larger is steadier near
singularities and slower."""
IK_MAX_STEP_RAD = 0.2
"""Largest joint change per iteration."""
IK_ORIENT_WEIGHT_M = 0.05
"""Metres of position error worth one radian of orientation error."""
IK_POS_TOL_M = 0.002
IK_ORIENT_TOL_RAD = 0.03
IK_SEEDS = 16
IK_TILT_SEEDS = 4
"""Seeds per leaning attempt: they start near the upright solution."""
IK_CONVERGE_FRACTION = 0.25
"""A seed stops once its error is this fraction of the tolerance."""
IK_MIN_PROGRESS = 0.01
"""Relative drop in error that counts as progress."""
IK_STALL_ITERS = 15
"""A seed is dropped after this many iterations without progress."""
REACH_SEEDS = (
    (0.0, 0.0, math.pi / 2),
    (-0.6, 0.6, 1.2),
    (0.6, -0.4, 1.4),
)
"""Shoulder lift, elbow flex and wrist flex of typical top-down reaches,
near, middle and far."""
IK_RANDOM_SEED = 0
TILT_STEP_RAD = 0.15
"""Step of the outward lean tried when straight down is out of reach."""
SMALL = 1e-6
"""Below this a sine or an angle counts as zero."""
LIMIT_MARGIN_RAD = 0.01
"""Solutions stay this far inside the URDF limits."""


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str
    """``revolute``, ``continuous``, ``prismatic`` or ``fixed``."""
    parent: str
    child: str
    origin: np.ndarray
    """4x4 transform from the parent link to the joint frame."""
    axis: np.ndarray
    lower: float = -math.pi
    upper: float = math.pi


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis roll, pitch, yaw to a 3x3 rotation."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


_I3 = np.eye(3)


def _skew(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cross-product matrix of ``axis`` and its square, for Rodrigues."""
    x, y, z = axis
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return k, k @ k


def axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues: rotation of ``angle`` about the unit ``axis``."""
    k, k2 = _skew(axis)
    return _I3 + math.sin(angle) * k + (1 - math.cos(angle)) * k2


def transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = translation
    return out


def _floats(text: str | None, default: str) -> np.ndarray:
    return np.array([float(v) for v in (text or default).split()])


def parse_urdf(path: Path = URDF_PATH) -> dict[str, Joint]:
    """All joints of a URDF, by name. Ignores transmissions."""
    root = ET.parse(path).getroot()
    joints: dict[str, Joint] = {}
    for el in root.findall("joint"):
        origin = el.find("origin")
        has_origin = origin is not None
        xyz = _floats(origin.get("xyz") if has_origin else None, "0 0 0")
        rpy = _floats(origin.get("rpy") if has_origin else None, "0 0 0")
        axis_el = el.find("axis")
        axis = _floats(
            axis_el.get("xyz") if axis_el is not None else None, "1 0 0"
        )
        norm = np.linalg.norm(axis)
        axis = axis / norm if norm > 0 else axis
        limit = el.find("limit")
        lower, upper = -math.pi, math.pi
        if limit is not None and el.get("type") != "continuous":
            lower = float(limit.get("lower", lower))
            upper = float(limit.get("upper", upper))
        joints[el.get("name")] = Joint(
            name=el.get("name"),
            kind=el.get("type"),
            parent=el.find("parent").get("link"),
            child=el.find("child").get("link"),
            origin=transform(rpy_matrix(*rpy), xyz),
            axis=axis,
            lower=lower,
            upper=upper,
        )
    return joints


def chain(
    joints: dict[str, Joint], base: str = BASE_LINK, tip: str = TIP_LINK
) -> list[Joint]:
    """The joints from ``base`` to ``tip``, in order."""
    by_child = {j.child: j for j in joints.values()}
    out: list[Joint] = []
    link = tip
    while link != base:
        if link not in by_child:
            raise ValueError(f"no joint leads to {link!r} from {base!r}")
        joint = by_child[link]
        out.append(joint)
        link = joint.parent
    return out[::-1]


@dataclass(frozen=True)
class IkSolution:
    q: np.ndarray
    """Arm joint angles in radians, in ``ARM_JOINTS`` order."""
    pos_error_m: float
    orient_error_rad: float
    iterations: int


class Kinematics:
    """FK and IK of one serial chain."""

    def __init__(
        self,
        urdf: Path = URDF_PATH,
        base: str = BASE_LINK,
        tip: str = TIP_LINK,
    ) -> None:
        self.chain = chain(parse_urdf(urdf), base, tip)
        self.active = [j for j in self.chain if j.kind != "fixed"]
        self.names = tuple(j.name for j in self.active)
        self.lower = np.array([j.lower for j in self.active])
        self.upper = np.array([j.upper for j in self.active])
        self._rng = np.random.default_rng(IK_RANDOM_SEED)
        self._skew = [_skew(j.axis) for j in self.active]

    def clip(self, q: np.ndarray) -> np.ndarray:
        return np.clip(
            q, self.lower + LIMIT_MARGIN_RAD, self.upper - LIMIT_MARGIN_RAD
        )

    def within_limits(self, q: np.ndarray) -> bool:
        return bool(np.all(q >= self.lower) and np.all(q <= self.upper))

    def _frames(self, q: np.ndarray) -> tuple[np.ndarray, list]:
        """Tip pose, and (origin, axis, kind) of each active joint, in
        base."""
        rot = np.eye(3)
        pos = np.zeros(3)
        axes = []
        i = 0
        for joint in self.chain:
            pos = pos + rot @ joint.origin[:3, 3]
            rot = rot @ joint.origin[:3, :3]
            if joint.kind == "fixed":
                continue
            axes.append((pos, rot @ joint.axis, joint.kind))
            if joint.kind == "prismatic":
                pos = pos + rot @ (joint.axis * q[i])
            else:
                k, k2 = self._skew[i]
                s, c = math.sin(q[i]), math.cos(q[i])
                rot = rot @ (_I3 + s * k + (1 - c) * k2)
            i += 1
        return transform(rot, pos), axes

    def fk(self, q: np.ndarray) -> np.ndarray:
        """The 4x4 tip pose in the base frame."""
        return self._frames(np.asarray(q, dtype=float))[0]

    def jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Tip pose and the 6xN geometric Jacobian (linear, angular)."""
        pose, axes = self._frames(np.asarray(q, dtype=float))
        tip = pose[:3, 3]
        jac = np.zeros((6, len(self.active)))
        for i, (origin, axis, kind) in enumerate(axes):
            if kind == "prismatic":
                jac[:3, i] = axis
            else:
                jac[:3, i] = _cross(axis, tip - origin)
                jac[3:, i] = axis
        return pose, jac

    def solve(
        self,
        target: np.ndarray,
        seed: np.ndarray | None = None,
        seeds: int = IK_SEEDS,
    ) -> IkSolution | None:
        """Reach a 4x4 target pose in base, or None.

        Tries ``seed`` first (for example the current joints), then a
        guess that faces the target, then random seeds, and returns the
        first solution within tolerance.
        """
        for start in self._starts(target, seed, seeds):
            sol = self._dls(target, start)
            if (
                sol.pos_error_m <= IK_POS_TOL_M
                and sol.orient_error_rad <= IK_ORIENT_TOL_RAD
            ):
                return sol
        return None

    def _starts(
        self, target: np.ndarray, seed: np.ndarray | None, seeds: int
    ) -> list[np.ndarray]:
        starts = []
        if seed is not None:
            starts.append(self.clip(np.asarray(seed, dtype=float)))
        # Face the target: on the SO-101 a positive pan (the first joint)
        # turns the arm towards -y.
        pan = -math.atan2(target[1, 3], target[0, 3])
        rest = len(self.active) - 1
        for reach in REACH_SEEDS:
            start = np.zeros(len(self.active))
            start[0] = pan
            start[1 : 1 + min(rest, len(reach))] = reach[:rest]
            starts.append(self.clip(start))
        while len(starts) < seeds:
            starts.append(self.clip(self._rng.uniform(self.lower, self.upper)))
        return starts

    def _dls(self, target: np.ndarray, q: np.ndarray) -> IkSolution:
        q = q.copy()
        weights = np.array([1, 1, 1] + [IK_ORIENT_WEIGHT_M] * 3)
        err = np.zeros(6)
        lam = IK_DAMPING**2 * np.eye(6)
        best = math.inf
        since_best = 0
        it = 0
        for it in range(IK_MAX_ITERS):  # noqa: B007 - reported below
            pose, jac = self.jacobian(q)
            err[:3] = target[:3, 3] - pose[:3, 3]
            err[3:] = rotation_error(pose[:3, :3], target[:3, :3])
            ew = err * weights
            cost = float(np.linalg.norm(ew))
            if (
                np.linalg.norm(err[:3]) <= IK_POS_TOL_M * IK_CONVERGE_FRACTION
                and np.linalg.norm(err[3:])
                <= IK_ORIENT_TOL_RAD * IK_CONVERGE_FRACTION
            ):
                break
            if cost < best * (1 - IK_MIN_PROGRESS):
                best, since_best = cost, 0
            else:
                since_best += 1
                if since_best >= IK_STALL_ITERS:
                    break
            jw = jac * weights[:, None]
            dq = jw.T @ np.linalg.solve(jw @ jw.T + lam, ew)
            peak = np.max(np.abs(dq))
            if peak > IK_MAX_STEP_RAD:
                dq *= IK_MAX_STEP_RAD / peak
            q = self.clip(q + dq)
        pose = self.fk(q)
        return IkSolution(
            q=q,
            pos_error_m=float(np.linalg.norm(target[:3, 3] - pose[:3, 3])),
            orient_error_rad=float(
                np.linalg.norm(rotation_error(pose[:3, :3], target[:3, :3]))
            ),
            iterations=it + 1,
        )

    def top_down(
        self, position: np.ndarray, yaw: float, tilt: float = 0.0
    ) -> np.ndarray:
        """Target pose: jaws pointing down, jaw axis at ``yaw`` in base.

        ``tilt`` leans the jaws outwards, away from the base, by that many
        radians: high above the table the wrist cannot bend far enough to
        point straight down.
        """
        position = np.asarray(position, dtype=float)
        radial = np.array([position[0], position[1], 0.0])
        norm = np.linalg.norm(radial)
        radial = radial / norm if norm > SMALL else np.array([1.0, 0, 0])
        approach = math.cos(tilt) * DOWN + math.sin(tilt) * radial
        jaw = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        jaw = jaw - (jaw @ approach) * approach
        jaw_norm = np.linalg.norm(jaw)
        if jaw_norm < SMALL:
            jaw = np.cross(approach, radial)
            jaw_norm = np.linalg.norm(jaw)
        rot = np.zeros((3, 3))
        rot[:, APPROACH_AXIS] = approach
        rot[:, JAW_AXIS] = jaw / jaw_norm
        third = 3 - APPROACH_AXIS - JAW_AXIS
        # Right-handed: x = y cross z, y = z cross x, z = x cross y.
        a, b = (third + 1) % 3, (third + 2) % 3
        rot[:, third] = np.cross(rot[:, a], rot[:, b])
        return transform(rot, position)

    def solve_top_down(
        self,
        position: np.ndarray,
        yaw: float,
        seed: np.ndarray | None = None,
        max_tilt: float = 0.0,
        seeds: int = IK_SEEDS,
    ) -> IkSolution | None:
        """Grasp from above.

        A parallel gripper is symmetric under a half turn, so ``yaw + pi``
        is tried as well. With a ``seed`` the jaw direction closer to the
        seed's is tried first and kept if it works; without, the better
        of the two. If straight down is out of reach, the jaws
        lean outwards in steps of ``TILT_STEP_RAD`` up to ``max_tilt``.
        ``seeds`` limits the search; pass ``IK_TILT_SEEDS`` when ``seed``
        is a nearby solution, so an unreachable target fails fast.
        """
        steps = int(max_tilt / TILT_STEP_RAD + SMALL)
        tilts = [i * TILT_STEP_RAD for i in range(steps + 1)]
        if max_tilt > 0 and tilts[-1] < max_tilt:
            tilts.append(max_tilt)
        flips = [0.0, math.pi]
        if seed is not None:
            # Keep the wrist roll near the seed's: try the jaw direction
            # closer to the seed's first.
            jaw = self.fk(seed)[:3, JAW_AXIS]
            if jaw[0] * math.cos(yaw) + jaw[1] * math.sin(yaw) < 0:
                flips.reverse()
        for i, tilt in enumerate(tilts):
            count = seeds if i == 0 else min(seeds, IK_TILT_SEEDS)
            sols = []
            for flip in flips:
                target = self.top_down(position, _wrap(yaw + flip), tilt)
                sol = self.solve(target, seed, count)
                if sol is not None:
                    sols.append(sol)
                    if seed is not None:
                        break
            if sols:
                return min(sols, key=_cost)
        return None


def rotation_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Axis times angle that turns ``current`` into ``target``, in base."""
    delta = target @ current.T
    cos = np.clip((np.trace(delta) - 1) / 2, -1.0, 1.0)
    angle = math.acos(cos)
    vec = np.array(
        [
            delta[2, 1] - delta[1, 2],
            delta[0, 2] - delta[2, 0],
            delta[1, 0] - delta[0, 1],
        ]
    )
    sin = math.sin(angle)
    if sin < SMALL:
        if angle < SMALL:
            return vec / 2
        # Half turn: the axis is the column of delta + I with most weight.
        sym = (delta + np.eye(3)) / 2
        axis = sym[:, int(np.argmax(np.diag(sym)))]
        return axis / np.linalg.norm(axis) * angle
    return vec / (2 * sin) * angle


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``np.cross`` for two 3-vectors, several times faster."""
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    )


def _cost(sol: IkSolution) -> float:
    return sol.pos_error_m + IK_ORIENT_WEIGHT_M * sol.orient_error_rad


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi
