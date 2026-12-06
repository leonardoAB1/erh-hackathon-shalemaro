"""Trace flat 2D outlines of the SO-101 from its URDF meshes for the HMI.

Writes ``hmi/web/src/so101.ts``: the gripper side-on (open and holding a
Duplo brick) and the whole arm side-on in one pose per step, as SVG paths
per part. Orthographic, triangles painted back to front, no shading.

    python -m shalemaro.hmi.trace_so101 <so101-follower folder> [out.ts]

The folder is the one with ``so101_follower.urdf`` and ``assets/``, from
the SO-ARM100 repository or the Studio install. Needs OpenCV.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

URDF_NAME = "so101_follower.urdf"
OUT = Path(__file__).parent / "web" / "src" / "so101.ts"
M_TO_MM = 1000.0
PAD_PX = 4
#: Outline simplification, in pixels.
EPS_PX = 0.7
#: Smaller specks (holes, slivers) are left out, in square pixels.
MIN_AREA_PX = 12

GRIPPER_LINKS = ["gripper_link", "moving_jaw_so101_v1_link"]
ARM_LINKS = [
    "base_link",
    "shoulder_link",
    "upper_arm_link",
    "lower_arm_link",
    "wrist_link",
    *GRIPPER_LINKS,
]
MOVING_JAW = "moving_jaw_so101_v1_link"
#: Gripper drawing scale, pixels per mm.
GRIPPER_PX = 3.0
ARM_PX = 1.5
#: Jaw angles in radians: open, and shut on a Duplo brick (a 32.7 mm gap
#: for its 31.8 mm width).
JAW_OPEN = 0.6
JAW_HOLD = 0.2
DUPLO_W_MM = 31.8
#: Where the brick sits between the jaws, as a share of the height.
GRIP_ROW = 0.8
#: A gap narrower than this share of the brick cannot hold it.
MIN_GAP_SHARE = 0.8
#: How much a gap off the brick width counts against a row off GRIP_ROW.
GAP_WEIGHT = 3
#: One static pose per step, in radians.
POSES = {
    "home": {
        "shoulder_lift": -1.7,
        "elbow_flex": 1.6,
        "wrist_flex": 0.8,
        "gripper": JAW_HOLD,
    },
    "pick": {
        "shoulder_lift": -0.3,
        "elbow_flex": 0.6,
        "wrist_flex": 1.1,
        "gripper": JAW_OPEN,
    },
    "inspect": {
        "shoulder_lift": -1.0,
        "elbow_flex": 1.0,
        "wrist_flex": -0.3,
        "gripper": JAW_HOLD,
    },
}


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp = np.cos(r), np.sin(r), np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _tf(xyz: list[float], rpy: list[float]) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = _rpy(*rpy)
    t[:3, 3] = xyz
    return t


def _turn(axis: list[float], angle: float) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.eye(4)
    t[:3, :3] = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
    return t


def _floats(text: str | None) -> list[float]:
    return [float(v) for v in (text or "0 0 0").split()]


@dataclass
class Robot:
    folder: Path
    visuals: dict[str, list[tuple[np.ndarray, str]]]
    joints: list[dict]

    @classmethod
    def load(cls, folder: Path) -> Robot:
        root = ET.parse(folder / URDF_NAME).getroot()
        visuals = {}
        for link in root.findall("link"):
            visuals[link.get("name")] = [
                (
                    _tf(
                        _floats(v.find("origin").get("xyz")),
                        _floats(v.find("origin").get("rpy")),
                    ),
                    v.find("geometry/mesh").get("filename"),
                )
                for v in link.findall("visual")
                if v.find("geometry/mesh") is not None
            ]
        joints = []
        for j in root.findall("joint"):
            o, ax = j.find("origin"), j.find("axis")
            joints.append(
                {
                    "name": j.get("name"),
                    "type": j.get("type"),
                    "parent": j.find("parent").get("link"),
                    "child": j.find("child").get("link"),
                    "t": _tf(_floats(o.get("xyz")), _floats(o.get("rpy"))),
                    "axis": _floats(ax.get("xyz"))
                    if ax is not None
                    else [0, 0, 1],
                }
            )
        return cls(folder, visuals, joints)

    def poses(self, q: dict[str, float]) -> dict[str, np.ndarray]:
        out = {"base_link": np.eye(4)}
        grew = True
        while grew:
            grew = False
            for j in self.joints:
                if j["parent"] in out and j["child"] not in out:
                    t = out[j["parent"]] @ j["t"]
                    if j["type"] == "revolute":
                        t = t @ _turn(j["axis"], q.get(j["name"], 0.0))
                    out[j["child"]] = t
                    grew = True
        return out


def _stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    n = int(np.frombuffer(data, np.uint32, 1, 80)[0])
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.frombuffer(data, rec, n, 84)["v"].astype(float)


def side_view() -> np.ndarray:
    """Looking along the gripper horn axis (+y), z up."""
    return np.array([[-1.0, 0, 0], [0, 0, 1], [0, 1, 0]])


def render(
    robot: Robot,
    links: list[str],
    q: dict[str, float],
    px: float,
    ref: str | None = None,
) -> tuple[np.ndarray, list[tuple[str, str]]]:
    """An id image (0 = empty, k = part k) and the parts, as
    (link, mesh stem)."""
    import cv2

    poses = robot.poses(q)
    if ref is not None:
        inv = np.linalg.inv(poses[ref])
        poses = {k: inv @ v for k, v in poses.items()}
    view = side_view()
    tris, ids, parts = [], [], []
    for link in links:
        for t, mesh in robot.visuals[link]:
            v = _stl(robot.folder / mesh)
            w = poses[link] @ t
            pts = (v.reshape(-1, 3) @ w[:3, :3].T + w[:3, 3]) @ view.T
            tris.append(pts.reshape(-1, 3, 3) * M_TO_MM)
            ids.append(np.full(len(v), len(parts) + 1))
            parts.append((link, Path(mesh).stem))
    tri = np.concatenate(tris)
    idx = np.concatenate(ids)
    xy = tri[:, :, :2] * np.array([1, -1])
    lo = xy.reshape(-1, 2).min(0)
    size = np.ceil((xy.reshape(-1, 2).max(0) - lo) * px).astype(int)
    img = np.zeros((size[1] + 2 * PAD_PX, size[0] + 2 * PAD_PX), np.uint8)
    pix = ((xy - lo) * px + PAD_PX).round().astype(np.int32)
    for i in np.argsort(tri[:, :, 2].mean(1)):
        cv2.fillConvexPoly(img, pix[i], int(idx[i]))
    return img, parts


def outlines(img: np.ndarray, parts: list[tuple[str, str]]) -> list[dict]:
    """One path per visible part, holes included (even-odd)."""
    import cv2

    out = []
    for k, (link, mesh) in enumerate(parts, start=1):
        mask = cv2.morphologyEx(
            (img == k).astype(np.uint8),
            cv2.MORPH_CLOSE,
            np.ones((3, 3), np.uint8),
        )
        contours, _ = cv2.findContours(
            mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
        )
        d = []
        for c in contours:
            if cv2.contourArea(c) < MIN_AREA_PX:
                continue
            pts = cv2.approxPolyDP(c, EPS_PX, True)[:, 0, :]
            d.append("M" + "L".join(f"{x} {y}" for x, y in pts) + "Z")
        if d:
            out.append(
                {
                    "link": link,
                    "servo": mesh.startswith("sts3215"),
                    "d": "".join(d),
                }
            )
    return out


def grip_gap(img: np.ndarray) -> dict[str, int]:
    """The empty run between the jaws nearest GRIP_ROW that fits the
    brick: its row and its left and right edge."""
    h = img.shape[0]
    want = DUPLO_W_MM * GRIPPER_PX
    best = None
    for row in range(h // 2, h):
        xs = np.where(img[row] > 0)[0]
        runs = np.split(xs, np.where(np.diff(xs) > 1)[0] + 1)
        for a, b in pairwise(runs):
            gap = int(b[0] - a[-1])
            if gap < want * MIN_GAP_SHARE:
                continue
            score = abs(row - h * GRIP_ROW) + GAP_WEIGHT * abs(gap - want)
            if best is None or score < best[0]:
                best = (score, row, int(a[-1]), int(b[0]))
    _, row, left, right = best
    return {"row": row, "left": left, "right": right}


def drawing(img: np.ndarray, parts: list[tuple[str, str]]) -> dict:
    paths = outlines(img, parts)
    return {
        "box": f"0 0 {img.shape[1]} {img.shape[0]}",
        "back": [p for p in paths if p["link"] != MOVING_JAW],
        "front": [p for p in paths if p["link"] == MOVING_JAW],
    }


def trace(folder: Path) -> dict:
    robot = Robot.load(folder)
    gripper = {}
    for state, jaw in (("open", JAW_OPEN), ("hold", JAW_HOLD)):
        img, parts = render(
            robot,
            GRIPPER_LINKS,
            {"gripper": jaw},
            GRIPPER_PX,
            ref="gripper_link",
        )
        gripper[state] = drawing(img, parts)
        if state == "hold":
            gripper[state]["grip"] = grip_gap(img)
    arm = {}
    for name, q in POSES.items():
        img, parts = render(robot, ARM_LINKS, q, ARM_PX)
        arm[name] = drawing(img, parts)
    return {
        "gripper": gripper,
        "arm": arm,
        "mm": {"gripper": GRIPPER_PX, "arm": ARM_PX},
    }


def write(data: dict, out: Path) -> None:
    head = (
        "// SO-101 outlines traced from the URDF meshes. Written by\n"
        "// `python -m shalemaro.hmi.trace_so101`; do not edit.\n"
    )
    body = "".join(
        f"export const {k.upper()} = {json.dumps(v)} as const\n"
        for k, v in data.items()
    )
    out.write_text(head + body, newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path, nargs="?", default=OUT)
    args = parser.parse_args()
    write(trace(args.folder), args.out)


if __name__ == "__main__":
    main()
