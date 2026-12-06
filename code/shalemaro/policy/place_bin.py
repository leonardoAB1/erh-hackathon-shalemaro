"""Drop the held brick into the good (green) or bad (orange) plate.

Finds the plate's AprilTag in the overhead camera, moves it into the
robot base with the calibration, plans with damped least squares IK
(``Kinematics``) and moves along minimum-jerk joint paths: lift, above
the plate, down, open, up.

Run from ``code/`` with Studio's python, Studio's robot session closed::

    python -m shalemaro.policy.place_bin            # dry run: no arm
    python -m shalemaro.policy.place_bin --go       # moves the arm
    python -m shalemaro.policy.place_bin --rescan   # bins moved

Plate positions are saved after the first scan and reused, so the tags
may be covered later.

Ctrl+C stops the arm and releases torque (the arm drops: hold it).
"""

import argparse
import json
import math
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np

from shalemaro.policy.kinematics import Kinematics

CALIB = Path(__file__).resolve().parents[1] / (
    "perception/calib/calib_20261206.json"
)
DB = Path.home() / "shalemaro-data/studio/data/physicalai.db"
PLATES_FILE = Path.home() / "shalemaro-data/place_bin/plates.json"
"""Plate positions from the last scan; the bins rarely move."""
OVERHEAD_SERIAL = "243622060230"
WIDTH, HEIGHT, FPS = 640, 480, 30
WARMUP_FRAMES = 30
TABLE_Z_M = 0.0
"""Table height in base: the arm stands on the table."""
PLATE_Z_M = 0.01
"""Plate rim above the table."""
GOOD_TAG, BAD_TAG = 1, 2
"""tag36h11 ids: 1 on the green plate, 2 on the orange (station.toml)."""

LIFT_M = 0.05
"""First move: straight up from where the brick is held."""
ABOVE_M = 0.12
"""Height above the plate tag to arrive at and leave from."""
DROP_M = 0.07
"""Height above the plate tag to open the gripper at."""
YAW_TRIES = 8
"""Jaw angles tried above the plate (half a turn, the jaws are
symmetric)."""
MAX_TILT_RAD = 0.7
"""High above the table the jaws may lean outwards this much."""
SPEED_DEG_S = 40.0
"""Peak-ish joint speed; sets each segment's duration."""
MIN_SEGMENT_S = 0.8
RATE_HZ = 30
GRIPPER_OPEN = 50.0
"""Gripper is 0 (closed) to 100 (open)."""
OPEN_SETTLE_S = 0.6
REST_SEED_DEG = np.array([0.0, -60.0, 60.0, 60.0, 0.0])
"""IK seed for a dry run, when the arm is not read."""


def verdict() -> bool:
    """True if the brick is good. Swap in AnomalyDINO / PatchCore here."""
    return True


def plate_positions(calib: dict) -> dict[int, np.ndarray]:
    """Tag centre of each plate seen by the overhead camera, in base (m)."""
    import pyrealsense2 as rs

    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(OVERHEAD_SERIAL)
    cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    pipe.start(cfg)
    try:
        for _ in range(WARMUP_FRAMES):
            frames = pipe.wait_for_frames()
        img = np.asanyarray(frames.get_color_frame().get_data())
    finally:
        pipe.stop()
    cam = calib["overhead"]
    K, dist = np.array(cam["K"]), np.array(cam["dist"])
    T_base_cam = np.array(cam["cam_in_base"])
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    )
    corners, ids, _ = detector.detectMarkers(img)
    # Ray through the tag centre onto the table: needs no tag size.
    cam = T_base_cam[:3, 3]
    out = {}
    for c, i in zip(corners, [] if ids is None else ids.ravel(), strict=True):
        centre = c.reshape(1, 4, 2).mean(1, keepdims=True)
        x, y = cv2.undistortPoints(centre, K, dist).ravel()
        ray = T_base_cam[:3, :3] @ np.array([x, y, 1.0])
        p = cam + ray * (TABLE_Z_M - cam[2]) / ray[2]
        out[int(i)] = p + [0, 0, PLATE_Z_M]
    return out


def load_plates(rescan: bool) -> dict[int, np.ndarray]:
    """Saved plate positions; scan (and save) if asked or none saved."""
    saved = {}
    if PLATES_FILE.exists():
        data = json.loads(PLATES_FILE.read_text())
        saved = {int(k): np.array(v) for k, v in data.items()}
    if saved and not rescan:
        plates = saved
        print("plates from", PLATES_FILE)
    else:
        # A tag hidden during the rescan keeps its saved position.
        plates = {**saved, **plate_positions(json.loads(CALIB.read_text()))}
        if plates:
            PLATES_FILE.parent.mkdir(parents=True, exist_ok=True)
            data = {k: v.round(4).tolist() for k, v in plates.items()}
            PLATES_FILE.write_text(json.dumps(data, indent=1), newline="\n")
        print("plates scanned and saved")
    print("plates in base (m):", {k: np.round(v, 3) for k, v in plates.items()})
    return plates


def min_jerk(q0: np.ndarray, q1: np.ndarray):
    """Joint setpoints from q0 to q1, zero speed and acceleration at ends."""
    span = np.max(np.abs(q1 - q0)[:5]) if len(q0) > 1 else 0.0
    steps = max(1, int(max(MIN_SEGMENT_S, span / SPEED_DEG_S) * RATE_HZ))
    for k in range(1, steps + 1):
        s = k / steps
        yield q0 + (q1 - q0) * (10 * s**3 - 15 * s**4 + 6 * s**5)


def plan(kin: Kinematics, q_deg: np.ndarray, plate: np.ndarray):
    """Arm waypoints (5 joints, degrees): lift, above, drop.

    Lift and drop only change the height and keep the gripper's
    orientation, so the wrist does not spin on the way up or down.
    """

    def check(name, sol):
        if sol is None:
            raise RuntimeError(f"IK: {name} unreachable")
        return sol.q

    def shifted(q, dz):
        pose = kin.fk(q)
        pose[2, 3] += dz
        return check("lift/drop", kin.solve(pose, seed=q))

    q0 = np.radians(q_deg[:5])
    lift = shifted(q0, LIFT_M)
    # Any jaw angle drops fine: keep the one closest to the lift joints.
    sols = [
        kin.solve_top_down(
            plate + [0, 0, ABOVE_M], yaw, seed=lift, max_tilt=MAX_TILT_RAD
        )
        for yaw in np.linspace(0, math.pi, YAW_TRIES, endpoint=False)
    ]
    sols = [s for s in sols if s is not None]
    above = check(
        "above",
        min(sols, key=lambda s: np.max(np.abs(s.q - lift)), default=None),
    )
    drop = shifted(above, DROP_M - ABOVE_M)
    return [
        (n, np.degrees(q))
        for n, q in (("lift", lift), ("above", above), ("drop", drop))
    ]


def connect():
    from physicalai_so101_plugin import SO101

    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as con:
        p = json.loads(
            con.execute(
                "select payload from project_robots where name=?",
                ("SO101 Follower",),
            ).fetchone()[0]
        )
    robot = SO101(
        port=p["connection_string"],
        calibration=p["calibration"],
        role="follower",
        unit="degrees",
    )
    robot.connect()
    return robot


def run(robot, waypoints: list[tuple[str, np.ndarray]]) -> None:
    q = np.asarray(robot.get_observation().joint_positions, float)
    grip = q[5]

    def go(target: np.ndarray) -> None:
        nonlocal q
        for setpoint in min_jerk(q, target):
            robot.send_action(setpoint.astype(np.float32))
            time.sleep(1 / RATE_HZ)
        q = target

    for name, arm in waypoints:
        print("->", name)
        go(np.append(arm, grip))
    print("-> open")
    go(np.append(q[:5], GRIPPER_OPEN))
    time.sleep(OPEN_SETTLE_S)
    print("-> up")
    go(np.append(waypoints[1][1], GRIPPER_OPEN))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--go", action="store_true", help="move the arm")
    ap.add_argument("--bin", choices=("good", "bad"), help="skip verdict()")
    ap.add_argument(
        "--rescan", action="store_true", help="bins moved: find them again"
    )
    args = ap.parse_args()

    good = verdict() if args.bin is None else args.bin == "good"
    tag = GOOD_TAG if good else BAD_TAG
    plates = load_plates(args.rescan)
    if tag not in plates:
        print(f"tag {tag} not known: run with --rescan, tag in view")
        return 1
    kin = Kinematics()
    robot = connect() if args.go else None
    try:
        q = (
            np.asarray(robot.get_observation().joint_positions, float)
            if robot
            else np.append(REST_SEED_DEG, 0)
        )
        waypoints = plan(kin, q, plates[tag])
        for name, w in waypoints:
            print(f"{name:6s}", np.round(w, 1))
        if robot:
            run(robot, waypoints)
    except KeyboardInterrupt:
        if robot:
            robot._set_torque(enabled=False)
            robot.torque_on_disconnect = False
        print("stopped, torque off")
    finally:
        if robot:
            robot.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
