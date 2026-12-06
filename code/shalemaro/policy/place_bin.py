"""Drop the held brick into the good (green) or bad (orange) plate.

Finds the plate's AprilTag in the overhead camera, moves it into the
robot base with the calibration, plans with damped least squares IK
(``Kinematics``) and moves along minimum-jerk joint paths: lift, above
the plate, down, open, up, above the pick area (home), then the VLA's
rest pose (wrist turned first, then folded; gripper closed). The gripper
squeezes first; if it closes on nothing, the arm only goes home.

Run from ``code/`` with Studio's python, Studio's robot session closed::

    python -m shalemaro.policy.place_bin            # dry run: no arm
    python -m shalemaro.policy.place_bin --go       # moves the arm
    python -m shalemaro.policy.place_bin --rescan   # bins moved
    python -m shalemaro.policy.place_bin --home --go  # only go home

Plate and pick area positions are saved after the first scan and reused,
so the tags may be covered later.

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
SPOTS_FILE = Path.home() / "shalemaro-data/place_bin/spots.json"
"""Plate and pick area positions from the last scan; they rarely move."""
OVERHEAD_SERIAL = "243622060230"
WIDTH, HEIGHT, FPS = 640, 480, 30
WARMUP_FRAMES = 30
TABLE_Z_M = 0.0
"""Table height in base: the arm stands on the table."""
PLATE_Z_M = 0.01
"""Plate rim above the table."""
TAGS = {1: "good", 2: "bad"}
"""tag36h11 ids: 1 on the green plate, 2 on the orange (station.toml)."""
PICK = "pick"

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
GRIP_SQUEEZE = 0.0
"""Gripper target to squeeze the brick: the jaws stop on it and push."""
GRIP_SETTLE_S = 0.5
EMPTY_BELOW = 2.5
"""Gripper reading below this after squeezing: nothing is held."""
HOME_ABOVE_M = 0.12
"""Home: this high above the centre of the pick area (15 cm is out of
reach with the jaws down)."""
REST_SEED_DEG = np.array([0.0, -60.0, 60.0, 60.0, 0.0])
# Rest pose the VLA's pick starts from, posed by hand on 6 Dec (Studio
# degrees, 5 joints + gripper): demo-like start, wrist rolled clear of the arm.
# Shoulder lift and elbow sit 3 units inside their limits, so this equals
# [poses.vla_rest] in station.toml (-97 / 97) and the HMI's home step stays put.
VLA_REST_DEG = np.array([-5.0, -98.2, 93.5, 66.7, -91.6, 1.5])
"""IK seed for a dry run, when the arm is not read."""


def verdict() -> bool:
    """True if the brick is good. Swap in AnomalyDINO / PatchCore here."""
    return True


def scan(calib: dict) -> dict[str, np.ndarray]:
    """Plates (tag centres) and pick area centre seen by the overhead
    camera, in base (m)."""
    import pyrealsense2 as rs

    from shalemaro.perception.pick_area import find_frame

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
    cam = T_base_cam[:3, 3]

    def on_table(px: np.ndarray) -> np.ndarray:
        # Ray through the pixel onto the table: needs no tag size.
        x, y = cv2.undistortPoints(px.reshape(1, 1, 2), K, dist).ravel()
        ray = T_base_cam[:3, :3] @ np.array([x, y, 1.0])
        return cam + ray * (TABLE_Z_M - cam[2]) / ray[2]

    corners, ids, _ = detector.detectMarkers(img)
    out = {}
    for c, i in zip(corners, [] if ids is None else ids.ravel(), strict=True):
        if int(i) in TAGS:
            centre = c.reshape(4, 2).mean(0)
            out[TAGS[int(i)]] = on_table(centre) + [0, 0, PLATE_Z_M]
    frame = find_frame(img)
    if frame is not None:
        out[PICK] = on_table(np.asarray(frame[0]).reshape(-1, 2).mean(0))
    return out


def load_spots(rescan: bool) -> dict[str, np.ndarray]:
    """Saved positions; scan (and save) if asked or none saved."""
    saved = {}
    if SPOTS_FILE.exists():
        data = json.loads(SPOTS_FILE.read_text())
        saved = {k: np.array(v) for k, v in data.items()}
    if saved and not rescan:
        spots = saved
        print("spots from", SPOTS_FILE)
    else:
        # Anything hidden during the rescan keeps its saved position.
        spots = {**saved, **scan(json.loads(CALIB.read_text()))}
        if spots:
            SPOTS_FILE.parent.mkdir(parents=True, exist_ok=True)
            data = {k: v.round(4).tolist() for k, v in spots.items()}
            SPOTS_FILE.write_text(json.dumps(data, indent=1), newline="\n")
        print("spots scanned and saved")
    print("spots in base (m):", {k: np.round(v, 3) for k, v in spots.items()})
    return spots


def min_jerk(q0: np.ndarray, q1: np.ndarray):
    """Joint setpoints from q0 to q1, zero speed and acceleration at ends."""
    span = np.max(np.abs(q1 - q0)[:5]) if len(q0) > 1 else 0.0
    steps = max(1, int(max(MIN_SEGMENT_S, span / SPEED_DEG_S) * RATE_HZ))
    for k in range(1, steps + 1):
        s = k / steps
        yield q0 + (q1 - q0) * (10 * s**3 - 15 * s**4 + 6 * s**5)


def _check(name: str, sol) -> np.ndarray:
    if sol is None:
        raise RuntimeError(f"IK: {name} unreachable")
    return sol.q


def shifted(kin: Kinematics, q: np.ndarray, dz: float) -> np.ndarray:
    """Same gripper orientation, ``dz`` higher: the wrist does not spin."""
    pose = kin.fk(q)
    pose[2, 3] += dz
    return _check("up/down", kin.solve(pose, seed=q))


def above(kin: Kinematics, pos: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Jaws down over ``pos``; of the jaw angles that work, the one
    closest to ``seed`` (any angle drops or hovers fine)."""
    sols = [
        kin.solve_top_down(pos, yaw, seed=seed, max_tilt=MAX_TILT_RAD)
        for yaw in np.linspace(0, math.pi, YAW_TRIES, endpoint=False)
    ]
    sols = [s for s in sols if s is not None]
    best = min(sols, key=lambda s: np.max(np.abs(s.q - seed)), default=None)
    return _check(f"above {np.round(pos, 3)}", best)


def plan(
    kin: Kinematics,
    q_deg: np.ndarray,
    spots: dict[str, np.ndarray],
    bin_name: str | None,
) -> list[tuple[str, np.ndarray]]:
    """Arm waypoints (5 joints, degrees). ``bin_name`` None: home only."""
    q = np.radians(q_deg[:5])
    out = []
    if bin_name is not None:
        lift = shifted(kin, q, LIFT_M)
        over = above(kin, spots[bin_name] + [0, 0, ABOVE_M], lift)
        drop = shifted(kin, over, DROP_M - ABOVE_M)
        out = [("lift", lift), ("above", over), ("drop", drop), ("up", over)]
        q = over
    home = above(kin, spots[PICK] + [0, 0, HOME_ABOVE_M], q)
    out.append(("home", home))
    roll = home.copy()
    roll[4] = np.radians(VLA_REST_DEG[4])  # turn the wrist first, then fold
    out += [("roll", roll), ("rest", np.radians(VLA_REST_DEG[:5]))]
    return [(n, np.degrees(w)) for n, w in out]


def connect(unit: str = "degrees"):
    """The follower, straight on its serial port (Studio's robot closed).
    ``unit``: degrees, or normalized as Studio and its policies use."""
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
        unit=unit,
    )
    robot.connect()
    return robot


def run(robot, waypoints: list[tuple[str, np.ndarray]]) -> None:
    """Move through the waypoints; squeeze before, open at ``drop``."""
    q = np.asarray(robot.get_observation().joint_positions, float)

    def go(target: np.ndarray) -> None:
        nonlocal q
        for setpoint in min_jerk(q, target):
            robot.send_action(setpoint.astype(np.float32))
            time.sleep(1 / RATE_HZ)
        q = target

    def gripper() -> float:
        return float(robot.get_observation().joint_positions[5])

    names = [n for n, _ in waypoints]
    if "drop" in names:
        print("-> squeeze")
        go(np.append(q[:5], GRIP_SQUEEZE))
        time.sleep(GRIP_SETTLE_S)
        held = gripper()
        print(f"   gripper at {held:.1f}")
        if held < EMPTY_BELOW:
            print("   nothing held: going home only")
            waypoints = waypoints[-3:]  # home, roll, rest
    for name, arm in waypoints:
        print("->", name)
        go(np.append(arm, VLA_REST_DEG[5] if name == "rest" else q[5]))
        if name == "drop":
            print("-> open")
            go(np.append(arm, GRIPPER_OPEN))
            time.sleep(OPEN_SETTLE_S)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--go", action="store_true", help="move the arm")
    ap.add_argument("--bin", choices=("good", "bad"), help="skip verdict()")
    ap.add_argument(
        "--rescan", action="store_true", help="bins moved: find them again"
    )
    ap.add_argument("--home", action="store_true", help="only go home")
    args = ap.parse_args()

    if args.home:
        bin_name = None
    elif args.bin:
        bin_name = args.bin
    else:
        bin_name = "good" if verdict() else "bad"
    spots = load_spots(args.rescan)
    missing = {bin_name, PICK} - set(spots) - {None}
    if missing:
        print(f"{missing} not known: run with --rescan, all in view")
        return 1
    kin = Kinematics()
    robot = connect() if args.go else None
    try:
        q = (
            np.asarray(robot.get_observation().joint_positions, float)
            if robot
            else np.append(REST_SEED_DEG, 0)
        )
        waypoints = plan(kin, q, spots, bin_name)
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
