"""Classical pick and place, run from the station.

Run with Studio's Python (it has the SO-101 driver, OpenCV, pyrealsense2),
from ``code/``, with Studio's camera feed open and no Studio session using
the arm::

    PY=~/physical-ai-studio/application/backend/.venv/bin/python
    PYTHONPATH=. $PY -m shalemaro.classical.pick detect
    PYTHONPATH=. $PY -m shalemaro.classical.pick teach
    PYTHONPATH=. $PY -m shalemaro.classical.pick run \\
        "pick the pink brick and put it in the green bin"            # dry
    PYTHONPATH=. $PY -m shalemaro.classical.pick run --execute "..."  # moves

``run`` without ``--execute`` moves nothing: it detects, plans and prints
every joint target. Ctrl+C during a real run stops the arm and releases
torque, so keep a hand near it.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

from shalemaro.bench.timing import step
from shalemaro.classical.detect import (
    Brick,
    detect_bricks,
    draw,
    workspace_mask,
)
from shalemaro.classical.instruction import parse_instruction
from shalemaro.classical.motion import GRIPPER, Arm, follower_config
from shalemaro.classical.pick_map import PickMap, Sample

DATA_DIR = Path(
    os.environ.get("SHALEMARO_DATA_DIR", Path.home() / "shalemaro-data")
)
MAP_FILE = DATA_DIR / "classical" / "pick_map.json"
DEBUG_IMAGE = DATA_DIR / "classical" / "last_detection.jpg"
HOME = "home"
BIN_PREFIX = "bin_"
GRIPPER_OPEN = 40.0
GRIPPER_CLOSED = 0.0
# A closed gripper reading this far above the closed command is held open
# by a brick.
GRASP_MIN_GAP = 3.0
MAX_ATTEMPTS = 3
APPROACH_SPEED_DPS = 30.0


def save_debug(rgb: np.ndarray, bricks: list[Brick]) -> None:
    import cv2

    DEBUG_IMAGE.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(DEBUG_IMAGE), draw(rgb, bricks))


def detect_once(source: str) -> tuple[np.ndarray, list[Brick]]:
    from shalemaro.classical.camera import Overhead

    with Overhead(source) as cam:
        rgb, depth = cam.grab()
    with step("brick_detect", device="CPU"):
        bricks = detect_bricks(rgb, depth, workspace_mask(rgb))
    save_debug(rgb, bricks)
    return rgb, bricks


def cmd_detect(args: argparse.Namespace) -> None:
    _, bricks = detect_once(args.camera)
    for i, b in enumerate(bricks):
        print(
            f"{i}: {b.color:6s} at ({b.center[0]:.0f}, {b.center[1]:.0f}) "
            f"yaw {b.yaw_deg:5.1f} height {b.height_mm:.0f} mm "
            f"area {b.area_px} px"
        )
    print(f"{len(bricks)} bricks, image: {DEBUG_IMAGE}")


def cmd_teach(args: argparse.Namespace) -> None:
    pm = PickMap.load(MAP_FILE) if MAP_FILE.exists() else PickMap()
    arm = Arm(**follower_config(), dry_run=False)
    arm.connect()
    print("Torque OFF: support the arm, it is now moved by hand.")
    arm.set_torque(enabled=False)
    help_text = (
        "commands: sample | home | bin <name> | undo | list | sign | quit\n"
        "  sample: one brick in the square, arm out of view -> Enter,\n"
        "          then guide the jaws around the brick -> Enter,\n"
        "          then lift straight up ~8 cm -> Enter"
    )
    print(help_text)
    try:
        while True:
            cmd = input("teach> ").strip().split()
            if not cmd:
                continue
            if cmd[0] == "quit":
                break
            if cmd[0] == "home":
                pm.poses[HOME] = arm.state().tolist()
            elif cmd[0] == "bin" and len(cmd) == 2:
                pm.poses[BIN_PREFIX + cmd[1]] = arm.state().tolist()
            elif cmd[0] == "sample":
                teach_sample(pm, arm, args.camera)
            elif cmd[0] == "undo" and pm.samples:
                pm.samples.pop()
            elif cmd[0] == "sign":
                pm.roll_sign = -pm.roll_sign
            elif cmd[0] == "list":
                for s in pm.samples:
                    print(f"  px {np.round(s.pixel)} yaw {s.yaw_deg:.0f}")
                print(f"  poses: {sorted(pm.poses)}  sign {pm.roll_sign}")
            else:
                print(help_text)
                continue
            pm.save(MAP_FILE)
            print(f"  saved {len(pm.samples)} samples -> {MAP_FILE}")
    finally:
        input("Hold the arm, then press Enter to turn torque back on.")
        arm.set_torque(enabled=True)
        arm.close()


def teach_sample(pm: PickMap, arm: Arm, camera: str) -> None:
    input("  arm out of view, one brick in the square, Enter")
    _, bricks = detect_once(camera)
    if len(bricks) != 1:
        print(f"  need exactly 1 brick, saw {len(bricks)}: {DEBUG_IMAGE}")
        return
    brick = bricks[0]
    print(
        f"  {brick.color} at {np.round(brick.center)} yaw {brick.yaw_deg:.0f}"
    )
    input("  jaws around the brick, ready to close, Enter")
    grasp = arm.state().tolist()
    input("  lift straight up about 8 cm, Enter")
    hover = arm.state().tolist()
    pm.samples.append(Sample(brick.center, brick.yaw_deg, grasp, hover))


def choose(bricks: list[Brick], color: str | None, pm: PickMap) -> Brick | None:
    """First brick of the asked colour inside the taught area."""
    for b in bricks:
        if (color is None or b.color == color) and pm.inside(b.center):
            return b
    return None


def cmd_run(args: argparse.Namespace) -> int:
    pm = PickMap.load(MAP_FILE)
    bins = [
        k.removeprefix(BIN_PREFIX) for k in pm.poses if k.startswith(BIN_PREFIX)
    ]
    color, bin_name = parse_instruction(args.instruction, bins)
    bin_name = bin_name or (bins[0] if len(bins) == 1 else None)
    if HOME not in pm.poses or bin_name is None:
        print(f"teach a home pose and name a bin; known bins: {bins}")
        return 1
    print(f"brick: {color or 'any'}  bin: {bin_name}")
    home = np.array(pm.poses[HOME])
    drop = np.array(pm.poses[BIN_PREFIX + bin_name])
    arm = Arm(**follower_config(), dry_run=not args.execute)
    arm.connect()
    started = time.perf_counter()
    try:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            arm.move_to(home)
            _, bricks = detect_once(args.camera)
            brick = choose(bricks, color, pm)
            if brick is None:
                seen = [b.color for b in bricks]
                print(f"no {color or ''} brick in the taught area; saw {seen}")
                return 1
            hover, grasp = pm.predict(
                brick.center, brick.yaw_deg, brick.is_square
            )
            print(
                f"attempt {attempt}: {brick.color} at "
                f"{np.round(brick.center)} yaw {brick.yaw_deg:.0f}"
            )
            hover[GRIPPER] = grasp[GRIPPER] = GRIPPER_OPEN
            arm.move_to(hover)
            arm.move_to(grasp, speed_dps=APPROACH_SPEED_DPS)
            arm.gripper(GRIPPER_CLOSED)
            held = (
                arm.dry_run
                or arm.state()[GRIPPER] > GRIPPER_CLOSED + GRASP_MIN_GAP
            )
            lift = hover.copy()
            lift[GRIPPER] = GRIPPER_CLOSED
            arm.move_to(lift, speed_dps=APPROACH_SPEED_DPS)
            if not held:
                print("  missed (gripper closed fully), retrying")
                arm.gripper(GRIPPER_OPEN)
                continue
            carry = drop.copy()
            carry[GRIPPER] = GRIPPER_CLOSED
            arm.move_to(carry)
            arm.gripper(GRIPPER_OPEN)
            arm.move_to(home)
            print(f"done in {time.perf_counter() - started:.1f} s")
            return 0
        print(f"gave up after {MAX_ATTEMPTS} attempts")
        return 1
    except KeyboardInterrupt:
        print("stopping: torque is released, hold the arm")
        arm.stop()
        return 130
    finally:
        arm.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--camera", choices=["studio", "direct"], default="studio"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("detect", help="detect bricks and save an image")
    sub.add_parser("teach", help="hand-guide the arm to build the pick map")
    run = sub.add_parser("run", help="pick and place one brick")
    run.add_argument("instruction")
    run.add_argument("--execute", action="store_true", help="really move")
    args = parser.parse_args()
    if args.cmd == "detect":
        cmd_detect(args)
    elif args.cmd == "teach":
        cmd_teach(args)
    else:
        sys.exit(cmd_run(args))


if __name__ == "__main__":
    main()
