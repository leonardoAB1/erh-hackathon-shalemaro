"""Calibrate all 3 cameras to the SO-101 base with one ChArUco board.

Board: DICT_6X6, 10x7 squares, 25 mm squares, 18 mm markers (A4 print).
Stop Studio first (it holds the arm ports and cameras).
Run from code/ with the Studio venv python (see README.md):

  python -m shalemaro.perception.calib.calib check    # cams see board?
  python -m shalemaro.perception.calib.calib capture  # SPACE save, q quit
  python -m shalemaro.perception.calib.calib capture --auto  # still ~1 s
  python -m shalemaro.perception.calib.calib solve [run_dir]
"""

import json
import os
import select
import sqlite3
import sys
import termios
import time
import tty
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
OUT = Path(os.environ.get("SHALEMARO_DATA_DIR", REPO_ROOT / "data")) / "calib"
DB = Path(
    os.environ.get(
        "CALIB_STUDIO_DB",
        Path.home() / "shalemaro-data/studio/data/physicalai.db",
    )
)
URDF = Path(
    os.environ.get(
        "CALIB_URDF",
        Path.home() / "physical-ai-studio/application/backend/.venv/lib"
        "/python3.13/site-packages/urdf/so101-follower/so101_follower.urdf",
    )
)
REALSENSE = {"overhead": "243622060230", "inspect": "243622060154"}
GRIPPER_DEV = (
    "/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-1080p-S1_SN0001-video-index0"
)
ARM_JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]
EE_LINK = "gripper_frame_link"
MIN_CORNERS = 8

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
BOARD = cv2.aruco.CharucoBoard((10, 7), 0.025, 0.018, DICT)
DETECTOR = cv2.aruco.CharucoDetector(BOARD)


# ---------- math ----------
def T(R=None, t=(0, 0, 0)):
    M = np.eye(4)
    M[:3, :3] = np.eye(3) if R is None else R
    M[:3, 3] = np.ravel(t)
    return M


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = (
        np.cos(r),
        np.sin(r),
        np.cos(p),
        np.sin(p),
        np.cos(y),
        np.sin(y),
    )
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def load_chain():
    """Joints from base_link to EE_LINK as (name, origin 4x4, axis)."""
    joints = {
        j.find("child").get("link"): j
        for j in ET.parse(URDF).getroot().findall("joint")
    }
    chain, link = [], EE_LINK
    while link in joints:
        j = joints[link]
        o = j.find("origin")
        xyz = [float(v) for v in o.get("xyz", "0 0 0").split()]
        ang = [float(v) for v in o.get("rpy", "0 0 0").split()]
        ax = j.find("axis")
        axis = (
            np.array([float(v) for v in ax.get("xyz").split()])
            if ax is not None
            else np.zeros(3)
        )
        chain.append((j.get("name"), T(rpy(*ang), xyz), axis))
        link = j.find("parent").get("link")
    return chain[::-1]


CHAIN = load_chain()


def fk(deg):
    """Base -> gripper_frame_link.

    deg = 5 arm joints in Studio degrees (0 = URDF zero).
    """
    q = dict(zip(ARM_JOINTS, np.radians(deg[:5]), strict=True))
    M = np.eye(4)
    for name, origin, axis in CHAIN:
        M = M @ origin
        if name in q:
            M = M @ T(cv2.Rodrigues(axis * q[name])[0])
    return M


def detect(img, K=None, dist=None):
    """ChArUco corners; with K also board pose T_cam_board.

    None if too few corners.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cc, ci, _, _ = DETECTOR.detectBoard(gray)
    if ci is None or len(ci) < MIN_CORNERS:
        return None
    obj, imgp = BOARD.matchImagePoints(cc, ci)
    out = {"obj": obj, "img": imgp, "n": len(ci)}
    if K is not None:
        ok, rv, tv = cv2.solvePnP(obj, imgp, K, dist)
        out["T"] = T(cv2.Rodrigues(rv)[0], tv)
    return out


# ---------- hardware ----------
class Cameras:
    def __init__(self):
        import pyrealsense2 as rs

        self.pipes, self.intr = {}, {}
        for name, serial in REALSENSE.items():
            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            pipe = rs.pipeline()
            prof = pipe.start(cfg)
            i = (
                prof.get_stream(rs.stream.color)
                .as_video_stream_profile()
                .get_intrinsics()
            )
            self.intr[name] = {
                "K": [[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]],
                "dist": list(i.coeffs),
            }
            self.pipes[name] = pipe
        self.cap = cv2.VideoCapture(GRIPPER_DEV, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)
        for _ in range(15):
            self.grab()

    def grab(self):
        out = {
            n: np.asanyarray(
                p.wait_for_frames().get_color_frame().get_data()
            ).copy()
            for n, p in self.pipes.items()
        }
        for _ in range(2):  # drop buffered frames
            self.cap.grab()
        out["gripper"] = self.cap.read()[1]
        return out

    def close(self):
        for p in self.pipes.values():
            p.stop()
        self.cap.release()


def arm(name, role):
    from physicalai_so101_plugin import SO101

    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as con:
        p = json.loads(
            con.execute(
                "select payload from project_robots where name=?", (name,)
            ).fetchone()[0]
        )
    r = SO101(
        port=p["connection_string"],
        calibration=p["calibration"],
        role=role,
        unit="degrees",
    )
    r.connect()
    return r


def joints(r):
    return np.asarray(r.get_observation().joint_positions, float)


def preview(frames, dets):
    tiles = []
    for name, img in frames.items():
        v = cv2.resize(img, (480, 360))
        d = dets.get(name)
        cv2.putText(
            v,
            f"{name}: {d['n'] if d else 0}",
            (10, 30),
            0,
            0.9,
            (0, 255, 0) if d else (0, 0, 255),
            2,
        )
        tiles.append(v)
    if HEADLESS:
        global _last_jpg
        if (
            time.time() - _last_jpg > 0.5
        ):  # open preview.jpg in VS Code, it refreshes
            OUT.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(OUT / "preview.jpg"), np.hstack(tiles))
            _last_jpg = time.time()
        print(
            "\r"
            + "  ".join(
                f"{n}: {dets[n]['n'] if dets.get(n) else 0:2d}" for n in frames
            ),
            end="",
            flush=True,
        )
    else:
        cv2.imshow("calib", np.hstack(tiles))


HEADLESS = not os.environ.get("DISPLAY")
_last_jpg = 0.0


def key():
    """Last pressed key (cv2 window, or terminal if headless), 255 if none."""
    if not HEADLESS:
        return cv2.waitKey(1) & 0xFF
    if select.select([sys.stdin], [], [], 0)[0]:
        return ord(sys.stdin.read(1))
    return 255


# ---------- commands ----------
def check():
    cams = Cameras()
    print("q to quit")
    try:
        while True:
            f = cams.grab()
            preview(f, {n: detect(i) for n, i in f.items()})
            if key() == ord("q"):
                break
    finally:
        cams.close()


def capture(auto=False):
    run = OUT / "runs" / time.strftime("%Y%m%d_%H%M%S")
    run.mkdir(parents=True)
    cams = Cameras()
    (run / "intrinsics.json").write_text(json.dumps(cams.intr, indent=1))
    leader, follower = (
        arm("SO101 Leader", "leader"),
        arm("SO101 Follower", "follower"),
    )
    poses = []
    try:
        # ease follower onto the leader pose over 3 s
        q0, q1 = joints(follower), joints(leader)
        for s in np.linspace(0, 1, 90):
            follower.send_action((q0 + (q1 - q0) * s).astype(np.float32))
            time.sleep(1 / 30)
        print(
            f"saving to {run}\nSPACE = save pose (hold still), q = quit"
            + (
                "\nAUTO: saves by itself when the arm is still ~1 s"
                " in a new pose"
                if auto
                else ""
            )
        )
        hist, away = [], 0
        while True:
            ql = joints(leader)
            follower.send_action(ql.astype(np.float32))
            f = cams.grab()
            dets = {n: detect(i) for n, i in f.items()}
            preview(f, dets)
            k = key()
            if k == ord("q"):
                break
            hist = (hist + [ql[:5]])[-15:]  # ~1 s of leader readings
            still = len(hist) == 15 and np.ptp(hist, axis=0).max() < 1.0
            new = all(
                np.abs(ql[:5] - np.array(p[:5])).max() > 12 for p in poses
            )
            grip_ok = dets["gripper"] and dets["gripper"]["n"] >= 20
            fixed_ok = (
                not dets["gripper"]
                and away < 3
                and all(
                    dets[n] and dets[n]["n"] >= 30
                    for n in ("overhead", "inspect")
                )
            )
            if auto and still and new and (grip_ok or fixed_ok):
                away += bool(fixed_ok)
                hist = []
                k = ord(" ")
            if k == ord(" "):
                time.sleep(0.5)  # let the arm settle
                f, q = cams.grab(), joints(follower)
                i = len(poses)
                for n, img in f.items():
                    cv2.imwrite(str(run / f"{i:02d}_{n}.png"), img)
                poses.append(q.tolist())
                (run / "joints.json").write_text(json.dumps(poses))
                print(
                    f"\n*** SAVED pose {i + 1} ***  joints {np.round(q, 1)}\a"
                )
    finally:
        try:
            follower.send_action(joints(follower).astype(np.float32))
            time.sleep(0.3)
            follower.set_torque(
                enabled=False
            )  # arm drops: keep a hand under it
        finally:
            follower.disconnect()
            leader.disconnect()
            cams.close()
    print(f"{len(poses)} poses. Next: solve {run}")


def solve(run):
    run = Path(run)
    poses = [np.array(q) for q in json.loads((run / "joints.json").read_text())]
    intr = {
        n: (np.array(v["K"]), np.array(v["dist"]))
        for n, v in json.loads((run / "intrinsics.json").read_text()).items()
    }
    imgs = {
        n: [
            cv2.imread(str(run / f"{i:02d}_{n}.png")) for i in range(len(poses))
        ]
        for n in ["overhead", "inspect", "gripper"]
    }

    # 1. gripper camera lens
    dets = [detect(im) for im in imgs["gripper"]]
    ok = [i for i, d in enumerate(dets) if d]
    rms, K, dist, _, _ = cv2.calibrateCamera(
        [dets[i]["obj"] for i in ok],
        [dets[i]["img"] for i in ok],
        imgs["gripper"][0].shape[1::-1],
        None,
        None,
    )
    intr["gripper"] = (K, dist.ravel())
    print(f"gripper lens: {len(ok)} views, reprojection {rms:.2f} px")

    # 2. gripper camera hand-eye: solves board->base and camera->gripper
    wd = [(i, detect(imgs["gripper"][i], K, dist)) for i in ok]
    wd = [(i, d) for i, d in wd if d]
    cTw = [d["T"] for _, d in wd]
    gTb = [np.linalg.inv(fk(poses[i])) for i, _ in wd]
    Rbw, tbw, Rgc, tgc = cv2.calibrateRobotWorldHandEye(
        [m[:3, :3] for m in cTw],
        [m[:3, 3:] for m in cTw],
        [m[:3, :3] for m in gTb],
        [m[:3, 3:] for m in gTb],
    )
    T_board_base, T_cam_grip = T(Rbw, tbw), T(Rgc, tgc)
    T_base_board = np.linalg.inv(T_board_base)
    T_grip_cam = np.linalg.inv(T_cam_grip)
    err = []
    for (_, d), g in zip(wd, gTb, strict=True):
        P = T_cam_grip @ g @ T_base_board  # predicted T_cam_board
        pr = cv2.projectPoints(
            d["obj"], cv2.Rodrigues(P[:3, :3])[0], P[:3, 3], K, dist
        )[0]
        err.append(
            np.linalg.norm(
                pr.reshape(-1, 2) - d["img"].reshape(-1, 2), axis=1
            ).mean()
        )
    print(
        f"gripper hand-eye: {len(wd)} poses, board predicted from FK off"
        f" by {np.mean(err):.1f} px (median {np.median(err):.1f});"
        f" camera {np.round(T_grip_cam[:3, 3] * 1000, 1)} mm"
        " from gripper frame"
    )

    out = {
        "board_in_base": T_base_board.tolist(),
        "gripper": {
            "K": K.tolist(),
            "dist": dist.ravel().tolist(),
            "cam_in_gripper_frame": T_grip_cam.tolist(),
            "fk_link": EE_LINK,
            "fk_error_px": float(np.mean(err)),
        },
    }

    # 3. fixed cameras: one PnP over all views (board and camera both static)
    for n in ["overhead", "inspect"]:
        Kn, dn = intr[n]
        ds = [d for d in (detect(im) for im in imgs[n]) if d]
        if not ds:
            print(f"{n}: board never seen, skipped")
            continue
        okp, rv, tv = cv2.solvePnP(
            np.vstack([d["obj"] for d in ds]),
            np.vstack([d["img"] for d in ds]),
            Kn,
            dn,
        )
        T_base_cam = T_base_board @ np.linalg.inv(T(cv2.Rodrigues(rv)[0], tv))
        out[n] = {
            "K": Kn.tolist(),
            "dist": dn.tolist(),
            "cam_in_base": T_base_cam.tolist(),
        }
        print(
            f"{n}: camera at {np.round(T_base_cam[:3, 3] * 1000)} mm"
            " in base frame"
        )
        # overlay: FK gripper point in every view, must sit on the gripper tip
        T_cam_base = np.linalg.inv(T_base_cam)
        for i, im in enumerate(imgs[n]):
            p = (T_cam_base @ fk(poses[i]))[:3, 3]
            uv = cv2.projectPoints(
                p.reshape(1, 3), np.zeros(3), np.zeros(3), Kn, dn
            )[0].ravel()
            v = im.copy()
            cv2.drawFrameAxes(
                v,
                Kn,
                dn,
                cv2.Rodrigues((T_cam_base @ fk(poses[i]))[:3, :3])[0],
                p,
                0.03,
            )
            cv2.circle(v, tuple(int(x) for x in uv), 6, (0, 0, 255), 2)
            (run / "overlay").mkdir(exist_ok=True)
            cv2.imwrite(str(run / "overlay" / f"{i:02d}_{n}.png"), v)

    (run / "calib.json").write_text(json.dumps(out, indent=1))
    print(
        f"saved {run / 'calib.json'}; check {run / 'overlay'}:"
        " red circle = FK gripper point"
    )


def run_cmd(cmd):
    if cmd == "check":
        check()
    elif cmd == "capture":
        capture(auto="--auto" in sys.argv)
    elif cmd == "solve":
        solve(
            sys.argv[2] if len(sys.argv) > 2 else max((OUT / "runs").iterdir())
        )


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    old = (
        termios.tcgetattr(sys.stdin)
        if HEADLESS and sys.stdin.isatty()
        else None
    )
    if old:
        tty.setcbreak(sys.stdin)  # single keys without Enter
    try:
        run_cmd(cmd)
    finally:
        if old:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
