# Camera calibration (ChArUco + hand-eye)

Puts all 3 cameras in the SO-101 base frame with one ChArUco board on the
table. Gripper cam: lens + hand-eye with `cv2.calibrateRobotWorldHandEye`
(solves gripper->cam and board->base together). D415s (overhead, inspect):
board PnP, then chained through board->base.

## Board

ChArUco `DICT_6X6_250`, 10x7 squares, 25 mm squares, 18 mm markers, printed
on A4 at 100 %. Check one square with a ruler. Tape it flat on the table.

## Run

Needs `cv2.aruco`, `pyrealsense2`, and `physicalai_so101_plugin`,
which are in the Studio venv, not in pixi. Stop Studio first (it
holds the arm ports and cameras). From `code/`:

```
PY=~/physical-ai-studio/application/backend/.venv/bin/python
$PY -m shalemaro.perception.calib.calib check        # cams see board? no arm
$PY -m shalemaro.perception.calib.calib capture      # moves the arm
$PY -m shalemaro.perception.calib.calib capture --auto
$PY -m shalemaro.perception.calib.calib solve [run_dir]  # default: latest
```

- `capture`: the follower follows the leader arm. SPACE saves a pose (hold
  still), q quits. `--auto` saves when the arm is still ~1 s in a new pose.
  Ctrl+C / q releases torque: keep a hand under the arm. Aim for ~15 poses
  with the board in the gripper cam, plus 2 with the arm out of the way.
- No `DISPLAY`: headless, keys from the terminal, preview written to
  `preview.jpg`.
- Output goes to `$SHALEMARO_DATA_DIR/calib/` (default `data/calib/`):
  `runs/<timestamp>/` with PNGs, `joints.json`, `intrinsics.json`, and after
  `solve` `calib.json` + `overlay/` (red circle = FK gripper point, must sit
  on the gripper tip).
- Paths: `CALIB_STUDIO_DB` (Studio sqlite, for arm ports and calibration),
  `CALIB_URDF` (SO-101 follower URDF). Defaults point to the station.
- Joints: Studio degrees, converted to URDF radians (0 = calib range
  midpoint).

## Output (`calib.json`)

4x4 matrices in metres, base frame = SO-101 `base_link`:

- `board_in_base`: T_base_board
- `gripper`: `K`, `dist`, `cam_in_gripper_frame` (T_gripper_cam, gripper =
  `fk_link` `gripper_frame_link`), `fk_error_px`
- `overhead`, `inspect`: `K`, `dist` (RealSense factory), `cam_in_base`
  (T_base_cam)

## Latest result

`calib_20261206.json` (6 Dec 2026, 00:34):

- Gripper lens reprojection 1.5 px; hand-eye 24 px (~1 cm) between the
  board predicted from FK and the board seen
- Gripper cam at (-16, 81, -70) mm in the gripper frame
- Overhead cam at (575, -138, 555) mm, inspect cam at (373, -194, 78) mm in
  the base frame

## Weak spot

Wrist roll barely varied across poses, so the hand-eye rotation about the
roll axis is poorly constrained. Next capture: vary wrist roll on purpose.
