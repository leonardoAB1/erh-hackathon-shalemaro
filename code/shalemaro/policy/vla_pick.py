"""Run a VLA pick model on the arm without Studio's server.

Loads the model's OpenVINO export, opens the three cameras and the arm
itself, and plays each action chunk at 30 Hz the way Studio's inference
does. Stops when you press Enter (the arm holds where it is) or after
``MAX_S``.

Run from ``code/`` with Studio's python, Studio's robot page closed::

    python -m shalemaro.policy.vla_pick                 # smolvla-ft2
    python -m shalemaro.policy.vla_pick --model <id>    # another model

Ctrl+C stops the arm and releases torque (the arm drops: hold it).
"""

import argparse
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from shalemaro.policy.place_bin import connect

MODELS = Path.home() / "shalemaro-data/studio/models"
DEFAULT_MODEL = "24d19d04-206f-479e-af51-0746bf621520"
"""smolvla-ft2."""
TASK = "pick up the lego brick"
RATE_HZ = 30
PLAY_FRACTION = 0.8
"""Share of each chunk played before the next inference (Studio: 0.2)."""
MAX_S = 40.0
READ_TIMEOUT_S = 2.0
REALSENSE = "physicalai.capture.RealSenseCamera"
UVC = "physicalai.capture.UVCCamera"
CAMERAS: dict[str, tuple[str, dict[str, Any]]] = {
    "images.overhead cam": (REALSENSE, {"serial_number": "243622060230"}),
    "images.inspect camera": (REALSENSE, {"serial_number": "243622060154"}),
    "images.gripper": (
        UVC,
        {
            "device": {
                "bus": "usb-0000:00:14.0-3.3",
                "index": 10,
                "sensor": "",
                "serial": "SN0001",
            },
            "width": 800,
            "height": 600,
        },
    ),
}
"""Model input to camera, as in Studio's project cameras (6 Dec)."""
REALSENSE_ARGS = {"width": 640, "height": 480, "enable_depth": True}
FPS = 30


def open_cameras() -> dict[str, Any]:
    """One shared camera per model input: joins a running publisher (for
    example Studio's) or starts its own."""
    from physicalai.capture import ColorMode, SharedCamera
    from physicalai.config import Config

    cameras = {}
    for name, (class_path, args) in CAMERAS.items():
        extra = REALSENSE_ARGS if class_path == REALSENSE else {}
        config = Config(class_path, {**extra, **args, "fps": FPS})
        camera = SharedCamera(camera=config, color_mode=ColorMode.RGB)
        camera.connect()
        cameras[name] = camera
    return cameras


def observation(robot: Any, cameras: dict[str, Any]) -> dict[str, Any]:
    """What Studio's model worker sends: state, RGB frames, task."""
    state = np.asarray(robot.get_observation().joint_positions, np.float32)
    obs: dict[str, Any] = {"state": state[np.newaxis], "task": [TASK]}
    for name, camera in cameras.items():
        frame = camera.read(timeout=READ_TIMEOUT_S)
        obs[name] = np.asarray(frame.data)[np.newaxis]
    return obs


def pick(
    robot: Any, cameras: dict[str, Any], model: Any, stop: threading.Event
) -> None:
    """Infer a chunk, play most of it, repeat until ``stop`` or MAX_S."""
    model.reset()
    end = time.monotonic() + MAX_S
    while not stop.is_set() and time.monotonic() < end:
        chunk = np.asarray(
            model.predict_action_chunk(observation(robot, cameras))
        )
        actions = chunk.reshape(-1, chunk.shape[-1])
        for action in actions[: max(1, int(len(actions) * PLAY_FRACTION))]:
            if stop.is_set():
                break
            robot.send_action(action.astype(np.float32))
            time.sleep(1 / RATE_HZ)


def load_model(model_id: str) -> Any:
    from physicalai.inference import InferenceModel

    export = MODELS / model_id / "exports/openvino"
    return InferenceModel(export, backend="openvino", device="GPU")


def run(model: Any, robot: Any, cameras: dict[str, Any]) -> None:
    """One pick, Enter to stop. ``robot`` connected with
    ``unit="normalized"``, as the model was trained."""
    stop = threading.Event()
    threading.Thread(
        target=lambda: (input("Picking: Enter stops\n"), stop.set()),
        daemon=True,
    ).start()
    try:
        pick(robot, cameras, model, stop)
    except KeyboardInterrupt:
        robot._set_torque(enabled=False)
        robot.torque_on_disconnect = False
        print("stopped, torque off")
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Studio model id")
    args = ap.parse_args()
    model = load_model(args.model)
    robot = connect("normalized")
    cameras = open_cameras()
    try:
        run(model, robot, cameras)
    finally:
        for camera in cameras.values():
            camera.disconnect()
        robot.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
