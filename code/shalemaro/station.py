"""The real station: the cell and skills behind the HMI.

Wires what the other modules provide into one ``Orchestrator``:

- Cameras are Studio's shared-memory streams. A depth tap reads the
  overhead RealSense depth from the same stream.
- Survey: tags, the black square and blocks from the overhead frame
  (``perception.survey``).
- Identify and inspect: the inspect camera through the detector
  (``detect.cell_parts.Inspector``), device switchable live.
- Motion: one Studio runtime session. The learned pick (ACT or a VLA)
  runs as a Studio model; the IK pick, IK place and taught poses go
  through Studio's joint-targets control (``scripts/patch_studio_targets.py``).
- The emergency stop closes the session: the arm holds with torque on.

A pose not yet taught, or a missing calibration, does not stop the HMI:
the motion step that needs it fails with a reason and the run holds with
an alarm, so cameras, survey and detector can be checked first.
"""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from shalemaro.config import CellConfig
from shalemaro.contracts import DeviceHealth, FailReason, Health, Strategy
from shalemaro.fsm import Step
from shalemaro.models import (
    Factory,
    Kind,
    ModelError,
    ModelSpec,
    Registry,
    RegistryDetector,
    Task,
)
from shalemaro.orchestrator import (
    CycleRecord,
    Orchestrator,
    Survey,
    Timing,
)
from shalemaro.skills import CycleContext, SkillStatus, failed

STUDIO_SECTION = "studio"
DEFAULT_PROJECT = "erh-2026"
DEFAULT_ENVIRONMENT = "shalemaro-data"
DEFAULT_PICK_TASK = "pick up the lego brick"
CONNECT_TIMEOUT_S = 10.0
LOAD_TIMEOUT_S = 120.0
DEPTH_RETRY_S = 2.0
DEPTH_READ_TIMEOUT_S = 2.0
SURVEY_FRESH_S = 1.0
"""A depth image older than this is not paired with the colour frame."""
CAMERA_SAVE_SHIFT_M = 0.002
"""Save the overhead camera pose when it moved more than this."""


class StationError(RuntimeError):
    """The station cannot start; the message says what to do."""


@dataclass(frozen=True)
class StudioSettings:
    host: str
    project: str
    environment: str
    pick_model: str | None
    """Name or id of the learned pick model in Studio; None = IK only."""
    pick_task: str
    pick_device: str
    backend: str

    @classmethod
    def from_config(cls, raw: dict) -> "StudioSettings":
        from shalemaro.policy.studio import DEFAULT_BACKEND, DEFAULT_HOST

        section = raw.get(STUDIO_SECTION, {})
        return cls(
            host=section.get("host", DEFAULT_HOST),
            project=section.get("project", DEFAULT_PROJECT),
            environment=section.get("environment", DEFAULT_ENVIRONMENT),
            pick_model=section.get("pick_model"),
            pick_task=section.get("pick_task", DEFAULT_PICK_TASK),
            pick_device=section.get("pick_device", "GPU"),
            backend=section.get("backend", DEFAULT_BACKEND),
        )


class DepthTap:
    """Latest aligned depth of one RealSense from Studio's stream.

    Same subscriber as the depth recorder; Studio's camera must output
    ``both`` (colour and depth).
    """

    def __init__(self, serial: str) -> None:
        self.serial = serial
        self.depth: np.ndarray | None = None
        self.time = 0.0
        self.error = ""
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name=f"depth-{serial}", daemon=True
        )

    def start(self) -> "DepthTap":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def latest(self, max_age_s: float = SURVEY_FRESH_S) -> np.ndarray | None:
        if self.depth is None or time.monotonic() - self.time > max_age_s:
            return None
        return self.depth

    def _run(self) -> None:
        from shalemaro.perception.depth_recorder import make_subscriber

        while not self._stop.is_set():
            try:
                camera = make_subscriber(self.serial)
                camera.connect(timeout=DEPTH_RETRY_S)
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as error:  # noqa: BLE001
                self.error = f"waiting for Studio ({type(error).__name__})"
                time.sleep(DEPTH_RETRY_S)
                continue
            self.error = ""
            try:
                while not self._stop.is_set():
                    camera.read(timeout=DEPTH_READ_TIMEOUT_S)
                    if camera.latest_depth is not None:
                        self.depth = np.asarray(camera.latest_depth)
                        self.time = time.monotonic()
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as error:  # noqa: BLE001
                self.error = f"lost ({type(error).__name__})"
            finally:
                try:
                    camera.disconnect()
                except BaseException:  # noqa: BLE001, S110
                    pass


@dataclass
class UnavailableSkill:
    """Stands in for a skill that cannot run yet; fails with the reason."""

    name: str
    why: str
    strategy: Strategy = Strategy.TAUGHT
    device: str = "CPU"

    def start(self, ctx: CycleContext) -> None:
        pass

    def poll(self) -> SkillStatus:
        return failed(FailReason.ERROR, self.why)

    def cancel(self) -> None:
        pass


class StationCell:
    """The ``Cell`` of the real station."""

    def __init__(
        self,
        config: CellConfig,
        overhead: Any,
        depth: DepthTap | None,
        inspector: Any,
        session: Any,
        gripper_empty: float,
    ) -> None:
        from shalemaro.perception import handeye, survey
        from shalemaro.perception.intrinsics import load_intrinsics

        self.config = config
        self.overhead = overhead
        self.depth = depth
        self.inspector = inspector
        self.session = session
        self.gripper_empty = gripper_empty
        self.intrinsics = load_intrinsics(config, "overhead")
        self.calibration = handeye.load()
        self.reference = survey.load_depth_reference(config)
        self.last_result: Any = None
        self._saved_cam: np.ndarray | None = None

    def _moved(self, T_world_cam: np.ndarray) -> bool:
        """The camera pose changed enough to be worth saving."""
        if self._saved_cam is None:
            return True
        shift = np.linalg.norm(T_world_cam[:3, 3] - self._saved_cam[:3, 3])
        return bool(shift > CAMERA_SAVE_SHIFT_M)

    def survey(self) -> Survey:
        from shalemaro.perception import handeye
        from shalemaro.perception.survey import (
            WORLD_FROM_CAMERA,
            analyse_frame,
        )

        color = self.overhead.latest()
        if color is None:
            raise RuntimeError("no overhead frame from Studio")
        depth = self.depth.latest() if self.depth is not None else None
        result = analyse_frame(
            color,
            depth,
            self.intrinsics,
            self.config,
            self.calibration,
            self.reference,
        )
        self.last_result = result
        T_world_cam = result.T_world_cam
        from_area = result.world_source != WORLD_FROM_CAMERA
        if depth is not None and T_world_cam is not None and from_area:
            calibration = self.calibration or handeye.Calibration()
            self.calibration = handeye.with_camera(
                calibration, "overhead", T_world_cam
            )
            if self._moved(T_world_cam):
                handeye.save(self.calibration)
                self._saved_cam = T_world_cam
        return result.survey

    def holding_block(self) -> bool:
        from shalemaro.policy.arm import JOINTS

        joints = self.session.joints
        if not joints:
            raise RuntimeError("no joint state from Studio")
        return joints[JOINTS[-1]] > self.gripper_empty

    def identify(self) -> str | None:
        return self.inspector.identify()

    def inspect(self, brick: str | None) -> Any:
        return self.inspector.inspect(brick)

    def emergency_stop(self) -> None:
        from shalemaro.policy.studio import emergency_stop

        emergency_stop(self.session)


def _connect(settings: StudioSettings) -> tuple[Any, str]:
    """A Studio session with the environment loaded, and the project id."""
    from shalemaro.policy.studio import (
        StudioSession,
        environment_draft,
        find_named,
        list_environments,
        list_projects,
    )

    try:
        project = find_named(list_projects(settings.host), settings.project)
        environment = find_named(
            list_environments(project["id"], settings.host),
            settings.environment,
        )
    except OSError as error:
        raise StationError(
            f"Studio is not reachable at {settings.host}: start it with "
            f"scripts/studio.sh ({error})"
        ) from error
    session = StudioSession(settings.host)
    session.connect(str(project["id"]))
    loaded = session.load_environment(environment_draft(environment, False))
    if not loaded.wait(LOAD_TIMEOUT_S) or loaded.failed:
        session.close()
        raise StationError(
            "Studio did not load the environment "
            f"{settings.environment!r}: {loaded.error_text or 'timeout'}. "
            "Close any Studio page that holds a session on the robot."
        )
    return session, str(project["id"])


def _pose(raw: dict, name: str) -> tuple[dict[str, float] | None, str]:
    from shalemaro.policy.joints import load_pose

    try:
        return load_pose(raw, name), ""
    except (KeyError, ValueError) as error:
        return None, str(error)


def model_factories(
    settings: StudioSettings,
    session: Any,
    project_id: str,
    raw: dict,
    inspect_pose: dict[str, float] | None,
    loads: dict[Task, Any],
) -> dict[Kind, Factory]:
    """How the station builds each kind of model. A Studio policy starts
    loading on its device at once (``prepare``); its pending load goes to
    ``loads`` so the caller can wait for it."""
    from shalemaro.detect.cell_parts import (
        CAMERA,
        InspectSettings,
        fusion_detector,
    )

    inspect = InspectSettings.from_config(raw)

    def studio(spec: ModelSpec) -> Any:
        from shalemaro.policy.studio import find_named, list_models
        from shalemaro.policy.studio_skill import ActPolicySkill, PoseReached

        options = spec.options
        model = find_named(
            list_models(project_id, settings.host),
            str(options.get("studio_name", spec.name)),
        )
        done = (
            PoseReached(inspect_pose)
            if inspect_pose and spec.task is Task.PICK
            else None
        )
        skill = ActPolicySkill(
            session=session,
            model_id=str(model["id"]),
            name=spec.name,
            task=str(options.get("prompt", settings.pick_task)),
            device=spec.device,
            done=done,
            backend=str(options.get("backend", settings.backend)),
        )
        loads[spec.task] = skill.prepare()
        return skill

    def openvino(spec: ModelSpec) -> Any:
        from shalemaro.detect.anomalib_ov import OpenVinoDetector

        options = spec.options
        models_dir = options.get("models_dir")
        return OpenVinoDetector(
            Path(models_dir).expanduser() if models_dir else None,
            camera=str(options.get("camera", CAMERA)),
            device=spec.device,
            precision=str(options.get("precision", inspect.precision)),
            model=str(options.get("model", spec.name)),
            default_brick=options.get("default_brick", inspect.default_brick),
        )

    def fusion(spec: ModelSpec) -> Any:
        options = spec.options
        detector = fusion_detector(
            InspectSettings(
                fusion_config=options.get("config"),
                fusion_stream=str(options.get("stream", "inspection")),
            )
        )
        if not detector.set_device(spec.device):
            raise ModelError(f"fusion cannot run on {spec.device}")
        return detector

    return {Kind.STUDIO: studio, Kind.OPENVINO: openvino, Kind.FUSION: fusion}


def _initial_pick(registry: Registry, loads: dict[Task, Any]) -> None:
    """Load the active pick policy before the HMI opens, as before."""
    if not registry.is_learned(Task.PICK):
        return
    spec = registry.active(Task.PICK)
    try:
        registry.get(Task.PICK)
    except ModelError as error:
        raise StationError(str(error)) from error
    pending = loads.get(Task.PICK)
    if pending is not None and (
        not pending.wait(LOAD_TIMEOUT_S) or pending.failed
    ):
        raise StationError(
            f"Studio could not load {spec.name} on {spec.device}: "
            f"{pending.error_text or 'timeout'}"
        )


def build_station(
    config: CellConfig,
    cameras: dict[str, Any],
    on_cycle: Callable[[CycleRecord], None],
    on_timing: Timing,
) -> Orchestrator:
    """The real cell and skills. Needs Studio running with the joint-targets
    patch applied, and a person at the station before any run starts."""
    from shalemaro.detect.anomalib_ov import draw_heatmap
    from shalemaro.detect.cell_parts import Inspector, InspectSettings
    from shalemaro.perception import handeye
    from shalemaro.perception.cameras import (
        INSPECT,
        OVERHEAD,
        OVERHEAD_SERIAL,
        add_overlay,
    )
    from shalemaro.perception.frames import invert
    from shalemaro.perception.survey import draw_overlay
    from shalemaro.policy.ik_skill import (
        IkPickSkill,
        IkPlaceSkill,
        TaughtPoseSkill,
    )
    from shalemaro.policy.joints import ArmJoints, GripperSettings
    from shalemaro.policy.kinematics import Kinematics
    from shalemaro.policy.monitors import stall_monitor
    from shalemaro.policy.studio_arm import StudioArm

    raw = config.raw
    settings = StudioSettings.from_config(raw)
    session, project_id = _connect(settings)
    arm = StudioArm(session)
    joints = ArmJoints.from_config(raw["arm"])
    gripper = GripperSettings.from_config(raw["arm"])
    kinematics = Kinematics()
    calibration = handeye.load()
    T_base_world = (
        invert(calibration.T_world_base)
        if calibration is not None and calibration.T_world_base is not None
        else None
    )
    inspect_pose, inspect_why = _pose(raw, "inspect")
    home_pose, home_why = _pose(raw, "home")

    if inspect_pose is None:
        ik_pick: Any = UnavailableSkill("ik_pick", inspect_why, Strategy.IK)
    elif T_base_world is None:
        ik_pick = UnavailableSkill(
            "ik_pick",
            "no hand-eye calibration: run the corner calibration first",
            Strategy.IK,
        )
    else:
        ik_pick = IkPickSkill(
            arm, kinematics, joints, inspect_pose, T_base_world, gripper
        )
    if T_base_world is None:
        ik_place: Any = UnavailableSkill(
            "ik_place", "no hand-eye calibration", Strategy.IK
        )
    else:
        ik_place = IkPlaceSkill(arm, kinematics, joints, T_base_world, gripper)
    home: Any = (
        TaughtPoseSkill("home", home_pose, arm)
        if home_pose is not None
        else UnavailableSkill("taught_home", home_why)
    )
    loads: dict[Task, Any] = {}
    registry = Registry(
        config.models,
        config.active_models,
        model_factories(
            settings, session, project_id, raw, inspect_pose, loads
        ),
    )
    _initial_pick(registry, loads)

    inspect_settings = InspectSettings.from_config(raw)
    if registry.active(Task.ANOMALY).kind is Kind.FUSION:
        inspect_settings.isolate = False  # YOLO finds the brick in the ROI
    inspector = Inspector(
        cameras[INSPECT].latest, RegistryDetector(registry), inspect_settings
    )
    depth = DepthTap(
        raw.get("cameras", {}).get("overhead_serial", OVERHEAD_SERIAL)
    ).start()
    cell = StationCell(
        config, cameras[OVERHEAD], depth, inspector, session, gripper.empty
    )

    def overhead_overlay(frame: np.ndarray) -> np.ndarray:
        if cell.last_result is None:
            return frame
        return draw_overlay(frame, cell.last_result)

    def inspect_overlay(frame: np.ndarray) -> np.ndarray:
        crop, result = inspector.last_crop, inspector.last_result
        if crop is None or result is None:
            return frame
        return paste_crop(frame, draw_heatmap(crop, result), inspector)

    add_overlay(OVERHEAD, overhead_overlay)
    add_overlay(INSPECT, inspect_overlay)

    orchestrator = Orchestrator(
        config,
        cell,
        {
            Step.PICK: (registry.cached(Task.PICK), ik_pick),
            Step.PLACE: (None, ik_place),
            Step.HOME: (None, home),
        },
        on_cycle=on_cycle,
        on_timing=on_timing,
        on_set_device=lambda _model, device: inspector.set_device(device),
        registry=registry,
    )
    orchestrator.supervisor.monitors.append(stall_monitor(arm))
    orchestrator.devices = station_health(session, depth, calibration)
    return orchestrator


def paste_crop(
    frame: np.ndarray, crop: np.ndarray, inspector: Any
) -> np.ndarray:
    """The drawn crop back into the frame at the inspector's ROI."""
    roi = getattr(getattr(inspector, "settings", None), "roi", None)
    if roi is None:
        if crop.shape == frame.shape:
            return crop
        return frame
    x, y, width, height = roi
    if crop.shape[:2] != (height, width):
        return frame
    out = frame.copy()
    out[y : y + height, x : x + width] = crop
    return out


def station_health(
    session: Any, depth: DepthTap, calibration: Any
) -> list[DeviceHealth]:
    """NE 107 status of what the station needs, at start."""
    return [
        DeviceHealth(
            "studio",
            Health.OK if session.connected else Health.FAILURE,
            "session open" if session.connected else "no session",
        ),
        DeviceHealth(
            "depth",
            Health.CHECK if depth.error else Health.OK,
            depth.error or "overhead depth",
        ),
        DeviceHealth(
            "calibration",
            Health.OK
            if calibration is not None and calibration.T_world_base is not None
            else Health.MAINTENANCE,
            "hand-eye"
            if calibration is not None and calibration.T_world_base is not None
            else "run the corner calibration",
        ),
    ]
