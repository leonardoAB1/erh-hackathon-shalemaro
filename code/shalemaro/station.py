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
- Known start poses: Home goes to ``[cycle] home_pose`` (neutral), and
  every motion skill first goes to its start pose (``start_pose`` of its
  candidate, else ``[cycle] start_pose``) unless it is already there or
  continues a handover (``policy.start_pose``). A pose not taught yet
  falls back to ``[cycle] fallback_pose`` (the VLA rest pose).

A pose not yet taught, or a missing calibration, does not stop the HMI:
the motion step that needs it fails with a reason and the run holds with
an alarm, so cameras, survey and detector can be checked first.
"""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from shalemaro.bench.scoreboard import Scoreboard
from shalemaro.bench.scoreboard import default_path as scores_path
from shalemaro.config import CellConfig, poses_path, read_poses, save_pose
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
from shalemaro.station_tests import StationBench

STUDIO_SECTION = "studio"
CAMERAS_SECTION = "cameras"
DEFAULT_PROJECT = "erh-2026"
DEFAULT_ENVIRONMENT = "shalemaro-data"
DEFAULT_PICK_TASK = "pick up the lego brick"
CONNECT_TIMEOUT_S = 10.0
LOAD_TIMEOUT_S = 120.0
DEPTH_RETRY_S = 2.0
DEPTH_READ_TIMEOUT_S = 2.0
SURVEY_FRESH_S = 1.0
"""A depth image older than this is not paired with the colour frame."""
GRIPPER_JOINT = "gripper.pos"
POSE_ERROR_CHECKS = 3
"""Gripper tag looks in a row that disagree with FK before IK takes
over: one bad detection is not enough."""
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
        reconnect: Callable[[], None] | None = None,
    ) -> None:
        from shalemaro.perception import handeye, survey
        from shalemaro.perception.intrinsics import load_intrinsics

        self.config = config
        self.overhead = overhead
        self.depth = depth
        self.inspector = inspector
        self.session = session
        self.gripper_empty = gripper_empty
        self.reconnect = reconnect
        self.intrinsics = load_intrinsics(config, "overhead")
        self.calibration_file = handeye.CalibrationFile()
        try:
            self.calibration = self.calibration_file.load()
        except ValueError:
            self.calibration = None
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
                self.calibration_file.save(self.calibration)
                self._saved_cam = T_world_cam
        return result.survey

    def holding_block(self) -> bool:
        from shalemaro.policy.arm import JOINTS

        joints = self.session.joints()
        if not joints:
            raise RuntimeError("no joint state from Studio")
        return joints[JOINTS[-1]] > self.gripper_empty

    def identify(self) -> str | None:
        return self.inspector.identify()

    def inspect(self, brick: str | None) -> Any:
        """The detector's result; for a brick with no model, an unsure
        result, so the operator is asked instead of faulting the run."""
        from shalemaro.detect.anomalib_ov import ModelNotFoundError

        try:
            return self.inspector.inspect(brick)
        except ModelNotFoundError:
            return no_model_result(brick)

    def emergency_stop(self) -> None:
        from shalemaro.policy.studio import emergency_stop

        emergency_stop(self.session)

    def reset(self) -> None:
        """After an emergency stop: open the Studio session again."""
        if self.session.connected or self.reconnect is None:
            return
        self.reconnect()


def find_environment(settings: StudioSettings) -> tuple[str, dict]:
    """The project id and the saved environment, over Studio's REST API."""
    from shalemaro.policy.studio import (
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
    return str(project["id"]), environment


def open_session(
    session: Any, project_id: str, environment: dict, name: str
) -> None:
    """Connect ``session`` and load the environment on it."""
    from shalemaro.policy.studio import environment_draft

    session.connect(project_id)
    loaded = session.load_environment(environment_draft(environment, False))
    if not loaded.wait(LOAD_TIMEOUT_S) or loaded.failed:
        session.close()
        raise StationError(
            f"Studio did not load the environment {name!r}: "
            f"{loaded.error_text or 'timeout'}. "
            "Close any Studio page that holds a session on the robot."
        )


def connect_studio(settings: StudioSettings) -> tuple[Any, str]:
    """A Studio session with the environment loaded, and the project id."""
    from shalemaro.policy.studio import StudioSession

    project_id, environment = find_environment(settings)
    session = StudioSession(settings.host)
    open_session(session, project_id, environment, settings.environment)
    return session, project_id


def _pose(raw: dict, name: str) -> tuple[dict[str, float] | None, str]:
    from shalemaro.policy.joints import load_pose

    try:
        return load_pose(raw, name), ""
    except (KeyError, ValueError) as error:
        return None, str(error)


Wrap = Callable[[Any, ModelSpec], Any]
"""Wraps a built motion skill, for example to start it from its pose."""


def model_factories(
    settings: StudioSettings,
    session: Any,
    project_id: str,
    raw: dict,
    inspect_pose: dict[str, float] | None,
    loads: dict[Task, Any],
    arm: Any = None,
    wrap: Wrap | None = None,
    home_pose: dict[str, float] | None = None,
) -> dict[Kind, Factory]:
    """How the station builds each kind of model. A Studio policy starts
    loading on its device at once (``prepare``); its pending load goes to
    ``loads`` so the caller can wait for it. A classical skill drives
    ``arm`` (the ``ArmCommander``). ``wrap`` goes around every motion
    skill (``StartPoseSkill``)."""
    from shalemaro.detect.cell_parts import (
        CAMERA,
        InspectSettings,
        fusion_detector,
    )

    inspect = InspectSettings.from_config(raw)

    def wrapped(skill: Any, spec: ModelSpec) -> Any:
        return wrap(skill, spec) if wrap is not None else skill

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
        driving = getattr(session, "driving", None)
        if not skill.loaded() and driving is not None and driving():
            # Studio loads only while the arm is held: after a block the
            # targets control still drives it (the market swaps here).
            if arm is not None:
                arm.hold()
            else:
                session.set_control(None)
        loads[spec.task] = skill.prepare()
        return wrapped(skill, spec)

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
                fusion_python=options.get("python"),
                fusion_backend=options.get("backend"),
            )
        )
        if not detector.set_device(spec.device):
            raise ModelError(f"fusion cannot run on {spec.device}")
        return detector

    def classical(spec: ModelSpec) -> Any:
        from shalemaro.policy.classical_skills import classical_skill

        if arm is None:
            raise ModelError(f"{spec.name}: no arm to drive")
        options = spec.options
        skill = classical_skill(
            str(options.get("skill", spec.name)),
            arm,
            raw.get("arm", {}),
            inspect_pose,
            options,
            home_pose,
        )
        return wrapped(skill, spec)

    return {
        Kind.STUDIO: studio,
        Kind.OPENVINO: openvino,
        Kind.FUSION: fusion,
        Kind.CLASSICAL: classical,
    }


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
    from shalemaro.detect.multicam import EXTRA_CAMERAS, MultiInspector
    from shalemaro.perception.cameras import (
        INSPECT,
        OVERHEAD,
        OVERHEAD_SERIAL,
        add_overlay,
        camera_serial,
    )
    from shalemaro.perception.frames import invert
    from shalemaro.perception.survey import draw_overlay
    from shalemaro.policy.ik_skill import IkPickSkill, IkPlaceSkill
    from shalemaro.policy.joints import (
        ArmJoints,
        GripperSettings,
        resolve_pose,
    )
    from shalemaro.policy.kinematics import Kinematics
    from shalemaro.policy.monitors import stall_monitor
    from shalemaro.policy.start_pose import NamedPoseSkill, StartPoseSkill
    from shalemaro.policy.studio import StudioSession
    from shalemaro.policy.studio_arm import StudioArm

    raw = config.raw
    settings = StudioSettings.from_config(raw)
    project_id, environment = find_environment(settings)
    session = StudioSession(settings.host)
    open_session(session, project_id, environment, settings.environment)
    arm = StudioArm(session)
    joints = ArmJoints.from_config(raw["arm"])
    gripper = GripperSettings.from_config(raw["arm"])
    kinematics = Kinematics()
    inspect_pose, inspect_why = _pose(raw, "inspect")

    def pose_source(name: str) -> Callable[[], dict[str, float] | None]:
        """The pose now: a pose saved from the HMI is used at once."""
        return lambda: resolve_pose(raw, name, config.fallback_pose)[0]

    home_pose = pose_source(config.home_pose)()

    def from_start_pose(skill: Any, name: str = "") -> Any:
        name = name or config.start_pose
        return StartPoseSkill(skill, name, pose_source(name), arm)

    def wrap(skill: Any, spec: ModelSpec) -> Any:
        return from_start_pose(skill, spec.start_pose)

    def ik_skills(calibration: Any) -> tuple[Any, Any]:
        """The IK pick and place for a calibration, or why not."""
        T_base_world = (
            invert(calibration.T_world_base)
            if calibration is not None and calibration.T_world_base is not None
            else None
        )
        if inspect_pose is None:
            pick: Any = UnavailableSkill("ik_pick", inspect_why, Strategy.IK)
        elif T_base_world is None:
            pick = UnavailableSkill(
                "ik_pick",
                "no hand-eye calibration: run the corner calibration first",
                Strategy.IK,
            )
        else:
            pick = from_start_pose(
                IkPickSkill(
                    arm,
                    kinematics,
                    joints,
                    inspect_pose,
                    T_base_world,
                    gripper,
                )
            )
        if T_base_world is None:
            place: Any = UnavailableSkill(
                "ik_place", "no hand-eye calibration", Strategy.IK
            )
        else:
            place = from_start_pose(
                IkPlaceSkill(arm, kinematics, joints, T_base_world, gripper)
            )
        return pick, place

    # the cell loads the calibration; use_calibration swaps these in
    ik_pick, ik_place = ik_skills(None)
    home = NamedPoseSkill(
        "home",
        pose_source(config.home_pose),
        arm,
        best_effort=True,
        fallback=pose_source(config.fallback_pose),
    )
    loads: dict[Task, Any] = {}
    registry = Registry(
        config.models,
        config.active_models,
        model_factories(
            settings,
            session,
            project_id,
            raw,
            inspect_pose,
            loads,
            arm,
            wrap,
            home_pose,
        ),
    )
    _initial_pick(registry, loads)

    def reconnect() -> None:
        open_session(session, project_id, environment, settings.environment)
        registry.release(Task.PICK)
        _initial_pick(registry, loads)

    inspect_settings = InspectSettings.from_config(raw)
    if registry.active(Task.ANOMALY).kind is Kind.FUSION:
        inspect_settings.isolate = False  # YOLO finds the brick in the ROI
    inspectors = {
        INSPECT: Inspector(
            cameras[INSPECT].latest,
            RegistryDetector(registry),
            inspect_settings,
        )
    }
    extra = inspect_settings.extra.get(EXTRA_CAMERAS, {})
    fusion_names = {
        spec.name
        for spec in registry.candidates(Task.ANOMALY)
        if spec.kind is Kind.FUSION
    }
    for camera, model in extra.items():
        try:
            detector = registry.build(Task.ANOMALY, str(model))
        except ModelError as error:
            raise StationError(f"inspect camera {camera}: {error}") from error
        # The [inspect] settings (isolate, frames, precision), but no ROI:
        # the ROI is the inspect camera's, and fusion and full-frame models
        # find the brick themselves. Fusion crops with YOLO, not isolate.
        camera_settings = replace(inspect_settings, roi=None)
        if str(model) in fusion_names:
            camera_settings.isolate = False
        inspectors[camera] = Inspector(
            cameras[camera].latest, detector, camera_settings
        )
    inspector = MultiInspector(inspectors)
    depth = DepthTap(
        camera_serial(raw.get(CAMERAS_SECTION), OVERHEAD, OVERHEAD_SERIAL)
    ).start()
    cell = StationCell(
        config,
        cameras[OVERHEAD],
        depth,
        inspector,
        session,
        gripper.empty,
        reconnect,
    )

    def overhead_overlay(frame: np.ndarray) -> np.ndarray:
        if cell.last_result is None:
            return frame
        return draw_overlay(frame, cell.last_result)

    def inspect_overlay(one: Any) -> Callable[[np.ndarray], np.ndarray]:
        def draw(frame: np.ndarray) -> np.ndarray:
            crop, result = one.last_crop, one.last_result
            if crop is None or result is None:
                return frame
            return paste_crop(frame, draw_heatmap(crop, result), one)

        return draw

    add_overlay(OVERHEAD, overhead_overlay)
    for camera, one in inspector.inspectors.items():
        if camera == OVERHEAD:
            # The overhead stream keeps its survey drawing.
            continue
        add_overlay(camera, inspect_overlay(one))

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
    supervisor = orchestrator.supervisor

    def use_calibration(latest: Any) -> None:
        """Skills, monitors and health for a calibration: at start, and
        after one is installed from the Tests panel."""
        pick, place = ik_skills(latest)
        supervisor.chains[Step.PICK].fallback = pick
        supervisor.chains[Step.PLACE].fallback = place
        # An ``ik`` takeover candidate uses these: without this the one
        # built before the calibration loaded stays (no hand-eye).
        orchestrator._own_fallbacks[Step.PICK] = pick
        orchestrator._own_fallbacks[Step.PLACE] = place
        supervisor.monitors[:] = [
            stall_monitor(
                arm,
                window_s=config.stall_window_s_classical,
                learned_window_s=config.stall_window_s_learned,
            ),
            *takeover_monitors(config, arm, joints, kinematics, cell),
        ]
        orchestrator.devices = station_health(session, depth, latest)

    use_calibration(cell.calibration)

    def reload_calibration() -> str | None:
        """Use the calibration file again when someone else wrote it."""
        if not cell.calibration_file.changed():
            return None
        latest = cell.calibration_file.load()
        cell.calibration = latest
        use_calibration(latest)
        if latest is None or latest.T_world_base is None:
            return "Calibration reloaded: no hand-eye in it"
        fit = latest.fit_median_px
        px = f", fit {fit:.1f} px" if fit is not None else ""
        return f"Calibration reloaded: {latest.world_source or 'unknown'}{px}"

    orchestrator.housekeeping = reload_calibration
    orchestrator.scoreboard = Scoreboard(scores_path())
    supervisor.grasp_probe = grasp_probe(arm, gripper)
    orchestrator.bench = StationBench(
        cell, arm, joints, home_pose, use_calibration
    )
    orchestrator.pose_saver = pose_saver(arm, raw, poses_path())
    return orchestrator


def pose_saver(arm: Any, raw: dict, path: Path) -> Callable[[str], str]:
    """Saves the arm's joints now as ``[poses.<name>]`` in ``path`` (never
    in station.toml) and in ``raw``, so skills that read the pose when
    they start use it at once."""

    def save(name: str) -> str:
        reading = arm.read_joints()
        if not reading:
            raise RuntimeError("no joint reading from the arm")
        save_pose(path, name, reading)
        raw.setdefault("poses", {})[name] = read_poses(path)[name]
        return f"Pose {name} saved to {path}"

    return save


NO_MODEL_SCORE = 0.0
"""Score and threshold of ``no_model_result``: a zero margin is unsure."""


def no_model_result(brick: str | None) -> Any:
    """An unsure inspection: score on the threshold, so ``DECIDE`` asks."""
    from shalemaro.detect.result import BAD, DefectResult

    return DefectResult(BAD, NO_MODEL_SCORE, NO_MODEL_SCORE, brick=brick)


def grasp_probe(arm: Any, gripper: Any) -> Callable[[], bool | None]:
    """Whether the jaws hold a block now, from the gripper reading."""

    def probe() -> bool | None:
        joints = arm.read_joints()
        if not joints or GRIPPER_JOINT not in joints:
            return None
        return bool(gripper.holds(joints[GRIPPER_JOINT]))

    return probe


def takeover_monitors(
    config: CellConfig,
    arm: Any,
    joints: Any,
    kinematics: Any,
    cell: "StationCell",
) -> list[Any]:
    """Monitors that hand a learned step to IK: a joint near its limit,
    and FK against the gripper tag when the hand-eye came from it."""
    from shalemaro.perception.survey import gripper_tag_id
    from shalemaro.perception.tags import detect_tags
    from shalemaro.policy.kinematics import BASE_LINK, Kinematics
    from shalemaro.policy.monitors import (
        gripper_tag_pose,
        joint_limit_monitor,
        only_learned,
        pose_error_monitor,
    )

    monitors = [
        only_learned(
            joint_limit_monitor(arm, joints, kinematics.lower, kinematics.upper)
        )
    ]
    calibration = cell.calibration
    tag = gripper_tag_id(config)
    if (
        tag is None
        or calibration is None
        or calibration.T_world_base is None
        or calibration.T_link_tag is None
        or not calibration.tag_link
    ):
        return monitors
    tag_kinematics = Kinematics(base=BASE_LINK, tip=calibration.tag_link)
    T_link_tag = calibration.T_link_tag

    def detect(frame: np.ndarray) -> dict[int, np.ndarray]:
        found = detect_tags(frame, cell.intrinsics, size_m=config.tag_size_m)
        return {t.id: t.T_cam_tag for t in found}

    def camera() -> np.ndarray | None:
        latest = cell.calibration
        return latest.T_world_cam.get("overhead") if latest else None

    def tag_in_base() -> np.ndarray | None:
        reading = arm.read_joints()
        if not reading:
            return None
        q = joints.to_radians(reading)
        if len(tag_kinematics.active) > len(q):
            q = np.r_[q, joints.maps["gripper"].to_rad(reading[GRIPPER_JOINT])]
        return tag_kinematics.fk(q) @ T_link_tag

    seen = gripper_tag_pose(cell.overhead.latest, detect, tag, camera)
    monitors.append(
        only_learned(
            pose_error_monitor(
                seen,
                tag_in_base,
                calibration.T_world_base,
                consecutive=POSE_ERROR_CHECKS,
            )
        )
    )
    return monitors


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
