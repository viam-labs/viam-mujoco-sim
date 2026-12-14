"""viam-labs:mujoco-sim:arm - a simulated arm.

Adapted from viam-modules/viam-isaac-sim (Apache-2.0); modified for MuJoCo.

Attributes:
  world (string, required)         - name of the viam-labs:mujoco-sim:world component
  asset (string)                   - a bundled arm, "lite6" (with its wide gripper)
                                     or "ur5e";
                                     its defaults apply under the attributes set here
  mjcf (string)                    - instead of asset: the arm's MJCF (.xml; kinematics
                                     are derived when kinematics_url is unset) or URDF (.urdf) file, absolute,
                                     ~, or relative to assets/. A URDF's joints need
                                     <limit effort>: the module adds a position servo
                                     on each, sized from it
  mesh_dir (string)                - a .urdf mjcf's mesh folder, absolute, ~ or relative
                                     to the file (default meshes/ beside it if it
                                     exists, else its folder)
  joints ([string])                - MJCF joint names in chain order (default inferred)
  flange_site (string)             - MJCF site at the flange (default attachment_site)
  flange_link (string)             - .urdf only: the link at the flange (default the
                                     file's one end link)
  home_keyframe (string)           - MJCF keyframe with the home ctrl (default home)
  home_joints ([float])            - the arm's start pose, one value per joint in
                                     chain order (radians; meters for a slide):
                                     overrides home_keyframe. A URDF has no
                                     keyframes, so it otherwise starts at zeros
  base_offset, flange_offset       - {translation: {x,y,z} mm, orientation: {o_x,o_y,
                                     o_z,theta deg}}: arm frame to MJCF world, and
                                     flange site to Viam's end effector
  collision (string)               - "kinematics" (default with an SVA file that has
                                     geometries): MuJoCo collides the arm links with
                                     the planner's shapes; "mesh": the MJCF's own
                                     collision geoms. On a body that gets a shape of
                                     at least 5 mm, all of that body's own colliding
                                     geoms are turned off (so a gripper's geoms
                                     sitting directly on the last link's body stop
                                     colliding; use "mesh" for such MJCFs)
  planning_geometry (string)       - derived kinematics only (an .xml mjcf or a robot
                                     limb, no kinematics_url): "shapes" (default), a
                                     fitted box or capsule per link; "mesh", the
                                     convex hulls of the link's MuJoCo collision
                                     geoms (what MuJoCo collides; slower to plan)
  visual_models (bool)             - derived or URDF kinematics (no kinematics_url):
                                     serve each link's visible geoms (a URDF's
                                     <visual>s) as a GLB through Get3DModels, for
                                     the 3D viewer (default false)
  position ([x,y,z] meters)        - fallback placement when no frame is set
  orientation_wxyz ([w,x,y,z])     - fallback orientation when no frame is set
  orientation_rpy_deg ([r,p,y])    - fallback orientation when no frame is set
  move_timeout_sec (float)         - max time to wait for a move (default 30)
  max_joint_deg_s (float)          - per-joint velocity limit on the commanded
                                     target (default 180)
  max_joint_deg_s2 (float)         - per-joint acceleration limit reported for
                                     trajectory parameterization
  is_moving_velocity_threshold_rad_s (float) - settle threshold (default 0.01)
  robot_control_freq_hz (float)    - MoveThroughJointPositions push rate (default 50)
  path_tolerance_delta_deg (float) - convergence tolerance (default 0.5)
  path_max_step_deg (float)        - max per-joint delta between pushed targets
                                     (default 2.0)
  kinematics_url (string)          - the arm's Viam kinematics file (optional for an
                                     .xml mjcf or a robot limb, derived when unset) (.json = SVA,
                                     .urdf = URDF): http(s)://, file://, or a path
                                     (absolute, ~, or relative to assets/). Read
                                     when the arm is configured. A .urdf mjcf's
                                     default: the file from its root to
                                     flange_link, served with its collision meshes

Place it with the standard frame. frame.parent is "world" or another
mujoco-sim component with a Viam frame, usually a base: the arm then rides
it, mounted at the frame's offset from the base's frame, and is built after
it (frame.parent is a dependency). An arm bound to a robot is framed on the
robot or on another arm bound to it (a limb on a torso arm).

Joint values are degrees, and mm for a slide joint (a torso lift), which
moves at up to 100 mm/s and is in place within 1 mm; the *_radians
DoCommands stay SI (rad, or m for a slide).
"""

import asyncio
import math
from datetime import timedelta
from typing import (
    Any,
    AsyncIterator,
    ClassVar,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    cast,
)

import numpy as np
from typing_extensions import Self
from viam.components import KinematicsReturn
from viam.components.arm import Arm, JointPositions, KinematicsFileFormat, Mesh, Pose
from viam.errors import MethodNotImplementedError
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import Geometry, ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import ValueTypes

from .. import FAMILY, NAMESPACE, robots
from ..handles import (
    DEFAULT_IS_MOVING_VELOCITY_THRESHOLD_RAD_S,
    ArmHandle,
    JointTrajectoryPoint,
)
from ..sim import ROBOT_LIMB_ASSETS, SimManager
from viam.spatialmath import Quaternion
from .utils import apply_frame_to_attrs, frame_parent, get_attrs, validate_sim_component

_DEFAULT_TOLERANCE_DEG = 0.5
_DEFAULT_CONTROL_FREQ_HZ = 50.0
_MAX_CONTROL_FREQ_HZ = 1000.0
_DEFAULT_MAX_STEP_DEG = 2.0
_MAX_MAX_STEP_DEG = 30.0
_SLIDE_TOLERANCE_M = 0.001
_SLIDE_MAX_STEP_M = 0.01
_DEGREES = 180.0 / math.pi
_MM = 1000.0


def _finite_si(values: Sequence[float], scale: np.ndarray, what: str) -> List[float]:
    """Viam joint values (degrees, mm for a slide) in SI (rad, m); `scale` per joint."""
    if len(values) != len(scale):
        raise ValueError(f"{what} needs {len(scale)} values, got {len(values)}")
    si = [float(v) / float(k) for v, k in zip(values, scale)]
    if not all(math.isfinite(v) for v in si):
        raise ValueError(f"{what} must be finite")
    return si


def _densify(
    start: Sequence[float],
    waypoints: Sequence[Sequence[float]],
    max_step_rad: float | np.ndarray,
) -> List[List[float]]:
    """Linearly interpolate targets between consecutive waypoints so no single
    step moves any joint by more than `max_step_rad` (one value, or one per
    joint). First segment runs from `start` (the arm's current joint
    positions) to `waypoints[0]`; the last emitted target equals
    `waypoints[-1]` exactly."""
    out: List[List[float]] = []
    prev: List[float] = list(start)
    for wp in waypoints:
        target = list(wp)
        steps = np.abs(np.subtract(prev, target)) / max_step_rad
        n = max(1, math.ceil(float(steps.max(initial=0.0))))
        for k in range(1, n + 1):
            t = k / n
            out.append(target[:] if k == n else [a + t * (b - a) for a, b in zip(prev, target)])
        prev = target
    return out


def _max_joint_deg_s(
    attrs: Mapping[str, Any], component_name: str
) -> float | None:
    raw = attrs.get("max_joint_deg_s")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{component_name}: max_joint_deg_s must be numeric")
    limit = float(raw)
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError(
            f"{component_name}: max_joint_deg_s must be finite and positive"
        )
    return limit


def _max_joint_deg_s2(
    attrs: Mapping[str, Any], component_name: str
) -> float | None:
    raw = attrs.get("max_joint_deg_s2")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{component_name}: max_joint_deg_s2 must be numeric")
    limit = float(raw)
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError(
            f"{component_name}: max_joint_deg_s2 must be finite and positive"
        )
    return limit


def _number(
    attrs: Mapping[str, Any],
    key: str,
    default: float,
    name: str,
    low: float,
    high: float = math.inf,
) -> float:
    """A finite, non-bool number in (low, high]."""
    raw = attrs.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{name}: {key} must be numeric")
    value = float(raw)
    if not math.isfinite(value) or not low < value <= high:
        raise ValueError(f"{name}: {key} must be finite and in ({low}, {high}]")
    return value


def _is_moving_velocity_threshold(
    attrs: Mapping[str, Any], component_name: str
) -> float:
    raw = attrs.get(
        "is_moving_velocity_threshold_rad_s",
        DEFAULT_IS_MOVING_VELOCITY_THRESHOLD_RAD_S,
    )
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(
            f"{component_name}: is_moving_velocity_threshold_rad_s must be numeric"
        )
    threshold = float(raw)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(
            f"{component_name}: is_moving_velocity_threshold_rad_s must be finite "
            "and non-negative"
        )
    return threshold


def _validate_limb(config: ComponentConfig, attrs: Mapping[str, Any]) -> None:
    """An arm bound to a robot file (robot set): ValueError for what doesn't go with it."""
    name, robot = config.name, attrs["robot"]
    if not isinstance(robot, str) or not robot:
        raise ValueError(f"{name}: robot must be the name of a viam-labs:mujoco-sim:robot")
    asset = attrs.get("asset")
    if "mjcf" in attrs or (asset is not None and asset not in ROBOT_LIMB_ASSETS):
        raise ValueError(
            f"{name}: set robot, or mjcf/asset, not both (a limb preset with robot: one of "
            f"{sorted(ROBOT_LIMB_ASSETS)})"
        )
    merged = {**ROBOT_LIMB_ASSETS.get(str(asset), {}), **attrs}
    if not merged.get("joints"):
        raise ValueError(f"{name}: an arm in a robot file needs joints")
    if merged.get("collision") == "kinematics":
        raise ValueError(f'{name}: collision "kinematics" is not supported for an arm in a robot file yet')
    # the robot or another of its arms: only the arm's construction can tell which
    if frame_parent(config) is None:
        raise ValueError(f'{name}: an arm in robot {robot} needs frame.parent "{robot}" or another of its arms')


class MujocoArm(Arm, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily(NAMESPACE, FAMILY), "arm")

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._handle: Optional[ArmHandle] = None
        self._attrs: Dict[str, Any] = {}
        self._move_timeout = 30.0
        # per joint, set at reconfigure: Viam units per SI unit (deg/rad, mm/m),
        # and the convergence tolerance and densify step in SI
        self._scale = np.array([])
        self._tolerance_rad = np.array([])
        self._control_period = 1.0 / _DEFAULT_CONTROL_FREQ_HZ
        self._max_step_rad = np.array([])
        self._moving_count = 0

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        arm = cls(config.name)
        arm.reconfigure(config, dependencies)
        return arm

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> Tuple[Sequence[str], Sequence[str]]:
        attrs = get_attrs(config)
        robot = attrs.get("robot")
        if robot is not None:
            _validate_limb(config, attrs)
        elif attrs.get("asset") in ROBOT_LIMB_ASSETS:
            raise ValueError(
                f"{config.name}: asset {attrs['asset']!r} is a limb of a robot file; set robot to the "
                "viam-labs:mujoco-sim:robot it belongs to"
            )
        deps, _ = validate_sim_component(config, needs_asset=robot is None, world_frame_only=False)
        url = attrs.get("kinematics_url")
        if url is not None:
            if not isinstance(url, str) or not url:
                raise ValueError(f"{config.name}: kinematics_url must be a URL or a file path")
            if "://" in url and url.split("://", 1)[0] not in ("file", "http", "https"):
                raise ValueError(
                    f"{config.name}: kinematics_url scheme must be file, http or https"
                )
            if "://" not in url:
                robots.resolve_path(url, f"{config.name}: kinematics_url")
        if isinstance(attrs.get("mjcf"), str):
            path = robots.resolve_path(attrs["mjcf"], f"{config.name}: mjcf")
            robots.check_flange_attrs(attrs, path.suffix.lower() == ".urdf", config.name)
        joints = attrs.get("joints")
        if joints is not None and (
            not isinstance(joints, list)
            or not joints
            or not all(isinstance(joint, str) and joint for joint in joints)
        ):
            raise ValueError(f"{config.name}: joints must be a list of MJCF joint names")
        home_joints = attrs.get("home_joints")
        if home_joints is not None and (
            not isinstance(home_joints, list)
            or not home_joints
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in home_joints)
        ):
            raise ValueError(f"{config.name}: home_joints must be a list of joint values")
        for key in ("flange_site", "flange_link", "home_keyframe"):
            if key in attrs and (not isinstance(attrs[key], str) or not attrs[key]):
                raise ValueError(f"{config.name}: {key} must be a name")
        if "mesh_dir" in attrs and (not isinstance(attrs["mesh_dir"], str) or not attrs["mesh_dir"]):
            raise ValueError(f"{config.name}: mesh_dir must be a folder path")
        if attrs.get("collision", "kinematics") not in ("kinematics", "mesh"):
            raise ValueError(f'{config.name}: collision must be "kinematics" or "mesh"')
        if attrs.get("planning_geometry", "shapes") not in ("shapes", "mesh"):
            raise ValueError(f'{config.name}: planning_geometry must be "shapes" or "mesh"')
        if not isinstance(attrs.get("visual_models", False), bool):
            raise ValueError(f"{config.name}: visual_models must be true or false")
        for key in ("base_offset", "flange_offset"):
            robots.parse_pose(attrs.get(key), f"{config.name}: {key}")
        _is_moving_velocity_threshold(attrs, config.name)
        _max_joint_deg_s(attrs, config.name)
        _max_joint_deg_s2(attrs, config.name)
        _number(attrs, "move_timeout_sec", 30.0, config.name, 0.0)
        _number(attrs, "path_tolerance_delta_deg", _DEFAULT_TOLERANCE_DEG, config.name, 0.0)
        _number(attrs, "robot_control_freq_hz", _DEFAULT_CONTROL_FREQ_HZ, config.name, 0.0, _MAX_CONTROL_FREQ_HZ)
        _number(attrs, "path_max_step_deg", _DEFAULT_MAX_STEP_DEG, config.name, 0.0, _MAX_MAX_STEP_DEG)
        parent = frame_parent(config)
        return ([*deps, parent] if parent else deps), []

    # Called once, from new(): viam-server rebuilds resources (close() then new()) on config changes.
    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> None:
        attrs = apply_frame_to_attrs(config, get_attrs(config))
        if parent := frame_parent(config):
            attrs["parent"] = parent
        self._move_timeout = float(attrs.get("move_timeout_sec", 30.0))
        self._control_period = 1.0 / float(
            attrs.get("robot_control_freq_hz", _DEFAULT_CONTROL_FREQ_HZ)
        )
        self._attrs = attrs
        self._handle = ArmHandle(SimManager.get(), self.name, attrs)
        slides = self._handle.slides
        self._scale = np.where(slides, _MM, _DEGREES)
        self._tolerance_rad = np.where(slides, _SLIDE_TOLERANCE_M, math.radians(
            float(attrs.get("path_tolerance_delta_deg", _DEFAULT_TOLERANCE_DEG))
        ))
        self._max_step_rad = np.where(slides, _SLIDE_MAX_STEP_M, math.radians(
            float(attrs.get("path_max_step_deg", _DEFAULT_MAX_STEP_DEG))
        ))

    async def close(self) -> None:
        if self._handle is not None:
            await asyncio.to_thread(self._handle.close)
            self._handle = None

    def _h(self) -> ArmHandle:
        if self._handle is None:
            raise RuntimeError(f"arm {self.name} is not attached to the sim")
        return self._handle

    async def get_end_position(self, **kwargs) -> Pose:
        (x, y, z), quat = await asyncio.to_thread(self._h().get_end_pose)
        return Quaternion(*quat).to_pose(x * 1000.0, y * 1000.0, z * 1000.0)

    async def move_to_position(self, pose: Pose, **kwargs) -> None:
        raise NotImplementedError(
            "IK and motion planning are Viam's job, not the module's: use the "
            "motion service or move_to_joint_positions"
        )

    async def _wait_for_joint_targets(
        self,
        handle: ArmHandle,
        targets: Sequence[float],
        tolerance_rad: np.ndarray,
        timeout_s: float,
    ) -> bool:
        """Block until the sim thread reports the joints within tolerance.

        The convergence check runs once per simulator frame on the sim thread,
        so there is no RPC polling or wall-clock sleep between checks; the
        wall-clock timeout only bounds a stalled move. Returns False on
        timeout."""
        future = await asyncio.to_thread(
            handle.wait_for_joint_targets, targets, tolerance_rad
        )
        try:
            await asyncio.wait_for(asyncio.wrap_future(future), timeout=timeout_s)
        except TimeoutError:
            future.cancel()
            return False
        return True

    def _stuck_joint_detail(
        self, current: Sequence[float], targets: Sequence[float], tolerance_rad: np.ndarray
    ) -> str:
        """The joints out of tolerance, in Viam units (degrees, mm for a slide)."""
        return ", ".join(
            f"j{index}: at {actual * scale:.1f} want {target * scale:.1f}"
            for index, (actual, target, tolerance, scale) in enumerate(
                zip(current, targets, tolerance_rad, self._scale)
            )
            if abs(actual - target) > tolerance
        )

    async def move_to_joint_positions(
        self, positions: JointPositions, **kwargs
    ) -> None:
        targets = _finite_si(positions.values, self._scale, "joint positions")
        handle = self._h()
        if (kwargs.get("extra") or {}).get("wait") is False:
            # leader/follower teleop (devrel:so101:teleop) sends one of these per cycle and
            # expects the call back at once: set the target and let the servos chase it. Waiting
            # here capped the loop at the arm's settling time, and a target the arm can't reach
            # (pressed into the table) stalled it for move_timeout_sec.
            await asyncio.to_thread(handle.set_joint_targets, targets)
            return
        self._moving_count += 1
        try:
            await asyncio.to_thread(handle.set_joint_targets, targets)
            if await self._wait_for_joint_targets(
                handle, targets, self._tolerance_rad, self._move_timeout
            ):
                return
            current = await asyncio.to_thread(handle.get_joint_positions)
            detail = self._stuck_joint_detail(
                current, targets, self._tolerance_rad
            )
            raise TimeoutError(
                f"arm {self.name} did not reach target within {self._move_timeout}s"
                f" (stuck joints: {detail or 'within tolerance but still moving'})"
            )
        finally:
            self._moving_count -= 1

    async def move_through_joint_positions(
        self, positions: Sequence[JointPositions], *args, **kwargs
    ) -> None:
        """Stream waypoint targets at `robot_control_freq_hz`. Sparse waypoint
        pairs are linearly interpolated so no single pushed target moves any
        joint by more than `path_max_step_deg`, or than `max_joint_deg_s`
        allows in one tick; otherwise drives would cut corners past
        intermediate waypoints they cannot reach in one tick."""
        handle = self._h()
        raw = [_finite_si(wp.values, self._scale, "joint positions") for wp in positions]
        if not raw:
            return

        nowait = (kwargs.get("extra") or {}).get("waitAtEnd") is False
        self._moving_count += 1
        try:
            # a no-wait move (teleop, one per cycle) continues from where the last one was
            # heading; restarting from the lagging measured pose loses ground every cycle
            read = handle.get_commanded_positions if nowait else handle.get_joint_positions
            start = await asyncio.to_thread(read)
            # never push targets faster than the joint limit: the rate-limited
            # servo would chase the newest target and cut corners off the plan
            limit = np.array(handle.dynamics_metadata()["max_velocity_rad_s"])
            stream = _densify(start, raw, np.minimum(self._max_step_rad, limit * self._control_period))
            if nowait:
                # RDK's teleop executor sends each plan like this and expects the call back at
                # once: follow the same path on the sim thread and return; a newer move replaces it.
                # ponytail: is_moving reads False while it runs; track the trajectory if a caller needs it
                points = [
                    JointTrajectoryPoint((i + 1) * self._control_period, tuple(targets))
                    for i, targets in enumerate(stream)
                ]
                await asyncio.to_thread(handle.start_trajectory, points)
                return

            loop = asyncio.get_running_loop()
            push_start = loop.time()
            for i, targets in enumerate(stream):
                await asyncio.to_thread(handle.set_joint_targets, targets)
                target_time = push_start + (i + 1) * self._control_period
                sleep_needed = target_time - loop.time()
                if sleep_needed > 0:
                    await asyncio.sleep(sleep_needed)

            final_targets = raw[-1]
            if await self._wait_for_joint_targets(
                handle, final_targets, self._tolerance_rad, self._move_timeout
            ):
                return
            current = await asyncio.to_thread(handle.get_joint_positions)
            detail = self._stuck_joint_detail(
                current, final_targets, self._tolerance_rad
            )
            raise TimeoutError(
                f"arm {self.name} did not converge on final waypoint "
                f"{len(raw)}/{len(raw)} within {self._move_timeout}s "
                f"(stuck joints: {detail or 'within tolerance but still moving'})"
            )
        finally:
            self._moving_count -= 1

    async def move_through_joint_positions_streamed(  # type: ignore
        self,
        batches: AsyncIterator[List[Arm.TrajectoryPoint]],
        **kwargs,
    ) -> AsyncIterator[Arm.TrajectoryUpdate]:
        last_time = timedelta(0)
        first = True
        handle = self._h()
        future = expected = None
        try:
            async for batch in batches:
                trajectory: list[JointTrajectoryPoint] = []
                batch_start = last_time
                for point in batch:
                    if first:
                        if point.time != timedelta(0):
                            raise ValueError("first trajectory point must have time zero")
                        first = False
                    elif point.time <= last_time:
                        raise ValueError("trajectory point times must strictly increase")
                    trajectory.append(
                        JointTrajectoryPoint(
                            time_s=(point.time - batch_start).total_seconds(),
                            positions=tuple(
                                _finite_si(point.positions, self._scale, "joint positions")
                            ),
                        )
                    )
                    last_time = point.time

                if trajectory:
                    # each batch joins the running trajectory; waiting for it to finish
                    # before taking the next added per-batch overhead (RDK sends 10 ms ones)
                    expected = trajectory[-1].positions
                    future = await asyncio.to_thread(handle.extend_trajectory, trajectory)
                yield Arm.TrajectoryUpdate()
        except BaseException:  # the stream failed or was cancelled: don't leave the arm playing it
            await asyncio.to_thread(handle.stop_trajectory)
            raise
        if future is not None:
            try:
                await asyncio.wrap_future(future)
            finally:
                await asyncio.to_thread(handle.stop_trajectory)
            if expected is not None:
                actual = await asyncio.to_thread(handle.get_joint_positions)
                # Viam units: degrees, mm for a slide
                error = max(
                    (
                        abs(want - got) * scale
                        for want, got, scale in zip(expected, actual, self._scale)
                    ),
                    default=0.0,
                )
                self.logger.info(
                    "%s: trajectory complete expected=%s actual=%s max_error=%.2f",
                    self.name,
                    [round(value * scale, 2) for value, scale in zip(expected, self._scale)],
                    [round(value * scale, 2) for value, scale in zip(actual, self._scale)],
                    error,
                )

    async def get_joint_positions(self, **kwargs) -> JointPositions:
        si = await asyncio.to_thread(self._h().get_joint_positions)
        return JointPositions(values=[value * scale for value, scale in zip(si, self._scale)])

    async def stop(self, **kwargs) -> None:
        await asyncio.to_thread(self._h().stop)

    async def is_moving(self) -> bool:
        """True while a MoveTo* RPC is in flight."""
        return self._moving_count > 0

    async def get_kinematics(self, **kwargs) -> KinematicsReturn:
        handle = self._h()
        fmt = (
            KinematicsFileFormat.KINEMATICS_FILE_FORMAT_URDF
            if handle.kinematics_urdf
            else KinematicsFileFormat.KINEMATICS_FILE_FORMAT_SVA
        )
        if not handle.kinematics_meshes:
            return fmt, handle.kinematics_data
        meshes = {
            path: Mesh(content_type=kind, mesh=data)
            for path, (kind, data) in handle.kinematics_meshes.items()
        }
        return fmt, handle.kinematics_data, meshes

    async def get_3d_models(self, **kwargs) -> Mapping[str, Mesh]:
        return {
            link: Mesh(content_type="model/gltf-binary", mesh=glb)
            for link, glb in self._h().visual_models.items()
        }

    async def set_manual_mode(
        self, manual_mode: bool, enabled_for: int = 0, **kwargs
    ) -> None:
        raise NotImplementedError("manual mode is not supported by the simulated arm")

    async def get_manual_mode(self, **kwargs) -> bool:
        return False

    async def get_properties(self, **kwargs) -> Arm.Properties:
        return Arm.Properties(
            support_manual_mode=False,
            support_cartesian_commands=False,
        )

    async def get_geometries(self, **kwargs) -> List[Geometry]:
        # every arm serves GetKinematics; viam-server (RDK >= 1.15) then poses the kinematics'
        # geometry at the current joints, labelled "<arm>:<link>" (empty if the file has none).
        # An empty reply here would suppress that
        raise MethodNotImplementedError("get_geometries")

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        cmd = command.get("command")
        if cmd == "get_joint_positions_radians":
            return cast(
                Mapping[str, ValueTypes],
                {"values": await asyncio.to_thread(self._h().get_joint_positions)},
            )
        if cmd == "dynamics_metadata":
            return await asyncio.to_thread(self._h().dynamics_metadata)
        if cmd == "set_joint_targets_radians":
            raw = command.get("values")
            count = len(self._h().joint_names())
            if not isinstance(raw, (list, tuple)) or len(raw) != count:
                raise ValueError(f"set_joint_targets_radians requires {count} values")
            targets = [float(value) for value in cast(Any, raw)]
            if not all(math.isfinite(value) for value in targets):
                raise ValueError("set_joint_targets_radians values must be finite")
            await asyncio.to_thread(self._h().set_joint_targets, targets)
            return {"accepted": True}
        raise ValueError(f"unknown command: {command}")
