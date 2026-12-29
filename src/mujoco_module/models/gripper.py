"""viam-labs:mujoco-sim:gripper - a gripper on a mujoco-sim arm or gantry.

Attributes:
  world (string, required)  - name of the viam-labs:mujoco-sim:world component
  mount (string, required)  - the viam-labs:mujoco-sim arm or gantry it is on
                              ("arm" is accepted as its older name)
  asset (string)            - "lite6_gripper": the arm MJCF's own gripper (default),
                              or "robotiq_2f85" / "robotiq_epick" (suction), a
                              bundled MJCF attached like mjcf
  mjcf (string)             - instead: a gripper MJCF (.xml) or URDF (.urdf) to attach
                              at the arm's flange site; absolute, ~, or relative to
                              assets/. A URDF's one movable joint that isn't a
                              <mimic> gets a position servo sized from its
                              <limit effort>
  mesh_dir (string)         - a .urdf mjcf's mesh folder, absolute, ~ or relative to
                              the file (default meshes/ beside it if it exists,
                              else its folder)
  actuator (string)         - the gripper's actuator (default inferred)
  open, closed (float)      - actuator values for open and closed (default the
                              low and high ends of its ctrlrange)
  sensorless (bool)         - IsHoldingSomething reports the latched grip
                              instead of contacts, like the production
                              gripper (default false)
  grip_force_n (float)      - force grippers: closing/opening force, > 0 and
                              within the actuator's ctrlrange (default 5);
                              suction grippers: the adhesion force (default the
                              actuator's maximum)

The gripper is binary: Open, Grab and GoToInputs latch a state and return
immediately, matching the viam-labs:isaac-sim Lite6 gripper. The jaws move
after the return, so read IsMoving or IsHoldingSomething after the next physics
step, or poll as scripted_pick.py (in viam-modules/viam-isaac-sim) does.
"""

import asyncio
import time
from collections.abc import Mapping, Sequence
from typing import ClassVar, Optional, Tuple

from grpclib import Status
from typing_extensions import Self
from viam.components.gripper import Gripper
from viam.errors import ViamGRPCError
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import Geometry, KinematicsFileFormat, ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import ValueTypes

from .. import FAMILY, NAMESPACE, robots
from ..handles import DEFAULT_GRIP_FORCE_N, GripperHandle
from ..sim import GRIPPER_ASSETS, SimManager
from .utils import apply_frame_to_attrs, finite_number, get_attrs, positive_number, validate_sim_component

SETTLE_POLL_S = 0.02
SETTLE_TIMEOUT_S = 10.0
# "set" with "squeeze" closes further only below this opening (percent): above what a held object leaves
# the 2F-85 at (50 mm cube: 55 square on, 80 across its diagonal), below what it reads fully open (99.7)
SQUEEZE_BELOW = 90.0


def _mount(name: str, attrs: dict) -> str:
    """The arm or gantry the gripper is on: `mount`, or `arm` (its older name)."""
    if "mount" in attrs and "arm" in attrs:
        raise ValueError(f'{name}: set "mount" or its older name "arm", not both')
    if "mount" not in attrs and "arm" not in attrs:
        raise ValueError(f'{name}: set "mount" to the mujoco-sim arm or gantry this gripper is on')
    mount = attrs.get("mount", attrs.get("arm"))
    if not mount or not isinstance(mount, str):
        raise ValueError(f'{name}: "mount" must be the name of a mujoco-sim arm or gantry')
    return mount


class MujocoGripper(Gripper, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily(NAMESPACE, FAMILY), "gripper")

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._handle: Optional[GripperHandle] = None
        self._sensorless = False
        self._closed = False
        self._move: Optional[asyncio.Future] = None  # the set_percent_open in flight
        self._warned: set[str] = set()  # deprecated DoCommand keys already warned about

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        gripper = cls(config.name)
        gripper.reconfigure(config, dependencies)
        return gripper

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> Tuple[Sequence[str], Sequence[str]]:
        world, _ = validate_sim_component(
            config, needs_asset=False, world_frame_only=False
        )
        attrs = get_attrs(config)
        mount = _mount(config.name, attrs)
        if attrs.get("asset", "lite6_gripper") not in GRIPPER_ASSETS:
            raise ValueError(f"{config.name}: asset must be one of {sorted(GRIPPER_ASSETS)}")
        if "mjcf" in attrs:
            if "asset" in attrs:
                raise ValueError(f"{config.name}: set asset or mjcf, not both")
            if not isinstance(attrs["mjcf"], str) or not attrs["mjcf"]:
                raise ValueError(f"{config.name}: mjcf must be a file path")
            robots.resolve_path(attrs["mjcf"], f"{config.name}: mjcf")
        if "mesh_dir" in attrs and (not isinstance(attrs["mesh_dir"], str) or not attrs["mesh_dir"]):
            raise ValueError(f"{config.name}: mesh_dir must be a folder path")
        if not isinstance(attrs.get("sensorless", False), bool):
            raise ValueError(f"{config.name}: sensorless must be a boolean")
        if "actuator" in attrs and (not isinstance(attrs["actuator"], str) or not attrs["actuator"]):
            raise ValueError(f"{config.name}: actuator must be an actuator name")
        for key in ("open", "closed"):
            if key in attrs:
                finite_number(config.name, attrs, key, 0.0)
        positive_number(config.name, attrs, "grip_force_n", DEFAULT_GRIP_FORCE_N)
        if config.HasField("frame") and config.frame.parent != mount:
            raise ValueError(
                f'{config.name}: frame.parent must be its mount "{mount}": the gripper serves its '
                "shape in its frame relative to the mount's end effector"
            )
        return [*world, mount], []

    # Called once, from new(): viam-server rebuilds resources (close() then new()) on config changes.
    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> None:
        attrs = apply_frame_to_attrs(config, get_attrs(config))  # its frame: where it serves its shape
        self._sensorless = bool(attrs.get("sensorless", False))
        self._closed = False
        self._handle = GripperHandle(SimManager.get(), self.name, _mount(self.name, attrs), attrs)

    async def close(self) -> None:
        self._cancel_move()
        if self._handle is not None:
            await asyncio.to_thread(self._handle.close)
            self._handle = None

    def _h(self) -> GripperHandle:
        if self._handle is None:
            raise RuntimeError(f"gripper {self.name} is not attached to the sim")
        return self._handle

    def _cancel_move(self) -> None:
        if self._move is not None:
            self._move.cancel()  # a newer command replaces the set_percent_open in flight

    async def _latch(self, closed: bool) -> None:
        handle = self._h()
        self._cancel_move()
        await asyncio.to_thread(handle.close_jaws if closed else handle.open_jaws)
        self._closed = closed

    async def open(self, **kwargs) -> None:
        await self._latch(False)

    async def grab(self, **kwargs) -> bool:
        await self._latch(True)
        return True

    async def stop(self, **kwargs) -> None:
        self._cancel_move()
        handle = self._h()
        await asyncio.to_thread(handle.stop)
        if not handle.suction:  # suction keeps its vacuum on Stop
            self._closed = False

    async def is_moving(self) -> bool:
        if self._move is not None and not self._move.done():
            return True
        return await asyncio.to_thread(self._h().is_moving)

    async def is_holding_something(self, **kwargs) -> Gripper.HoldingStatus:
        handle = self._h()
        firm_grasp = await asyncio.to_thread(handle.firm_grasp)
        meta = {"input": 1.0 if self._closed else 0.0, "firm_grasp": firm_grasp}
        if handle.suction:
            meta["vacuum"] = await asyncio.to_thread(handle.vacuum)
        else:
            jaw = await asyncio.to_thread(handle.jaw)
            meta.update(jaw=jaw, open=handle.open_q, closed=handle.closed_q)
            if handle.slide:  # the names Lite6 clients read
                meta.update(jaw_m=jaw, open_m=handle.open_q, closed_m=handle.closed_q)
        holding = self._closed if self._sensorless else firm_grasp
        return Gripper.HoldingStatus(is_holding_something=holding, meta=meta)

    async def get_current_inputs(self, **kwargs) -> list[float]:
        # None: the planner's model of this gripper has no DoF (get_kinematics
        # raises), and viam-server before 1.16 panics planning a joint goal
        # when a frame's inputs outnumber its DoF. The latch is in
        # IsHoldingSomething's meta["input"].
        return []

    async def go_to_inputs(self, values: list[float], **kwargs) -> None:
        if len(values) != 1 or float(values[0]) not in (0.0, 1.0):
            raise ViamGRPCError(
                f"gripper {self.name}: input must be a single 0 (open) or 1 (closed)",
                Status.INVALID_ARGUMENT,
            )
        await self._latch(float(values[0]) == 1.0)

    async def get_kinematics(
        self, **kwargs
    ) -> Tuple[KinematicsFileFormat.ValueType, bytes]:
        # Deliberate for the PoC: no jaw collision box, so the planner is
        # more permissive, not wrong.
        raise NotImplementedError("the simulated gripper serves no kinematics")

    async def get_geometries(self, **kwargs) -> list[Geometry]:
        """The gripper's collision shape, open and closed, for the motion planner
        (RDK falls back to it when get_kinematics raises); none for a gripper in
        its arm's own file, whose kinematics carry it."""
        return list(self._handle.geometries) if self._handle is not None else []

    def _position(self) -> dict:
        """The jaw's opening as a percentage of its travel (100 = open), and the latched command."""
        handle = self._h()
        if handle.suction:
            return {"position": 0.0 if self._closed else 100.0, "input": 1.0 if self._closed else 0.0}
        span = handle.closed_q - handle.open_q
        pct = 100.0 * (handle.closed_q - handle.jaw()) / span if span else 100.0
        return {"position": float(min(100.0, max(0.0, pct))), "input": 1.0 if self._closed else 0.0}

    async def set_percent_open(self, percent_open: float, **kwargs) -> None:
        """Drives the jaw to the opening and waits for it to settle; unlike Open and Grab, it blocks."""
        if not self._h()._position:
            return await super().set_percent_open(percent_open, **kwargs)
        if not 0.0 <= float(percent_open) <= 1.0:
            raise ViamGRPCError(
                f"gripper {self.name}: percent_open must be in [0, 1], got {percent_open}",
                Status.INVALID_ARGUMENT,
            )
        self._cancel_move()
        self._move = move = asyncio.ensure_future(self._drive(100.0 * percent_open))
        try:
            await move
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if not move.cancelled() or (current is not None and current.cancelling()):
                raise  # this call itself was cancelled, not replaced or stopped
        finally:
            if self._move is move:
                self._move = None

    async def _drive(self, percent: float) -> None:
        """Sets the opening, then waits until the jaw stops: no joint velocity and no
        change across a poll in which sim time moved (it reached the target, or something
        blocks it). A sim that doesn't step (paused) times out rather than looking settled."""
        handle = self._h()
        self._closed = await asyncio.to_thread(handle.set_opening, percent)
        tolerance = 1e-3 * abs(handle.closed_q - handle.open_q)
        last, then = await asyncio.to_thread(handle.jaw_and_time)
        deadline = time.monotonic() + SETTLE_TIMEOUT_S
        while True:
            await asyncio.sleep(SETTLE_POLL_S)
            jaw, now = await asyncio.to_thread(handle.jaw_and_time)
            if now > then and abs(jaw - last) <= tolerance and not await asyncio.to_thread(handle.is_moving):
                return
            if time.monotonic() > deadline:
                raise ViamGRPCError(
                    f"gripper {self.name} did not settle within {SETTLE_TIMEOUT_S}s",
                    Status.DEADLINE_EXCEEDED,
                )
            last, then = jaw, now

    async def get_percent_open(self, **kwargs) -> float:
        if not self._h()._position:
            return await super().get_percent_open(**kwargs)
        return (await asyncio.to_thread(self._position))["position"] / 100.0

    async def get_properties(self, **kwargs) -> Gripper.Properties:
        # force and suction grippers only latch open or closed
        return Gripper.Properties(percent_open_supported=self._h()._position)

    def _squeeze(self, command: Mapping[str, ValueTypes]) -> float:
        try:
            squeeze = finite_number(f"gripper {self.name}", dict(command), "squeeze", 0.0)
            if not 0.0 <= squeeze <= 100.0:
                raise ValueError(f"gripper {self.name}: squeeze must be in [0, 100], got {squeeze}")
        except ValueError as e:
            raise ViamGRPCError(str(e), Status.INVALID_ARGUMENT) from e
        return squeeze

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        if command.get("command") == "measure":
            return await asyncio.to_thread(self._h().measure)
        if command.get("command") == "position":
            return await asyncio.to_thread(self._position)
        # devrel:so101:gripper's shorthand, which viam-labs:vla's do_command gripper speaks:
        # {"get": true} -> {"position": 0-100}, {"set": 0-100} (100 = open). A sim write never
        # blocks, so "wait" is accepted and ignored. A set's "squeeze" (0-100 points) closes further than
        # asked below SQUEEZE_BELOW: a trained policy's "closed" is the opening a held object left.
        for key in ("set", "get"):
            if key in command and key not in self._warned:
                self._warned.add(key)
                self.logger.warning(
                    "%s: the %r DoCommand is deprecated; use SetPercentOpen / GetPercentOpen",
                    self.name, key,
                )
        if "set" in command:
            percent = min(max(float(command["set"]), 0.0), 100.0)  # type: ignore[arg-type]
            squeeze = self._squeeze(command)
            if percent < SQUEEZE_BELOW:
                percent = max(percent - squeeze, 0.0)
            self._cancel_move()
            self._closed = await asyncio.to_thread(self._h().set_opening, percent)
            return {"position": percent}
        if command.get("get"):
            return {"position": (await asyncio.to_thread(self._position))["position"]}
        raise ValueError(f"unknown command: {command}")
