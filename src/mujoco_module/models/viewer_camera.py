"""viam-labs:mujoco-sim:viewer_camera - the view the browser viewer app shows.

Attributes:
  world (string, required) - name of the viam-labs:mujoco-sim:world component
  width / height (int)     - image size (default 1280 x 720); width a multiple
                             of 16 and at least 576, height even
  fov_deg (float)          - vertical field of view (default 60)
  position / target ([x,y,z] meters) - where the view starts, and what
                             reset_view returns to (default [3, 3, 2] looking
                             at [0, 0, 0.5])

One client at a time drives the view with DoCommands, and everyone watches the
same GetImages stream. It's a model of its own, not `camera`, so a viewer can
never move a camera the robot's code uses. The view is a free camera placed at
render time, so moving it never rebuilds the scene.
"""

import asyncio
import contextlib
import math
import subprocess
import time
from io import BytesIO
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple

import mujoco
from google.protobuf.timestamp_pb2 import Timestamp
from PIL import Image
from typing_extensions import Self
from viam.components.camera import Camera
from viam.media.video import CameraMimeType, NamedImage
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResponseMetadata, ResourceName
from viam.proto.component.camera import GetPropertiesResponse, IntrinsicParameters
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import ValueTypes

from .. import FAMILY, NAMESPACE
from ..frame_strip import STRIP_CELLS, STRIP_PX, draw_strip
from ..sim import Contribution, SimManager
from ..viewer_session import ViewerSession
from ..viewer_stats import StageTimes, cpu_seconds
from .utils import get_attrs, validate_sim_component, vector3, whole_number

DEFAULT_WIDTH, DEFAULT_HEIGHT = 1280, 720
DEFAULT_FOV_DEG = 60.0
DEFAULT_POSITION = (3.0, 3.0, 2.0)
DEFAULT_TARGET = (0.0, 0.0, 0.5)
MIN_WIDTH = STRIP_CELLS * STRIP_PX  # a narrower frame can't hold the sequence number
FRAME_RATE = 30  # without one viam-server streams at 20 fps

CLIENT_COMMANDS = (
    "heartbeat", "join", "take_control", "leave", "set_view", "follow", "reset_view",
)
COMMANDS = (*CLIENT_COMMANDS, "list_followable", "get_timing")


class _RenderTimes(StageTimes):
    """StageTimes that also reads which GPU is drawing. GL_RENDERER needs the GL
    context, which only the rendering thread has; render_view records the
    "render" stage from that thread, just after drawing."""

    def __init__(self) -> None:
        super().__init__()
        self.gl_renderer: Optional[str] = None

    def add(self, stage, seconds: float) -> None:
        super().add(stage, seconds)
        if stage == "render" and self.gl_renderer is None:
            with contextlib.suppress(Exception):  # a diagnostic must never cost a frame
                from OpenGL import GL  # late: mujoco picks the GL platform first

                name = GL.glGetString(GL.GL_RENDERER)
                self.gl_renderer = name.decode(errors="replace") if name else None


class MujocoViewerCamera(Camera, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily(NAMESPACE, FAMILY), "viewer_camera")

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._sim: Optional[SimManager] = None
        self._session: Optional[ViewerSession] = None
        self._times = _RenderTimes()
        self._world = ""
        self._width, self._height = DEFAULT_WIDTH, DEFAULT_HEIGHT
        self._fov_deg = DEFAULT_FOV_DEG

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        camera = cls(config.name)
        camera.reconfigure(config, dependencies)
        return camera

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> Tuple[Sequence[str], Sequence[str]]:
        if config.HasField("frame"):
            raise ValueError(
                f"{config.name}: viewer_camera takes position and target, not a frame"
            )
        attrs = get_attrs(config)
        width = whole_number(config.name, attrs, "width", DEFAULT_WIDTH)
        # viam-server's video encoder crops whatever is past a multiple of 16
        if width < MIN_WIDTH or width % 16:
            raise ValueError(
                f"{config.name}: width must be a multiple of 16, {MIN_WIDTH} or more, "
                f"such as {DEFAULT_WIDTH}"
            )
        height = whole_number(config.name, attrs, "height", DEFAULT_HEIGHT)
        if height < STRIP_PX or height % 2:
            raise ValueError(f"{config.name}: height must be even and {STRIP_PX} or more")
        fov = attrs.get("fov_deg", DEFAULT_FOV_DEG)
        if (
            isinstance(fov, bool)
            or not isinstance(fov, (int, float))
            or not math.isfinite(fov)
            or not 0 < fov < 180
        ):
            raise ValueError(f"{config.name}: fov_deg must be finite and between 0 and 180")
        vector3(config.name, attrs, "position")
        vector3(config.name, attrs, "target")
        position, target = _start(attrs)
        if position == target:
            raise ValueError(f"{config.name}: position and target must differ")
        return validate_sim_component(config, needs_asset=False, world_frame_only=False)

    # Called once, from new(): viam-server rebuilds resources (close() then new()) on config changes.
    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> None:
        attrs = get_attrs(config)
        self._world = str(attrs["world"])
        self._width = int(attrs.get("width", DEFAULT_WIDTH))
        self._height = int(attrs.get("height", DEFAULT_HEIGHT))
        self._fov_deg = float(attrs.get("fov_deg", DEFAULT_FOV_DEG))
        width, height = self._width, self._height

        def build(spec: mujoco.MjSpec) -> None:
            # nothing to add to the scene: the camera is placed at render time
            spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, width)
            spec.visual.global_.offheight = max(spec.visual.global_.offheight, height)

        sim = SimManager.get()
        sim.set_contribution(self.name, Contribution(build=build, render_sizes=((width, height),)))
        self._sim = sim
        # the sim keeps the session, so a rebuilt component finds its viewers where they were
        self._session = sim.viewer_session(self.name, *_start(attrs))

    async def close(self) -> None:
        if self._sim is not None:
            await asyncio.to_thread(self._sim.remove_contribution, self.name)
            self._sim = None

    def _attached(self) -> Tuple[SimManager, ViewerSession]:
        if self._sim is None or self._session is None:
            raise RuntimeError(f"camera {self.name} is not attached to the sim")
        return self._sim, self._session

    def _image(self) -> NamedImage:
        sim, session = self._attached()
        rgb, seq = sim.render_view(session, self._width, self._height, self._fov_deg, self._times)
        draw_strip(rgb, seq)
        started = time.perf_counter()
        buffer = BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buffer, format="JPEG", quality=90)
        self._times.add("encode", time.perf_counter() - started)
        return NamedImage("color", buffer.getvalue(), CameraMimeType.JPEG)

    async def get_images(
        self, *, filter_source_names: Optional[Sequence[str]] = None, **kwargs
    ) -> Tuple[List[NamedImage], ResponseMetadata]:
        captured = Timestamp()
        captured.GetCurrentTime()  # before the render, as a real camera stamps exposure
        sources = filter_source_names
        images = []
        if not sources or "color" in sources or self.name in sources:
            images.append(await asyncio.to_thread(self._image))
        return images, ResponseMetadata(captured_at=captured)

    async def get_point_cloud(self, **kwargs) -> Tuple[bytes, str]:
        raise NotImplementedError("viewer_camera has no point cloud; use a mujoco-sim camera")

    async def get_geometries(self, **kwargs):
        return []

    async def get_properties(self, **kwargs) -> GetPropertiesResponse:
        focal = (self._height / 2.0) / math.tan(math.radians(self._fov_deg) / 2.0)
        return GetPropertiesResponse(
            supports_pcd=False,
            frame_rate=FRAME_RATE,
            intrinsic_parameters=IntrinsicParameters(
                width_px=self._width,
                height_px=self._height,
                focal_x_px=focal,
                focal_y_px=focal,
                center_x_px=self._width / 2.0,
                center_y_px=self._height / 2.0,
            ),
        )

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        # off the event loop: several commands wait for the sim thread
        return await asyncio.to_thread(self._command, command)

    def _command(self, command: Mapping[str, ValueTypes]) -> Mapping[str, ValueTypes]:
        sim, session = self._attached()
        cmd = command.get("command")
        if cmd not in COMMANDS:
            raise ValueError(
                f"{self.name}: unknown command {cmd!r}; use one of: {', '.join(COMMANDS)}"
            )
        if cmd == "list_followable":
            return {"bodies": sim.followable()}
        if cmd == "get_timing":
            return self._timing(sim, bool(command.get("reset", False)))

        client_id = command.get("client_id")
        if not isinstance(client_id, str) or not client_id:
            raise ValueError(f"{self.name}: {cmd} needs a client_id, a non-empty string")
        if cmd == "heartbeat":
            session.heartbeat(client_id)
        elif cmd == "join":
            session.join(client_id, bool(command.get("watch_only", False)))
        elif cmd == "take_control":
            session.take_control(client_id)
        elif cmd == "leave":
            session.leave(client_id)
        elif cmd == "set_view":
            self._set_view(session, client_id, command)
        elif cmd == "follow":
            body = self._body(command)
            # origin_of reads the sim's state, so this runs on the sim thread
            sim.run(lambda: session.follow(client_id, body, sim.origin_of))
        else:
            session.reset_view(client_id)
        return self._state(sim, session, client_id)

    def _set_view(
        self, session: ViewerSession, client_id: str, command: Mapping[str, ValueTypes]
    ) -> None:
        # numbers arrive as floats; whole_number turns 7.0 into 7
        seq = whole_number(self.name, command, "seq", None)
        epoch = whole_number(self.name, command, "epoch", None)
        for key in ("position", "target"):
            if key not in command:
                raise ValueError(f"{self.name}: set_view needs {key}, a list of 3 numbers")
            vector3(self.name, command, key)
        session.set_view(client_id, seq, epoch, command["position"], command["target"])

    def _body(self, command: Mapping[str, ValueTypes]) -> Optional[str]:
        body = command.get("body", "")
        # The SDK hands a JSON null over as protobuf's NullValue: the int 0 (numbers are floats).
        if body is None or (type(body) is int and body == 0):
            return None
        if not isinstance(body, str) or not body:
            raise ValueError(
                f"{self.name}: follow needs body, a name from list_followable, or null to stop"
            )
        return body

    def _state(
        self, sim: SimManager, session: ViewerSession, client_id: str
    ) -> Dict[str, Any]:
        state = session.state(client_id)
        view = state["view"]
        # a protobuf Struct takes lists, not tuples
        view["position"], view["target"] = list(view["position"]), list(view["target"])
        return {**state, "world": self._world, "session": sim.session_id, "status": sim.status()}

    def _timing(self, sim: SimManager, reset: bool) -> Dict[str, Any]:
        try:
            cpu = cpu_seconds()
        except (OSError, subprocess.SubprocessError, ValueError):  # no ps, or one we can't read
            cpu = {"module": None, "viam_server": None}
        assert sim.cfg is not None
        # what draws the frames, which is classic when Filament was asked for but can't run
        filament = sim.cfg.lighting.renderer == "filament" and sim._filament_off is None
        return {
            "stages": self._times.snapshot(reset),
            "cpu_seconds": cpu,
            "gl_renderer": self._times.gl_renderer,
            "renderer": "filament" if filament else "classic",
        }


def _start(attrs: Mapping[str, Any]) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    position = tuple(float(v) for v in attrs.get("position", DEFAULT_POSITION))
    target = tuple(float(v) for v in attrs.get("target", DEFAULT_TARGET))
    return position, target
