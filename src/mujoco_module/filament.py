"""Filament, MuJoCo 4.0's physically based renderer, for the world's
`lighting.renderer: "filament"` (experimental). Colour only: depth stays with
the classic renderer, which shares the camera, so the two line up.

Filament can abort the process when it can't start (Linux without libvulkan),
so unavailable_reason() first creates a context and renders a frame in a
short-lived subprocess."""

from __future__ import annotations

import ctypes
import ctypes.util
import functools
import os
import re
import subprocess
import sys
import threading
from typing import Any

import mujoco
import numpy as np

PROBE_TIMEOUT_S = 15.0  # under a frame's 30 s, so a hung probe falls back instead of failing the frame
_PROBE = """
import mujoco, numpy as np
from mujoco_module import filament
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light dir="0 0 -1"/><geom type="sphere" size=".1"/></worldbody></mujoco>')
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
c = mujoco.MjvGLCamera()
c.pos, c.forward, c.up = [0, -1, 0], [0, 1, 0], [0, 0, 1]
c.frustum_near, c.frustum_far, c.frustum_top, c.frustum_bottom = 0.01, 10, 0.01, -0.01
assert filament.FilamentRenderer(m).render(d, c, (8, 8)).shape == (8, 8, 3)
"""


@functools.cache
def _run_loop() -> tuple[Any, Any]:
    """CoreFoundation's CFRunLoopRunInMode and its default mode."""
    cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
    run = cf.CFRunLoopRunInMode
    run.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_bool]
    run.restype = ctypes.c_int32
    return run, ctypes.c_void_p.in_dll(cf, "kCFRunLoopDefaultMode")


def service_main_thread() -> None:
    """On macOS Filament finishes a frame through the main thread's run loop,
    so a frame rendered on another thread waits until the main thread gives
    the run loop a turn. The sim's main loop (the main thread in the module)
    calls this every tick while the world renders with Filament. A no-op off
    macOS and off the main thread."""
    if sys.platform != "darwin" or threading.current_thread() is not threading.main_thread():
        return
    run, mode = _run_loop()
    run(mode, 0.0, True)


@functools.cache
def unavailable_reason() -> str | None:
    """None when Filament renders in this process's environment; otherwise
    why not (the probe's last line of output). Checked once per process."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}  # finds mujoco_module
    try:
        result = subprocess.run(
            [sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=PROBE_TIMEOUT_S, check=False, env=env,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"{type(error).__name__}: {error}"
    if result.returncode == 0:
        return None
    lines = (result.stderr + result.stdout).strip().splitlines() or ["no output"]
    errors = [line for line in lines if re.search(r"Error|Exception|Panic|reason:", line)]
    return f"exit code {result.returncode}: {(errors or lines)[-1].strip()}"


class FilamentRenderer:
    """One mjrf context and scene for a model; a render target per size.
    Use it from one thread (the one that made it)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        msaa: int = 0,
        shadow_map_size: int | None = None,
        softness: float | None = None,
        bulb_radius: float | None = None,
    ) -> None:
        from mujoco.studio import window  # noqa: F401  registers Filament's material providers
        from mujoco import mjrf
        from mujoco.rendering.filament.model_scene import ModelScene
        from mujoco.rendering.filament.renderer import Renderer, View

        self.model = model
        self._view = View
        self._renderer = Renderer(mjrf.Context(mjrf.ContextConfig()))
        self._scene = ModelScene(self._renderer.context, model, scene=self._renderer.scene("s"))
        if msaa > 1:
            self._scene.scene.set_msaa(msaa)
        for i in range(model.nlight):
            light = self._scene.get_light(i)
            if shadow_map_size is not None:
                light.set_shadow_map_size(shadow_map_size)
            if softness is not None:
                light.set_softness(softness)
            if bulb_radius is not None:
                light.set_bulb_radius(bulb_radius)
        self._buffers: dict[tuple[int, int], np.ndarray] = {}

    def render(
        self,
        data: mujoco.MjData,
        camera: mujoco.MjvGLCamera,
        size: tuple[int, int],
        shadows: bool = True,
        reflections: bool = True,
    ) -> np.ndarray:
        """RGB (height, width, 3) uint8 from camera, which classic's
        update_scene fills (pass mjv_averageCamera of its two eye cameras)."""
        name = f"{size[0]}x{size[1]}"
        buffer = self._buffers.get(size)
        if buffer is None:
            buffer = self._buffers[size] = np.zeros((size[1], size[0], 3), np.uint8)
            self._renderer.target(name, buffer)
        self._scene.update(data)
        self._renderer.render([self._view(scene="s", target=name, camera=camera, shadows=shadows, reflections=reflections)])
        return buffer.copy()

    def close(self) -> None:
        """Drops the context; the GPU memory goes with the last reference."""
        self._buffers.clear()
        self._scene = self._renderer = None  # type: ignore[assignment]
