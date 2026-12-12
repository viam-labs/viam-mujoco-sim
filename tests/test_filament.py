"""mujoco_module.filament: the subprocess pre-check and the renderer.
Rendering runs only on macOS here; Linux CI (osmesa) has no Vulkan."""

import sys

import mujoco
import numpy as np
import pytest

from mujoco_module import filament

XML = """<mujoco><worldbody><light pos="0 0 2" dir="0 0 -1"/>
<geom type="plane" size="1 1 .1" rgba=".5 .5 .5 1"/><geom type="box" pos="0 0 .1" size=".1 .1 .1" rgba="1 0 0 1"/>
<camera name="c" pos=".6 -.6 .6" xyaxes="1 1 0 -.4 .4 1"/></worldbody></mujoco>"""


def test_a_failing_probe_reports_why(monkeypatch):
    monkeypatch.setattr(filament, "_PROBE", "import sys; print('noise'); print('Panic: no device', file=sys.stderr); sys.exit(3)")
    filament.unavailable_reason.cache_clear()
    try:
        assert filament.unavailable_reason() == "exit code 3: Panic: no device"
    finally:
        filament.unavailable_reason.cache_clear()


@pytest.mark.skipif(sys.platform != "darwin", reason="Filament runs in CI only on macOS")
def test_renders_the_classic_camera_view():
    assert filament.unavailable_reason() is None
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    classic = mujoco.Renderer(model, 48, 64)
    classic.update_scene(data, camera="c")
    camera = mujoco.mjv_averageCamera(classic.scene.camera[0], classic.scene.camera[1])
    renderer = filament.FilamentRenderer(model, msaa=4, shadow_map_size=1024)
    rgb = renderer.render(data, camera, (64, 48))
    assert rgb.shape == (48, 64, 3) and rgb.dtype == np.uint8 and rgb.std() > 1

    def red(image):  # by hue: the renderers shade the box's faces differently
        return (image[..., 0].astype(int) > image[..., 1].astype(int) + 40).sum()

    expected = red(classic.render())
    assert abs(red(rgb) - expected) < 0.25 * expected  # the box, in the same view and about as big
    renderer.close()
    classic.close()
