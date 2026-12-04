"""examples/dmp/cabinet.xml: it loads as a scene, its drawers, sensors and handles sit where
examples/dmp/dmp_skill.py assumes, and a pulled drawer slides out on its own."""

from pathlib import Path

import mujoco
import numpy as np

from mujoco_module.scenes import load_scene

CABINET = Path(__file__).parents[1] / "examples" / "dmp" / "cabinet.xml"
HANDLE_Z_M = (0.21, 0.39, 0.57)  # dmp_skill.HANDLE_Z_MM, in metres
HANDLE_OUT_M = 0.035  # dmp_skill.HANDLE_OUT_MM


def model():
    m = mujoco.MjModel.from_xml_path(str(CABINET))
    return m, mujoco.MjData(m)


def test_cabinet_loads_as_a_scene():
    load_scene("cabinet", str(CABINET))  # raises on anything a scene can't hold


def test_three_drawers_with_sensors_and_handles():
    m, data = model()
    mujoco.mj_forward(m, data)
    for i, z in enumerate(HANDLE_Z_M):
        joint = m.joint(f"drawer_{i}")
        assert joint.type == mujoco.mjtJoint.mjJNT_SLIDE
        assert np.allclose(joint.range, [0.0, 0.25])
        m.sensor(f"drawer_{i}_open")  # KeyError if missing
        assert np.allclose(data.site(f"drawer_{i}_handle").xpos, [HANDLE_OUT_M, 0.0, z])


def test_drawers_touch_nothing_closed_or_open():
    m, data = model()
    for q in (0.0, 0.25):
        for i in range(3):
            data.joint(f"drawer_{i}").qpos[0] = q
        mujoco.mj_forward(m, data)
        assert data.ncon == 0


def test_a_pulled_drawer_slides_out_alone():
    m, data = model()
    body = m.body("drawer_1").id
    for _ in range(int(2.0 / m.opt.timestep)):
        data.xfrc_applied[body] = [30.0, 0, 0, 0, 0, 0]
        mujoco.mj_step(m, data)
    opened = [float(data.joint(f"drawer_{i}").qpos[0]) for i in range(3)]
    assert opened[1] > 0.2
    assert opened[0] < 1e-3 and opened[2] < 1e-3
