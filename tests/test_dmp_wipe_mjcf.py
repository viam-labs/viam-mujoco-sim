"""examples/dmp/wiper.xml and wipe_table.xml: they load in the module as a gripper and a scene, the
pad rests preloaded at its limit, and a pressed pad reads on every touch cell under it."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from mujoco_module.handles import ArmHandle, GripperHandle
from mujoco_module.scenes import load_scene

DMP = Path(__file__).parents[1] / "examples" / "dmp"
WIPER = DMP / "wiper.xml"
TABLE = DMP / "wipe_table.xml"
TRAVEL_M = 0.02
TCP_MM = 70.0  # wipe_skill.WIPER_TCP_MM
THRESHOLD_N = 0.3  # wipe_skill.TOUCH_N


@pytest.fixture
def wiper(sim):
    ArmHandle(sim, "arm", {"asset": "ur5e"})
    return GripperHandle(sim, "wiper", "arm", {"mjcf": str(WIPER)})


def test_wiper_opens_retracted_and_closes_extended(wiper):
    assert (wiper.open_q, wiper.closed_q) == (0.0, pytest.approx(TRAVEL_M))


def test_free_pad_rests_preloaded_at_its_limit(sim, wiper):
    wiper.close_jaws()
    sim.advance(0.5)
    assert wiper.jaw() == pytest.approx(TRAVEL_M, abs=5e-4)
    wiper.open_jaws()
    sim.advance(0.5)
    assert wiper.jaw() == pytest.approx(0.0, abs=5e-4)


def test_tcp_is_the_retracted_pad_face(wiper):
    assert wiper.measure()["tcp_mm"] == pytest.approx(TCP_MM, abs=2.0)


def test_table_loads_as_a_scene_with_360_cells():
    load_scene("table", str(TABLE))  # raises on anything a scene can't hold
    m = mujoco.MjModel.from_xml_path(str(TABLE))
    names = {m.sensor(i).name for i in range(m.nsensor)}
    assert names == {f"cell_{r}_{c}" for r in range(18) for c in range(20)}
    data = mujoco.MjData(m)
    mujoco.mj_forward(m, data)
    assert np.allclose(data.site("cell_0_0").xpos, [0.01, 0.01, 0.0])
    assert np.allclose(data.site("cell_17_19").xpos, [0.39, 0.35, 0.0])
    assert m.site("cell_0_0").bodyid == m.body("table").id


def pressed(press_m: float, tilt_deg: float = 0.0):
    """The table, and the wiper on a mocap holder (the flange) pointing down, tilted tilt_deg about
    x and 0.6 x that about y, centred on the 5 x 3 cells cols 5-9, rows 4-6, high enough that the
    free extended face would be press_m below the surface. Settled for 1 s with the pad driven
    extended."""
    spec = mujoco.MjSpec.from_file(str(TABLE))
    quat = np.zeros(4)
    mujoco.mju_euler2Quat(quat, np.radians([180.0 + tilt_deg, 0.6 * tilt_deg, 0.0]), "xyz")
    holder = spec.worldbody.add_body(
        name="holder",
        mocap=True,
        pos=[0.15, 0.11, TRAVEL_M - press_m + TCP_MM / 1000.0],
        quat=quat,
    )
    frame = holder.add_frame()
    spec.attach(mujoco.MjSpec.from_file(str(WIPER)), prefix="w/", frame=frame)
    m = spec.compile()
    data = mujoco.MjData(m)
    data.ctrl[0] = 0.03
    for _ in range(int(1.0 / m.opt.timestep)):
        mujoco.mj_step(m, data)
    return m, data


def test_pressed_pad_reads_on_every_cell_under_it():
    _, data = pressed(0.010)
    under = {f"cell_{r}_{c}" for r in range(4, 7) for c in range(5, 10)}
    for name in under:
        assert data.sensor(name).data[0] > THRESHOLD_N, name
    for name in ("cell_4_10", "cell_3_7"):
        assert data.sensor(name).data[0] == 0.0, name
    assert data.sensor("cell_15_15").data[0] == 0.0
    assert data.joint("w/pad_slide").qpos[0] == pytest.approx(0.010, abs=1e-3)


def test_a_tilted_flange_still_loads_every_cell():
    """The arm holds the flange about 0.6 degrees off level under the push; the pad's gimbal keeps
    the whole face down. Without it, one side reads 0 N."""
    _, data = pressed(0.005, tilt_deg=1.0)
    for name in (f"cell_{r}_{c}" for r in range(4, 7) for c in range(5, 10)):
        assert data.sensor(name).data[0] > THRESHOLD_N, name
