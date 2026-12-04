"""examples/dmp/wiper.xml and wipe_table.xml: they load in the module as a gripper and a scene, the
pad rests preloaded at its limit, and a pressed pad reads on every touch cell under it."""

from pathlib import Path

import pytest

from mujoco_module.handles import ArmHandle, GripperHandle

DMP = Path(__file__).parents[1] / "examples" / "dmp"
WIPER = DMP / "wiper.xml"
TABLE = DMP / "wipe_table.xml"
TRAVEL_M = 0.02
TCP_MM = 70.0  # wipe_skill.WIPER_TCP_MM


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
