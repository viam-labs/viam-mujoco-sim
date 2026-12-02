"""A world prop keeps its spawn pose when what holds it is added after it
started falling; a prop something moved keeps its place."""

import mujoco
import pytest

from mujoco_module.models.scene import scene_contribution
from mujoco_module.scenes import load_scene
from mujoco_module.sim import Contribution, WorldConfig

KEPT = 0.02  # m: a rebuild recomputes poses, so a rolling prop reads one step further on
SPAWN = (1.0, 0.5, 0.781)
# the slam-nav course's cup: 70 mm wide, 60 mm tall, 1 mm above a 0.75 m cabinet
CUP = {"name": "cup", "type": "cylinder", "size": 0.07, "scale": [1, 1, 0.857],
       "position": list(SPAWN), "mass": 0.25}

# worldbody geoms, as in the course's office: no body of their own, and the
# scene's plane replaces the world's floor
OFFICE = """
<mujoco>
  <worldbody>
    <geom type="plane" size="0 0 0.05"/>
    <geom type="box" size="0.25 0.3 0.375" pos="1 0.5 0.375"/>
  </worldbody>
</mujoco>
"""


def configure(sim, *props, **attrs):
    sim.configure_world(WorldConfig.from_attrs({"props": list(props), **attrs}))


def where(sim, name="cup"):
    return sim.get_prop_pose(name)["position"]


def on_cabinet(sim, name="cup", spawn=SPAWN):
    return where(sim, name) == pytest.approx(spawn, abs=0.003)


def box(center, half, name="cabinet"):
    """A fixed box, as an obstacle builds one."""
    def build(spec):
        body = spec.worldbody.add_body(name=f"{name}/obstacle", pos=list(center))
        body.add_geom(name=f"{name}/obstacle", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(half))

    return Contribution(build=build)


CABINET = box((1.0, 0.5, 0.375), (0.25, 0.3, 0.375))


def pusher(axis, pos, half=(0.02, 0.15, 0.15), mass=5.0):
    """A block on an actuated slide, standing in for a robot."""
    def build(spec):
        body = spec.worldbody.add_body(name="pusher", pos=list(pos), gravcomp=1)
        body.add_joint(name="pusher/slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=list(axis))
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=list(half), mass=mass)
        actuator = spec.add_actuator(
            name="pusher/drive", target="pusher/slide", trntype=mujoco.mjtTrn.mjTRN_JOINT
        )
        actuator.set_to_position(kp=2000.0, kv=200.0)

    return Contribution(build=build)


def drive(sim, target, seconds=1.0):
    sim.data.actuator("pusher/drive").ctrl = target
    sim.advance(seconds)


def office(tmp_path):
    path = tmp_path / "office.xml"
    path.write_text(OFFICE)
    position, quat = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
    return scene_contribution("office", load_scene("office", str(path), position, quat), position, quat)


# 0.02 s: still just above the cabinet's top; 0.2 s: in mid-air inside it; 2 s: on the floor
@pytest.mark.parametrize("seconds", [0.02, 0.2, 2.0])
@pytest.mark.parametrize("kind", ["scene", "obstacle"])
def test_prop_is_on_a_surface_that_arrives_late(sim, tmp_path, kind, seconds):
    configure(sim, CUP)
    sim.advance(seconds)
    sim.set_contribution("office", office(tmp_path) if kind == "scene" else CABINET)
    sim.advance(1.0)
    assert on_cabinet(sim)
    assert sim.get_prop_pose("cup")["orientation_wxyz"][0] == pytest.approx(1.0, abs=1e-3)


def test_unrelated_arrivals_before_and_after_the_surface(sim):
    configure(sim, CUP)
    sim.advance(1.0)
    sim.set_contribution("wall", box((3.0, 0.0, 0.5), (0.1, 1.0, 0.5), "wall"))
    sim.advance(0.5)
    assert where(sim)[2] == pytest.approx(0.03, abs=0.003)  # nothing to hold it yet
    sim.set_contribution("cabinet", CABINET)
    sim.advance(0.5)
    before = where(sim)
    sim.set_contribution("bench", box((-3.0, 0.0, 0.5), (0.1, 1.0, 0.5), "bench"))
    assert where(sim) == pytest.approx(before, abs=KEPT)
    assert on_cabinet(sim)


def test_stacked_props_come_back_together(sim):
    top = (1.0, 0.5, 0.842)
    configure(sim, CUP, {**CUP, "name": "lid", "position": list(top)})
    sim.advance(2.0)
    sim.set_contribution("cabinet", CABINET)
    sim.advance(1.0)
    assert on_cabinet(sim)
    assert on_cabinet(sim, "lid", top)


def test_a_thin_shelf_is_not_missed(sim):
    configure(sim, CUP)
    sim.advance(2.0)
    sim.set_contribution("shelf", box((1.0, 0.5, 0.749), (0.25, 0.3, 0.001), "shelf"))
    sim.advance(1.0)
    assert on_cabinet(sim)


def test_prop_waits_for_a_robots_tray(sim):
    """A tray that moves holds a prop too."""
    configure(sim, CUP)
    sim.advance(2.0)
    sim.set_contribution("pusher", pusher((0, 0, 1), (1.0, 0.5, 0.74), (0.2, 0.2, 0.01)))
    sim.advance(1.0)
    assert where(sim) == pytest.approx(SPAWN, abs=0.01)


def test_scene_prop_is_on_a_later_obstacle(sim, tmp_path):
    path = tmp_path / "props.xml"
    path.write_text('<mujoco><worldbody><body name="crate" pos="1 0.5 0.8"><freejoint/>'
                    '<geom type="box" size="0.05 0.05 0.05" mass="0.5"/></body></worldbody></mujoco>')
    position, quat = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
    sim.set_contribution(
        "cell", scene_contribution("cell", load_scene("cell", str(path), position, quat), position, quat)
    )
    sim.advance(2.0)
    sim.set_contribution("cabinet", CABINET)
    sim.advance(1.0)
    assert on_cabinet(sim, "cell/crate", (1.0, 0.5, 0.8))


def test_prop_survives_its_surface_being_edited(sim):
    """viam-server closes a resource and makes it again: the cup falls in between."""
    configure(sim, CUP)
    sim.set_contribution("cabinet", CABINET)
    sim.advance(1.0)
    sim.remove_contribution("cabinet")
    sim.advance(1.0)
    sim.set_contribution("cabinet", CABINET)
    sim.advance(1.0)
    assert on_cabinet(sim)


def test_a_hot_reloaded_pose_is_the_new_spawn(sim):
    configure(sim, CUP)
    sim.set_contribution("cabinet", CABINET)
    sim.advance(1.0)
    sim.remove_contribution("cabinet")  # the world's dependents close first
    moved = (0.95, 0.6, 0.781)
    configure(sim, {**CUP, "position": list(moved)})
    sim.advance(1.0)
    sim.set_contribution("cabinet", CABINET)
    sim.advance(1.0)
    assert on_cabinet(sim, spawn=moved)
    sim.set_contribution("wall", box((3.0, 0.0, 0.5), (0.1, 1.0, 0.5), "wall"))
    assert on_cabinet(sim, spawn=moved)


def test_prop_where_nothing_new_is_under_it_keeps_its_place(sim):
    """Untouched, but it rolled off what was already there."""
    ball = {"name": "ball", "type": "sphere", "size": 0.06, "position": [1.24, 0.5, 0.79]}
    configure(sim, ball, {"name": "tip", "fixed": True, "size": 0.02, "position": [1.21, 0.5, 0.77]})
    sim.set_contribution("cabinet", CABINET)
    sim.advance(2.0)
    before = where(sim, "ball")
    assert before[2] < 0.1
    sim.set_contribution("wall", box((-3.0, 0.0, 0.5), (0.1, 1.0, 0.5), "wall"))
    assert where(sim, "ball") == pytest.approx(before, abs=KEPT)


def test_set_prop_pose_keeps_its_place(sim):
    configure(sim, CUP)
    sim.advance(1.0)
    sim.set_prop_pose("cup", [1.5, 0.5, 0.03], [1, 0, 0, 0])
    sim.advance(0.1)
    sim.set_contribution("cabinet", CABINET)
    sim.advance(0.5)
    assert where(sim) == pytest.approx([1.5, 0.5, 0.03], abs=0.003)


@pytest.mark.parametrize("command", ["park", "reset"])
def test_park_and_reset_start_over(sim, command):
    configure(sim, CUP)
    sim.set_prop_pose("cup", [1.5, 0.5, 0.03], [1, 0, 0, 0])
    sim.park_props(["cup"]) if command == "park" else sim.reset()
    sim.advance(1.0)
    sim.set_contribution("cabinet", CABINET)
    sim.advance(1.0)
    assert on_cabinet(sim)


def test_pushed_prop_keeps_its_place(sim):
    configure(sim, CUP)
    sim.set_contribution("pusher", pusher((1, 0, 0), (0.5, 0.5, 0.2)))
    sim.advance(1.0)
    drive(sim, 0.75)
    drive(sim, 0.0)
    pushed = where(sim)
    assert pushed[0] > 1.25
    sim.set_contribution("shelf", box((1.0, 0.5, 0.74), (0.2, 0.3, 0.01), "shelf"))
    assert where(sim) == pytest.approx(pushed, abs=KEPT)


def test_prop_pushed_by_another_prop_keeps_its_place(sim):
    block = {"name": "block", "size": 0.1, "position": [0.8, 0.5, 0.05], "mass": 0.2}
    configure(sim, CUP, block)
    sim.set_contribution("pusher", pusher((1, 0, 0), (0.5, 0.5, 0.2)))
    sim.advance(1.0)
    drive(sim, 0.6)
    drive(sim, 0.0)
    pushed = where(sim)
    assert pushed[0] > 1.1
    sim.set_contribution("shelf", box((1.0, 0.5, 0.74), (0.2, 0.3, 0.01), "shelf"))
    assert where(sim) == pytest.approx(pushed, abs=KEPT)


def test_carried_prop_keeps_its_place(sim):
    """Set down on the floor by what carried it off the cabinet, then the cabinet is edited."""
    configure(sim, CUP)
    sim.set_contribution("pusher", pusher((0, 0, 1), (1.0, 0.5, 0.74), (0.2, 0.2, 0.01)))
    sim.advance(0.5)
    drive(sim, -0.73)
    carried = where(sim)
    assert carried[2] < 0.1
    sim.set_contribution("cabinet", box((1.0, 0.5, 0.6), (0.1, 0.1, 0.01)))
    assert where(sim) == pytest.approx(carried, abs=KEPT)


def test_moved_prop_stays_moved_across_rebuilds(sim):
    configure(sim, CUP)
    sim.set_prop_pose("cup", [1.0, 0.5, 1.2], [1, 0, 0, 0])
    for index in range(3):
        sim.set_contribution(f"wall{index}", box((3.0 + index, 0.0, 0.5), (0.1, 1.0, 0.5), f"wall{index}"))
    sim.advance(2.0)
    fell = where(sim)
    sim.set_contribution("cabinet", box((1.0, 0.5, 0.6), (0.1, 0.1, 0.01)))
    assert where(sim) == pytest.approx(fell, abs=KEPT)
    # a prop that left the config and came back starts over
    configure(sim)
    configure(sim, CUP)
    sim.advance(0.5)
    sim.remove_contribution("cabinet")
    sim.advance(1.0)
    sim.set_contribution("cabinet", CABINET)
    assert on_cabinet(sim)


def test_not_put_back_into_something_that_overlaps_its_spawn(sim, caplog):
    configure(sim, CUP)
    sim.advance(1.0)
    fell = where(sim)
    sim.set_contribution("crate", box((1.0, 0.5, 0.7), (0.2, 0.2, 0.1), "crate"))
    assert where(sim) == pytest.approx(fell, abs=KEPT)
    assert "overlapping its spawn pose" in caplog.text


# an idle belt under the cup's spawn, and a shelf just above it that comes later
BELT = ((1, 0, 0), (1.0, 0.5, 0.3), (0.3, 0.3, 0.01))
SHELF = box((1.0, 0.5, 0.749), (0.25, 0.3, 0.001), "shelf")


def test_landing_on_something_that_moves_is_only_falling(sim):
    configure(sim, CUP)
    sim.set_contribution("pusher", pusher(*BELT))
    sim.advance(1.0)
    assert where(sim)[2] == pytest.approx(0.34, abs=0.005)  # on the belt
    sim.set_contribution("shelf", SHELF)
    sim.advance(0.5)
    assert on_cabinet(sim)


def test_a_belt_that_moves_a_landed_prop_moves_it(sim):
    configure(sim, CUP)
    sim.set_contribution("pusher", pusher(*BELT))
    sim.advance(1.0)
    drive(sim, 0.1)
    moved = where(sim)
    assert moved[0] > 1.05  # carried most of the way; it slips a little
    sim.set_contribution("shelf", SHELF)
    assert where(sim) == pytest.approx(moved, abs=KEPT)
