import mujoco
import pytest

from mujoco_module.sim import MAX_SUBSTEPS, SLIP_THRESHOLD_S, SimManager, WorldConfig
from conftest import BLOCK


def test_props_round_trip_and_zero_velocity(sim):
    joint = sim.model.joint("pick_block")
    sim.data.qvel[joint.dofadr[0] : joint.dofadr[0] + 6] = 1.0
    result = sim.set_prop_pose("pick_block", [0.2, 0.1, 0.3], [0, 0, 0, 2])
    assert result["prop"] == "pick_block"
    assert result["position"] == pytest.approx([0.2, 0.1, 0.3])
    assert result["orientation_wxyz"] == pytest.approx([0, 0, 0, 1])
    assert (sim.data.qvel[joint.dofadr[0] : joint.dofadr[0] + 6] == 0).all()
    assert sim.get_prop_pose("pick_block")["position"] == pytest.approx([0.2, 0.1, 0.3])


def test_park_props_restores_spawn(sim):
    sim.set_prop_pose("pick_block", [0.5, 0.5, 0.5], [1, 0, 0, 0])
    parked = sim.park_props(["pick_block"])
    assert parked["poses"]["pick_block"]["position"] == pytest.approx(BLOCK["position"])


def test_fixed_and_unknown_props_are_rejected(sim):
    pad = {"name": "pad", "fixed": True, "size": 0.2, "position": [0.3, -0.2, 0.005]}
    sim.configure_world(WorldConfig.from_attrs({"props": [BLOCK, pad]}))
    with pytest.raises(ValueError, match="fixed"):
        sim.set_prop_pose("pad", [0, 0, 0], [1, 0, 0, 0])
    with pytest.raises(ValueError, match="unknown prop"):
        sim.get_prop_pose("nope")


def test_prop_config_validation():
    with pytest.raises(ValueError, match="type must be one of"):
        WorldConfig.from_attrs({"props": [{"name": "s", "type": "cone"}]})
    with pytest.raises(ValueError, match="sphere's scale must be uniform"):
        WorldConfig.from_attrs({"props": [{"name": "s", "type": "sphere", "scale": [1, 1, 2]}]})
    with pytest.raises(ValueError, match="non-negative"):
        WorldConfig.from_attrs({"props": [{"name": "b", "static_friction": -1}]})
    with pytest.raises(ValueError, match="dynamic_friction must be non-negative"):
        WorldConfig.from_attrs({"props": [{"name": "b", "dynamic_friction": -1}]})
    with pytest.raises(ValueError, match="duplicate"):
        WorldConfig.from_attrs({"props": [{"name": "b"}, {"name": "b"}]})
    with pytest.raises(ValueError, match="fixed"):
        WorldConfig.from_attrs({"props": [{"name": "b", "fixed": "false"}]})
    with pytest.raises(ValueError, match="real_time"):
        WorldConfig.from_attrs({"real_time": "false"})
    WorldConfig.from_attrs({"props": [{"name": "b", "static_friction": 0}]})


def test_bad_contribution_keeps_running_scene(sim):
    from mujoco_module.sim import Contribution

    before = sim.generation

    def clash(spec):
        spec.worldbody.add_body(name="pick_block")  # duplicate body name

    with pytest.raises(ValueError):
        sim.set_contribution("bad", Contribution(build=clash))
    assert sim.generation == before
    assert "bad" not in sim._contributions


def test_real_time_pacing_and_slips(sim, clock):
    sim.tick()
    assert sim.data.time == 0.0
    clock.now = 0.05
    sim.tick()
    assert sim.data.time == pytest.approx(0.05, abs=sim.model.opt.timestep)
    clock.now = 10.0  # far behind: one tick can only do MAX_SUBSTEPS steps
    sim.tick()
    assert sim.slips == 1
    assert 10.0 - sim.data.time > SLIP_THRESHOLD_S
    assert sim.data.time == pytest.approx(0.05 + MAX_SUBSTEPS * 0.002, abs=0.002)


def test_pause_stops_stepping(sim, clock):
    sim.pause()
    clock.now = 1.0
    sim.tick()
    assert sim.data.time == 0.0
    sim.play()
    clock.now = 1.02
    sim.tick()
    assert sim.data.time == pytest.approx(0.02, abs=0.002)


def test_status_reports_rtf_and_warnings(sim, clock):
    for step in range(1, 11):
        clock.now = step * 0.01
        sim.tick()
    status = sim.status()
    assert status["playing"] is True
    assert status["real_time_factor"] == pytest.approx(1.0, abs=0.25)
    sim.data.warning[int(mujoco.mjtWarning.mjWARN_BADQACC)].number = 2
    assert sim.status()["warnings"] == {"mjWARN_BADQACC": 2}


def test_failing_step_callback_is_removed(sim):
    def boom(_dt):
        raise RuntimeError("boom")

    sim.step_callbacks["boom"] = boom
    sim.advance(0.01)
    assert "boom" not in sim.step_callbacks


def test_run_fails_fast_after_main_loop_stops():
    import threading

    manager = SimManager()
    thread = threading.Thread(target=manager.main_loop, daemon=True)
    thread.start()
    manager.request_stop()
    thread.join(timeout=5)
    with pytest.raises(RuntimeError, match="stopped"):
        manager.run(lambda: None, timeout=5)


def test_rebuild_carries_state_and_inits_only_new_contributions(sim):
    from mujoco_module.sim import Contribution

    inits = []

    def build(spec):
        body = spec.worldbody.add_body(name="pendulum", pos=[1, 1, 1])
        body.add_joint(name="swing", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0])
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05], mass=1.0)
        spec.add_actuator(name="swing", target="swing",
                          trntype=mujoco.mjtTrn.mjTRN_JOINT, gainprm=[1] + [0] * 9)

    def init(model, data):
        inits.append(1)
        data.qpos[model.joint("swing").qposadr[0]] = 0.5

    sim.set_contribution("pendulum", Contribution(build=build, init=init))
    sim.data.ctrl[sim.model.actuator("swing").id] = 0.25
    sim.advance(0.2)
    swing = float(sim.data.qpos[sim.model.joint("swing").qposadr[0]])
    before_t = sim.data.time
    # a new prop listed FIRST shifts every qpos address
    extra = {"name": "aaa_first", "size": 0.03, "position": [-1, -1, 0.5]}
    sim.configure_world(WorldConfig.from_attrs({"props": [extra, BLOCK]}))
    assert sim.data.time == before_t
    assert sim.data.qpos[sim.model.joint("swing").qposadr[0]] == pytest.approx(swing)
    assert sim.data.ctrl[sim.model.actuator("swing").id] == 0.25
    sim.set_contribution("pendulum", Contribution(build=build, init=init))  # replaced
    assert inits == [1]
    sim.reset()
    assert inits == [1, 1]


def test_reconfigure_moves_a_prop_whose_config_pose_changed(sim):
    other = {"name": "other", "size": 0.03, "position": [-0.5, -0.5, 0.5]}
    sim.configure_world(WorldConfig.from_attrs({"props": [BLOCK, other]}))
    # both props move in the sim; only the block's config changes
    sim.set_prop_pose("pick_block", [0.4, 0.4, 0.4], [1, 0, 0, 0])
    sim.set_prop_pose("other", [-0.2, -0.2, 0.2], [1, 0, 0, 0])
    moved = dict(BLOCK, position=[0.7, -0.3, 0.25], orientation_wxyz=[0, 0, 0, 1])
    sim.configure_world(WorldConfig.from_attrs({"props": [moved, other]}))
    block = sim.get_prop_pose("pick_block")
    assert block["position"] == pytest.approx(moved["position"])
    assert block["orientation_wxyz"] == pytest.approx(moved["orientation_wxyz"])
    # an unchanged prop keeps its simulated pose across the rebuild
    assert sim.get_prop_pose("other")["position"] == pytest.approx([-0.2, -0.2, 0.2])


def test_prop_shapes_build_matching_geoms(sim):
    import mujoco

    sim.configure_world(WorldConfig.from_attrs({"props": [
        {"name": "ball", "type": "sphere", "size": 0.06, "position": [0, 0, 0.5]},
        {"name": "can", "type": "cylinder", "size": 0.06, "scale": [1, 1, 2], "position": [0.5, 0, 0.5]},
        {"name": "pill", "type": "capsule", "size": 0.04, "scale": [1, 1, 3], "position": [1, 0, 0.5]},
        {"name": "brick", "size": 0.1, "scale": [1, 2, 0.5], "position": [1.5, 0, 0.5]},
    ]}))
    geom = sim.model.geom
    assert geom("ball").type[0] == mujoco.mjtGeom.mjGEOM_SPHERE
    assert geom("ball").size[0] == pytest.approx(0.03)
    assert geom("can").type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER
    assert tuple(geom("can").size[:2]) == pytest.approx((0.03, 0.06))
    assert geom("pill").type[0] == mujoco.mjtGeom.mjGEOM_CAPSULE
    assert tuple(geom("pill").size[:2]) == pytest.approx((0.02, 0.04))
    assert geom("brick").type[0] == mujoco.mjtGeom.mjGEOM_BOX
    assert tuple(geom("brick").size) == pytest.approx((0.05, 0.1, 0.025))
    sim.advance(1.0)  # they fall and come to rest on the floor
    assert sim.data.body("ball").xpos[2] == pytest.approx(0.03, abs=0.002)
    assert sim.data.body("brick").xpos[2] == pytest.approx(0.025, abs=0.002)


def test_mesh_props_parse_and_build(sim):
    import mujoco
    import trimesh

    from mujoco_module.meshes import MeshSource

    cfg = WorldConfig.from_attrs({"props": [
        {"name": "widget", "type": "mesh", "mesh": "/w.stl", "scale": 0.001, "mass": 0.3,
         "position": [0.3, 0, 0.3]},
    ]})
    (prop,) = cfg.props
    assert prop.shape == "mesh" and prop.mesh == MeshSource("/w.stl", (0.001,) * 3, 0.05)
    hash(cfg)  # stays hashable

    def box(extents, center):
        b = trimesh.creation.box(extents).apply_translation(center)
        return b.vertices.copy(), b.faces.copy()

    pieces = {"widget": [box((0.1, 0.1, 0.02), (0, 0, 0)), box((0.1, 0.1, 0.04), (0, 0, 0.03))]}
    sim.configure_world(cfg, pieces)
    assert sim.model.geom("widget/0").type[0] == mujoco.mjtGeom.mjGEOM_MESH
    assert sim.model.body("widget").mass[0] == pytest.approx(0.3)
    sim.advance(1.0)
    # bottom piece's underside is 10 mm below the body origin
    assert sim.data.body("widget").xpos[2] == pytest.approx(0.01, abs=0.003)
    assert sim.get_prop_pose("widget")["position"][2] == pytest.approx(0.01, abs=0.003)

    moved = sim.set_prop_pose("widget", [0.5, 0, 0.3], [1, 0, 0, 0])
    assert moved["position"] == pytest.approx([0.5, 0, 0.3])
    sim.park_props(["widget"])
    assert sim.get_prop_pose("widget")["position"] == pytest.approx([0.3, 0, 0.3])

    # a rebuild that fails to compile leaves the previous world in place
    bad = WorldConfig.from_attrs({"props": [{"name": "x", "type": "mesh", "mesh": "/x.stl"}]})
    old_cfg, old_pieces, old_textures = sim.cfg, sim.prop_pieces, sim.textures
    with pytest.raises(ValueError):
        sim.configure_world(bad, {"x": []})
    assert sim.cfg is old_cfg and sim.prop_pieces is old_pieces
    assert sim.textures is old_textures


def test_mesh_prop_validation(sim):
    with pytest.raises(ValueError, match="prop w: a mesh prop needs mesh"):
        WorldConfig.from_attrs({"props": [{"name": "w", "type": "mesh"}]})
    with pytest.raises(ValueError, match='prop w: mesh only applies to type "mesh"'):
        WorldConfig.from_attrs({"props": [{"name": "w", "mesh": "/a.stl"}]})
    with pytest.raises(ValueError, match="prop w: threshold"):
        WorldConfig.from_attrs({"props": [{"name": "w", "type": "mesh", "mesh": "/a.stl", "threshold": 2}]})
    with pytest.raises(ValueError, match='prop w: threshold only applies to type "mesh"'):
        WorldConfig.from_attrs({"props": [{"name": "w", "threshold": 0.1}]})
    cfg = WorldConfig.from_attrs({"props": [{"name": "w", "type": "mesh", "mesh": "/a.stl"}]})
    with pytest.raises(ValueError, match="pieces not loaded"):
        sim.configure_world(cfg)


def _link(name, parent, inits):
    """A contribution adding body `name` on body `parent` (None: the world),
    waiting while the parent isn't in the spec."""
    from mujoco_module.sim import Contribution

    def build(spec):
        body = spec.worldbody if parent is None else spec.body(parent)
        if body is None:
            return False
        body.add_body(name=name, pos=[0, 0, 0.1]).add_geom(size=[0.01], mass=0.1)

    return Contribution(build=build, init=lambda _m, _d: inits.append(name))


def test_a_chain_builds_in_any_insertion_order(sim):
    inits = []
    for name, parent in (("camera", "gripper"), ("gripper", "arm"), ("arm", "base"), ("base", None)):
        sim.set_contribution(name, _link(name, parent, inits))
    assert sim.model.body("camera").parentid == sim.model.body("gripper").id
    assert sim._built == {"base", "arm", "gripper", "camera"}
    # each init ran once, on the model it first appeared in: the base's
    assert sorted(inits) == ["arm", "base", "camera", "gripper"]
    # an unrelated contribution doesn't re-init the chain
    sim.set_contribution("other", _link("other", None, inits))
    assert sorted(inits) == ["arm", "base", "camera", "gripper", "other"]


def test_a_missing_parent_leaves_its_dependants_out_until_it_returns(sim):
    inits = []
    sim.set_contribution("arm", _link("arm", "base", inits))
    sim.set_contribution("gripper", _link("gripper", "arm", inits))
    assert sim._built == set() and inits == []  # waiting, without an error
    assert mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "arm") < 0
    sim.set_contribution("base", _link("base", None, inits))
    assert sorted(inits) == ["arm", "base", "gripper"]
    sim.remove_contribution("base")
    assert sim._built == set()
    sim.reset()
    assert len(inits) == 3  # reset inits only what is built
    sim.set_contribution("base", _link("base", None, inits))
    assert sorted(inits[3:]) == ["arm", "base", "gripper"]  # back: init again


def test_pause_at_sim_time_stops_stepping_there_until_resumed(sim, clock):
    waiter = sim.pause_at_sim_time(0.05)
    clock.now = 1.0  # wall time is far past it
    sim.tick()
    assert waiter.result(timeout=0) == {"sim_time_s": pytest.approx(0.05), "paused": True}
    clock.now = 2.0
    sim.tick()
    assert sim.data.time == pytest.approx(0.05)
    assert sim.slips == 0  # stopped, not behind

    # a time already reached stops it where it is
    assert sim.pause_at_sim_time(0.0).result(timeout=0) == {"sim_time_s": pytest.approx(0.05), "paused": True}

    sim.resume_sim_time()
    clock.now = 2.02
    sim.tick()
    assert sim.data.time == pytest.approx(0.07, abs=0.002)
    assert sim.slips == 0


def test_pause_at_sim_time_stops_a_sim_that_is_not_real_time(sim):
    sim.configure_world(WorldConfig.from_attrs({"props": [BLOCK], "real_time": False}))
    waiter = sim.pause_at_sim_time(0.01)
    sim.tick()  # MAX_SUBSTEPS steps would run to 0.1
    assert waiter.result(timeout=0) == {"sim_time_s": pytest.approx(0.01), "paused": True}


def test_a_new_pause_at_sim_time_replaces_one_still_waiting(sim, clock):
    first = sim.pause_at_sim_time(1.0)
    second = sim.pause_at_sim_time(0.01)
    assert first.result(timeout=0) == {"sim_time_s": 0.0, "paused": False}
    clock.now = 1.0
    sim.tick()
    assert second.result(timeout=0) == {"sim_time_s": pytest.approx(0.01), "paused": True}


def test_pause_at_sim_time_answers_at_once_while_the_sim_is_paused(sim, clock):
    waiter = sim.pause_at_sim_time(0.05)
    sim.pause()
    assert waiter.result(timeout=0) == {"sim_time_s": 0.0, "paused": True}
    assert sim.pause_at_sim_time(0.05).result(timeout=0) == {"sim_time_s": 0.0, "paused": True}

    sim.play()
    clock.now = 1.0
    sim.tick()
    assert sim.data.time == pytest.approx(0.05)


def test_pause_at_sim_time_answers_a_reset_from_the_start_of_the_new_run(sim, clock):
    # reset on the way to the time asked for
    sim.advance(0.1)
    waiter = sim.pause_at_sim_time(1.0)
    sim.reset()
    assert waiter.result(timeout=0) == {"sim_time_s": 0.0, "paused": True}

    # reset while stopped: the next command hears of it
    sim.advance(0.1)
    assert sim.pause_at_sim_time(0.1).result(timeout=0)["sim_time_s"] == pytest.approx(0.1)
    sim.reset()
    assert sim.pause_at_sim_time(0.2).result(timeout=0) == {"sim_time_s": 0.0, "paused": True}
    clock.now = 5.0
    sim.tick()
    assert sim.data.time == 0.0


def test_a_waiting_pause_at_sim_time_fails_when_the_sim_stops(running_sim):
    running_sim.configure_world(WorldConfig.from_attrs({}))
    waiter = running_sim.pause_at_sim_time(1e9)
    running_sim.request_stop()
    with pytest.raises(RuntimeError, match="stopped"):
        waiter.result(timeout=5)


@pytest.mark.parametrize("real_time", [True, False])
def test_pause_at_sim_time_stops_where_the_clock_has_rounded_short_of_the_time(sim, clock, real_time):
    sim.configure_world(WorldConfig.from_attrs({"props": [BLOCK], "real_time": real_time}))
    # MuJoCo's clock is a running sum of timesteps: minutes in, it is nanoseconds behind
    behind = 5e-9
    sim.data.time = 0.098 - behind
    waiter = sim.pause_at_sim_time(0.1)
    clock.now = 1.0
    sim.tick()
    stopped_at = waiter.result(timeout=0)["sim_time_s"]
    assert stopped_at == pytest.approx(0.1 - behind, abs=1e-12)  # and not a step later
    assert sim.pause_at_sim_time(0.1).result(timeout=0) == {"sim_time_s": stopped_at, "paused": True}
