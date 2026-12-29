import asyncio

import mujoco
import numpy as np
import pytest
from grpclib import Status
from viam.errors import ViamGRPCError
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from mujoco_module.handles import ArmHandle, GripperHandle
from mujoco_module.models.gripper import MujocoGripper
from mujoco_module.sim import WorldConfig


@pytest.fixture
def cell(sim):
    arm = ArmHandle(sim, "pick-arm", {"asset": "lite6"})
    gripper = GripperHandle(sim, "pick-gripper", "pick-arm", {"grip_force_n": 5.0})
    return arm, gripper


def test_open_and_close_move_the_jaw(sim, cell):
    _, gripper = cell
    gripper.open_jaws()
    sim.advance(0.5)
    assert gripper.jaw() == pytest.approx(gripper.open_q, abs=0.001)
    assert not gripper.is_moving()
    gripper.close_jaws()
    sim.advance(0.01)
    assert gripper.is_moving()
    sim.advance(0.5)
    assert gripper.jaw() == pytest.approx(gripper.closed_q, abs=0.001)
    assert not gripper.firm_grasp()  # closed on nothing


def test_grasp_holds_and_lifts_block(sim, cell):
    arm, gripper = cell
    gripper.open_jaws()
    sim.advance(0.5)
    tip = sim.data.site("pick-arm/end_effector").xpos.copy()
    # Place the block between the open jaws, weightless while they close.
    sim.set_prop_pose("pick_block", list(tip + [0, 0, 0.006]), [1, 0, 0, 0])
    gravity = sim.model.opt.gravity.copy()
    sim.model.opt.gravity[:] = 0
    gripper.close_jaws()
    sim.advance(0.5)
    sim.model.opt.gravity[:] = gravity
    sim.advance(0.5)
    assert gripper.firm_grasp()
    start_z = sim.get_prop_pose("pick_block")["position"][2]
    arm.set_joint_targets([0.0, -0.4, 1.57, 0.0, 1.57, 0.0])
    sim.advance(3.0)
    assert gripper.firm_grasp()
    assert sim.get_prop_pose("pick_block")["position"][2] - start_z > 0.05


def test_held_block_does_not_creep_over_many_short_moves(sim, cell):
    # each start and stop used to slide the block down the Lite6's jaws until it fell out
    arm, gripper = cell
    gripper.open_jaws()
    sim.advance(0.5)
    tip = sim.data.site("pick-arm/end_effector")
    sim.set_prop_pose("pick_block", list(tip.xpos + [0, 0, 0.006]), [1, 0, 0, 0])
    gravity = sim.model.opt.gravity.copy()
    sim.model.opt.gravity[:] = 0
    gripper.close_jaws()
    sim.advance(0.5)
    sim.model.opt.gravity[:] = gravity
    sim.advance(0.5)

    def offset():
        return np.linalg.norm(np.array(sim.get_prop_pose("pick_block")["position"]) - tip.xpos)

    start = offset()
    for i in range(20):  # 10 mm hops, as cell.py pick makes
        arm.set_joint_targets([0.0, -0.4 + (0.02 if i % 2 else -0.02), 1.57, 0.0, 1.57, 0.0])
        sim.advance(1.0)
    assert gripper.firm_grasp()
    assert offset() - start < 0.002


def test_an_integrated_jaw_gripper_brings_grasping_contacts_and_takes_them_away(sim, cell):
    _, gripper = cell  # the Lite6's own gripper, in its arm's file
    assert sim.model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert sim.model.opt.impratio == 10
    gripper.close()
    defaults = mujoco.MjSpec().option
    assert sim.model.opt.cone == defaults.cone
    assert sim.model.opt.impratio == defaults.impratio


def test_gripper_requires_attached_arm(sim):
    with pytest.raises(RuntimeError, match="configure the arm or gantry first"):
        GripperHandle(sim, "pick-gripper", "missing-arm", {})


def test_gripper_survives_arm_removal_and_releases_on_close(sim, cell):
    arm, gripper = cell
    arm.close()
    sim.advance(0.05)  # arm absent: the callback must not crash
    with pytest.raises(RuntimeError, match="not in the scene"):
        gripper.jaw()
    ArmHandle(sim, "pick-arm", {"asset": "lite6"})
    gripper.open_jaws()
    sim.advance(0.5)
    assert gripper.jaw() == pytest.approx(gripper.open_q, abs=0.001)
    gripper.close()
    actuator = sim.model.actuator("pick-arm/gripper").id
    assert sim.data.ctrl[actuator] == 0.0


def test_one_finger_touching_a_block_is_not_holding(sim, cell):
    import mujoco
    import numpy as np

    _, gripper = cell
    gripper.open_jaws()
    sim.advance(0.5)
    left = sim.data.geom("pick-arm/gripper_left_finger").xpos.copy()
    right = sim.data.geom("pick-arm/gripper_right_finger").xpos.copy()
    outward = (left - right) / np.linalg.norm(left - right)
    # the block overlaps the left fingertip from outside the jaws
    sim.set_prop_pose("pick_block", list(left + outward * 0.015), [1, 0, 0, 0])
    mujoco.mj_forward(sim.model, sim.data)
    block = sim.model.body("pick_block").id
    fingers = {"pick-arm/gripper_left_finger", "pick-arm/gripper_right_finger"}
    touching = [
        c for c in sim.data.contact[: sim.data.ncon]
        if block in (sim.model.geom_bodyid[c.geom1], sim.model.geom_bodyid[c.geom2])
        and {sim.model.body(sim.model.geom_bodyid[g]).name for g in (c.geom1, c.geom2)} & fingers
    ]
    assert touching
    assert not gripper.firm_grasp()


def test_force_stop_releases_and_grip_force_is_bounded_by_ctrlrange(sim, cell):
    _, gripper = cell
    gripper.close_jaws()
    sim.advance(0.1)
    gripper.stop()
    sim.step_once()
    assert sim.data.ctrl[sim.model.actuator("pick-arm/gripper").id] == 0.0
    with pytest.raises(ValueError, match=r"grip_force_n 20.0 is outside the actuator's ctrlrange \[-10.0, 10.0\]"):
        GripperHandle(sim, "strong", "pick-arm", {"grip_force_n": 20})


POSITION_GRIPPER_MJCF = """<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.3">
      <geom size="0.03" pos="0 0 -0.06"/>
      <body name="l1"><joint name="a" axis="0 0 1"/><geom size="0.02"/>
        <site name="attachment_site"/>
        <body name="hand" pos="0 0 0.05"><geom size="0.02" contype="0" conaffinity="0"/>
          <body name="finger"><joint name="f" type="slide" axis="0 1 0" range="0 0.04"/>
            <geom type="box" size="0.005 0.005 0.005" pos="0 0 0.03"/></body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_a" joint="a" kp="50" kv="5"/>
    <position name="grip" joint="f" kp="100" kv="5" ctrlrange="0 0.04"/>
  </actuator>
</mujoco>"""

ONE_JOINT_SVA = {
    "name": "one",
    "links": [
        {"id": "base", "parent": "world", "translation": {"x": 0, "y": 0, "z": 300}},
        {"id": "tool", "parent": "a", "translation": {"x": 0, "y": 0, "z": 0}},
    ],
    "joints": [{"id": "a", "type": "revolute", "parent": "base", "axis": {"x": 0, "y": 0, "z": 1}}],
}


@pytest.fixture
def position_arm(sim, tmp_path):
    import json

    def make(mjcf=POSITION_GRIPPER_MJCF):
        (tmp_path / "arm.xml").write_text(mjcf)
        (tmp_path / "arm.json").write_text(json.dumps(ONE_JOINT_SVA))
        return ArmHandle(
            sim, "arm", {"mjcf": str(tmp_path / "arm.xml"), "kinematics_url": str(tmp_path / "arm.json")}
        )

    return make


def test_position_gripper_opens_closes_and_stops_where_it_is(sim, position_arm):
    position_arm()
    # grip_force_n means nothing to a position gripper
    gripper = GripperHandle(sim, "g", "arm", {"grip_force_n": 1000})
    assert (gripper.open_q, gripper.closed_q) == (0.0, pytest.approx(0.04))
    gripper.close_jaws()
    sim.advance(0.5)
    assert gripper.jaw() == pytest.approx(0.04, abs=1e-3)
    gripper.open_jaws()
    sim.advance(0.03)
    gripper.stop()
    stopped = gripper.jaw()
    assert 0.002 < stopped < 0.038
    sim.advance(0.5)
    assert gripper.jaw() == pytest.approx(stopped, abs=2e-3)
    assert not gripper.is_moving()


def test_gripper_actuator_inference_errors(sim, position_arm):
    position_arm(POSITION_GRIPPER_MJCF.replace('<position name="grip" joint="f" kp="100" kv="5" ctrlrange="0 0.04"/>', ""))
    with pytest.raises(ValueError, match="has no gripper actuator"):
        GripperHandle(sim, "g", "arm", {})
    with pytest.raises(ValueError, match="actuator 'nope' is not in the MJCF"):
        GripperHandle(sim, "g", "arm", {"actuator": "nope"})


BARE_ARM_MJCF = POSITION_GRIPPER_MJCF.replace(
    '<position name="grip" joint="f" kp="100" kv="5" ctrlrange="0 0.04"/>', ""
)

GRIPPER_MJCF = """<mujoco>
  <option cone="elliptic" impratio="10"/>
  <worldbody>
    <body name="palm"><geom type="box" size="0.02 0.02 0.01"/>
      <body name="jaw" pos="0 0 0.03">
        <joint name="slide" type="slide" axis="0 1 0" range="0 0.03"/>
        <geom type="box" size="0.005 0.005 0.01"/>
      </body>
    </body>
  </worldbody>
  <actuator><position name="drive" joint="slide" kp="100" kv="5" ctrlrange="0 0.03"/></actuator>
</mujoco>"""


@pytest.fixture
def gripper_file(tmp_path):
    path = tmp_path / "gripper.xml"
    path.write_text(GRIPPER_MJCF)
    return str(path)


def test_gripper_mjcf_attaches_at_the_flange_with_its_options(sim, position_arm, gripper_file):
    import mujoco

    position_arm(BARE_ARM_MJCF)
    gripper = GripperHandle(sim, "g", "arm", {"mjcf": gripper_file})
    assert sim.data.body("g/palm").xpos == pytest.approx(sim.data.site("arm/attachment_site").xpos)
    assert sim.model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert sim.model.opt.impratio == 10
    gripper.close_jaws()
    sim.advance(0.5)
    assert gripper.jaw() == pytest.approx(0.03, abs=1e-3)
    gripper.open_jaws()
    sim.advance(0.5)
    assert gripper.jaw() == pytest.approx(0.0, abs=1e-3)
    gripper.close()
    assert mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "g/palm") < 0
    defaults = mujoco.MjSpec().option  # the gripper took its contact settings with it
    assert sim.model.opt.cone == defaults.cone
    assert sim.model.opt.impratio == defaults.impratio


def test_attached_gripper_follows_its_arm_out_and_back(sim, position_arm, gripper_file):
    arm = position_arm(BARE_ARM_MJCF)
    gripper = GripperHandle(sim, "g", "arm", {"mjcf": gripper_file})
    arm.close()
    sim.advance(0.05)
    with pytest.raises(RuntimeError, match="not in the scene"):
        gripper.jaw()
    position_arm(BARE_ARM_MJCF)
    gripper.close_jaws()
    sim.advance(0.5)
    assert gripper.jaw() == pytest.approx(0.03, abs=1e-3)


def test_gripper_mjcf_on_an_arm_with_its_own_gripper_is_an_error(sim, cell, gripper_file):
    with pytest.raises(ValueError, match="arm 'pick-arm' already has a gripper in its MJCF"):
        GripperHandle(sim, "g", "pick-arm", {"mjcf": gripper_file})


def test_gripper_mjcf_with_two_actuators_is_an_error(sim, position_arm, tmp_path):
    position_arm(BARE_ARM_MJCF)
    path = tmp_path / "two.xml"
    path.write_text(GRIPPER_MJCF.replace("</actuator>", '<motor name="extra" joint="slide"/></actuator>'))
    with pytest.raises(ValueError, match=r"more than one gripper actuator \['drive', 'extra'\]; set actuator"):
        GripperHandle(sim, "g", "arm", {"mjcf": str(path)})
    # naming one picks it
    GripperHandle(sim, "g", "arm", {"mjcf": str(path), "actuator": "drive"})


def test_unnamed_finger_bodies_under_a_named_root_still_grip(sim, position_arm):
    position_arm(POSITION_GRIPPER_MJCF.replace('<body name="finger">', "<body>"))
    gripper = GripperHandle(sim, "g", "arm", {})
    gripper.close_jaws()
    sim.advance(0.5)
    assert gripper.jaw() == pytest.approx(0.04, abs=1e-3)
    assert not gripper.firm_grasp()  # reads without a KeyError


def test_unnamed_root_body_is_an_error(sim, position_arm, tmp_path):
    position_arm(BARE_ARM_MJCF)
    unnamed_root = tmp_path / "root.xml"
    unnamed_root.write_text(GRIPPER_MJCF.replace('<body name="palm">', "<body>"))
    with pytest.raises(ValueError, match="root body has no name"):
        GripperHandle(sim, "g", "arm", {"mjcf": str(unnamed_root)})


SUCTION_MJCF = """<mujoco>
  <worldbody>
    <body name="tool"><geom type="cylinder" size="0.02 0.01" pos="0.08 0 0.01"/>
      <body name="cup" pos="0.08 0 0.0225">
        <geom type="cylinder" size="0.0125 0.0025" margin="0.002"/>
      </body>
    </body>
  </worldbody>
  <actuator><adhesion name="suction" body="cup" ctrlrange="0 1" gain="20"/></actuator>
</mujoco>"""


@pytest.fixture
def suction_file(tmp_path):
    path = tmp_path / "suction.xml"
    path.write_text(SUCTION_MJCF)
    return str(path)


def ctrl(sim, actuator):
    return sim.data.ctrl[sim.model.actuator(actuator).id]


def test_suction_grab_open_and_stop_set_the_vacuum(sim, position_arm, suction_file):
    position_arm(BARE_ARM_MJCF)
    gripper = GripperHandle(sim, "g", "arm", {"mjcf": suction_file})
    assert gripper.suction
    gripper.close_jaws()
    sim.step_once()
    assert ctrl(sim, "g/suction") == 1.0
    assert gripper.vacuum() == 1.0
    gripper.stop()  # keeps the vacuum: a held object is not dropped
    sim.step_once()
    assert ctrl(sim, "g/suction") == 1.0
    assert not gripper.is_moving()
    gripper.open_jaws()
    sim.step_once()
    assert ctrl(sim, "g/suction") == 0.0
    assert gripper.vacuum() == 0.0


def test_suction_grip_force_is_the_adhesion_force(sim, position_arm, suction_file):
    position_arm(BARE_ARM_MJCF)
    gripper = GripperHandle(sim, "g", "arm", {"mjcf": suction_file, "grip_force_n": 5})
    gripper.close_jaws()
    sim.step_once()
    assert ctrl(sim, "g/suction") == pytest.approx(0.25)  # 5 N of a 20 N gain
    assert gripper.vacuum() == pytest.approx(0.25)
    with pytest.raises(ValueError, match=r"grip_force_n 30.0 is outside the suction actuator's range \[0, 20\] N"):
        GripperHandle(sim, "g2", "arm", {"mjcf": suction_file, "grip_force_n": 30})
    with pytest.raises(ValueError, match="open and closed do not apply to a suction gripper"):
        GripperHandle(sim, "g2", "arm", {"mjcf": suction_file, "open": 0, "closed": 1})


def test_suction_holds_a_free_body_only_with_the_vacuum_on(sim, position_arm, suction_file):
    import mujoco

    from conftest import BLOCK
    from mujoco_module.sim import WorldConfig

    position_arm(BARE_ARM_MJCF)
    gripper = GripperHandle(sim, "g", "arm", {"mjcf": suction_file})
    top = sim.data.body("g/cup").xpos + [0, 0, 0.0025]
    on_cup = list(top + [0, 0, BLOCK["size"] / 2])
    sim.set_prop_pose("pick_block", on_cup, [1, 0, 0, 0])
    assert not gripper.firm_grasp()  # touching, vacuum off
    gripper.close_jaws()
    assert gripper.firm_grasp()
    gripper.open_jaws()
    assert not gripper.firm_grasp()  # released, though still touching
    # a fixed body (like an obstacle) under vacuum is not holding
    shelf = {"name": "shelf", "type": "cube", "size": BLOCK["size"], "fixed": True, "position": on_cup}
    sim.configure_world(WorldConfig.from_attrs({"props": [{**BLOCK, "position": [0.5, 0.5, 0.02]}, shelf]}))
    sim.set_prop_pose("pick_block", [0.5, 0.5, 0.02], [1, 0, 0, 0])
    mujoco.mj_forward(sim.model, sim.data)
    cup = sim.model.body("g/cup").id
    shelf_id = sim.model.body("shelf").id
    assert any(
        {cup, shelf_id} == {sim.model.geom_bodyid[c.geom1], sim.model.geom_bodyid[c.geom2]}
        for c in sim.data.contact[: sim.data.ncon]
    )
    gripper.close_jaws()
    assert not gripper.firm_grasp()


def test_integrated_suction_gripper(sim, position_arm):
    position_arm(POSITION_GRIPPER_MJCF.replace(
        '<position name="grip" joint="f" kp="100" kv="5" ctrlrange="0 0.04"/>',
        '<adhesion name="grip" body="hand" ctrlrange="0 1" gain="10"/>',
    ))
    gripper = GripperHandle(sim, "g", "arm", {})
    assert gripper.suction
    gripper.close_jaws()
    sim.step_once()
    assert ctrl(sim, "arm/grip") == 1.0
    assert not gripper.firm_grasp()


def test_suction_model_reports_vacuum_and_keeps_it_on_stop(running_sim, tmp_path, suction_file):
    import asyncio
    import json

    from viam.proto.app.robot import ComponentConfig
    from viam.utils import dict_to_struct

    from mujoco_module.models.arm import MujocoArm
    from mujoco_module.models.gripper import MujocoGripper
    from mujoco_module.models.world import MujocoWorld

    def config(name, attrs):
        return ComponentConfig(name=name, attributes=dict_to_struct(attrs))

    (tmp_path / "arm.xml").write_text(BARE_ARM_MJCF)
    (tmp_path / "arm.json").write_text(json.dumps(ONE_JOINT_SVA))
    MujocoWorld.new(config("sim-world", {"real_time": False}), {})
    arm = {"world": "sim-world", "mjcf": str(tmp_path / "arm.xml"), "kinematics_url": str(tmp_path / "arm.json")}
    MujocoArm.new(config("arm", arm), {})
    gripper = MujocoGripper.new(config("g", {"world": "sim-world", "arm": "arm", "mjcf": suction_file}), {})
    asyncio.run(gripper.grab())
    asyncio.run(gripper.stop())
    status = asyncio.run(gripper.is_holding_something())
    assert status.meta == {"input": 1.0, "firm_grasp": False, "vacuum": 1.0}
    assert status.is_holding_something is False
    asyncio.run(gripper.open())
    assert asyncio.run(gripper.is_holding_something()).meta["vacuum"] == 0.0


def test_a_gripper_names_its_mount_once():
    def deps(attrs):
        return MujocoGripper.validate_config(ComponentConfig(name="g", attributes=dict_to_struct(attrs)))[0]

    assert deps({"world": "w", "mount": "gantry"}) == ["w", "gantry"]
    assert deps({"world": "w", "arm": "pick-arm"}) == ["w", "pick-arm"]  # its older name
    for attrs, message in (
        ({"world": "w"}, 'set "mount"'),
        ({"world": "w", "mount": "gantry", "arm": "gantry"}, "not both"),
        ({"world": "w", "mount": ""}, '"mount" must be'),
    ):
        with pytest.raises(ValueError, match=message):
            deps(attrs)


def test_position_command_reports_opening_percent(running_sim):
    import asyncio
    import time

    from viam.proto.app.robot import ComponentConfig
    from viam.utils import dict_to_struct

    from mujoco_module.models.arm import MujocoArm
    from mujoco_module.models.gripper import MujocoGripper
    from mujoco_module.models.world import MujocoWorld

    def config(name, attrs):
        return ComponentConfig(name=name, attributes=dict_to_struct(attrs))

    def settle(gripper, timeout=5.0):
        time.sleep(0.05)  # let the command reach the sim thread
        end = time.monotonic() + timeout
        while asyncio.run(gripper.is_moving()):
            assert time.monotonic() < end, "gripper still moving"
            time.sleep(0.02)

    MujocoWorld.new(config("sim-world", {"real_time": False}), {})
    MujocoArm.new(config("arm", {"world": "sim-world", "asset": "lite6"}), {})
    gripper = MujocoGripper.new(config("g", {"world": "sim-world", "arm": "arm"}), {})

    asyncio.run(gripper.open())
    settle(gripper)
    opened = asyncio.run(gripper.do_command({"command": "position"}))
    assert opened["position"] == pytest.approx(100.0, abs=1.0)
    assert opened["input"] == 0.0

    asyncio.run(gripper.grab())
    settle(gripper)
    closed = asyncio.run(gripper.do_command({"command": "position"}))
    assert closed["position"] == pytest.approx(0.0, abs=1.0)  # closed on nothing
    assert closed["input"] == 1.0


def test_position_gripper_set_opening_is_proportional(sim, position_arm):
    position_arm()
    gripper = GripperHandle(sim, "g", "arm", {})
    assert gripper.set_opening(50) is False  # 50 % open latches open
    sim.advance(0.5)
    assert gripper.jaw() == pytest.approx(0.02, abs=2e-3)
    assert gripper.set_opening(-5) is True  # clamped to closed
    sim.advance(0.5)
    assert gripper.jaw() == pytest.approx(0.04, abs=1e-3)
    gripper.set_opening(100)
    sim.advance(0.5)
    assert gripper.jaw() == pytest.approx(0.0, abs=1e-3)


def test_get_and_set_commands_speak_the_so101_shorthand(running_sim):
    import asyncio
    import time

    from mujoco_module.models.arm import MujocoArm
    from mujoco_module.models.world import MujocoWorld

    def config(name, attrs):
        return ComponentConfig(name=name, attributes=dict_to_struct(attrs))

    def settle(gripper, timeout=5.0):
        time.sleep(0.05)  # let the command reach the sim thread
        end = time.monotonic() + timeout
        while asyncio.run(gripper.is_moving()):
            assert time.monotonic() < end, "gripper still moving"
            time.sleep(0.02)

    MujocoWorld.new(config("sim-world", {"real_time": False}), {})
    MujocoArm.new(config("arm", {"world": "sim-world", "asset": "lite6"}), {})
    gripper = MujocoGripper.new(config("g", {"world": "sim-world", "arm": "arm"}), {})

    # the Lite6's jaw is force driven: set latches it, closed below 50
    assert asyncio.run(gripper.do_command({"set": 20.0, "wait": False})) == {"position": 20.0}
    settle(gripper)
    assert asyncio.run(gripper.do_command({"get": True}))["position"] == pytest.approx(0.0, abs=1.0)
    assert asyncio.run(gripper.is_holding_something()).meta["input"] == 1.0

    assert asyncio.run(gripper.do_command({"set": 150.0})) == {"position": 100.0}  # clamped
    settle(gripper)
    assert asyncio.run(gripper.do_command({"get": True}))["position"] == pytest.approx(100.0, abs=1.0)
    assert asyncio.run(gripper.is_holding_something()).meta["input"] == 0.0


def test_percent_open_drives_a_position_gripper(running_sim, tmp_path, monkeypatch):
    import asyncio
    import json

    from grpclib import Status

    from mujoco_module.models import gripper as gripper_model
    from mujoco_module.models.arm import MujocoArm
    from mujoco_module.models.world import MujocoWorld

    def config(name, attrs):
        return ComponentConfig(name=name, attributes=dict_to_struct(attrs))

    (tmp_path / "arm.xml").write_text(POSITION_GRIPPER_MJCF)
    (tmp_path / "arm.json").write_text(json.dumps(ONE_JOINT_SVA))
    MujocoWorld.new(config("sim-world", {"real_time": False}), {})
    arm = {"world": "sim-world", "mjcf": str(tmp_path / "arm.xml"), "kinematics_url": str(tmp_path / "arm.json")}
    MujocoArm.new(config("arm", arm), {})
    gripper = MujocoGripper.new(config("g", {"world": "sim-world", "arm": "arm"}), {})
    assert asyncio.run(gripper.get_properties()).percent_open_supported is True

    for target in (0.25, 1.0):
        asyncio.run(gripper.set_percent_open(target))  # blocks until the jaw settles
        assert asyncio.run(gripper.is_moving()) is False
        assert asyncio.run(gripper.get_percent_open()) == pytest.approx(target, abs=0.02)
        # the same 0-100 scale as the "get" DoCommand
        assert asyncio.run(gripper.do_command({"get": True}))["position"] == pytest.approx(
            100.0 * target, abs=2.0
        )
    for bad in (-0.1, 1.1, float("nan")):
        with pytest.raises(Exception) as error:
            asyncio.run(gripper.set_percent_open(bad))
        assert error.value.grpc_code == Status.INVALID_ARGUMENT

    # a paused sim never steps: the jaw looks still, but that is a timeout, not settled
    monkeypatch.setattr(gripper_model, "SETTLE_TIMEOUT_S", 0.3)
    running_sim.pause()
    with pytest.raises(Exception) as error:
        asyncio.run(gripper.set_percent_open(0.0))
    assert error.value.grpc_code == Status.DEADLINE_EXCEEDED
    running_sim.play()

    async def replace_and_stop():
        first = asyncio.ensure_future(gripper.set_percent_open(0.0))
        await asyncio.sleep(0.05)
        assert await gripper.is_moving()
        second = asyncio.ensure_future(gripper.set_percent_open(0.5))
        await asyncio.wait_for(first, 0.1)  # replaced: returns at once, no error
        assert not second.done()
        assert await gripper.is_moving()
        await second
        assert await gripper.is_moving() is False
        assert await gripper.get_percent_open() == pytest.approx(0.5, abs=0.02)

        third = asyncio.ensure_future(gripper.set_percent_open(1.0))
        await asyncio.sleep(0.05)
        await gripper.stop()
        await asyncio.wait_for(third, 0.1)
        assert await gripper.is_moving() is False

        # Open, Grab and the "set" DoCommand also replace a move in flight
        for other, target in ((gripper.open, 0.0), (gripper.grab, 1.0), (lambda: gripper.do_command({"set": 50.0}), 0.0)):
            move = asyncio.ensure_future(gripper.set_percent_open(target))
            await asyncio.sleep(0.05)
            await other()
            await asyncio.wait_for(move, 0.1)

        # closing the gripper cancels its move too
        move = asyncio.ensure_future(gripper.set_percent_open(0.0))
        await asyncio.sleep(0.05)
        await gripper.close()
        await asyncio.wait_for(move, 0.1)

    asyncio.run(replace_and_stop())


def test_get_and_set_commands_warn_once_that_they_are_deprecated(running_sim, caplog):
    import asyncio

    from mujoco_module.models.arm import MujocoArm
    from mujoco_module.models.world import MujocoWorld

    def config(name, attrs):
        return ComponentConfig(name=name, attributes=dict_to_struct(attrs))

    MujocoWorld.new(config("sim-world", {"real_time": False}), {})
    MujocoArm.new(config("arm", {"world": "sim-world", "asset": "lite6"}), {})
    gripper = MujocoGripper.new(config("g", {"world": "sim-world", "arm": "arm"}), {})
    for _ in range(2):
        assert asyncio.run(gripper.do_command({"set": 100.0})) == {"position": 100.0}
        assert "position" in asyncio.run(gripper.do_command({"get": True}))
    warnings = [r.getMessage() for r in caplog.records if "deprecated" in r.getMessage()]
    assert len(warnings) == 2
    assert "'set'" in warnings[0] and "'get'" in warnings[1]
    assert all("SetPercentOpen / GetPercentOpen" in w for w in warnings)


def test_force_and_suction_grippers_do_not_support_percent_open(sim, cell, position_arm, suction_file):
    import asyncio

    from grpclib import Status

    _, force = cell
    position_arm(BARE_ARM_MJCF)
    for handle in (force, GripperHandle(sim, "cup", "arm", {"mjcf": suction_file})):
        gripper = MujocoGripper("g")
        gripper._handle = handle
        assert asyncio.run(gripper.get_properties()).percent_open_supported is False
        for call in (gripper.set_percent_open(0.5), gripper.get_percent_open()):
            with pytest.raises(Exception) as error:
                asyncio.run(call)
            assert error.value.grpc_code == Status.UNIMPLEMENTED


def on_this_thread(monkeypatch):
    """Run the model's sim calls inline, for a `sim` that only the test thread may drive."""
    async def inline(fn, *args):
        return fn(*args)

    monkeypatch.setattr("mujoco_module.models.gripper.asyncio.to_thread", inline)


@pytest.mark.parametrize("squeeze, holds", [(None, False), (10.0, True)])
def test_squeeze_keeps_a_block_commanded_at_slightly_looser_than_its_held_reading(sim, monkeypatch, squeeze, holds):
    # what a trained policy sends: the next measured opening, which is what the block holds the jaws at
    on_this_thread(monkeypatch)
    block = {
        "name": "red-block",
        "type": "cube",
        "size": 1,
        "scale": [0.05, 0.05, 0.05],
        "position": [0.71, -0.18, 0.03],
        "mass": 0.1,
        "color": [0.85, 0.08, 0.08],
        "static_friction": 1.5,
    }
    sim.configure_world(WorldConfig.from_attrs({"props": [block]}))
    arm = ArmHandle(sim, "ur", {"asset": "ur5e"})
    gripper = MujocoGripper("g")
    gripper._handle = GripperHandle(sim, "g", "ur", {"asset": "robotiq_2f85"})

    def do(command):
        reply = asyncio.run(gripper.do_command(command))
        sim.advance(1.0)
        return reply

    do({"set": 100.0})
    pinch = sim.data.site("g/pinch").xpos.copy()
    sim.set_prop_pose("red-block", list(pinch), [1, 0, 0, 0])
    gravity = sim.model.opt.gravity.copy()
    sim.model.opt.gravity[:] = 0  # weightless while the jaws close
    asyncio.run(gripper.grab())
    sim.advance(1.0)
    sim.model.opt.gravity[:] = gravity
    sim.advance(0.5)
    held = do({"get": True})["position"]
    assert 50 < held < 60  # a 50 mm block stops the jaws here

    do({"set": held + 3} if squeeze is None else {"set": held + 3, "squeeze": squeeze})
    joints = list(arm.get_joint_positions())
    for turn in (0.5, -0.5, 0.0):
        arm.set_joint_targets([joints[0] + turn, *joints[1:]])
        sim.advance(2.0)
    block = np.asarray(sim.get_prop_pose("red-block")["position"])
    assert bool(np.linalg.norm(block - sim.data.site("g/pinch").xpos) < 0.02) is holds


def test_squeeze_closes_further_only_below_its_threshold(sim, position_arm, monkeypatch):
    on_this_thread(monkeypatch)
    position_arm()
    gripper = MujocoGripper("g")
    gripper._handle = GripperHandle(sim, "g", "arm", {})

    def set_to(percent, **more):
        return asyncio.run(gripper.do_command({"set": percent, **more}))["position"]

    assert set_to(55.0) == 55.0  # no squeeze: as before
    assert set_to(55.0, squeeze=10) == 45.0
    assert set_to(89.9, squeeze=10) == pytest.approx(79.9)
    for untouched in (90.0, 99.0, 100.0, 150.0):  # open commands
        assert set_to(untouched, squeeze=10) == min(untouched, 100.0)
    assert set_to(4.0, squeeze=10) == 0.0  # clamped
    assert set_to(-5.0, squeeze=10) == 0.0
    sim.advance(0.5)
    assert gripper._handle.jaw() == pytest.approx(gripper._handle.closed_q, abs=1e-3)


@pytest.mark.parametrize("bad", [-1.0, 101.0, float("nan"), float("inf"), "10", True, None])
def test_a_bad_squeeze_is_refused_and_moves_nothing(sim, position_arm, monkeypatch, bad):
    on_this_thread(monkeypatch)
    position_arm()
    gripper = MujocoGripper("g")
    gripper._handle = GripperHandle(sim, "g", "arm", {})
    ctrl = gripper._handle._ctrl
    with pytest.raises(ViamGRPCError, match="squeeze") as error:
        asyncio.run(gripper.do_command({"set": 0.0, "squeeze": bad}))
    assert error.value.grpc_code == Status.INVALID_ARGUMENT
    assert gripper._handle._ctrl == ctrl
