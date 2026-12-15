"""The bundled SO-101 (asset "so101", gripper asset "so101_gripper")."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from mujoco_module import robots
from mujoco_module.handles import ArmHandle, GripperHandle

KINEMATICS = Path(__file__).parents[1] / "assets" / "robotstudio_so101" / "so101_kinematics.json"


def make_arm(sim, **attrs):
    return ArmHandle(sim, "so101-arm", {"asset": "so101", **attrs})


def test_so101_loads_five_joints_at_zero(sim):
    arm = make_arm(sim)
    assert len(arm.joint_names()) == 5
    assert arm.get_joint_positions() == pytest.approx([0.0] * 5, abs=1e-6)


@pytest.mark.parametrize("seed", range(4))
def test_so101_flange_matches_devrel_kinematics(sim, seed):
    """If this fails, the motion service plans the sim arm against the wrong kinematics,
    and code moved from a devrel:so101:arm lands somewhere else."""
    arm = make_arm(sim)
    rng = np.random.default_rng(seed)
    joints = list(rng.uniform(-1.2, 1.2, 5))
    ids = arm._now()[1]
    sim.data.qpos[ids.qpos] = joints
    mujoco.mj_kinematics(sim.model, sim.data)
    (x, y, z), quat = arm.get_end_pose()
    kinematics = robots.parse_kinematics(KINEMATICS.read_bytes(), urdf=False, label="so101")
    expected = kinematics.forward(joints)["tool"]
    assert np.allclose([x, y, z], expected[:3, 3], atol=1.5e-3)
    assert np.allclose(robots.transform(quat=quat)[:3, :3], expected[:3, :3], atol=1e-2)


def test_so101_reaches_joint_targets(sim):
    arm = make_arm(sim)
    target = [0.5, -0.4, 0.6, 0.3, -0.5]
    arm.set_joint_targets(target)
    sim.advance(6.0)
    assert arm.get_joint_positions() == pytest.approx(target, abs=0.02)


def test_so101_gripper_asset_closes_on_grab_and_opens_on_open(sim):
    make_arm(sim)
    gripper = GripperHandle(sim, "so101-gripper", "so101-arm", {"asset": "so101_gripper"})
    gripper.open_jaws()
    sim.advance(2.0)
    opened = gripper.jaw()
    gripper.close_jaws()
    sim.advance(2.0)
    closed = gripper.jaw()
    assert opened == pytest.approx(1.745, abs=0.05)
    assert closed < 0.0 < opened
