# De-palletizing

[`examples/depalletize/depalletize.json`](depalletize.json) is a UR5e with a
Robotiq ePick on a 400 mm pedestal, between a pallet of twelve 1 kg cartons
(190 × 150 × 150 mm, two layers of 3 × 2) and a conveyor. The pedestal,
pallet and conveyor are obstacles; the cartons are props, which the motion
planner does not see on its own.

[`examples/depalletize/depalletize.py`](depalletize.py) unloads the pallet over
one client session:

```sh
uv run python examples/depalletize/depalletize.py <machine address> <api key id> <api key>
```

It restacks the cartons (`park_props`), then for each one, top layer first,
moves the cup onto its top face, grabs, lifts, carries it over the conveyor,
lowers and lets go, and reports whether it landed on the belt. The conveyor
doesn't move: the script moves each carton off its far end with
`set_prop_pose` to clear the drop spot. Run it again to start over.

Every `motion.move` passes a `WorldState`: the cartons still on the pallet as
obstacles, read with `get_prop_pose`. The one being picked is left out only for
the final straight-down approach onto it (otherwise the planner may route the
arm through it), and the ones under it only for the first 25 mm of a lift. While a carton is held, the
`WorldState` also carries it as a transform on the gripper, so the planner
keeps the carton clear of everything too:

```python
Transform(
    reference_frame="held_carton",
    pose_in_observer_frame=PoseInFrame(reference_frame="pick-gripper", pose=Pose(z=76, o_z=1)),
    physical_object=Geometry(
        center=Pose(o_z=1),  # RDK needs a centre pose, even the identity
        box=RectangularPrism(dims_mm=Vector3(x=190, y=150, z=146)),
        label="held_carton",
    ),
)
```

The box hangs below the tool point, just clear of the gripper's own planner
box, and is a few millimetres shorter than the carton so it doesn't touch the
surface the carton sat on. Use the same pattern for any object a gripper
carries.
