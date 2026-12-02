# Parcel sorting

[`examples/parcel-sort/parcel-sort.json`](parcel-sort.json) is a sorting cell: a
UR5e with a Robotiq ePick on a 400 mm pedestal; a 2 m conveyor along +Y in
front of it; a spawner feeding small (0.4–0.8 kg), medium (1.2–1.8 kg) and
large (2.5–3 kg) parcels, whose sizes overlap and whose colours share one
range, so neither tells them apart; a photo-eye across the belt; a scale beside
it; and a light and a heavy bin (the bundled bin mesh, scaled up). Parcels that
reach the outfeed drop into a despawn chute.

The `belt` and `scale` frames carry `geometry` boxes, so the motion planner
keeps the arm off them: the belt's runs from the floor to the belt's top (not
the rail tops, which would enclose the parcels riding on it), the scale's
covers its platform. RDK never asks a motor or sensor for its shape, so without
these boxes the planner would route straight through both. The `world-state`
service shows their exact shapes, the belt's rails included, in the 3D scene.

[`examples/parcel-sort/parcel_sort.py`](parcel_sort.py) sorts them:

```sh
uv run python examples/parcel-sort/parcel_sort.py <machine address> <api key id> <api key> [parcels]
```

For each parcel (10 by default) it runs the belt until the photo-eye's `count`
goes up, stops it, and finds the leading parcel with the spawner's
`get_parcels`. It picks the parcel by suction, sets it on the scale, waits for
`stable`, reads `weight_kg`, picks it again and drops it in the light (under
1 kg) or heavy bin. Binned parcels never despawn, so it lets go over the
quarter of the bin with the lowest pile, high enough to clear it. Every move
plans around the other parcels on the belt and in the bin, passed to the
motion service as obstacles, and carries a held parcel as a transform on the
gripper, sized from `get_parcels`, as in [De-palletizing](../depalletize/README.md).
Moves that carry a parcel add an `OrientationConstraint` (5°), so the cup
stays pointing down along the whole path, not only at its ends. At the end it reads `get_parcels` again and
reports any parcel that isn't in its right bin.
