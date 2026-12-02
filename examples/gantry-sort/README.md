# Gantry sort

[`examples/gantry-sort/gantry-sort.json`](gantry-sort.json) is a table under a
1000 x 800 x 500 mm gantry with an ePick on its column, eight 60 mm blocks on
the table (`red_1`..`red_4`, `blue_1`..`blue_4`) and a bin for each colour.
[`examples/gantry-sort/gantry_sort.py`](gantry_sort.py) moves every block into
its colour's bin:

```sh
uv run python examples/gantry-sort/gantry_sort.py <machine address> <api key id> <api key> [--direct]
```

It resets the world, then for each block reads its pose with the world's
`get_prop_pose`, goes over it, down to its top, grabs, checks the cup holds
it, carries it over a free quarter of its bin, lowers it and lets go. At the
end it checks every block is in its bin. By default each move is
`motion.move` on the gripper, with the other blocks as obstacles and the held
block as a transform on the gripper; the planner moves the gantry's three
axes. With `--direct` the same moves are `gantry.move_to_position` calls, the
world point turned into axis positions by the script. On a MacBook both sort
all eight in about 44 s.

Give a `--direct` run a few seconds before starting the next one. A client
that drove the gantry itself leaves it in its session's care: when that
session expires, a moment after the script exits, viam-server stops the
gantry, and a move the next run has started fails as superseded. A
motion-service run doesn't hand the gantry to its session, so it leaves
nothing behind.
