# Machine tending on a rail

[`examples/rail-tending/rail-tending.json`](rail-tending.json) is a UR5e with a
Robotiq 2F-85 on a 2.6 m [rail](../../docs/models/rail.md) (world x
-1300 to 1300 mm), and four stations in a row beside it, 650 mm off the rail:
a parts table with four 40 mm parts (`part_1`..`part_4`), machine A, machine
B, and an outfeed table. The machines are top-loading: a 450 mm base with
four 180 mm walls around its top, open above. The stations span more than
the arm can reach from any one spot (machine B is about 1.8 m from the arm's
base at rail 0), so every move is the rail and the arm together.
[`examples/rail-tending/rail_tending.py`](rail_tending.py) runs the parts
through both machines:

```sh
uv run python examples/rail-tending/rail_tending.py <machine address> <api key id> <api key> [--parts N]
```

It resets the world, then pipelines the parts so both machines stay busy:
part 1 into A, then on to B; then for each next part, load it into A, unload
B's part to the outfeed, and move A's part on to B; last, B's part to the
outfeed. Each transfer is a grab and a place, and every move is one
`motion.move` of the gripper to a world pose; RDK plans the rail and the arm
together, as one 7-joint chain. Long moves go between transit poses, 120 mm
over the machines' walls above each station's front half, so they happen in
open air; only the short moves (down to a part, up, into a machine) happen
near the walls. A machine's cycle is a 2 s wait after it's loaded: the arm
idles meanwhile, it doesn't overlap with other work. Each transfer prints its
time, whether the part landed within 30 mm of its slot and how far off it
was, and the rail travel; at the end, how many parts are on the outfeed.

It isn't fully reliable. On a MacBook (viam-server v1.16.0), five full
4-part runs landed 43 of 49 transfers on their slot (about 88%), and ended
with 4, 3, 3, 1 and 1 parts on the outfeed: one clean run in five. A
transfer takes 16 to 52 s; a clean run about 350 s, with 11 to 12 m of rail
travel. Of the six failures, four were parts dragged or dropped (one landed
about 700 mm off) and two were the arm stalling against a machine wall
("did not converge on final waypoint"), which stops the run.

The cause is how RDK v1.16's builtin motion runs a plan across two
components. It plans the rail and the arm together (in 0.1 to 0.3 s), but
executes them one at a time, in either order, and parks the rail at a
different spot each time, often several hundred mm short of the station with
the arm stretched out. So a short move can come with a big rail move that
drags a held or just-placed part, the arm-first half of a long move can
swing into a wall, and an awkward stretched grasp can drop a part. The
transit poses are why it mostly works; with open-front machines, plans
alternated rail and arm for dozens of steps a move and jammed far more often.

What didn't help:

- A `collision_buffer_mm` on the moves: any buffer large enough to matter
  forbids the grasps, since the closed pads sit about 10 mm above the surface
  at the grip pose.
- A linear constraint on the short moves at a station: one clean run, but
  five times slower (about 1870 s), and the planner sometimes refuses
  ("linear with cbirrt not allowed").

What would likely fix it: parking the rail at each station and making the
short moves with the arm alone (which needs straight-line arm moves), or RDK
executing a combined plan's components together. The rail itself isn't the
problem: it reaches each position within 1 mm, carries the arm, and takes
combined plans.
