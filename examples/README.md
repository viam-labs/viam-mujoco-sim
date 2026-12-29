# Examples

Each folder is one cell: its machine config, the task script that runs it (if it has one), and a
README with the walkthrough. Every config uses the module as a `local` module at
`/ABSOLUTE/PATH/TO/viam-mujoco-sim/run.sh`. Point that at your checkout, or replace the entry with the
registry one from the [main README](../README.md#getting-started). Run scripts from the repo root:
`uv run python examples/<cell>/<script>.py <machine address> <api key id> <api key>`.

| Cell | Configs | Script | What it is |
|---|---|---|---|
| [pick](pick/) | `lite6-pick.json`, `ur5e-pick.json`, `scene-pick.json` | | A single arm picking a block: the Lite6, a UR5e with a 2F-85, or a Lite6 at an MJCF workbench scene |
| [vision-pick](vision-pick/) | `vision-pick.json`, `vision-pick-suction.json` | `vision_pick.py` | A UR5e with a wrist camera finds blocks with vision services and sorts them into three bins |
| [gantry-sort](gantry-sort/) | `gantry-sort.json` | `gantry_sort.py` | An XYZ gantry with an ePick sorts blocks into two bins |
| [conveyor-pick](conveyor-pick/) | `conveyor-pick.json` | `conveyor_pick.py` | A UR5e with an ePick picks parcels off a running belt |
| [parcel-sort](parcel-sort/) | `parcel-sort.json` | `parcel_sort.py` | A belt, spawner, photo-eye and scale; parcels sorted by weight into two bins |
| [depalletize](depalletize/) | `depalletize.json` | `depalletize.py` | A UR5e with an ePick de-palletizes cartons onto a conveyor |
| [rail-tending](rail-tending/) | `rail-tending.json` | `rail_tending.py` | A UR5e on a floor rail tends two machines |
| [mobile-nav](mobile-nav/) | `rover-lidar.json`, `rover-nav.json`, `rover-avoid.json`, `rover-avoid-lidar.json`, `husky-lidar.json`, `car-nav.json` | `rover_avoid.py` | Bases in a walled pen: LIDAR, SLAM and navigation, obstacle avoidance; a Husky and a car-like (ackermann) base |
| [mobile-pick](mobile-pick/) | `husky-ur5e.json` | `mobile_pick.py`, `sensor_check.py` | A UR5e riding a Husky between two tables |
| [aloha-handover](aloha-handover/) | `aloha-handover.json` | `aloha_handover.py` | The ALOHA: two arms from one robot file pass a block across a table |
| [tiago-pick](tiago-pick/) | `tiago-pick.json` | `tiago_pick.py` | A TIAGo++ carries a block from a low table to a shelf |
| [language-blocks](language-blocks/) | `language-blocks.json`, `steerable-blocks.json` | `expert.py`, `eval.py`, `steer_expert.py`, `steer_eval.py` | A UR5e bins coloured blocks in the order a sentence gives, or follows short commands: demos with language labels, and policy evaluation |

[render-compare](render-compare/) is not a cell: it renders cells with the classic and Filament renderers side by side and times them.
