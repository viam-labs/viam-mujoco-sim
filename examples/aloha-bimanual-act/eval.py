"""Score a vla:controller on the held-out seeds.

Usage: uv run python examples/aloha-bimanual-act/eval.py <address> <key-id> <key> --controller aloha-act-joints
       [--seeds 1000-1029]

Per seed: reset and place the bar, start the controller with the task, stop at success or TIME_LIMIT_S, score.
Appends to eval-<controller>.jsonl and prints k/n beside the expert's rate on the same seeds (ceiling.jsonl)."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path

from viam.components.generic import Generic
from viam.components.gripper import Gripper
from viam.robot.client import RobotClient
from viam.services.generic import Generic as GenericService

sys.path.insert(0, str(Path(__file__).parent))
import handover as h

HERE = Path(__file__).parent
RPC_S = 10.0  # a hung controller call fails the seed instead of the whole run
SETTLE_S = 0.5  # demos start recording only after the expert plans, so the scene has settled; match that


async def episode(robot, controller, seed: int) -> dict:
    world = Generic.from_robot(robot, "sim-world")
    right = Gripper.from_robot(robot, "right-gripper")
    t0, error, success, handed = time.monotonic(), "", False, False
    bar, holding = None, None
    try:
        await h.place_bar(world, seed)
        for side in ("left", "right"):
            await Gripper.from_robot(robot, f"{side}-gripper").open()
        await asyncio.sleep(SETTLE_S)
        t0 = time.monotonic()
        await asyncio.wait_for(controller.do_command({"command": "start", "task": h.TASK}), RPC_S)
        while time.monotonic() - t0 < h.TIME_LIMIT_S:
            await asyncio.sleep(1.0)
            status = await asyncio.wait_for(controller.do_command({"command": "status"}), RPC_S)
            if status.get("state") == "error":
                error = status.get("last_error", "")
                break
            # Polled each second: the right gripper must hold the bar at some point, or a left-arm-only
            # placement would score.
            holding = (await asyncio.wait_for(right.is_holding_something(), RPC_S)).is_holding_something
            handed = handed or holding
            if h.scored(await asyncio.wait_for(h.bar_mm(world), RPC_S), holding, handed):
                success = True
                break
    except Exception as e:  # a failed start or poll is this seed's error; the next seed still runs
        error = f"{type(e).__name__}: {e}"
    finally:
        seconds = round(time.monotonic() - t0, 1)
        try:
            await asyncio.wait_for(controller.do_command({"command": "stop"}), RPC_S)
        except Exception as e:
            error = error or f"stop failed: {e}"
    await asyncio.sleep(1.0)
    try:  # where the bar ended up, success or not; a failed read is this seed's error, not the run's
        bar = await asyncio.wait_for(h.bar_mm(world), RPC_S)
        holding = (await asyncio.wait_for(right.is_holding_something(), RPC_S)).is_holding_something
        success = success or h.scored(bar, holding, handed)
    except Exception as e:
        error = error or f"final check failed: {type(e).__name__}: {e}"
    return {"seed": seed, "success": success, "seconds": seconds, "error": error, "handed": handed,
            "bar_mm": bar and [round(v) for v in bar], "holding": holding,
            "off_target_mm": bar and round(math.dist(bar[:2], h.TARGET_MM))}


def ceiling(seeds: range) -> str:
    path = HERE / "ceiling.jsonl"
    if not path.exists():
        return "expert: not measured (run expert.py --no-capture --seeds <the same seeds>)"
    rows = {r["seed"]: r["success"] for r in map(json.loads, path.read_text().splitlines())}
    hits = [rows[s] for s in seeds if s in rows]
    if not hits:
        return "expert: not measured on these seeds"
    return f"expert: {sum(hits)}/{len(hits)}"


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("address")
    p.add_argument("key_id")
    p.add_argument("key")
    p.add_argument("--controller", required=True)
    p.add_argument("--seeds", default=h.EVAL_SEEDS)
    a = p.parse_args()
    seeds = h.seeds(a.seeds)
    robot = await RobotClient.at_address(a.address, RobotClient.Options.with_api_key(api_key=a.key, api_key_id=a.key_id))
    controller = GenericService.from_robot(robot, a.controller)
    out = HERE / f"eval-{a.controller}.jsonl"
    wins = 0
    try:
        for seed in seeds:
            row = await episode(robot, controller, seed)
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            wins += row["success"]
            print(f"seed {seed}: {'ok' if row['success'] else 'FAIL'} bar {row['bar_mm']} off {row['off_target_mm']} mm"
                  f"{' held' if row['holding'] else ''}{'' if row['handed'] else ' no-handover'} {row['error']}",
                  flush=True)
    finally:
        await robot.close()
    bar = " (bar 15/30)" if a.seeds == h.EVAL_SEEDS else ""
    print(f"{a.controller}: {wins}/{len(seeds)}{bar}; {ceiling(seeds)}")


if __name__ == "__main__":
    asyncio.run(main())
