"""The steerable scene (steerable-blocks.json), beside blocks.py's: two blocks each of red, green and blue,
the grey bin and a yellow one. World frame and units as in blocks.py."""

from __future__ import annotations

import json
import math
import random
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import blocks as b

HERE = Path(__file__).parent
# The yellow bin mirrors the grey one across the blocks. Beside it on the base side, at (270, 300), the carries
# passing the base would peak at 67 of the arm's 60 deg/s; here they peak at 52.
BINS = {"grey": b.BIN_MM, "yellow": (500.0, -420.0)}
# the two of a colour; a short layout takes one of each colour first
NAMES = tuple(f"{c}-block{second}" for c in b.COLOURS for second in ("", "-2"))
# where the expert moves the tool while it isn't over a bin
WORK_X_MM, WORK_Y_MM, WORK_Z_MM = (340, 660), (-260, 100), (100, 330)
# x, y, z mm: on the floor behind the scene camera, for the blocks an episode doesn't use
PARKED = {name: (2000.0 + 150.0 * i, 0.0, b.BLOCK_MM / 2) for i, name in enumerate(NAMES)}
TRIES = 200  # rejected draws before a layout starts over: the first few blocks can leave no room for the rest
PICTURE = 256  # points are given from 0 to 255 both ways, whatever the camera's resolution

_ITEMS = {c["name"]: c for c in json.loads((HERE / "steerable-blocks.json").read_text())["components"]}
_TABLE = _ITEMS["table"]["frame"]
_CAMERA = _ITEMS["scene-cam"]


def colour_of(name: str) -> str:
    return name.split("-")[0]


def layout(seed: int, n: int = 6) -> dict[str, tuple[float, float, float]]:
    """n blocks' starting x mm, y mm and yaw degrees, by prop name."""
    rng = random.Random(f"steer {seed}")
    points: list[tuple[float, float]] = []
    rejected = 0
    while len(points) < n:
        p = rng.uniform(*b.AREA_X_MM), rng.uniform(*b.AREA_Y_MM)
        if all(math.dist(p, q) >= b.MIN_GAP_MM for q in points):
            points.append(p)
            continue
        rejected += 1
        if rejected == TRIES:
            points, rejected = [], 0
    names = sorted(NAMES, key=lambda name: name.endswith("-2"))[:n]
    return {name: (x, y, rng.uniform(-b.MAX_YAW_DEG, b.MAX_YAW_DEG)) for name, (x, y) in zip(names, points)}


def where(position: Sequence[float]) -> str:
    """"grey" or "yellow" (in that bin), "table" (on or above it) or "lost" (off it). position: a block centre's
    [x, y, z] in metres, as get_prop_pose returns it."""
    x, y, z = (v * 1000 for v in position)
    for name, (bx, by) in BINS.items():
        if max(abs(x - bx), abs(y - by)) < b.BIN_HALF_MM and z < b.BIN_RIM_MM + 10:  # as b.binned
            return name
    over = all(abs(v - _TABLE["translation"][k]) <= _TABLE["geometry"][k] / 2 for k, v in (("x", x), ("y", y)))
    # the floor is only just under the table top, so off the table is told by x and y
    return "table" if over and z > b.TABLE_TOP_MM else "lost"


def pixel(point_mm: Sequence[float]) -> tuple[int, int] | None:
    """Where a world point shows in the scene camera's picture, x right and y down from the top left, both
    scaled to 0 to 255; None if it is outside the picture."""
    attrs = _CAMERA["attributes"]
    at = [_CAMERA["frame"]["translation"][k] for k in "xyz"]
    forward = _unit([t * 1000 - a for t, a in zip(attrs["target"], at)])
    right = _unit([forward[1], -forward[0], 0.0])  # level, as the sim aims a camera with a target
    down = [forward[1] * right[2] - forward[2] * right[1], forward[2] * right[0] - forward[0] * right[2],
            forward[0] * right[1] - forward[1] * right[0]]
    ray = [p - a for p, a in zip(point_mm, at)]
    depth = math.sumprod(ray, forward)
    if depth <= 0:
        return None
    width, height = attrs["width"], attrs["height"]
    focal = height / 2 / math.tan(math.radians(attrs["fov_deg"]) / 2)
    u = width / 2 + focal * math.sumprod(ray, right) / depth
    v = height / 2 + focal * math.sumprod(ray, down) / depth
    if not (0 <= u < width and 0 <= v < height):
        return None
    return int(u * PICTURE / width), int(v * PICTURE / height)


def _unit(v: list[float]) -> list[float]:
    length = math.hypot(*v)
    return [c / length for c in v]
