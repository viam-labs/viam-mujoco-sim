"""Who is watching the viewer camera, who drives it, and what it looks at.

No MuJoCo or Viam here: bodies are looked up through a function the caller passes in,
so the control rules can be tested without a simulation.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

Vec3 = tuple[float, float, float]
OriginOf = Callable[[str], Vec3 | None]  # a body's world position; None if it's gone

_SILENCE_LIMIT_S = 10.0
_ZERO: Vec3 = (0.0, 0.0, 0.0)
# What a view may be: far enough apart to have a direction, near enough to draw.
_MIN_DISTANCE_M = 1e-3
_MAX_COORDINATE_M = 1e6
# Following a body and back rounds coordinates, by well under this at the limits.
_ROUNDING_M = 1e-9


@dataclass(frozen=True)
class Captured:
    position: Vec3  # world
    target: Vec3  # world
    seq: int


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def checked_view(position: Vec3, target: Vec3, origin: Vec3 = _ZERO) -> tuple[Vec3, Vec3]:
    """A camera needs finite numbers and somewhere to look.

    origin is what position and target are offsets from. The coordinate limit is on the
    world position, so that following a body can't make a legal view illegal."""
    px, py, pz = (float(v) for v in position)
    tx, ty, tz = (float(v) for v in target)
    if not all(math.isfinite(v) for v in (px, py, pz, tx, ty, tz)):
        raise ValueError("position and target must be finite numbers")
    if (px, py, pz) == (tx, ty, tz):
        raise ValueError("position and target must differ")
    if math.dist((px, py, pz), (tx, ty, tz)) < _MIN_DISTANCE_M - _ROUNDING_M:
        raise ValueError("position and target must be at least 1 mm apart")
    world = (*_add((px, py, pz), origin), *_add((tx, ty, tz), origin))
    if any(abs(v) > _MAX_COORDINATE_M + _ROUNDING_M for v in world):
        raise ValueError("position and target must be within 1e6 m of the world's origin")
    return (px, py, pz), (tx, ty, tz)


class ViewerSession:
    """One shared view, driven by at most one client at a time.

    Commands arrive on other threads than the one that renders, so a single lock guards
    everything. There is no timer: silent clients are dropped at the start of each call,
    which is soon enough because nothing can observe them in between.

    While following a body, the position and target are offsets from its origin along
    world axes. The epoch goes up whenever those coordinates change meaning or the driver
    changes, so a late set_view is never read in the wrong coordinates.
    """

    def __init__(
        self, position: Vec3, target: Vec3, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._start = checked_view(position, target)
        self._position, self._target = self._start
        self._follow: str | None = None
        self._origin: Vec3 = _ZERO  # the followed body's, as last seen
        self._epoch = 0
        self._seq = 0
        self._last_seen: dict[str, float] = {}  # joined clients
        self._driver: str | None = None
        self.last_azimuth: float = 0.0  # the renderer's: the heading to keep looking straight down

    def set_start(self, position: Vec3, target: Vec3) -> None:
        """Change where reset_view goes, leaving the current view alone."""
        start = checked_view(position, target)
        with self._locked():
            self._start = start

    def heartbeat(self, client_id: str) -> None:
        with self._locked():
            self._touch(client_id)

    def join(self, client_id: str, watch_only: bool = False) -> None:
        """Register a viewer. It drives only if it's alone, so a newcomer never takes a
        free seat ahead of the people already watching. A driver that joins again with
        watch_only gives up control."""
        with self._locked():
            alone = all(other == client_id for other in self._last_seen)
            self._last_seen[client_id] = self._clock()
            if watch_only:
                if client_id == self._driver:
                    self._set_driver(None)
            elif alone:
                self._set_driver(client_id)

    def take_control(self, client_id: str) -> None:
        with self._locked():
            self._touch(client_id)
            if client_id in self._last_seen and self._driver is None:
                self._set_driver(client_id)

    def leave(self, client_id: str) -> None:
        with self._locked():
            self._drop(client_id)

    def set_view(self, client_id: str, seq: int, epoch: int, position: Vec3, target: Vec3) -> None:
        with self._locked():
            self._touch(client_id)
            if client_id != self._driver or epoch != self._epoch or seq <= self._seq:
                return
            self._position, self._target = checked_view(position, target, self._origin)
            self._seq = seq

    def follow(self, client_id: str, body: str | None, origin_of: OriginOf) -> None:
        """Start or stop following. The camera stays put; only the coordinates change."""
        with self._locked():
            self._touch(client_id)
            if client_id != self._driver:
                return
            if body is None:
                if self._follow is not None:
                    self._rebase(None, _ZERO)
                return
            origin = origin_of(body)
            if origin is None:
                raise ValueError(f"can't follow '{body}': there's no such body in the world")
            self._rebase(body, origin)

    def reset_view(self, client_id: str) -> None:
        with self._locked():
            self._touch(client_id)
            if client_id != self._driver:
                return
            self._position, self._target = self._start
            self._follow, self._origin = None, _ZERO
            self._epoch += 1

    def capture(self, origin_of: OriginOf) -> Captured:
        """The view to render, in world coordinates, with the seq that produced it.

        origin_of runs under the lock, so it must not call back into this object.
        """
        with self._locked():
            if self._follow is not None:
                origin = origin_of(self._follow)
                if origin is None:
                    self._rebase(None, _ZERO)  # from the origin last seen
                else:
                    self._origin = origin
            return Captured(
                _add(self._position, self._origin), _add(self._target, self._origin), self._seq
            )

    def state(self, client_id: str) -> dict[str, Any]:
        with self._locked():
            return {
                "joined": client_id in self._last_seen,
                "driving": client_id == self._driver,
                "driver_present": self._driver is not None,
                "viewers": len(self._last_seen),
                "seq": self._seq,
                "view": {
                    "position": self._position,
                    "target": self._target,
                    "follow": self._follow,
                    "epoch": self._epoch,
                },
            }

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self._lock:
            cutoff = self._clock() - _SILENCE_LIMIT_S
            for client_id in [c for c, seen in self._last_seen.items() if seen < cutoff]:
                self._drop(client_id)
            yield

    # The methods below expect the lock to be held.

    def _touch(self, client_id: str) -> None:
        """Any command from a joined client shows it's still there, applied or not."""
        if client_id in self._last_seen:
            self._last_seen[client_id] = self._clock()

    def _drop(self, client_id: str) -> None:
        self._last_seen.pop(client_id, None)
        if client_id == self._driver:
            self._set_driver(None)

    def _set_driver(self, client_id: str | None) -> None:
        if client_id != self._driver:
            self._driver = client_id
            self._epoch += 1

    def _rebase(self, follow: str | None, origin: Vec3) -> None:
        """Re-express the view relative to a new origin (zero for the world)."""
        self._position = _sub(_add(self._position, self._origin), origin)
        self._target = _sub(_add(self._target, self._origin), origin)
        self._follow, self._origin = follow, origin
        self._epoch += 1
