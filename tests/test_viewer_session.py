import math
import threading

import pytest

from mujoco_module.viewer_session import ViewerSession

P, T = (3.0, 3.0, 2.0), (0.0, 0.0, 0.5)


@pytest.fixture
def s(clock):
    return ViewerSession(P, T, clock=clock)


def test_first_to_join_drives_and_second_watches(s):
    s.join("a")
    s.join("b")
    assert s.state("a")["driving"] and not s.state("b")["driving"]
    assert s.state("b")["viewers"] == 2 and s.state("b")["driver_present"]


def test_watch_only_never_drives(s):
    s.join("w", watch_only=True)
    assert s.state("w")["joined"] and not s.state("w")["driving"]


def test_heartbeat_never_registers(s):
    s.heartbeat("ghost")
    assert s.state("ghost")["joined"] is False and s.state("ghost")["viewers"] == 0


def test_silent_driver_expires_and_a_watcher_takes_over(s, clock):
    s.join("a")
    s.join("b")
    for _ in range(4):
        clock.now += 3
        s.heartbeat("b")
    assert s.state("b")["driver_present"] is False
    s.join("c")
    assert not s.state("c")["driving"]  # a newcomer doesn't jump the queue
    s.take_control("b")
    assert s.state("b")["driving"]


def test_take_control_refused_while_someone_drives(s):
    s.join("a")
    s.join("b")
    s.take_control("b")
    assert s.state("a")["driving"] and not s.state("b")["driving"]


def test_simultaneous_takeover_has_one_winner(s):
    s.join("a")
    names = [f"w{i}" for i in range(8)]
    for n in names:
        s.join(n)
    s.leave("a")
    gate = threading.Barrier(8)

    def go(n):
        gate.wait()
        s.take_control(n)

    threads = [threading.Thread(target=go, args=(n,)) for n in names]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(s.state(n)["driving"] for n in names) == 1


def test_set_view_applies_and_renews_control(s, clock):
    s.join("a")
    e = s.state("a")["view"]["epoch"]
    clock.now += 9
    s.set_view("a", 1, e, (1, 0, 1), (0, 0, 0))
    clock.now += 9
    st = s.state("a")
    assert st["driving"] and st["seq"] == 1 and st["view"]["position"] == (1, 0, 1)


@pytest.mark.parametrize("client,seq,epoch_delta", [("b", 6, 0), ("a", 5, 0), ("a", 6, -1)])
def test_ignored_set_view_changes_nothing(s, client, seq, epoch_delta):
    s.join("a")
    s.join("b")
    e = s.state("a")["view"]["epoch"]
    s.set_view("a", 5, e, (1, 0, 1), T)
    s.set_view(client, seq, e + epoch_delta, (9, 9, 9), T)
    assert s.state("a")["seq"] == 5 and s.state("a")["view"]["position"] == (1, 0, 1)


def test_follow_keeps_the_camera_still_then_moves_with_the_body(s):
    s.join("a")
    origin = {"husky": (1.0, 2.0, 0.0)}
    before = s.capture(origin.get)
    s.follow("a", "husky", origin.get)
    assert s.capture(origin.get).position == pytest.approx(before.position)
    assert s.state("a")["view"]["position"] == pytest.approx((2.0, 1.0, 2.0))
    origin["husky"] = (2.0, 2.0, 0.0)
    assert s.capture(origin.get).position == pytest.approx((4.0, 3.0, 2.0))
    s.follow("a", None, origin.get)
    assert s.state("a")["view"]["position"] == pytest.approx((4.0, 3.0, 2.0))


def test_lost_body_stops_following_in_place(s):
    s.join("a")
    s.follow("a", "box", lambda _: (1.0, 0.0, 0.0))
    before, e = s.capture(lambda _: (2.0, 0.0, 0.0)), s.state("a")["view"]["epoch"]
    after = s.capture(lambda _: None)
    assert after.position == pytest.approx(before.position)
    view = s.state("a")["view"]
    assert view["follow"] is None and view["epoch"] == e + 1


def test_reset_view_restores_the_start_and_stops_following(s):
    s.join("a")
    s.follow("a", "box", lambda _: (1.0, 0.0, 0.0))
    s.reset_view("a")
    view = s.state("a")["view"]
    assert (view["position"], view["target"], view["follow"]) == (P, T, None)


def test_seq_continues_for_the_next_driver(s):
    s.join("a")
    s.join("b")
    s.set_view("a", 500, s.state("a")["view"]["epoch"], (1, 0, 1), T)
    s.leave("a")
    s.take_control("b")
    assert s.state("b")["seq"] == 500


@pytest.mark.parametrize("position", [(math.nan, 0, 0), (math.inf, 0, 0), T])
def test_bad_views_are_rejected(s, position):
    s.join("a")
    with pytest.raises(ValueError):
        s.set_view("a", 1, s.state("a")["view"]["epoch"], position, T)


def test_unknown_follow_body_is_rejected(s):
    s.join("a")
    with pytest.raises(ValueError, match="can't follow 'nope'"):
        s.follow("a", "nope", lambda _: None)


def test_every_change_of_driver_and_view_coordinates_moves_the_epoch(s, clock):
    def epoch():
        return s.state("b")["view"]["epoch"]

    def origin(_):
        return (1.0, 0.0, 0.0)

    s.join("b", watch_only=True)
    start = epoch()
    s.take_control("b")
    assert epoch() == start + 1
    s.follow("b", "box", origin)
    assert epoch() == start + 2
    s.follow("b", None, origin)
    assert epoch() == start + 3
    s.follow("b", None, origin)  # nothing to unfollow
    assert epoch() == start + 3
    s.reset_view("b")
    assert epoch() == start + 4
    clock.now += 11  # expiry leaves nobody driving
    assert epoch() == start + 5


def test_watchers_cannot_follow_or_reset(s):
    s.join("a")
    s.join("b")
    s.follow("a", "box", lambda _: (1.0, 0.0, 0.0))
    before = s.state("a")["view"]
    s.follow("b", None, lambda _: None)
    s.follow("b", "nope", lambda _: None)
    s.reset_view("b")
    assert s.state("a")["view"] == before


def test_new_start_waits_for_the_next_reset(s):
    s.join("a")
    s.set_start((5.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    assert s.state("a")["view"]["position"] == P
    s.reset_view("a")
    view = s.state("a")["view"]
    assert (view["position"], view["target"]) == ((5.0, 0.0, 1.0), (1.0, 0.0, 0.0))


def _origin(_):
    return (1.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "command",
    [
        lambda s, c: s.follow(c, "box", _origin),
        lambda s, c: s.reset_view(c),
        lambda s, c: s.take_control(c),
    ],
    ids=["follow", "reset_view", "take_control"],
)
def test_any_command_from_a_driver_counts_as_contact(s, clock, command):
    s.join("a")
    clock.now += 9
    command(s, "a")
    clock.now += 9
    assert s.state("a")["driving"]


def test_taking_control_counts_as_contact(s, clock):
    s.join("w", watch_only=True)
    clock.now += 9
    s.take_control("w")
    clock.now += 9
    assert s.state("w")["driving"]


def test_ignored_set_view_keeps_its_sender_joined(s, clock):
    s.join("a")
    s.join("b")
    clock.now += 9
    s.set_view("b", 1, s.state("b")["view"]["epoch"], (1, 0, 1), T)  # a watcher
    s.set_view("a", 1, -1, (1, 0, 1), T)  # a stale epoch
    clock.now += 9
    assert s.state("b")["joined"] and s.state("a")["driving"]


@pytest.mark.parametrize(
    "command",
    [
        lambda s, c: s.follow(c, "box", _origin),
        lambda s, c: s.reset_view(c),
        lambda s, c: s.set_view(c, 1, 0, (1, 0, 1), T),
    ],
    ids=["follow", "reset_view", "set_view"],
)
def test_driver_only_calls_never_register_anyone(s, command):
    command(s, "ghost")
    assert not s.state("ghost")["joined"] and s.state("ghost")["viewers"] == 0


def test_a_driver_rejoining_watch_only_gives_up_control(s):
    s.join("a")
    s.join("b")
    epoch = s.state("a")["view"]["epoch"]
    s.join("a", watch_only=True)
    state = s.state("a")
    assert state["joined"] and not state["driving"] and not state["driver_present"]
    assert state["viewers"] == 2 and state["view"]["epoch"] == epoch + 1


def test_a_driver_rejoining_keeps_control(s):
    s.join("a")
    epoch = s.state("a")["view"]["epoch"]
    s.join("a")
    assert s.state("a")["driving"] and s.state("a")["view"]["epoch"] == epoch


def test_a_watcher_rejoining_watch_only_leaves_the_driver_alone(s):
    s.join("a")
    s.join("b")
    epoch = s.state("a")["view"]["epoch"]
    s.join("b", watch_only=True)
    assert s.state("a")["driving"] and s.state("a")["view"]["epoch"] == epoch


def test_set_view_while_following_takes_offsets_from_the_body(s):
    origin = {"box": (1.0, 2.0, 0.5)}
    s.join("a")
    s.follow("a", "box", origin.get)
    s.set_view("a", 1, s.state("a")["view"]["epoch"], (2.0, -1.0, 1.0), (0.25, 0.0, 0.0))
    view = s.capture(origin.get)
    assert (view.position, view.target) == ((3.0, 1.0, 1.5), (1.25, 2.0, 0.5))
    origin["box"] = (-4.0, 2.0, 0.5)
    view = s.capture(origin.get)
    assert (view.position, view.target) == ((-2.0, 1.0, 1.5), (-3.75, 2.0, 0.5))


def test_take_control_from_a_stranger_does_nothing(s):
    s.take_control("ghost")
    state = s.state("ghost")
    assert not state["joined"] and not state["driving"] and not state["driver_present"]
    assert state["viewers"] == 0 and state["view"]["epoch"] == 0


@pytest.mark.parametrize(
    "position,target,message",
    [
        ((0.0009, 0.0, 0.0), (0.0, 0.0, 0.0), "at least 1 mm apart"),
        ((5e-324, 0.0, 0.0), (0.0, 0.0, 0.0), "at least 1 mm apart"),
        ((1.1e6, 0.0, 0.0), T, "within 1e6 m"),
        ((3.0, 3.0, 2.0), (0.0, -1.1e6, 0.0), "within 1e6 m"),
        ((1e308, 0.0, 0.0), (-1e308, 0.0, 0.0), "within 1e6 m"),
    ],
    ids=["too-close", "denormal", "far-position", "far-target", "overflowing"],
)
def test_extreme_views_are_rejected_everywhere(s, position, target, message):
    s.join("a")
    with pytest.raises(ValueError, match=message):
        s.set_view("a", 1, s.state("a")["view"]["epoch"], position, target)
    with pytest.raises(ValueError, match=message):
        s.set_start(position, target)
    with pytest.raises(ValueError, match=message):
        ViewerSession(position, target)
    assert s.state("a")["view"]["position"] == P and s.state("a")["seq"] == 0


def test_views_at_the_limits_are_accepted(s):
    ViewerSession((0.001, 0.0, 0.0), (0.0, 0.0, 0.0))
    ViewerSession((1e6, -1e6, 1e6), (-1e6, 1e6, -1e6))


# rounding in the change of coordinates must not push a view at a limit over it
@pytest.mark.parametrize(
    "position,target",
    [
        ((0.001, 0.0, 1.0), (0.0, 0.0, 1.0)),
        ((1e6, 1e6, 1e6), (1e6 - 0.001, 1e6, 1e6)),
        ((-1e6, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ],
    ids=["closest", "closest-and-furthest", "furthest"],
)
# x = 10 and 1000 round 1 mm down, the others round 1e6 up
@pytest.mark.parametrize(
    "origin", [(10.0, -7.0, 0.1), (1000.0, 0.3, 1e3), (-123.456, 1e5 / 3, -2.2)]
)
def test_a_legal_view_stays_legal_while_following(position, target, origin):
    s = ViewerSession(position, target)
    s.join("a")
    s.follow("a", "box", lambda _: origin)
    view = s.state("a")["view"]
    # the offsets the client was given, sent straight back
    s.set_view("a", 1, view["epoch"], view["position"], view["target"])
    assert s.state("a")["seq"] == 1
    s.follow("a", None, lambda _: origin)
    view = s.state("a")["view"]
    s.set_view("a", 2, view["epoch"], view["position"], view["target"])
    assert s.state("a")["seq"] == 2


def test_the_distance_limit_is_on_the_world_coordinates_while_following(s):
    s.join("a")
    s.follow("a", "box", lambda _: (100.0, 0.0, 0.0))
    epoch = s.state("a")["view"]["epoch"]
    with pytest.raises(ValueError, match="within 1e6 m"):
        s.set_view("a", 1, epoch, (1e6 - 50, 0.0, 0.0), (0.0, 0.0, 0.0))
    s.set_view("a", 1, epoch, (-1e6 - 50, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert s.state("a")["seq"] == 1
