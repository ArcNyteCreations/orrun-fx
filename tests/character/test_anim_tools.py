# SPDX-License-Identifier: GPL-3.0-or-later
"""The animator's tools as commands (docs/plans/animation-tools.md A4-A6, A8, A9)."""

from __future__ import annotations

import copy
import dataclasses
import time

import numpy as np
import pytest


from orrunfx_testing import check_speed

from orrunfx.character import motion as M
from orrunfx.core.commands import CommandError, Engine
from orrunfx.solvers.character import pose_at, rig_limits, root_at

G, FPS = 9.81, 24.0


@pytest.fixture(scope="module")
def biped(tmp_path_factory):
    from orrunfx.character.core.package import publish
    from orrunfx.character.core.rig import build_plan

    return str(publish(build_plan("biped").character, str(tmp_path_factory.mktemp("biped")), note="biped").path)


@pytest.fixture
def engine(biped):
    e = Engine()
    e.new_scene()
    e.create_object("character", "hero", package=biped, tier="far")
    return e


def hero(e):
    return e.scene.find("hero")


def where(e, joint, frame):
    c = hero(e)
    lim = rig_limits(c.package)
    return M.sample(c, [frame, frame + 1.0], lim).joints[0, lim.sk.index(joint)]


def jump(e, slow=1.0, air=10, dist=0.5):
    """A stiff body thrown along an exact ballistic path between two stands; ``slow`` stretches its time."""
    T = air / FPS
    keys = [{"time": 0.0, "pose": {}, "root": [0, 0, 0, 0]}]
    for i in range(air + 1):
        t = i / FPS
        keys.append({"time": (6 / FPS + t) * slow, "pose": {}, "root": [0, -dist * t / T, 0.5 * G * t * (T - t), 0]})
    keys.append({"time": (6 / FPS + T + 6 / FPS) * slow, "pose": {}, "root": [0, -dist, 0, 0]})
    e.set_param("hero", "keys", keys)


# ------------------------------------------------------------------ drag
def test_drag_keys_the_whole_body_and_holds_the_feet(engine):
    e = engine
    feet = {j: where(e, j, 0) for j in ("foot.L", "foot.R", "toe.L", "toe.R")}
    r = e.pose_drag("hero", "hand.R", [0.0, -0.35, -0.45], frame=12, relative=True)
    assert r["left"] < 0.02 and r["allowed"] and r["keys"] == 1
    assert abs(r["root"][2]) > 0.02  # the hips came along
    assert len(r["held"]) == 2
    for j in r["held"]:  # flat feet, or their balls once the heels had to lift
        assert np.linalg.norm(where(e, j, 12) - feet[j]) < 2e-3
    e.undo()
    assert not hero(e).keys


def test_first_key_that_moves_the_body_leaves_the_others_standing(engine):
    e = engine
    e.char_rig_key("hero", 0.0, {"upperarm.L": {"flex": 30.0}})
    before = where(e, "head", 0)
    e.pose_drag("hero", "hand.R", [0.0, -0.3, -0.5], frame=24, relative=True)
    assert np.allclose(where(e, "head", 0), before, atol=1e-9)


def test_drag_in_world_space_on_a_turned_travelled_body(engine):
    e = engine
    e.set_param("hero", "position", [1.0, 2.0, 0.0])
    e.set_param("hero", "keys", [{"time": 0.0, "pose": {}, "root": [0.5, 0.0, 0.0, 90.0]}])
    at = where(e, "hand.L", 0) + [1.0, 2.0, 0.0]
    r = e.pose_drag("hero", "hand.L", (at + [0.05, 0.05, 0.1]).tolist(), frame=0)
    assert r["left"] < 1e-2
    assert np.linalg.norm(where(e, "hand.L", 0) + [1.0, 2.0, 0.0] - at - [0.05, 0.05, 0.1]) < 1e-2


def test_drag_says_what_is_wrong(engine):
    with pytest.raises(CommandError, match="no joint"):
        engine.pose_drag("hero", "tentacle", [0, 0, 1])
    with pytest.raises(CommandError, match="metres"):
        engine.pose_drag("hero", "hand.R", [0, 1])


# ------------------------------------------------------------------ live in-betweens
@pytest.fixture
def shift(engine):
    """Two keys, both feet down in both: the body goes from a stand to a low reach."""
    engine.char_rig_key("hero", 0.0, {})
    engine.pose_drag("hero", "hand.R", [0.1, -0.35, -0.5], frame=20, relative=True)
    return engine


def test_planted_feet_do_not_slide(shift):
    e = shift
    loose = e.anim_score("hero")["worst_slide_mm"]
    keys = copy.deepcopy(hero(e).channels)
    e.anim_inbetween("hero")
    c = hero(e)
    lim = rig_limits(c.package)
    tr = M.sample(c, np.arange(0, 20.01, 0.5), lim)
    for j in ("toe.L", "toe.R"):  # the low reach lifts the heels: the balls of the feet stay
        p = tr.joints[:, lim.sk.index(j)]
        assert np.linalg.norm(p - p[0], axis=1).max() < 2e-3, f"loose was {loose} mm"
    assert all(lim.allowed(q) for q in tr.q)
    assert c.channels == keys  # never written into the keys


def test_live_is_repeatable_and_follows_its_keys(shift):
    e = shift
    e.anim_inbetween("hero")
    c = hero(e)
    a = pose_at(c, 10.3 / FPS)
    M._LIVE.clear()
    M._SOLVED.clear()
    b = pose_at(c, 10.3 / FPS)
    assert all(np.array_equal(a[j], b[j]) for j in a)
    from orrunfx.scene.anim_store import scene_dirty_range

    before = copy.deepcopy(e.scene)
    e.pose_drag("hero", "hand.R", [0.0, 0.0, 0.2], frame=20, relative=True)
    after = pose_at(hero(e), 10.3 / FPS)
    assert max(np.abs(after[j] - a[j]).max() for j in a) > 0.5
    lo, hi = scene_dirty_range(before, e.scene)
    assert lo <= 0.0 and hi >= 20.0
    # a key past the live span: the frames outside what is reported play to the last bit as before
    for f in (32, 40):
        e.char_rig_key("hero", f / FPS, {"upperarm.L": {"flex": 30.0}})
    before = copy.deepcopy(e.scene)
    e.char_rig_key("hero", 40 / FPS, {"upperarm.L": {"flex": 60.0}})
    lo, hi = scene_dirty_range(before, e.scene)
    x, y = (M.sample(c, np.arange(50.0), rig_limits(c.package)) for c in (before.find("hero"), hero(e)))
    moved = np.flatnonzero((x.q != y.q).any(1) | (x.root != y.root).any(1))
    assert len(moved) and lo > 0.0 and lo <= moved[0] and moved[-1] <= hi


def test_a_change_outside_a_live_span_leaves_it_alone(shift):
    e = shift
    e.anim_inbetween("hero")
    e.char_rig_key("hero", 40 / FPS, {"upperarm.L": {"flex": 30.0}})
    a = pose_at(hero(e), 10 / FPS)
    e.char_rig_key("hero", 40 / FPS, {"upperarm.L": {"flex": 60.0}})
    b = pose_at(hero(e), 10 / FPS)
    assert all(np.array_equal(a[j], b[j]) for j in a)


def test_a_moving_foot_steps_through_the_air(engine):
    e = engine
    e.set_param("hero", "keys", [{"time": 0.0, "pose": {}, "root": [0, 0, 0, 0]},
                                 {"time": 1.0, "pose": {}, "root": [0, -0.4, 0, 0]}])
    e.anim_inbetween("hero")
    c, lim = hero(e), rig_limits(hero(e).package)
    tr = M.sample(c, np.arange(25.0), lim)
    z = np.stack([tr.joints[:, lim.sk.index(j), 2] for j in ("foot.L", "foot.R")])
    up = z - z[:, :1] > 0.01
    assert up.any(1).all() and not up.all(0).any()  # both step, never both at once
    assert e.anim_score("hero")["worst_slide_mm"] < 5.0


def test_bake_gives_the_same_motion_as_keys(shift):
    e = shift
    e.anim_inbetween("hero")
    c, lim = hero(e), rig_limits(hero(e).package)
    fr = np.arange(0, 21.0)
    a = M.sample(c, fr, lim)
    r = e.anim_bake("hero")
    assert r["baked"] == 21 and not hero(e).live
    b = M.sample(hero(e), fr, lim)
    assert np.abs(a.q - b.q).max() < 0.1 and np.abs(a.root - b.root).max() < 1e-5


# ------------------------------------------------------------------ sliders
def test_tween_sliders(engine):
    e = engine
    e.char_rig_key("hero", 0.0, {"upperarm.L": {"flex": 10.0}})
    e.char_rig_key("hero", 1.0, {"upperarm.L": {"flex": 50.0}})
    flex = lambda: e.char_rig_pose("hero", 0.5)["pose"]["upperarm.L"]["flex"]  # noqa: E731
    e.anim_tween("hero", 12, 0.25)
    assert flex() == pytest.approx(20.0, abs=0.01)
    e.anim_tween("hero", 12, 0.5, "blend_next")
    assert flex() == pytest.approx(35.0, abs=0.01)
    e.anim_tween("hero", 12, 1.0, "push_pull")  # 5 past the middle becomes 10
    assert flex() == pytest.approx(40.0, abs=0.01)
    with pytest.raises(CommandError, match="before it"):
        e.anim_tween("hero", 0, 0.5)


# ------------------------------------------------------------------ layers
def test_layers_play_and_edits_go_through_them(engine):
    e = engine
    e.char_rig_key("hero", 0.0, {"upperarm.L": {"flex": 20.0}})
    c = hero(e)
    base = pose_at(c, 0.0)["upperarm.L"].copy()
    e.anim_layer("hero", "nudge", channels={"root.z": [[0, 0.1, "linear"]], "lowerarm.L.rx": [[0, 0.0, "linear"]]})
    assert root_at(c, 0.0) == pytest.approx((0, 0, 0.1, 0))
    assert np.allclose(pose_at(c, 0.0)["upperarm.L"], base, atol=1e-6)
    e.anim_layer("hero", "nudge", weight=0.5)
    assert root_at(c, 0.0)[2] == pytest.approx(0.05)
    r = e.pose_drag("hero", "hand.R", [0.0, -0.1, 0.0], frame=0, relative=True)
    assert root_at(c, 0.0) == pytest.approx(r["root"], abs=1e-6)  # what plays is what was asked for
    e.anim_layer("hero", "nudge", mute=True)
    assert root_at(c, 0.0)[2] == pytest.approx(r["root"][2] - 0.05, abs=1e-6)
    e.anim_layer("hero", "nudge", remove=True)
    assert not c.layers


def test_layers_survive_save_and_fps(engine, tmp_path):
    e = engine
    jump(e)
    e.anim_layer("hero", "lift", channels={"root.z": [[0, 0.0, "linear"], [12, 0.2, "linear"]]})
    e.pose_pin("hero", "foot.L", 2, 4)
    e.anim_inbetween("hero", 0, 6)
    from orrunfx.scene.scene import character_from_dict

    import dataclasses

    c = hero(e)
    d = character_from_dict(dataclasses.asdict(c))
    assert (d.layers, d.contacts, d.live) == (c.layers, c.contacts, c.live)
    z = root_at(c, 0.4)
    c.fps = 48.0
    assert root_at(c, 0.4) == pytest.approx(z, abs=1e-6)
    assert c.contacts[0]["start"] == 4.0


# ------------------------------------------------------------------ the physics ghost
def test_a_ballistic_jump_is_ok(engine):
    jump(engine)
    before = copy.deepcopy(hero(engine).channels)
    g = engine.physics_ghost("hero")
    air = [s for s in g["spans"] if s["kind"] == "air"]
    assert len(air) == 1 and air[0]["state"] == "ok" and air[0]["off"] < 5e-3
    assert hero(engine).channels == before


def test_a_slow_jump_is_off_and_accepting_brings_back_gravity(engine):
    e = engine
    jump(e, slow=1 / 0.7)
    before = copy.deepcopy(hero(e).channels)
    air = [s for s in e.physics_ghost("hero")["spans"] if s["kind"] == "air"]
    assert air[0]["state"] == "off"
    r = e.physics_accept("hero")
    assert r["accepted"] and hero(e).channels == before
    c = hero(e)
    g = M.ghost(c)
    a, b = next((s["start"], s["end"]) for s in g.spans if s["kind"] == "air")
    tr = M.sample(c, np.arange(a, b + 1))
    acc = np.diff(tr.com[:, 2], 2) * FPS**2
    assert np.abs(acc / -G - 1.0).max() < 0.02
    assert next(s for s in g.spans if s["kind"] == "air")["state"] == "ok"
    e.anim_layer("hero", "physics", weight=0.0)
    assert np.allclose(M.sample(c, [15.0, 16.0]).com, M.sample(c, [15.0, 16.0], base=True).com, atol=1e-6)


def test_leaning_past_the_feet_is_off_balance(engine):
    e = engine
    keys = [{"time": t, "pose": {}, "root": [0, 0, 0, 0]} for t in (0.0, 1.0)]
    e.set_param("hero", "keys", keys)
    assert all(s["state"] == "ok" for s in e.physics_ghost("hero")["spans"])
    r = e.pose_drag("hero", "head", [0.0, -0.45, -0.1], frame=24, relative=True, balance=False)
    assert r["pin_moved"] < 2e-3
    e.char_rig_copy_key("hero", 1.0, 2.0)
    e.anim_inbetween("hero")  # feet that stay put to begin with: the correction must not move them
    was = e.anim_score("hero")["balance_error_cm"]
    assert was > 4.0
    e.physics_accept("hero")
    now = e.anim_score("hero")
    assert now["balance_error_cm"] < 0.6 * was and now["worst_slide_mm"] < 5.0


def test_pins_overrule_what_the_feet_look_like(engine):
    e = engine
    jump(e)
    assert len(e.anim_contacts("hero")["contacts"]["foot.L"]) == 2
    e.pose_pin("hero", "foot.L", 0, 30, "free")
    assert not e.anim_contacts("hero")["contacts"]["foot.L"]
    e.pose_pin("hero", "foot.L", 10, 12, "auto")
    assert [(x["start"], x["end"]) for x in hero(e).contacts] == [(0.0, 10.0), (12.0, 30.0)]


# ------------------------------------------------------------------ code mode, speed
def test_one_script_is_one_undo_step(engine):
    e = engine
    e.run_script("""
char_rig_key(name="hero", time=0.0, pose={})
pose_drag(name="hero", joint="hand.R", to=[0.0, -0.3, -0.4], frame=20, relative=True)
pose_pin(name="hero", joint="foot.L", start=0, end=20)
anim_inbetween(name="hero")
physics_accept(name="hero")
s = anim_score(name="hero")
s["worst_slide_mm"]
""")
    c = hero(e)
    assert c.keys and c.live and c.contacts
    e.undo()
    c = hero(e)
    assert not (c.keys or c.live or c.contacts or c.layers)


def test_a_stock_rig_plays_above_24_fps(engine):
    from orrunfx_testing import check_speed

    e = engine
    jump(e)
    e.pose_drag("hero", "hand.R", [0.0, -0.3, -0.2], frame=6, relative=True)
    e.anim_inbetween("hero", 0, 6)
    e.physics_accept("hero")
    c, lim = hero(e), rig_limits(hero(e).package)
    M.sample(c, np.arange(23.0), lim)  # live spans and key poses worked out once, as on the first play
    ts = []
    for f in np.arange(0.25, 22.0, 0.5):
        t0 = time.perf_counter()
        q = M._dofs(lim, pose_at(c, f / FPS, lim))
        lim.world(q[None])
        root_at(c, f / FPS)
        ts.append(time.perf_counter() - t0)
    ms = 1e3 * float(np.median(ts))
    check_speed(ms < 1000.0 / 24.0, f"the stock rig: {ms:.1f} ms a frame, over the 24 fps bar")


# ------------------------------------------------------------------ keys: whole-pose key, breakdowns, many channels at once
def _play(e, frames):
    c = hero(e)
    tr = M.sample(c, np.asarray(frames, float), rig_limits(c.package))
    return np.hstack([tr.q, tr.root])


def _all_channels(e, move, name="hero"):
    """Every pose channel of the character with ``move(frame)`` applied to its keys."""
    c = hero(e)
    out = {f"{name}/{t}": [[move(k[0]), k[1], k[2]] for k in (ch["keys"] if isinstance(ch, dict) else ch)]
           for t, ch in c.channels.items()}
    rest = [k.time * c.fps for k in c.keys if not k.pose and k.root is None]
    return {**out, f"{name}/pose": [[move(f), 0.0, "ease"] for f in rest]} if rest else out


def test_pose_key_plays_what_was_given_through_a_layer(engine):
    e = engine
    e.char_rig_key("hero", 0.0, {"upperarm.L": {"flex": 10.0}})
    e.anim_layer("hero", "lift", weight=0.5, channels={"root.z": [[0, 0.2, "smooth"]]})
    e.pose_key("hero", 12, {"upperarm.L": {"flex": 40.0}}, [0.1, 0.0, 0.3, 15.0])
    assert np.allclose(root_at(hero(e), 0.5), [0.1, 0.0, 0.3, 15.0], atol=1e-6)
    assert e.char_rig_pose("hero", 0.5)["pose"]["upperarm.L"]["flex"] == pytest.approx(40.0, abs=0.05)
    with pytest.raises(CommandError, match="yaw"):
        e.pose_key("hero", 12, root=[0.0, 0.0])


def test_whole_keys_move_whole_and_live_frames_follow(shift):
    e = shift
    e.anim_inbetween("hero")
    blend, before = hero(e).blend, _play(e, [0, 5, 10, 20])
    e.anim_edit_keys(_all_channels(e, lambda f: f * 2))
    c = hero(e)
    assert c.blend == blend and [k.time * 24 for k in c.keys] == pytest.approx([0, 40])
    assert [(x["start"], x["end"]) for x in c.live] == [(0, 40)]
    got = _play(e, [0, 40])
    assert np.allclose(got, before[[0, -1]], atol=1e-6)
    e.undo()
    assert np.allclose(_play(e, [0, 5, 10, 20]), before, atol=1e-9)


def test_part_of_a_whole_pose_key_moves_and_the_rest_plays_as_before(engine):
    e = engine
    e.char_rig_key("hero", 0.0, {})
    e.char_rig_key("hero", 0.5, {"upperarm.L": {"flex": 40.0}, "upperarm.R": {"flex": 40.0}})
    e.char_rig_key("hero", 1.0, {"upperarm.R": {"flex": 20.0}})
    lim = rig_limits(hero(e).package)
    fr = np.arange(0, 25)
    left = np.isin(lim._dof_joint, [lim.sk.index("upperarm.L")])
    before = _play(e, fr)
    c = hero(e)
    moved = {f"hero/{t}": [[k[0] + 6, k[1], k[2]] for k in ch] for t, ch in c.channels.items() if t.startswith("upperarm.L")}
    r = e.anim_edit_keys(moved)
    assert r["blend"] == {"hero": "channels"}
    after = _play(e, fr)
    keep = np.append(~left, [True] * 4)
    assert np.allclose(after[:, keep], before[:, keep], atol=1e-4)
    assert np.argmax(np.abs(after[:, :-4][:, left]).max(1)) == 18
    e.undo()
    assert hero(e).blend == "limits" and np.allclose(_play(e, fr), before, atol=1e-12)


def test_nodes_and_characters_in_one_undo_step(engine):
    e = engine
    e.char_rig_key("hero", 0.5, {"upperarm.L": {"flex": 40.0}})
    e.create_object("rigid_box", "crate")
    node = next(k for k, n in e.scene.graph["nodes"].items() if n["type"] == "rigid_box")
    e.set_keyframe(node, "position", 0, 0.5, component="z")
    e.anim_edit_keys({**_all_channels(e, lambda f: f + 3), f"{node}/position.z": [[9, 0.5, "linear"]]})
    assert hero(e).keys[0].time == pytest.approx(15 / 24)
    assert e.get_animation(node)["channels"]["position.z"]["keys"][0][0] == 9
    e.undo()
    assert hero(e).keys[0].time == 0.5 and e.get_animation(node)["channels"]["position.z"]["keys"][0][0] == 0
    with pytest.raises(CommandError):
        e.anim_edit_keys({"hero/upperarm.L.rx": [[-4, 1.0, "ease"]]})


def test_tween_leaves_a_breakdown_and_splits_the_live_span(shift):
    e = shift
    e.anim_inbetween("hero")
    e.anim_tween("hero", 8, 0.7)
    c = hero(e)
    marks = {k["f"] for ch in c.channels.values() for k in ch if isinstance(k, dict) and k.get("k") == "breakdown"}
    assert marks == {8.0}
    assert [(x["start"], x["end"]) for x in c.live] == [(0, 8), (8, 20)]
    e.char_rig_delete_key("hero", 8 / 24)
    assert [(x["start"], x["end"]) for x in hero(e).live] == [(0, 20)]


def test_curves_blend_plays_the_handles(engine):
    e = engine
    e.char_rig_key("hero", 0.0, {})
    e.char_rig_key("hero", 1.0, {"upperarm.L": {"flex": 40.0}})
    path = next(t for t in hero(e).channels if t.startswith("upperarm.L"))
    ks = e.anim_edit_keys({f"hero/{path}": [[0, 0.0, "linear"], [24, 20.0, "linear"]]}, blend="curves")
    assert ks["blend"] == {"hero": "curves"}
    assert e.anim_evaluate(12, "hero")["values"][f"hero/{path}"] == pytest.approx(10.0, abs=1e-6)
    e.anim_edit_keys({f"hero/{path}": [{"f": 0, "v": 0.0, "i": "bezier", "hr": [8, 0.0], "ht": "free"},
                                       {"f": 24, "v": 20.0, "i": "bezier", "hl": [-8, 0.0], "ht": "free"}]})  # fmt: skip
    assert e.anim_evaluate(6, "hero")["values"][f"hero/{path}"] < 4.0


def test_a_sliding_foot_is_not_a_flight(engine):
    """Standing keys whose feet slide a little: the weight still rests on them."""
    e = engine
    e.set_param("hero", "keys", [{"time": i / 2, "pose": {}, "root": [0, -0.5 * i, 0, 0]} for i in range(3)])
    assert {s["kind"] for s in e.physics_ghost("hero")["spans"]} == {"ground"}


def test_live_body_path_has_no_corners(engine):
    """The hips going down and up again: the filled frames pass the middle key without a jolt."""
    e = engine
    e.pose_key("hero", 0, pose={}, root=[0, 0, 0, 0])
    e.pose_drag("hero", "hand.R", [0.1, -0.35, -0.5], frame=12, relative=True)
    e.pose_key("hero", 24, pose={}, root=[0, 0, 0, 0])
    e.anim_inbetween("hero")
    c = hero(e)
    z = np.array([root_at(c, f / FPS)[2] for f in range(25)])
    assert z[12] < -0.02
    straight = abs(z[12]) / 12  # a path of straight lines turns round by twice this at the key
    assert np.abs(np.diff(z, 2)).max() < 1.2 * straight


def test_keys_can_fill_their_in_betweens_as_they_are_set(engine):
    e = engine
    e.pose_key("hero", 0, pose={}, live=True)
    e.pose_drag("hero", "hand.R", [0.1, -0.35, -0.3], frame=10, relative=True, live=True)
    e.pose_key("hero", 20, pose={}, live=True)
    assert [(x["start"], x["end"]) for x in hero(e).live] == [(0, 10), (10, 20)]
    e.undo()
    assert [(x["start"], x["end"]) for x in hero(e).live] == [(0, 10)]


def test_a_lost_package_still_plays_its_keys_and_layers(shift):
    e = shift
    e.anim_inbetween("hero")
    e.anim_layer("hero", "up", channels={"root.z": [[0, 0.1, "linear"]]})
    c = copy.deepcopy(hero(e))
    c.package = "/nowhere/body.usda"
    keys = copy.deepcopy(c)
    keys.live, keys.layers = [], []
    a, b = pose_at(c, 0.4), pose_at(keys, 0.4)
    assert a and all(np.allclose(a[j], b[j]) for j in b)
    assert root_at(c, 0.4)[2] == pytest.approx(root_at(keys, 0.4)[2] + 0.1)


def test_an_edit_works_out_only_the_frames_it_reaches(engine, monkeypatch):
    """Twelve keys, every stretch filled: changing one key solves the stretches beside it (and the next ones, whose
    path leans on it), not all eleven."""
    e = engine
    for i in range(12):
        e.pose_key("hero", 4 * i, pose={"upperarm.L": {"flex": 5.0 * i}}, root=[0, 0, -0.01 * (i % 2), 0])
    e.anim_inbetween("hero")
    done, solve = [], M._solve_span
    monkeypatch.setattr(M, "_solve_span", lambda c, lim, fr, *a: done.append(fr[0]) or solve(c, lim, fr, *a))
    e.pose_key("hero", 20, pose={"upperarm.L": {"flex": 70.0}}, root=[0, 0, -0.02, 0])
    assert done and set(done) <= {12.0, 16.0, 20.0, 24.0}
    done.clear()
    e.undo()
    pose_at(hero(e), 18 / FPS)
    assert not done  # the frames from before the edit are still there


def test_the_ghost_of_a_walk_stays_smooth(engine):
    """A captured walk: the ghost's body moves no more jerkily than the walk does, keeps the standing feet on their
    spots, and carries its weight where the ghost's path says."""
    from pathlib import Path

    e = engine
    e.char_rig_import_motion("hero", str(Path(__file__).parents[1] / "data" / "motion" / "biped_walk.bvh"), every=2)
    c = hero(e)
    lim = rig_limits(c.package)
    g = M.ghost(c, lim=lim)
    assert g.off.max() > M.TOUCH
    tr = M.track(lim, g.track.frames, c.fps, g.q, g.root)

    def jerk(p):
        return np.linalg.norm(np.diff(p, 2, axis=0), axis=2).max(1)

    assert np.percentile(jerk(tr.joints), 95) < 1.4 * np.percentile(jerk(g.track.joints), 95)
    assert jerk(tr.joints).max() < 1.4 * jerk(g.track.joints).max()
    for j, m in g.contacts.items():
        i = lim.sk.index(j)
        assert np.linalg.norm((tr.joints - g.track.joints)[m, i], axis=1).max(initial=0.0) < 3e-3
    assert np.linalg.norm(tr.com - g.com, axis=1).mean() < 0.02


def _jump(e):
    """Stand, crouch, stand, a low jump that hangs too long, land, crouch, stand; with a breakdown in the first crouch."""
    for f, y, z in ((0, 0.0, 0.0), (8, 0.0, 0.0), (14, 0.0, 0.0), (20, -0.2, 0.13), (26, -0.4, 0.0), (32, -0.4, 0.0), (44, -0.4, 0.0)):
        e.pose_key("hero", f, pose={}, root=[0, y, z, 0])
        if f in (8, 32):
            e.pose_drag("hero", "pelvis", [0, 0, -0.16], frame=f, relative=True)
    e.anim_inbetween("hero", 0, 14)
    e.anim_inbetween("hero", 26, 44)


def test_the_tween_slider_keeps_standing_feet_on_the_floor(engine):
    _jump(engine)
    before = where(engine, "foot.L", 0)
    for amount in (0.3, 0.7):
        engine.anim_tween("hero", 4, amount)
        assert np.linalg.norm(where(engine, "foot.L", 4) - before) < 0.002
    for f in (2, 6, 10):
        assert np.linalg.norm(where(engine, "foot.L", f) - before) < 0.002


def test_a_jump_is_one_flight_between_two_stands(engine):
    _jump(engine)
    engine.anim_tween("hero", 4, 0.7)
    c = hero(engine)
    g = M.ghost(c, lim=rig_limits(c.package), poses=False)
    assert [s["kind"] for s in g.spans] == ["ground", "air", "ground"]
    air = g.spans[1]
    assert (air["start"], air["end"], air["state"]) == (16.0, 24.0, "off")
    rise = 9.81 * (10 / 24) ** 2 / 8  # what 10 frames off the floor need, stand to stand
    assert g.com[:, 2].max() - g.com[15, 2] == pytest.approx(rise, abs=0.02)


def test_one_sunk_key_is_not_the_floor(engine):
    for f, z in ((0, 0.0), (10, -0.06), (20, 0.0), (30, 0.0)):
        engine.pose_key("hero", f, pose={}, root=[0, 0, z, 0])
    c = hero(engine)
    lim = rig_limits(c.package)
    assert M.floor_of(lim, M.sample(c, M.whole_frames(c, None, None), lim), c) == pytest.approx(0.0, abs=1e-6)


def test_a_drag_in_mid_jump_does_not_hold_the_feet_in_the_air(engine):
    _jump(engine)
    held = lambda f: engine.pose_drag("hero", "hand.R", [0.0, -0.1, 0.1], frame=f, relative=True, key=False)["held"]  # noqa: E731
    assert held(20) == []
    assert held(8) == ["foot.L", "foot.R"]


# ---------------------------------------------------------------- what a review found (2026-12-22)
def _played(e, frames):
    c = hero(e)
    return M.sample(c, frames, rig_limits(c.package))


def test_a_key_beside_another_in_a_live_span_still_plays(engine):
    e = engine
    e.scene.settings.fps = 60
    e.pose_key("hero", 0, pose={})
    e.pose_key("hero", 60, pose={"upperarm.L": {"flex": 40.0}}, live=True)
    e.pose_key("hero", 1, pose={})  # 0.4 of a character frame after the first
    assert all(x["end"] - x["start"] >= 1.0 for x in hero(e).live)
    e.char_rig_pose("hero", 0.3 / 60)


def test_accepting_part_of_a_motion_leaves_the_rest_alone(engine):
    e = engine
    for f, y in ((0, 0.0), (30, 0.3), (60, 0.0), (90, 0.3)):
        e.pose_key("hero", f, pose={}, root=[0, y, 0, 0])
    was = _played(e, [0.0, 5.0, 45.0, 60.0, 90.0])
    assert e.physics_accept("hero", 10, 40)["accepted"]
    now = _played(e, [0.0, 5.0, 45.0, 60.0, 90.0])
    assert np.abs(now.joints - was.joints).max() < 1e-9
    part = _played(e, [20.0, 25.0])
    e.physics_accept("hero", 50, 85)  # another part: the first stays
    assert np.abs(_played(e, [20.0, 25.0]).joints - part.joints).max() < 1e-6


def test_bake_keeps_muted_layers_and_reaches_as_far_as_the_playing_ones(engine):
    e = engine
    e.pose_key("hero", 0, pose={}, root=[0, 0, 0, 0])
    e.pose_key("hero", 20, pose={}, root=[0, 0, 0, 0])
    e.anim_layer("hero", "off", channels={"root.x": [[0, 0.5, "linear"]]}, mute=True)
    e.anim_layer("hero", "rise", channels={"root.z": [[0, 0.0, "linear"], [30, 0.3, "linear"]]})
    e.anim_bake("hero")
    assert [ly["name"] for ly in hero(e).layers] == ["off"]
    assert _played(e, [30.0, 31.0]).root[0, 2] == pytest.approx(0.3, abs=1e-6)


def test_bake_of_curves_keeps_joints_at_rest_at_rest(engine):
    e = engine
    for f, v in ((0, 90.0), (20, 0.0), (40, 0.0), (60, 90.0)):
        e.anim_set_key("hero/shin.L.rx", f, v)
    hero(e).blend = "curves"
    before = _played(e, np.arange(0.0, 61.0, 5.0)).q
    e.anim_bake("hero", 20, 40)
    assert np.abs(_played(e, np.arange(0.0, 61.0, 5.0)).q - before).max() < 0.5


def test_part_of_the_live_spans_can_be_filled_or_baked(engine):
    e = engine
    for f in (0, 20, 40):
        e.pose_key("hero", f, pose={"upperarm.L": {"flex": float(f)}})
    e.anim_inbetween("hero")
    e.anim_inbetween("hero", 10, 40)
    assert [(x["start"], x["end"]) for x in hero(e).live] == [(0, 20), (20, 40)]
    e.anim_bake("hero", 10, 20)
    assert [(x["start"], x["end"]) for x in hero(e).live] == [(0, 10), (20, 40)]


def test_older_key_commands_do_not_count_layers_twice(engine):
    e = engine
    e.pose_key("hero", 0, pose={}, root=[0, 0, 0.1, 0])
    e.pose_key("hero", 24, pose={}, root=[0, 0, 0.1, 0])
    e.anim_layer("hero", "lift", channels={"root.z": [[0, 0.1, "linear"]]})
    e.anim_set_key("hero/upperarm.L.rx", 12, 30.0)
    e.char_rig_key("hero", 0.25, {"upperarm.L": {"flex": 10.0}})
    assert _played(e, [6.0, 12.0]).root[:, 2] == pytest.approx([0.2, 0.2], abs=1e-6)


def test_floor_under_the_feet_follows_the_layers(engine):
    e = engine
    e.pose_key("hero", 0, pose={}, root=[0, 0, 0, 0])
    e.pose_key("hero", 24, pose={}, root=[0, 0, 0, 0])
    look = lambda: e.pose_drag("hero", "hand.R", [0, -0.05, 0], frame=0, relative=True, key=False)["held"]  # noqa: E731
    assert look() == ["foot.L", "foot.R"]
    e.anim_layer("hero", "step", channels={"root.z": [[0, 0.3, "linear"]]})
    assert look() == ["foot.L", "foot.R"]


def test_feet_asked_to_stay_stay_flat(engine):
    e = engine
    e.pose_key("hero", 10, pose={})
    before = where(e, "foot.L", 10)
    r = e.pose_drag("hero", "hand.R", [0, -0.35, -0.6], frame=10, relative=True, pins=["foot.L", "foot.R"])
    assert r["held"] == ["foot.L", "foot.R"] and r["pin_moved"] < 0.002
    assert np.linalg.norm(where(e, "foot.L", 10) - before) < 0.002


def test_a_hold_over_part_of_a_live_span_holds(engine):
    e = engine
    e.pose_key("hero", 0, pose={}, root=[0, 0, 0, 0])
    e.pose_key("hero", 24, pose={"upperarm.L": {"flex": 80.0}}, root=[0, -0.4, 0, 0])
    e.anim_inbetween("hero")
    e.pose_pin("hero", "hand.L", 5, 12, "hold")
    e.pose_pin("hero", "foot.L", 5, 15, "hold")
    c, lim = hero(e), rig_limits(hero(e).package)
    tr = M.sample(c, np.arange(0.0, 25.0), lim)
    for j, a, b in (("hand.L", 5, 12), ("foot.L", 5, 15)):
        p = tr.joints[a : b + 1, lim.sk.index(j)]
        assert np.linalg.norm(p - p[0], axis=1).max() < 0.004, j
    step = np.linalg.norm(np.diff(tr.joints[:, lim.sk.index("foot.L")], axis=0), axis=1)
    assert step.max() < 0.12  # it catches up in stride, no jump


def test_holds_move_with_the_keys_they_sit_on(engine):
    e = engine
    e.pose_key("hero", 0, pose={})
    e.pose_key("hero", 24, pose={"upperarm.L": {"flex": 40.0}}, live=True)
    e.pose_pin("hero", "foot.L", 0, 24, "hold")
    ch = e.anim_channels("hero")
    edits = {f"hero/{t}": [[f + 10, v, i] for f, v, i in (k[:3] for k in ks)] for t, ks in hero(e).channels.items()}
    assert ch and edits
    e.anim_edit_keys({**edits, "hero/pose": [[10, 0.0, "smooth"]]})
    assert [(x["start"], x["end"]) for x in hero(e).contacts] == [(10, 34)]
    assert [(x["start"], x["end"]) for x in hero(e).live] == [(10, 34)]


def test_a_hold_on_a_joint_the_body_has_not_is_passed_over(engine):
    e = engine
    e.pose_key("hero", 0, pose={})
    hero(e).contacts = [{"joint": "l_foot", "start": 0.0, "end": 10.0, "state": "hold"}]
    assert e.pose_drag("hero", "hand.R", [0, -0.05, 0], frame=2, relative=True)["held"] == ["foot.L", "foot.R"]


def test_one_undo_step_when_the_history_is_full(engine):
    e = engine
    e.create_object("rigid_box", "crate")
    crate = next(k for k, n in e.scene.graph["nodes"].items() if n["type"] == "rigid_box")
    e.set_keyframe(crate, "position", 0, 0.0, component="x")
    e.pose_key("hero", 0, pose={"upperarm.L": {"flex": 5.0}})
    e.undo_limit = 3
    for f in (30, 40, 50):
        e.pose_key("hero", f, pose={})
    was = copy.deepcopy(hero(e).channels)
    e.anim_edit_keys({f"{crate}/position.x": [[5, 1.0, "smooth"]], "hero/root.x": [[0, 0.1, "smooth"]]})
    assert len(e._undo) == 3
    e.undo()
    assert hero(e).channels == was
    assert [k[0] for k in e.get_animation(crate)["channels"]["position.x"]["keys"]] == [0]


def test_deleting_one_limb_of_a_pose_eases_between_its_other_keys(engine):
    e = engine
    arm = lambda s, v: {f"upperarm.{s}": {"flex": v}}  # noqa: E731
    e.char_rig_key("hero", 0.0, arm("L", 10.0))
    e.char_rig_key("hero", 0.5, {**arm("L", 10.0), **arm("R", 40.0)})
    e.char_rig_key("hero", 1.0, {**arm("L", 10.0), **arm("R", 40.0)})
    right = {t: ks for t, ks in hero(e).channels.items() if t.startswith("upperarm.R.")}
    e.anim_edit_keys({f"hero/{t}": [k for k in ks if abs(k[0] - 12) > 0.1] for t, ks in right.items()})
    assert e.char_rig_pose("hero", 0.5)["pose"]["upperarm.R"]["flex"] == pytest.approx(20.0, abs=1.0)


def test_part_of_a_pose_in_an_older_shot_is_refused(engine):
    e = engine
    e.char_rig_key("hero", 0.0, {"upperarm.L": {"flex": 10.0}})
    e.char_rig_key("hero", 0.5, {"upperarm.L": {"flex": 10.0}, "upperarm.R": {"flex": 40.0}})
    hero(e).blend = "euler"
    right = {t: ks for t, ks in hero(e).channels.items() if t.startswith("upperarm.R.")}
    with pytest.raises(CommandError, match="older shot"):
        e.anim_edit_keys({f"hero/{t}": [[18, k[1], k[2]] for k in ks] for t, ks in right.items()})


def test_a_key_after_a_live_span_dirties_the_span(engine):
    from orrunfx.core.simcache import _list_frame

    e = engine
    for f, y in ((0, 0.0), (20, -0.2), (40, -0.4)):
        e.pose_key("hero", f, pose={}, root=[0, y, 0, 0])
    e.anim_inbetween("hero")
    a = dataclasses.asdict(hero(e))
    was = _played(e, np.arange(0.0, 41.0)).joints
    e.anim_set_key("hero/root.y", 40, -0.2)
    b = dataclasses.asdict(hero(e))
    moved = np.abs(_played(e, np.arange(0.0, 41.0)).joints - was).max((1, 2)) > 1e-9
    assert _list_frame("characters", [a], [b], 24.0) <= np.flatnonzero(moved)[0]


def test_a_layer_alone_moves_the_body_for_the_cloth(engine):
    from orrunfx.solvers.character import moves_until

    e = engine
    e.pose_key("hero", 0, pose={})
    assert moves_until(hero(e)) == 0.0
    e.anim_layer("hero", "rise", channels={"root.z": [[0, 0.0, "linear"], [24, 0.2, "linear"]]})
    assert moves_until(hero(e)) == pytest.approx(1.0)
    e.anim_layer("hero", "rise", mute=True)
    assert moves_until(hero(e)) == 0.0


def test_bad_layers_and_spans_are_refused(engine):
    e = engine
    e.pose_key("hero", 0, pose={})
    for field, bad in (("live", [[0, 24]]), ("layers", [{"name": "x", "channels": 3}]), ("contacts", [{"start": 0, "end": 5}])):
        with pytest.raises(CommandError):
            e.set_param("hero", field, bad)
    with pytest.raises(CommandError):
        e.anim_layer("hero", "lift", channels={"root.z": [[0, [1.0, 2.0, 3.0], "linear"]]})
    e.char_rig_pose("hero", 0.0)


def test_many_live_characters_keep_their_in_betweens(engine, biped):
    e = engine
    for i in range(12):
        e.create_object("character", f"c{i}", package=biped, tier="far")
        e.pose_key(f"c{i}", 0, pose={})
        e.pose_key(f"c{i}", 10, pose={"upperarm.L": {"flex": 5.0 + i}}, live=True)
    cs = [e.scene.find(f"c{i}") for i in range(12)]
    first = [M.version(c) for c in cs]
    assert [M.version(c) for c in cs] == first and len(set(first)) == 12


def test_a_mid_drag_solve_keeps_up_with_the_hand(biped):
    from orrunfx.character.core.rig import fullbody as FB

    lim = rig_limits(biped)
    q = np.zeros(lim.D)
    d = FB.Drag(lim, q, "hand.R")
    took = []
    for i in range(1, 41):
        t = time.perf_counter()
        d.move(d.start + np.array([0.0, -0.35, -0.5]) * i / 40)
        took.append(time.perf_counter() - t)
    check_speed(float(np.median(took)) < 0.033, f"a mid-drag solve took {1000 * np.median(took):.1f} ms (limit 33 ms)")
