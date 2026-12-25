# SPDX-License-Identifier: GPL-3.0-or-later
"""What works on a channel after its keys: Blender's F-curve modifiers, Lag and Spring (docs/plans/motion-cleanup.md A1, A2, A8)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter1d

from orrunfx.anim import curve as C
from orrunfx.anim import modifiers as M
from orrunfx.anim import store as AS
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.nodegraph import Graph

RAMP = {"keys": [[0, 0.0, "linear"], [40, 8.0, "linear"]], "extrapolation": "linear"}
WAVY = {"keys": [[0, 0.0, "smooth"], [7, 3.0, "smooth"], [11, -2.0, "smooth"], [30, 5.0, "smooth"]]}


def at(ch, mods, t):
    return float(C.value_at({**ch, "modifiers": mods}, t))


# -- A1: what existed keeps its numbers --------------------------------------------------------------------------------------
def _sums():
    r = random.Random(4)
    kinds = ["constant", "linear", "smooth", "ease", "bezier", "sine", "back", "elastic", "bounce"]
    out = []
    for _ in range(120):
        f, keys = r.uniform(-10, 10), []
        for _ in range(r.randint(1, 7)):
            keys.append([f, r.uniform(-5, 5), r.choice(kinds)])
            f += r.uniform(0.5, 12)
        some = [{"type": "noise", "strength": r.random(), "scale": r.uniform(0.5, 9), "seed": 3}, {"type": "stepped", "step": r.uniform(0.5, 4), "offset": 0.3},
                {"type": "limits", "min": -2, "max": 3.0}, {"type": "cycles"}]
        ch = {"keys": keys, "extrapolation": r.choice(["hold", "linear", "cycle", "cycle_offset", "bounce"]), "modifiers": [r.choice(some) for _ in range(r.randint(0, 3))]}
        out.append(sum(sum(C.sample(C.check_channel(ch), r.uniform(-40, 90))) * (i + 1) for i in range(12)))
    return out


def test_channels_from_before_keep_their_exact_numbers():
    """120 random channels with the old modifiers; the file was written by the code before the new ones came (4cbc09d2)."""
    was = json.loads((Path(__file__).parents[1] / "data" / "anim" / "modifiers-before-41.json").read_text())
    assert _sums() == pytest.approx(was, rel=1e-12, abs=1e-12)


# -- A2: lag and spring ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("m", [{"type": "lag", "frames": 6}, {"type": "spring", "frames": 9, "damping": 0.15}, {"type": "spring", "frames": 14, "damping": 1.0}])
def test_a_spring_on_a_ramp_is_the_damped_oscillator(m):
    w, z = M.pace(m)
    # x'' = w^2 (g - x) - 2 z w x', g = 0.2 t, at rest at 0
    ref = solve_ivp(lambda t, y: [y[1], w * w * (0.2 * t - y[0]) - 2 * z * w * y[1]], (0, 40), [0.0, 0.0], rtol=1e-12, atol=1e-13, dense_output=True)
    for t in (0.1, 3.0, 7.37, 20.0, 39.99):
        assert at(RAMP, [m], t) == pytest.approx(ref.sol(t)[0], abs=1e-8)


def test_a_spring_after_a_jump_swings_once_in_its_frames_and_settles():
    ch = {"keys": [[0, 0.0, "constant"], [10, 1.0, "constant"]]}
    m = {"type": "spring", "frames": 12, "damping": 0.2}
    w, z = M.pace(m)
    wd = w * math.sqrt(1 - z * z)
    t = np.linspace(11, 60, 99)
    want = [1 - math.exp(-z * w * (x - 9.875)) * (math.cos(wd * (x - 9.875)) + z * w / wd * math.sin(wd * (x - 9.875))) for x in t]
    got = np.array([at(ch, [m], x) for x in t])
    assert np.abs(got - want).max() < 0.01
    assert got.max() > 1.3 and at(ch, [m], 130) == pytest.approx(1.0, abs=1e-6)


def test_a_frame_is_the_same_played_to_or_jumped_to():
    m = [{"type": "spring", "frames": 20, "damping": 0.05}, {"type": "lag", "frames": 5}]
    M._runs.clear()
    direct = at(WAVY, m, 27.3)
    M._runs.clear()
    for f in np.arange(0, 27.3, 0.37):
        at(WAVY, m, float(f))
    assert at(WAVY, m, 27.3) == direct


def test_lag_has_caught_up_nine_tenths_after_its_frames():
    ch = {"keys": [[0, 0.0, "constant"], [10, 1.0, "constant"]]}
    assert 0.88 < at(ch, [{"type": "lag", "frames": 8}], 18) < 0.94
    assert at(ch, [{"type": "lag", "frames": 0}], 10) == 1.0


# -- the others, against a second method -------------------------------------------------------------------------------------
def test_smooth_is_the_gaussian_filter():
    x = np.array([float(C.value_at(WAVY, f)) for f in range(-20, 60)])
    want = gaussian_filter1d(x, 2.0, truncate=3.0)[20:40]
    got = [at(WAVY, [{"type": "smooth", "sigma": 2.0, "width": 6}], f) for f in range(20)]
    assert np.allclose(got, want, atol=1e-12)


@pytest.mark.parametrize("m, want", [
    ({"type": "generator", "coefficients": [1.0, 2.0, 0.5]}, lambda v, t: 1 + 2 * t + 0.5 * t * t),
    ({"type": "generator", "mode": "factorized", "coefficients": [1.0, 2.0, 3.0, -1.0], "additive": True}, lambda v, t: v + (t + 2) * (3 * t - 1)),
    ({"type": "function", "amplitude": 2.0, "multiplier": 0.3, "offset": 1.0, "value_offset": 4.0}, lambda v, t: 2 * math.sin(0.3 * t + 1) + 4),
    ({"type": "function", "function": "sinc", "additive": True}, lambda v, t: v + np.sinc(t)),
    ({"type": "envelope", "min": 0.0, "max": 2.0, "points": [[0, 0.0, 1.0], [10, 0.0, 3.0]]}, lambda v, t: v / 2 * (1 + 0.2 * t)),
    ({"type": "limits", "min": -1.0, "max": 1.0}, lambda v, t: min(max(v, -1.0), 1.0)),
    ({"type": "limits", "max_frame": 5}, lambda v, t: float(C.value_at(WAVY, min(t, 5)))),
    ({"type": "stepped", "step": 4, "offset": 1}, lambda v, t: float(C.value_at(WAVY, 1 + math.floor((t - 1) / 4) * 4))),
    ({"type": "stepped", "step": 4, "start": 5, "end": 8}, lambda v, t: float(C.value_at(WAVY, math.floor(t / 4) * 4)) if 5 <= t <= 8 else v),
])  # fmt: skip
def test_modifiers_say_what_blender_says(m, want):
    for t in (0.0, 1.3, 4.9, 5.5, 7.5, 9.0):
        v = float(C.value_at(WAVY, t))
        assert at(WAVY, [m], t) == pytest.approx(want(v, t), abs=1e-9)
        assert at(WAVY, [{**m, "mute": True}], t) == v
        assert at(WAVY, [{**m, "influence": 0.25}], t) == pytest.approx(v + 0.25 * (want(v, t) - v), abs=1e-9)


def test_a_modifier_comes_in_and_goes_out():
    m = {"type": "function", "multiplier": 0.0, "value_offset": 10.0, "start": 10, "end": 20, "blend_in": 4, "blend_out": 2}
    flat = {"keys": [[0, 0.0, "linear"]]}
    assert [at(flat, [m], t) for t in (9, 10, 12, 14, 18, 19, 20, 21)] == [0, 0, 5, 10, 10, 5, 0, 0]


@pytest.mark.parametrize("m", [{"type": "smooth", "sigma": 1.7, "width": 5}, {"type": "spring", "frames": 9}, {"type": "noise", "depth": 3, "scale": 4.0},
                               {"type": "generator", "mode": "factorized", "coefficients": [0.1, 2.0, 0.3]}, {"type": "function", "function": "sinc"},
                               {"type": "smooth", "start": 2, "end": 28, "blend_in": 6, "blend_out": 9}])  # fmt: skip
def test_speed_is_the_slope(m):
    ch = {**WAVY, "modifiers": [m]}
    for t in (3.1, 8.6, 17.33, 24.4):
        v, d = C.sample(ch, t)
        assert d == pytest.approx((C.sample(ch, t + 1e-4)[0] - C.sample(ch, t - 1e-4)[0]) / 2e-4, abs=2e-2)


@pytest.mark.parametrize("m", [{"type": "wobble"}, {"type": "lag", "frames": -1}, {"type": "lag", "frames": math.nan}, {"type": "smooth", "speed": 1},
                               {"type": "envelope", "min": 1.0, "max": 1.0}, {"type": "limits", "start": 9, "end": 3}, "lag", {"type": "generator", "coefficients": []}])  # fmt: skip
def test_nonsense_is_refused(m):
    with pytest.raises((M.ModifierError, C.CurveError)):
        C.check_channel({**WAVY, "modifiers": [m]})


def test_what_a_change_touches():
    moved = {"keys": [[0, 0.0, "smooth"], [7, 3.0, "smooth"], [11, -1.0, "smooth"], [30, 5.0, "smooth"]]}
    span = lambda mods: AS.dirty_range({"channels": {"a": {**WAVY, "modifiers": mods}}}, {"channels": {"a": {**moved, "modifiers": mods}}})  # noqa: E731
    bare = span([])
    wide = span([{"type": "smooth", "width": 5}])
    assert wide[0] == bare[0] - 5 and wide[1] == bare[1] + 5
    assert span([{"type": "lag"}])[1] == math.inf


def test_frames_stay_right_when_the_scene_changes_speed():
    m = [{"type": "spring"}, {"type": "smooth"}, {"type": "function", "multiplier": 0.4}, {"type": "limits", "max_frame": 12}, {"type": "stepped"}]
    ch = {**WAVY, "modifiers": m[:1] + m[2:4]}
    twice = {"keys": [[2 * k[0], *k[1:]] for k in WAVY["keys"]], "modifiers": [M.scaled(x, 2.0) for x in ch["modifiers"]]}
    for t in (3.0, 9.5, 21.0):  # (the finer quarter frames make the bigger one a little more exact)
        assert float(C.value_at(twice, 2 * t)) == pytest.approx(float(C.value_at(ch, t)), abs=2e-2)


# -- on nodes ----------------------------------------------------------------------------------------------------------------
@pytest.fixture
def eng():
    e = Engine()
    e.create_node("transform", name="t")
    for f, v in ((0, 0.0), (10, 2.0)):
        e.set_keyframe("t", "translate", f, v, "constant", component="x")
    return e


def x_at(e, f):
    return Graph(e.scene.graph).channel_value("t", "translate.x", f)


def test_a_node_channel_springs_is_saved_and_undone(eng, tmp_path):
    spring = {"type": "spring", "frames": 12, "damping": 0.2}
    got = eng.anim_set_channel("t/translate.x", modifiers=[spring])
    assert got["modifiers"] == [spring]
    assert max(x_at(eng, f) for f in range(10, 40)) > 2.5 and x_at(eng, 9) == 0.0
    assert eng.get_animation("t")["channels"]["translate.x"]["modifiers"] == [spring]
    eng.save_scene(str(tmp_path / "a.orrun"))
    other = Engine()
    other.load_scene(str(tmp_path / "a.orrun"))
    assert [x_at(other, f) for f in range(40)] == [x_at(eng, f) for f in range(40)]
    eng.undo()
    assert x_at(eng, 15) == 2.0
    eng.redo()
    assert x_at(eng, 15) != 2.0
    eng.set_keyframe("t", "translate", 20, 0.0, "constant", component="x")  # another key leaves them
    assert eng.get_animation("t")["channels"]["translate.x"]["modifiers"] == [spring]
    eng.clear_animation("t", "translate", "x")
    assert "curves" not in eng.scene.graph["nodes"]["t"]


def test_a_modifier_comes_after_an_expression(eng):
    eng.set_expression("t", "translate", "F * 2", "y")
    eng.anim_set_channel("t/translate.y", modifiers=[{"type": "limits", "max": 9.0}])
    assert [Graph(eng.scene.graph).channel_value("t", "translate.y", f) for f in (2, 20)] == [4.0, 9.0]
    with pytest.raises(CommandError, match="expression"):
        eng.anim_set_channel("t/translate.y", extrapolation="linear")


def test_a_node_channel_goes_round(eng):
    eng.set_keyframe("t", "translate", 5, 1.0, "linear", component="x")
    eng.anim_set_channel("t/translate.x", extrapolation="cycle")
    assert x_at(eng, 27.5) == pytest.approx(x_at(eng, 7.5))


def test_a_copy_and_a_box_keep_them(eng):
    eng.anim_set_channel("t/translate.x", modifiers=[{"type": "lag", "frames": 4}])
    was = x_at(eng, 12)
    copy = eng.paste_nodes(eng.copy_nodes(["t"]))
    new = next(k for k, n in eng.scene.graph["nodes"].items() if k != "t" and n["type"] == "transform")
    assert copy and Graph(eng.scene.graph).channel_value(new, "translate.x", 12) == was


def test_a_solver_that_reads_keys_gets_the_swing():
    keys = [[0, 0.0, "constant"], [10, 1.0, "constant"]]
    out = Graph._played_out("f", "strength", keys, {"modifiers": [{"type": "spring", "frames": 12}]})
    ch = {"keys": keys, "modifiers": [{"type": "spring", "frames": 12}]}
    assert out[-1][0] > 30 and all(v == pytest.approx(float(C.value_at(ch, f))) for f, v, _ in out)

# -- A8: files from before ---------------------------------------------------------------------------------------------------
def test_a_scene_from_before_plays_as_it_did():
    data = Path(__file__).parents[1] / "data"
    want = json.loads((data / "anim" / "format40-values.json").read_text())
    e = Engine()
    e.load_scene(str(data / "scenes" / "format40-before-modifiers-everywhere.orrun"))
    g, wind = Graph(e.scene.graph), e.scene.anim["channels"]["wind/strength"]
    for i, f in enumerate(want["frames"]):
        assert g.channel_value(want["node"], "translate.x", f) == pytest.approx(want["x"][i], abs=1e-12)
        assert g.channel_value(want["node"], "translate.z", f) == pytest.approx(want["z"][i], abs=1e-12)
        assert float(C.value_at(wind, f)) == pytest.approx(want["wind"][i], abs=1e-12)
        assert np.array(e.object_attachment(want["lantern_id"], f)["matrix"])[:3, 3] == pytest.approx(want["lantern"][i], abs=1e-9)
