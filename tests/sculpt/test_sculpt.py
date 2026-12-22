# SPDX-License-Identifier: GPL-3.0-or-later
"""Sculpting fields by hand (M3, docs/SCULPT_MODE.md): the mask grid, every brush on brick generations, symmetry and
masks, Sculpt Layer strokes that re-apply upstream, and the character exit tests of the plan:

* a Muscle layer sculpted on the biceps follows the muscle when the elbow bends and the biceps flexes;
* an elbow corrective sculpted at 120 degrees blends in by the joint's angle, with no pop from 0 to 160 degrees;
* bone, muscle and fat layers and the corrective survive a bone-length drag.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.sculpt import layer as LY
from orrunfx.sculpt.body import BodyLayer, BodyState, Frames, SculptedBody, key_weights, tissue_gate
from orrunfx.sculpt.brushes import BRUSHES, Stroke, StrokeError, falloff, mirrors
from orrunfx.sculpt.canvas import SPAN, Canvas, Lazy
from orrunfx.sculpt.gens import LayerGens, replay

R = 0.1
CELL = 0.004


def _ball(p):
    return np.linalg.norm(p, axis=1) - R


def _arc(n=13, half=0.03):
    return [[x, 0.0, float(np.sqrt(R * R - x * x)), 1.0] for x in np.linspace(-half, half, n)]


def _stroke(brush, **kw):
    d = {"brush": brush, "radius": 0.03, "strength": 0.8, "dabs": _arc()}
    d.update(kw)
    return Stroke.from_dict(d)


def _new_layer() -> LayerGens:
    return LayerGens.start(CELL, (0.0, 0.0, R))


def _grid(lg: LayerGens, key=None):
    return lg.grids()[key] if key in lg.works else LayerGens.start(CELL, (0, 0, R)).grids().get(key, _Zero())


class _Zero:
    def sample(self, p):
        return np.zeros(len(np.asarray(p).reshape(-1, 3)))

    def digest(self):
        return "zero"


def _sculpt(brush, lg=None, **kw):
    lg = lg or _new_layer()
    replay(lg, None, _stroke(brush, **kw), _ball)
    return _grid(lg)


TOP = np.array([[0.0, 0.0, R]])


# -- the grid -------------------------------------------------------------------------------------------------------
def test_gather_scatter_and_band_agree():
    g = Canvas(0.01)
    rng = np.random.default_rng(1)
    vals = rng.normal(size=(17, 9, 12)).astype(np.float32)
    g0 = np.array([-5, 3, -11])
    g.scatter(g0, vals)
    assert np.array_equal(g.gather(g0, g0 + np.array(vals.shape) - 1), vals)
    assert np.array_equal(g.gather(g0 + 1, g0 + 3), vals[1:4, 1:4, 1:4])
    # the band (8^3 tiles sharing borders) reads the same value at every vertex
    idx = rng.integers(0, np.array(vals.shape), size=(200, 3))
    pts = (g0 + idx) * 0.01
    assert np.allclose(g.sample(pts), vals[tuple(idx.T)], atol=1e-6)
    assert Canvas.from_bytes(g.to_bytes()).digest() == g.digest()
    assert all(b.shape == (SPAN,) * 3 for b in g.blocks.values())


def test_lazy_grid_samples_the_field_once_per_block():
    calls = []

    def f(p):
        calls.append(len(p))
        return _ball(p)

    lz = Lazy(CELL, f)
    a = lz.gather([0, 0, 20], [10, 10, 30])
    n = len(calls)
    b = lz.gather([0, 0, 20], [10, 10, 30])
    assert len(calls) == n and np.array_equal(a, b)
    assert np.allclose(a[0, 0, 5], _ball(np.array([[0, 0, 25 * CELL]]))[0], atol=1e-6)


# -- brushes --------------------------------------------------------------------------------------------------------
GROWS = ("draw", "inflate", "clay", "clay_strips", "layer", "boolean")


@pytest.mark.parametrize("brush", GROWS)
def test_building_brushes_grow_and_invert_carves(brush):
    up = _sculpt(brush).sample(TOP)[0]
    down = _sculpt(brush, invert=True).sample(TOP)[0]
    assert up < -1e-4, f"{brush} should build up at the stroke"
    assert down > 1e-4, f"{brush} with invert should carve"


def test_every_brush_replays_and_is_deterministic():
    for b in [b for b in BRUSHES if b != "project"]:  # that one needs a target: test_field_health.py
        a, c = _sculpt(b), _sculpt(b)
        assert a.digest() == c.digest(), b
        if b != "mask":
            assert a.work.hash() == c.work.hash(), b


def test_smooth_flattens_a_bump_and_flatten_pulls_to_the_plane():
    lg = _new_layer()
    replay(lg, None, _stroke("draw", strength=1.0), _ball)
    bump = _grid(lg).sample(TOP)[0]
    replay(lg, None, _stroke("smooth", strength=1.0, radius=0.04), _ball)
    assert _grid(lg).sample(TOP)[0] > bump + 1e-4, "smooth takes the bump down"
    f = _sculpt("flatten", strength=1.0)
    assert f.sample(np.array([[0.0, 0.0, R + 0.0]]))[0] > 0.0, "flatten shaves the dome towards the plane"


def test_grab_moves_the_surface_with_the_cursor():
    st = {"brush": "grab", "radius": 0.03, "strength": 1.0, "dabs": [[0, 0, R, 1], [0, 0, R + 0.01, 1]]}
    lg = _new_layer()
    replay(lg, None, Stroke.from_dict(st), _ball)
    d = _ball(np.array([[0, 0, R + 0.008]]))[0] + _grid(lg).sample(np.array([[0, 0, R + 0.008]]))[0]
    assert d < 0, "the top was pulled out about 1 cm"


def test_symmetry_mirrors_and_radial_copies():
    g = _sculpt("draw", dabs=[[0.05, 0.0, float(np.sqrt(R * R - 0.0025)), 1.0]], symmetry="x")
    a = g.sample(np.array([[0.05, 0.0, np.sqrt(R * R - 0.0025)]]))[0]
    b = g.sample(np.array([[-0.05, 0.0, np.sqrt(R * R - 0.0025)]]))[0]
    assert a < -1e-4 and abs(a - b) < 0.1 * abs(a)
    assert len(mirrors(Stroke.from_dict({"brush": "draw", "radius": 1, "symmetry": "xy"}))) == 4
    assert len(mirrors(Stroke.from_dict({"brush": "draw", "radius": 1, "radial": 6}))) == 6


def test_mask_protects_what_it_covers():
    lg = _new_layer()
    replay(lg, None, _stroke("mask", strength=1.0, radius=0.05), _ball)
    assert lg.mask.blocks and None not in lg.works, "the mask brush paints the mask, not the shape"
    replay(lg, None, _stroke("draw"), _ball)
    assert abs(_grid(lg).sample(TOP)[0]) < 1e-5, "a masked area does not move"


def test_falloffs_and_bad_strokes():
    t = np.linspace(0, 1, 11)
    for k in ("smooth", "sphere", "root", "sharp", "linear"):
        w = falloff(t, k)
        assert w[0] == pytest.approx(1.0) and w[-1] == 0.0 and (np.diff(w) <= 1e-12).all()
    assert falloff(np.array([0.5]), "curve", [[0, 1], [1, 0]])[0] == pytest.approx(0.5)
    with pytest.raises(StrokeError):
        Stroke.from_dict({"brush": "chisel", "radius": 0.1})
    with pytest.raises(StrokeError):
        Stroke.from_dict({"brush": "draw", "radius": -1})
    with pytest.raises(StrokeError):
        Stroke.from_dict({"brush": "draw", "radius": 0.1, "dabs": [[0, 0]]})


def test_replay_cache_equals_a_full_replay():
    s1 = _stroke("draw").to_dict()
    s2 = _stroke("pinch").to_dict()
    a = LY.cook(LY.parse([s1]), "ball-cache", _ball, CELL)
    b = LY.cook(LY.parse([s1, s2]), "ball-cache", _ball, CELL)  # starts from the remembered first stroke
    c = LY.cook(LY.parse([s1, s2]), "ball-fresh", _ball, CELL)
    assert b.works[None].hash() == c.works[None].hash()
    assert a.works[None].hash() != b.works[None].hash()
    # the second state shares every page the pinch did not change with the first
    from orrunfx_core import sculpt_changed

    changed = len(sculpt_changed(b.works[None], a.works[None]))
    assert 0 < changed < b.works[None].count(0)


# -- the Sculpt Layer node and commands ----------------------------------------------------------------------------
def _engine_ball():
    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": R})
    e.set_node_flag("ball", "display")
    return e


def test_strokes_live_in_the_node_undo_and_reapply_upstream():
    e = _engine_ball()
    r = e.sculpt_stroke("ball", _stroke("draw").to_dict())
    lay = r["layer"]
    assert e.scene.graph["nodes"][lay]["type"] == "sculpt_layer"
    assert e.scene.graph.get("display") == lay
    up = e.field(lay).distance(TOP)[0]
    assert up < -0.003
    e.sculpt_stroke(lay, _stroke("draw", invert=True).to_dict())
    assert e.field(lay).distance(TOP)[0] > up
    e.undo()
    assert e.field(lay).distance(TOP)[0] == pytest.approx(up, abs=1e-6)
    e.set_node_param("ball", "radius", 0.12)  # the strokes re-apply on the bigger ball, still on its top
    assert e.field(lay).distance(np.array([[0, 0, 0.12]]))[0] < -0.003
    e.sculpt_layer_set(lay, opacity=0.5)
    half = e.field(lay).distance(np.array([[0, 0, 0.12]]))[0]
    assert -0.003 < half < 0
    rows = e.sculpt_layers(lay)
    assert rows["base"] == "ball" and rows["layers"][0]["strokes"] == 1
    with pytest.raises(CommandError):
        e.sculpt_stroke(lay, {"brush": "draw", "radius": 0.01, "dabs": []})


def test_layer_into_a_brick_store_as_an_offset_layer():
    from orrunfx.unified.bricks import BrickStore

    g = _sculpt("draw", strength=1.0)
    st = BrickStore.from_distance(_ball, (np.full(3, -0.12), np.full(3, 0.12)), CELL, levels=2)
    ly = LY.to_brick_layer(st, g, "bump", tissue="muscle", driver="elbow", key=120.0)
    assert ly.op == "offset" and ly.tags == {"tissue": "muscle", "driver": "elbow", "key": 120.0}
    p = np.array([[0.0, 0.0, R - 0.002], [0.0, 0.0, R + 0.002]])
    want = _ball(p) + g.sample(p)
    assert np.allclose(st.distance(p), want, atol=CELL * 0.6)


# -- the character exit tests ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def arm():
    from orrunfx.core.sculpt_nodes import template

    return template("arm")


def _biceps_surface(st: BodyState):
    k, _ = st.muscle_rows(posed=False)["biceps_brachii.L"]
    mid = k[len(k) // 2]
    names, a, b, _ = st.bone_rows(posed=False)
    i = names.index("upperarm01.L")
    t = np.clip((mid - a[i]) @ (b[i] - a[i]) / ((b[i] - a[i]) @ (b[i] - a[i])), 0, 1)
    out = mid - (a[i] + t * (b[i] - a[i]))
    out /= np.linalg.norm(out)
    s = np.linspace(0, 0.1, 801)
    d = SculptedBody(st).sdf(mid + out * s[:, None])
    along = (k[-1] - k[0]) / np.linalg.norm(k[-1] - k[0])
    return mid + out * s[np.argmax(d > 0)], along


def _layer(st, tissue, strokes, driver=""):
    body = SculptedBody(st)
    frames = Frames.capture(st, tissue)
    gate = tissue_gate(st, tissue, posed=True)
    state = LY.cook(LY.parse(strokes), f"arm|{tissue}|{json.dumps(strokes)[:64]}", body.sdf,
                    0.003 if tissue != "detail" else 0.001, gate)  # fmt: skip
    return BodyLayer(tissue, tissue, state.grids(), frames, 1.0, driver)


def _bulge(plain: SculptedBody, sculpted: SculptedBody, n=56):
    lo, hi = plain.bounds()
    g = np.stack(np.meshgrid(*[np.linspace(lo[a], hi[a], n) for a in range(3)], indexing="ij"), -1).reshape(-1, 3)
    d0 = plain.sdf(g)
    near = np.abs(d0) < 0.012
    g, d0 = g[near], d0[near]
    diff = d0 - sculpted.sdf(g)
    w = np.clip(diff - 0.3 * diff.max(), 0.0, None)
    return (g * w[:, None]).sum(0) / max(w.sum(), 1e-12), float(diff.max())


def _biceps_layer(arm):
    st0 = BodyState(arm)
    surf, along = _biceps_surface(st0)
    dabs = [list(surf + along * x) + [1.0] for x in np.linspace(-0.02, 0.02, 9)]
    s = {"brush": "clay", "radius": 0.025, "strength": 1.0, "dabs": dabs}
    return st0, _layer(st0, "muscle", [s, s])


def test_exit_muscle_bulge_follows_the_flexed_biceps(arm):
    st0, ly = _biceps_layer(arm)
    k0, _ = st0.muscle_rows(posed=True)["biceps_brachii.L"]
    c0, m0 = _bulge(SculptedBody(st0), SculptedBody(st0, [ly]))
    gap0 = np.linalg.norm(c0 - k0[len(k0) // 2])
    assert m0 > 0.008, "the layer builds the biceps up"
    for pose, act in (({"lowerarm01.L": [0, 100, 0]}, {"biceps_brachii.L": 1.0}),
                      ({"upperarm01.L": [0, -60, 0], "lowerarm01.L": [0, 120, 0]}, {"biceps_brachii.L": 1.0})):
        st = BodyState(arm, {}, pose, act)
        k, _ = st.muscle_rows(posed=True)["biceps_brachii.L"]
        c, m = _bulge(SculptedBody(st), SculptedBody(st, [ly]))
        assert abs(m - m0) < 0.25 * m0, "the bulge keeps its size"
        gap = np.linalg.norm(c - k[len(k) // 2])
        assert abs(gap - gap0) < 0.006, f"the bulge rides the biceps belly ({gap:.4f} m vs {gap0:.4f} m at rest)"
        assert np.linalg.norm(c - c0) > 0.01 or "upperarm01.L" not in pose, "and moved with it"


def _elbow_probe(st0):
    j = st0.ch.skeleton.index("lowerarm01.L")
    elbow = st0.rest_world[j][:3, 3]
    names, a, b, _ = st0.bone_rows(posed=False)
    i = names.index("upperarm01.L")
    back = np.cross(b[i] - a[i], [0.0, 1.0, 0.0])
    back /= np.linalg.norm(back)
    s = np.linspace(0, 0.1, 801)
    d = SculptedBody(st0).sdf(elbow + back * s[:, None])
    return elbow + back * s[np.argmax(d > 0)]


def test_exit_elbow_corrective_blends_in_by_angle_with_no_pop(arm):
    st120 = BodyState(arm, {}, {"lowerarm01.L": [0, 120, 0]})
    st0 = BodyState(arm)
    p_rest = _elbow_probe(st0)
    frames = Frames.capture(st0, "skin")
    p_posed = frames.map(st120, p_rest[None], to_rest=False)[0]
    stroke = {"brush": "inflate", "radius": 0.03, "strength": 1.0, "dabs": [list(p_rest) + [1.0]] * 6, "key": 120.0}
    ly = _layer(st0, "skin", [stroke], driver="lowerarm01.L")
    assert list(ly.grids) == [120.0]
    probes = frames.map(st0, p_rest[None] + np.random.default_rng(3).normal(scale=0.01, size=(40, 3)), to_rest=False)
    vals = []
    for ang in np.arange(0.0, 161.0, 1.0):
        st = BodyState(arm, {}, {"lowerarm01.L": [0, float(ang), 0]})
        q = frames.map(st, probes, to_rest=False)
        vals.append(ly.sample(st, q))
    vals = np.array(vals)
    full = np.abs(vals[120]).max()
    assert full > 0.001 and np.abs(vals[0]).max() < 1e-9, "nothing at rest, the full fix at 120 degrees"
    assert np.abs(np.diff(vals, axis=0)).max() < 0.05 * full, "no pop between neighbouring degrees"
    for ang in (120.0, 140.0, 160.0):  # held past the key
        assert ly.weight_of(BodyState(arm, {}, {"lowerarm01.L": [0, ang, 0]}))[120.0] == pytest.approx(1.0)
    assert p_posed is not None
    assert key_weights([60.0, 120.0], 90.0) == pytest.approx([0.5, 0.5])


def test_exit_layers_survive_a_bone_length_drag(arm):
    st0, mus = _biceps_layer(arm)
    names, a, b, _ = st0.bone_rows(posed=False)
    i = names.index("upperarm01.L")
    mid_bone = 0.5 * (a[i] + b[i])
    side = np.cross(b[i] - a[i], [0.0, 1.0, 0.0])
    side /= -np.linalg.norm(side)
    s = np.linspace(0, 0.1, 801)
    surf = mid_bone + side * s[np.argmax(SculptedBody(st0).sdf(mid_bone + side * s[:, None]) > 0)]
    bone = _layer(st0, "bone", [{"brush": "draw", "radius": 0.02, "strength": 1.0, "dabs": [list(surf) + [1]] * 4}])
    fat = _layer(st0, "fat", [{"brush": "inflate", "radius": 0.02, "strength": 1.0, "dabs": [list(surf) + [1]] * 3}])
    st = BodyState(arm, {"upperarm01.L": 1.3})
    names2, a2, b2, _ = st.bone_rows(posed=True)
    j = names2.index("upperarm01.L")
    assert np.linalg.norm(b2[j] - a2[j]) == pytest.approx(1.3 * np.linalg.norm(b[i] - a[i]), rel=1e-6)
    # the bone and fat bump stays halfway down the longer humerus
    for ly in (bone, fat):
        c0, m0 = _bulge(SculptedBody(st0), SculptedBody(st0, [ly]))
        c, m = _bulge(SculptedBody(st), SculptedBody(st, [ly]))
        t0 = (c0 - a[i]) @ (b[i] - a[i]) / ((b[i] - a[i]) @ (b[i] - a[i]))
        t = (c - a2[j]) @ (b2[j] - a2[j]) / ((b2[j] - a2[j]) @ (b2[j] - a2[j]))
        assert abs(t - t0) < 0.06 and abs(m - m0) < 0.3 * m0, ly.tissue
    # the biceps bulge rides the stretched biceps
    k, _ = st.muscle_rows(posed=True)["biceps_brachii.L"]
    k0, _ = st0.muscle_rows(posed=True)["biceps_brachii.L"]
    c0, _ = _bulge(SculptedBody(st0), SculptedBody(st0, [mus]))
    c, m = _bulge(SculptedBody(st), SculptedBody(st, [mus]))
    assert m > 0.006
    assert abs(np.linalg.norm(c - k[len(k) // 2]) - np.linalg.norm(c0 - k0[len(k0) // 2])) < 0.008


def test_body_nodes_and_stroke_command(arm):
    e = Engine()
    e.create_node("character_body", "arm", {"template": "arm"})
    e.set_node_flag("arm", "display")
    info = e.sculpt_body("arm")
    assert info["body"] and "lowerarm01.L" in info["joints"] and "biceps_brachii.L" in info["muscles"]
    surf, _ = _biceps_surface(BodyState(arm))
    r = e.sculpt_stroke("arm", {"brush": "clay", "radius": 0.025, "strength": 1.0, "dabs": [list(surf) + [1.0]]},
                        tissue="muscle")
    lay = r["layer"]
    p = e.scene.graph["nodes"][lay]["params"]
    assert p["tissue"] == "muscle" and json.loads(p["frames"])["muscles"], "the rest frames are kept with the layer"
    assert e.field(lay).distance(np.array([surf]))[0] < -0.001
    # sculpted at a pose: the stroke is stored at rest, keyed when the layer has a driver
    e.sculpt_layer_set(lay, driver="lowerarm01.L")
    e.set_node_param("arm", "pose", json.dumps({"lowerarm01.L": [0, 90, 0]}))
    r2 = e.sculpt_stroke(lay, {"brush": "draw", "radius": 0.02, "dabs": [list(surf) + [1.0]]})
    assert r2["key"] == pytest.approx(90.0, abs=0.5)
    assert e.sculpt_layers(lay)["layers"][0]["keys"] == [r2["key"]]
