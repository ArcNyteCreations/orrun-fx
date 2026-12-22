# SPDX-License-Identifier: GPL-3.0-or-later
"""Filters on layers and masks (blur, sharpen, warp, levels, hue), drips, and showing one layer or a mask alone."""

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine

pytest.importorskip("slangpy")



@pytest.fixture(autouse=True)
def _fresh():
    from orrunfx.paint import node as PN
    from orrunfx.paint.gpu import gpu

    try:
        gpu()
    except Exception as e:  # noqa: BLE001 - no Vulkan device at all
        pytest.skip(str(e))
    PN._DONE.clear()
    PN._SAMPLES.clear()


def _edge(kind="field_box", res=64, detail=0, **p):
    """A field, roughness 0 where x < 0 and 1 elsewhere."""
    e = Engine()
    e.create_node(kind, "it", p or ({"size": [0.1, 0.1, 0.1]} if kind == "field_box" else {}))
    grey = {"value": [0.18] * 3}
    e.paint_add_layer("it", {"name": "low", "channels": {"albedo": grey, "roughness": {"value": 0.0}, "metal": {"value": 0.0}}})
    r = e.paint_add_layer("it", {"name": "high", "channels": {"roughness": {"value": 1.0}},
                                 "masks": [{"kind": "region", "params": {"min": [0, -1, -1], "max": [1, 1, 1]}}]})
    e.set_node_param(r["node"], "resolution", res)
    if detail:
        e.set_node_param(r["node"], "detail", detail)
    return e, r["node"]


def _cook(e, n):
    from orrunfx.core.import_nodes import textured_parts
    from orrunfx.paint.surface import BrickSamples

    f = e.field(n)
    assert f is not None
    s = BrickSamples([(textured_parts(f)[0][0], np.eye(3, 4))])
    b = s.base()
    return s, b


def _tiles(e, n):
    from orrunfx.core.import_nodes import textured_parts

    return {k: np.asarray(v).copy() for k, v in textured_parts(e.field(n))[0][0].levels[0].tiles.items()}


@pytest.mark.parametrize("size", [0.002, 0.004, 0.008, 0.02])
def test_f1_blur_is_the_blur_it_says_and_flat_stays_flat(size):
    from scipy.special import erf

    e, n = _edge(size=[max(0.1, 8 * size)] * 3)
    e.paint_add_filter("it", "blur", {"size": size}, ["albedo", "roughness"])
    s, b = _cook(e, n)
    top = (s.normals[:, 2] > 0.99) & (np.abs(s.positions[:, :2]) < 2.5 * size).all(1)
    want = 0.5 * (1.0 + erf(s.positions[top, 0] / (size * np.sqrt(2.0))))
    err = np.abs(b["roughness"][top] - want)
    assert err.max() < 0.06, err.max()
    assert np.ptp(b["albedo"], axis=0).max() < 2 / 255  # one colour everywhere: no seam at a brick or a corner


def test_f1_blur_goes_round_an_edge_without_a_step():
    e = Engine()
    e.create_node("field_box", "it", {"size": [0.1, 0.1, 0.1]})
    r = e.paint_add_layer("it", {"name": "flat", "channels": {"roughness": {"value": 0.0}}})
    e.paint_add_layer("it", {"name": "top", "channels": {"roughness": {"value": 1.0}},
                             "masks": [{"kind": "region", "params": {"min": [-1, -1, 0.0499], "max": [1, 1, 1]}}]})
    e.paint_add_filter("it", "blur", {"size": 0.01}, ["roughness"])
    e.set_node_param(r["node"], "resolution", 64)
    s, b = _cook(e, r["node"])
    mid = np.abs(s.positions[:, 1]) < 0.01
    up = mid & (s.normals[:, 2] > 0.99) & (s.positions[:, 0] > 0.047)
    side = mid & (s.normals[:, 0] > 0.99) & (s.positions[:, 2] > 0.047)
    a, c = b["roughness"][up].mean(), b["roughness"][side].mean()
    assert 0.4 < c < a < 0.65 and a - c < 0.15, (a, c)


def test_sharpen_undoes_some_blur_and_levels_and_hue_are_exact():
    e, n = _edge()
    e.paint_add_filter("it", "blur", {"size": 0.006}, ["roughness"])
    s, soft = _cook(e, n)
    e.paint_add_filter("it", "sharpen", {"size": 0.006, "amount": 1.5}, ["roughness"])
    _s, sharp = _cook(e, n)
    near = (s.normals[:, 2] > 0.99) & (np.abs(s.positions[:, 0]) < 0.004)
    slope = [np.polyfit(s.positions[near, 0], b["roughness"][near], 1)[0] for b in (soft, sharp)]
    assert slope[1] > 1.25 * slope[0]
    e.paint_remove_layer("it", 3)
    e.paint_add_filter("it", "levels", {"in_low": 0.25, "in_high": 0.75, "out_low": 0.2, "out_high": 0.8}, ["roughness"])
    _s, b = _cook(e, n)
    want = 0.2 + 0.6 * np.clip((soft["roughness"] - 0.25) / 0.5, 0, 1)
    assert np.abs(b["roughness"] - want).max() < 0.05  # both sides have been through the tiles' BC5
    e.paint_add_filter("it", "hue", {"saturation": 0.0, "brightness": 2.0}, ["albedo"])
    _s, b = _cook(e, n)
    assert np.abs(b["albedo"] - 0.36).max() < 0.01


def test_f1_warp_moves_an_edge_by_no_more_than_it_says_and_a_mask_holds_a_filter():
    e, n = _edge()
    e.paint_add_filter("it", "warp", {"amount": 0.01, "scale": 0.02}, ["roughness"])
    s, b = _cook(e, n)
    x, r = s.positions[:, 0], b["roughness"]
    far = np.abs(x) > 0.013
    assert np.abs(r[far] - (x[far] > 0)).max() < 0.02
    moved = (np.abs(r - (x > 0)) > 0.5) & (s.normals[:, 2] > 0.99)
    assert moved.sum() > 20  # it does something
    e.paint_add_mask("it", 2, {"kind": "region", "params": {"min": [-1, 0, -1], "max": [1, 1, 1]}})
    _s, b = _cook(e, n)
    off = s.positions[:, 1] < -0.002
    assert np.abs(b["roughness"][off] - (x[off] > 0)).max() < 0.02


def test_f1_warp_goes_across_bricks_and_edges_without_a_step():
    """Paint that rises slowly along x, warped: neighbours differ by no more than the warp bends it, on every facing."""
    from scipy.spatial import cKDTree

    e = Engine()
    e.create_node("field_box", "it", {"size": [0.1, 0.1, 0.1], "corner_radius": 0.01})
    n = e.paint_add_layer("it", {"name": "low", "channels": {"roughness": {"value": 0.0}}})["node"]
    e.set_node_param(n, "resolution", 64)
    e.paint_add_layer("it", {"name": "ramp", "channels": {"roughness": {"value": 1.0}},
                             "masks": [{"kind": "height", "params": {"axis": [1, 0, 0], "start": -0.05, "end": 0.05}}]})
    s, b = _cook(e, n)
    d, i = cKDTree(s.positions).query(s.positions, k=5)
    near = d < 0.0011
    was = (np.abs(b["roughness"][i] - b["roughness"][:, None]) * near).max()
    e.paint_add_filter("it", "warp", {"amount": 0.01, "scale": 0.04}, ["roughness"])
    s, b = _cook(e, n)
    now = (np.abs(b["roughness"][i] - b["roughness"][:, None]) * near).max()
    assert now < was + 0.05


def test_filter_on_a_mask_blurs_it_and_leaves_later_masks_sharp():
    from scipy.special import erf

    e, n = _edge()
    e.paint_add_filter("it", "blur", {"size": 0.006}, mask_of=1)
    e.paint_add_mask("it", 1, {"kind": "region", "params": {"min": [-1, 0, -1], "max": [1, 1, 1]}})
    s, b = _cook(e, n)
    top = (s.normals[:, 2] > 0.99) & (np.abs(s.positions[:, 0]) < 0.03) & (np.abs(s.positions[:, 1]) < 0.04)
    want = 0.5 * (1.0 + erf(s.positions[:, 0] / (0.006 * np.sqrt(2.0)))) * (s.positions[:, 1] > 0)
    assert np.abs(b["roughness"] - want)[top].max() < 0.06
    with pytest.raises(CommandError):
        e.paint_add_filter("it", "hue", mask_of=1)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_strokes_under_filters_give_what_a_whole_cook_gives(seed):
    from orrunfx.paint import node as PN

    e, n = _edge()
    e.paint_add_layer("it", {"kind": "paint", "name": "one"})
    e.paint_add_filter("it", "blur", {"size": 0.0015 if seed == 1 else 0.004})
    e.paint_add_filter("it", "blur", {"size": 0.004}, mask_of=1)
    e.paint_add_layer("it", {"kind": "paint", "name": "two"})
    e.paint_add_filter("it", "warp", {"amount": 0.002, "scale": 0.02})
    r = np.random.default_rng(seed)
    part = 0
    _tiles(e, n)
    for k in range(14):
        a = r.uniform(-0.04, 0.04, 2)
        seg = [[*a, 0.05], [*(a + r.uniform(-0.01, 0.01, 2)), 0.05]]
        kw = [{"roughness": float(r.random())}, {"brush": "smudge"}, {"color": [1, 0, 0]}][int(r.integers(3))]
        e.paint_stroke("it", seg, 0.004, layer=int(r.choice([2, 4])), **kw)
        was = PN._DONE[0][3]
        got = _tiles(e, n)
        part += PN._DONE[0][3] is not was
        if k % 4 == 3:
            PN._DONE.clear()
            whole = PN.paint_field(e._paint_under(n), PN.parse(_stack(e, n)), 64, 0, _stack(e, n))
            from orrunfx.core.import_nodes import textured_parts

            want = textured_parts(whole)[0][0] if not hasattr(whole, "levels") else whole
            for c, v in want.levels[0].tiles.items():
                assert np.abs(got[c].astype(int) - np.asarray(v).astype(int)).max() <= 1, (k, c)


def _stack(e, n):
    from orrunfx.paint.graph import plain

    return plain(e._paint_stack(n))


def test_drips_run_down_the_sides_only_and_every_filter_is_a_node():
    e = Engine()
    e.create_node("field_box", "it", {"size": [0.1, 0.1, 0.1]})
    r = e.paint_add_layer("it", {"name": "rust", "channels": {"roughness": {"value": 1.0}},
                                 "masks": [{"kind": "generator", "params": {"type": "drips", "amount": 0.8, "length": 0.03}}]})
    e.paint_add_layer("it", {"name": "base", "channels": {"roughness": {"value": 0.0}}}, 0)
    n = r["node"]
    e.set_node_param(n, "resolution", 128)
    s, b = _cook(e, n)
    top, side = np.abs(s.normals[:, 2]) > 0.99, np.abs(s.normals[:, 2]) < 0.01
    v = b["roughness"]
    assert v[top].max() < 0.02 and 0.03 < (v[side] > 0.3).mean() < 0.6
    # longer down than across: how alike neighbours are a few mm away
    from scipy.spatial import cKDTree

    f = side & (s.normals[:, 0] > 0.99) & (np.abs(s.positions[:, 1:]) < 0.04).all(1)
    t = cKDTree(s.positions[f])
    alike = [np.corrcoef(v[f], v[f][t.query(s.positions[f] + np.array(d))[1]])[0, 1] for d in ([0, 0, -0.005], [0, 0.005, 0])]
    assert alike[0] > alike[1] + 0.3, alike
    e.paint_add_filter("it", "blur", {"size": 0.003})
    e.paint_add_filter("it", "sharpen", {"size": 0.003}, mask_of=1)
    types = {x["type"] for x in e.scene.graph["nodes"].values()}
    assert {"paint_filter", "mask_filter", "mask_drips"} <= types
    node = next(k for k, x in e.scene.graph["nodes"].items() if x["type"] == "paint_filter")
    e.set_node_param(node, "size", 0.007)
    assert e.paint_layers("it")["layers"][2]["filter"]["size"] == 0.007


def test_showing_one_layer_or_its_mask():
    e, n = _edge()
    red = e.paint_add_layer("it", {"name": "red", "channels": {"albedo": {"value": [0.5, 0.0, 0.0]}},
                                   "masks": [{"kind": "region", "params": {"min": [-1, 0, -1], "max": [1, 1, 1]}}]})
    e.paint_add_folder("it", "group", [2], masks=[{"kind": "region", "params": {"min": [0, -1, -1], "max": [1, 1, 1]}}])
    s, before = _cook(e, n)
    e.paint_show("it", "mask", "2.0")
    _s, b = _cook(e, n)
    both = (s.positions[:, 0] > 0) & (s.positions[:, 1] > 0)
    assert np.abs(b["albedo"][both] - 0.8).max() < 0.02 and b["albedo"][~both].max() < 0.02
    e.paint_show("it", "layer", 1)
    _s, b = _cook(e, n)
    assert np.abs(b["roughness"][s.positions[:, 0] > 0] - 1).max() < 0.01 and b["albedo"].std() < 0.01
    from orrunfx.paint.export import whole_picture

    f = e.field(n, graph=whole_picture(e.scene.graph))
    e.paint_show("it")
    assert f.key() == e.field(n).key()
    _s, b = _cook(e, n)
    assert np.array_equal(b["albedo"], before["albedo"])
    with pytest.raises(CommandError):
        e.paint_show("it", "mask")
    assert red["node"] == n


def test_wrong_filters_say_what_is_wrong():
    e, _n = _edge()
    for op, st, ch in (("smear", {}, None), ("blur", {"size": 0}, None), ("blur", {"amount": 1}, None), ("blur", {}, ["colour"]),
                       ("warp", {"amount": -1.0}, None), ("blur", {}, [])):
        with pytest.raises(CommandError):
            e.paint_add_filter("it", op, st, ch)
