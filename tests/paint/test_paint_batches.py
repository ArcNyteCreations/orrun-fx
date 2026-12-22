# SPDX-License-Identifier: GPL-3.0-or-later
"""Whole cooks in batches of tiles (docs/plans/painter-whole-cook.md): the same bytes as all of the object at once."""

import copy

import numpy as np
import pytest

from orrunfx.core.commands import Engine

pytest.importorskip("slangpy")


@pytest.fixture(scope="module", autouse=True)
def vk():
    from orrunfx.paint.gpu import gpu

    try:
        return gpu()
    except Exception as e:  # noqa: BLE001 - no Vulkan device at all
        pytest.skip(str(e))


def _dab(x, y, r=0.012, **kw):
    return {"dabs": [[x, y, 0.05, r, 0.6, 1.0]], "channels": {"albedo": [0.9, 0.1, 0.1], "roughness": 0.2}, **kw}


HUE = {"kind": "filter", "filter": {"op": "hue", "hue": 120.0}}


def _stacks(tmp_path) -> dict:
    from orrunfx.paint.smart import material_layers
    from orrunfx.terrain.images import write_png

    img = str(write_png(tmp_path / "a.png", np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8)))
    chipped = material_layers("chipped_paint")
    strokes = [_dab(0.01 * k - 0.05, 0.02 * (k % 3), tip=["round", "square", "spatter"][k % 3]) for k in range(9)]
    painted = {"kind": "paint", "name": "p", "strokes": [*strokes, {**_dab(0, 0), "erase": True}, _dab(0.05, 0.03, mirror="x")]}
    flood = {"kind": "flood", "params": {"point": [0.05, 0.0, 0.05], "by": "flat", "angle": 20.0}}
    return {
        "wear": chipped,
        "strokes": [*chipped, painted],
        "folder": [{"kind": "folder", "opacity": 0.8, "masks": [{"kind": "noise"}], "layers": [painted, *chipped]}],
        "region": [painted, {"channels": {"albedo": {"value": [0.1, 0.2, 0.9]}}, "masks": [flood]}],
        "far apart": [painted, {"channels": {"emission": {"value": [2.0, 0.5, 0.0]}, "anisotropy": {"value": 0.6}},
                                "masks": [{"kind": "region", "params": {"min": [0.08, -1, -1], "max": [1, 1, 1]}}]}],
        "image": [{"channels": {"albedo": {"triplanar": {"image": img, "scale": 0.05}}}}, painted],
        "cavities": [painted, *material_layers("dirt_cavities")],
        "hue": [painted, HUE],
    }


NAMES = ("wear", "strokes", "folder", "region", "far apart", "image", "cavities", "hue")


def _same(a, b) -> None:
    assert a.tile_channels == b.tile_channels
    for n, (la, lb) in enumerate(zip(a.levels, b.levels, strict=True)):
        assert np.array_equal(la.facing, lb.facing) and set(la.tiles) == set(lb.tiles)
        for name in la.tiles:
            assert np.array_equal(la.tiles[name], lb.tiles[name]), (name, n)


def _batches(monkeypatch, texels: int) -> list:
    """Batches of ``texels`` texels; the list grows by one a batch."""
    from orrunfx.paint import node as PN
    from orrunfx.paint.surface import Batches

    ran, add = [], Batches.add
    monkeypatch.setattr(PN, "BATCH", texels)
    monkeypatch.setattr(Batches, "add", lambda self, *a: (ran.append(a[:3]), add(self, *a))[1])
    PN._DONE.clear()
    return ran


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("detail", [0, 16])
def test_w1_batches_give_the_bytes_of_the_whole(monkeypatch, tmp_path, name, detail):
    from orrunfx.paint import node as PN

    ran = _batches(monkeypatch, 1 << 11)
    stack = _stacks(tmp_path)[name]
    e = Engine()
    e.create_node("field_box", name="b", params={"size": [0.2, 0.16, 0.1], "corner_radius": 0.01})
    f = e.field("b")
    want = PN.paint_field(f, PN.parse(stack), 64, detail)  # no stack as data: all at once
    assert not ran
    got = PN.paint_field(f, PN.parse(stack), 64, detail, stack)
    assert len(ran) > 3
    _same(got, want)
    if name in ("strokes", "far apart"):  # what the batches kept of each layer serves the next brush stroke
        more = copy.deepcopy(stack)
        next(d for d in more if d.get("kind") == "paint")["strokes"].append(_dab(-0.06, -0.04))
        n = len(ran)
        quick = PN.paint_field(f, PN.parse(more), 64, detail, more)
        assert len(ran) == n
        _same(quick, PN.paint_field(f, PN.parse(more), 64, detail))


def test_w1_an_import_of_two_parts_in_batches(monkeypatch, tmp_path):
    """Batches never span parts, and a channel painted on one part alone is stored there alone."""
    from orrunfx.core.import_nodes import store_of
    from orrunfx.paint import node as PN
    from orrunfx.paint.replay import Replay
    from orrunfx.paint.surface import BrickSamples

    parts = []
    for size, x in ((0.1, 0.0), (0.06, 0.2)):
        e = Engine()
        e.create_node("field_box", "it", {"size": [size] * 3})
        e.paint_add_layer("it", {"channels": {"roughness": {"value": 0.4}}})
        st = store_of(e.field(e.paint_layers("it")["node"]))
        m = np.eye(3, 4)
        m[0, 3] = x
        parts.append((st, m))
    stack = _stacks(tmp_path)["far apart"]
    ran = _batches(monkeypatch, 1 << 11)
    layers = PN.parse(stack)
    want = BrickSamples(parts)
    want = want.write(PN._evaluate(None, want, layers, 0.002, lambda _f: lambda _s, d: d))
    s = BrickSamples(parts)
    got = PN._in_batches(None, s, layers, 0.002, lambda _f: lambda _s, d: d, Replay(s, stack, None))
    assert {r[0] for r in ran} == {0, 1}
    for a, b in zip(got, want, strict=True):
        _same(a, b)
    assert "emission" in got[1].tile_channels and "emission" not in got[0].tile_channels


def test_w1_filters_that_read_past_a_texel_cook_whole(monkeypatch):
    from orrunfx.paint import node as PN

    blur = {"kind": "filter", "filter": {"op": "blur", "size": 0.003}}
    assert PN.reads_past([blur]) and PN.reads_past([{"kind": "folder", "layers": [blur]}])
    assert PN.reads_past([{"channels": {}, "masks": [{"kind": "filter", "params": {}}]}])
    assert not PN.reads_past([HUE, {"kind": "paint", "strokes": [_dab(0, 0)]}])


def test_put_blocks_gives_the_bytes_of_put_texels():
    from orrunfx.paint.surface import _copy_store, ensure_layout
    from orrunfx.unified.bricks import BrickStore, TileChannel

    e = Engine()
    e.create_node("field_box", name="b", params={"size": [0.1, 0.08, 0.1], "corner_radius": 0.02})
    st = BrickStore.from_field(e.field("b"), 0.1 / 64)
    ensure_layout(st, e.field("b"), 8)
    bi, f = st.tile_layout()
    a = np.random.default_rng(3).uniform(0, 255, (len(bi), 64, 3)).astype(np.float32)
    for ch in (TileChannel("colour", "bc7", 8, "srgb"), TileChannel("normal", "bc5", 8, "normal-axis", (128.0, 128.0, 255.0)),
               TileChannel("emission", "f16", 8, "physical", (0.0, 0.0, 0.0))):
        got, want = _copy_store(st), _copy_store(st)
        want.put_texels(ch, bi, f, a)
        got.put_blocks(ch, got.encode_texels(ch, a), batch=50)
        _same(got, want)
