# SPDX-License-Identifier: GPL-3.0-or-later
"""Whole cooks in batches of tiles (docs/plans/painter-whole-cook.md): the same bytes as all of the object at once."""

import copy
import subprocess
import sys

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


def _box(**p):
    e = Engine()
    e.create_node("field_box", name="b", params={"size": [0.2, 0.16, 0.1], "corner_radius": 0.01, **p})
    return e.field("b")


def test_many_fills_and_projections_are_worked_out_once_a_cook(monkeypatch, tmp_path):
    """Each batch asks for every one of them: none may be dropped and made again before the last batch."""
    from scipy.sparse import csgraph

    from orrunfx.paint import node as PN
    from orrunfx.paint.surface import BrickSamples
    from orrunfx.terrain.images import write_png

    img = str(write_png(tmp_path / "a.png", np.full((8, 8, 3), 200, np.uint8)))
    faces = [(k, s) for k in range(3) for s in (-1, 1)]
    half = np.array([0.1, 0.08, 0.05])
    stack = [{"channels": {"roughness": {"value": 0.1 * i}}, "masks": [
        {"kind": "flood", "params": {"point": (np.eye(3)[k] * s * half).tolist(), "by": "flat", "angle": 20.0}}]}
        for i, (k, s) in enumerate(faces)]
    stack += [{"channels": {"albedo": {"projection": {"image": img, "camera": {"position": (np.eye(3)[k] * s + 0.01).tolist()}}}}}
              for k, s in faces]
    f = _box()
    want = PN.paint_field(f, PN.parse(stack), 64, 0)
    ran = _batches(monkeypatch, 1 << 11)
    PN._SAMPLES.clear()
    made, plain, project = [], csgraph.connected_components, BrickSamples._project
    monkeypatch.setattr(csgraph, "connected_components", lambda *a, **k: (made.append("fill"), plain(*a, **k))[1])
    monkeypatch.setattr(BrickSamples, "_project", lambda self, spec: (made.append("image"), project(self, spec))[1])
    _same(PN.paint_field(f, PN.parse(stack), 64, 0, stack), want)
    assert len(ran) > 3 and made.count("fill") == 6 and made.count("image") == 6
    s = PN._DONE[0][0]
    assert not s.hold and len(s._floods) <= 4 and len(s._projected) <= 4


def test_a_batch_holds_the_coverage_of_a_few_strokes_at_a_time(monkeypatch):
    from orrunfx.paint import node as PN
    from orrunfx.paint import surface as PS

    stack = [{"kind": "paint", "strokes": [_dab(0.001 * k - 0.02, 0.0) for k in range(40)]}]
    f = _box()
    want = PN.paint_field(f, PN.parse(stack), 64, 0)
    ran = _batches(monkeypatch, 1 << 13)
    monkeypatch.setattr(PS, "COVER_BYTES", 1 << 19)  # 8 strokes' coverage of a batch of 8192 texels
    asked, cover = [], PS.BrickSamples._cover
    monkeypatch.setattr(PS.BrickSamples, "_cover", lambda self, rows: (asked.append(len(rows)), cover(self, rows))[1])
    _same(PN.paint_field(f, PN.parse(stack), 64, 0, stack), want)
    assert len(ran) > 1 and max(asked) == 8 and sum(asked) == 40 * len(ran)


def test_a_mask_with_its_own_numbers_still_cooks(monkeypatch):
    from orrunfx.paint import node as PN

    f = _box()
    _batches(monkeypatch, 1 << 11)
    ran, run = [], PN._run_batches  # (its result is stored in batches, but worked out all at once)
    monkeypatch.setattr(PN, "_run_batches", lambda *a: (ran.append(1), run(*a)))
    PN.paint_field(f, PN.parse([{"channels": {"metal": {"value": 1.0}}}]), 64, 0, [])
    assert ran
    n = len(PN._DONE[0][0])
    stack = [{"channels": {"metal": {"value": 1.0}}, "masks": [{"kind": "paint", "values": np.linspace(0, 1, n).tolist()}]}]
    assert PN.reads_past(stack)
    del ran[:]
    got = PN.paint_field(f, PN.parse(stack), 64, 0, stack)
    assert not ran
    _same(got, PN.paint_field(f, PN.parse(stack), 64, 0))


def test_a_region_fill_needs_little_memory():
    """The pairs of neighbours a fill walks took over 1 KB a sample when all were looked up at once."""
    import tracemalloc

    from orrunfx.paint import node as PN

    f = _box(size=[0.2, 0.16, 0.1], corner_radius=0.02)
    s = PN._samples_for(f, 96, 16, [])[1]
    s.flood([0.0, 0.0, 0.05], 20.0, "flat")
    s._links, s._floods = None, {}
    tracemalloc.start()
    try:
        s.flood([0.0, 0.0, 0.05], 20.0, "flat")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(s) > 100_000 and peak / len(s) < 950  # (1212 before, in one go)


def test_a_region_fill_does_not_depend_on_how_neighbours_are_looked_up(monkeypatch):
    from orrunfx.paint import node as PN
    from orrunfx.paint import surface as S

    s = PN._samples_for(_box(size=[0.1, 0.08, 0.05], corner_radius=0.01), 48, 16, [])[1]
    got = []
    for run in (1 << 30, 997):
        monkeypatch.setattr(S, "LINKS", run)
        s._links, s._floods = None, {}
        got.append([s.flood([0.0, 0.0, 0.05], a, by) for a, by in ((5.0, "angle"), (20.0, "flat"), (30.0, "connected"))])
    assert all(np.array_equal(a, b) and a.any() for a, b in zip(*got, strict=True))


def test_an_error_part_way_leaves_nothing_behind(monkeypatch, tmp_path):
    from orrunfx.paint import node as PN
    from orrunfx.paint.surface import Batches

    f, stack = _box(size=[0.2, 0.16, 0.1], corner_radius=0.02), _stacks(tmp_path)["region"]
    whole = PN.paint_field(f, PN.parse(stack), 48, 16)
    ran = _batches(monkeypatch, 1024)
    add = Batches.add

    def fail(self, *a):
        if len(ran) == 3:
            raise RuntimeError("disk on fire")
        add(self, *a)

    with monkeypatch.context() as m:
        m.setattr(Batches, "add", fail)
        with pytest.raises(RuntimeError, match="on fire"):
            PN.paint_field(f, PN.parse(stack), 48, 16, stack)
    s = PN._samples_for(f, 48, 16, PN.parse(stack))[1]
    assert not s.hold and not s.kept and not s._covered and not s._ahead
    ran.clear()
    _same(PN.paint_field(f, PN.parse(stack), 48, 16, stack), whole)
    assert len(ran) > 3


def test_taking_strokes_and_layers_back_after_a_cook_in_batches(monkeypatch, tmp_path):
    from orrunfx.paint import node as PN

    f, full = _box(size=[0.2, 0.16, 0.1], corner_radius=0.02), _stacks(tmp_path)["strokes"]
    _batches(monkeypatch, 1024)
    PN.paint_field(f, PN.parse(full), 48, 16, full)
    fewer = copy.deepcopy(full)
    fewer[-1]["strokes"] = fewer[-1]["strokes"][:-2]
    for stack in (fewer, [fewer[-1], *fewer[:-1]], full, full[:-1]):
        _same(PN.paint_field(f, PN.parse(stack), 48, 16, stack), PN.paint_field(f, PN.parse(stack), 48, 16))


def test_anisotropy_kept_another_way_still_cooks(monkeypatch):
    """A store from elsewhere may keep ``aniso`` in another codec than painting does."""
    from orrunfx.paint import node as PN
    from orrunfx.paint.surface import BrickSamples, _copy_store
    from orrunfx.unified.bricks import TileChannel

    aniso = [{"channels": {"anisotropy": {"value": 0.7}, "tangent": {"value": [1, 0, 0]}}}]
    st = _copy_store(PN.paint_field(_box(size=[0.1, 0.1, 0.1]), PN.parse(aniso), 48, 8))
    bi, f = st.tile_layout()
    img = st.tile_texels("aniso")[2]
    st.tile_channels.pop("aniso")
    for lv in st.levels:
        lv.tiles.pop("aniso")
    st.put_texels(TileChannel("aniso", "bc7", 8, "physical", (127.5, 127.5, 0.0), scale=(2 / 255, 2 / 255, 1.0),
                              offset=(-256 / 255, -256 / 255, 0.0)), bi, f, img * 127.5 + 128)
    ran = _batches(monkeypatch, 1024)
    half = [{**aniso[0], "masks": [{"kind": "region", "params": {"min": [0.0, -1, -1], "max": [1, 1, 1]}}]}]
    part = [(st, np.eye(3, 4))]
    monkeypatch.setattr(PN, "_samples_for", lambda *_a: (part, BrickSamples(part), 0.002))
    f = _box(size=[0.1, 0.1, 0.1])  # (stands for the import: only its paint is asked for)
    for stack in ([{"channels": {"roughness": {"value": 0.3}}}], half):
        _same(PN.paint_field(f, PN.parse(stack), 48, 8, stack), PN.paint_field(f, PN.parse(stack), 48, 8))
    assert not ran


@pytest.mark.parametrize("op", ["smudge", "soften", "clone"])
def test_strokes_that_move_paint_cook_in_batches(monkeypatch, tmp_path, op):
    """Such a stroke reads past a batch: it is played on its own tiles first, and the batches take it from there."""
    from orrunfx.paint import node as PN

    f, full = _box(size=[0.2, 0.16, 0.1], corner_radius=0.02), _stacks(tmp_path)["strokes"]
    move = {"dabs": [[x, 0.0, 0.05, 0.012, 0.5, 1.0] for x in (-0.02, -0.01, 0.0, 0.01)], "op": op, "strength": 0.8}
    if op == "clone":
        move["from"] = [0.03, 0.02, 0.0]
    full[-1]["strokes"] = [*full[-1]["strokes"], move, _dab(0.0, 0.0, 0.006)]
    ran = _batches(monkeypatch, 1024)
    fill = [*full, {"channels": {"metal": {"value": 1.0}}, "opacity": 0.5}]
    for stack in (full, fill, [HUE, *full]):  # new, with what is kept, and with something else under the stroke
        ran.clear()
        _same(PN.paint_field(f, PN.parse(stack), 48, 16, stack), PN.paint_field(f, PN.parse(stack), 48, 16))
        assert len(ran) > 3


def test_an_image_above_leaves_what_lies_under_it_kept(tmp_path):
    from orrunfx.paint.replay import keys

    stacks = _stacks(tmp_path)
    smudge = {"kind": "paint", "strokes": [{"dabs": [[0, 0, 0.05, 0.01, 0.5, 1.0]], "op": "smudge"}]}
    image = stacks["image"][0]
    path = image["channels"]["albedo"]["triplanar"]["image"]
    own = keys([*stacks["wear"], smudge], [])
    at = str(len(stacks["wear"]))
    assert keys([*stacks["wear"], smudge, image], [(path, 1, 1)])[at][0] == own[at][0]
    under = [keys([image, smudge], [(path, t, 1)])["1"][0] for t in (1, 2)]
    assert under[0] != under[1]  # the image under it was edited


def test_changing_the_detail_keeps_the_bricks(monkeypatch):
    from orrunfx.paint import node as PN
    from orrunfx.unified.bricks import BrickStore

    f, stack = _box(size=[0.15, 0.1, 0.1]), [{"channels": {"roughness": {"value": 0.3}}}]
    want = {}
    for r in (8, 16):
        PN._BARE.clear()
        PN._SAMPLES.clear()
        want[r] = PN.paint_field(f, PN.parse(stack), 48, r)
    PN._BARE.clear()
    made, bake = [], BrickStore.from_field
    monkeypatch.setattr(BrickStore, "from_field", classmethod(lambda _c, *a, **k: (made.append(1), bake(*a, **k))[1]))
    for r in (8, 16, 8):
        PN._SAMPLES.clear()
        _same(PN.paint_field(f, PN.parse(stack), 48, r), want[r])
    assert len(made) == 1


_GUARD = r"""
import ctypes, mmap, sys
from types import SimpleNamespace
import numpy as np
from orrunfx.paint import stack as ST
from orrunfx.paint.gpu import gpu

try:
    g = gpu()
except Exception as e:  # no Vulkan driver at all
    print("skip: no Vulkan device:", e)
    sys.exit(0)
if "llvmpipe" not in g.dev.info.adapter_name:
    print("skip: a hardware GPU's addresses are not host pointers")
    sys.exit(0)
libc = ctypes.CDLL(None)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
page = mmap.PAGESIZE


def ends_at_a_hole(a):  # a buffer whose next byte always faults
    at = libc.mmap(None, 2 * page, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
    assert libc.mprotect(at + page, page, 0) == 0
    raw = np.ascontiguousarray(a, np.float32).tobytes()
    ctypes.memmove(at + page - len(raw), raw, len(raw))
    return SimpleNamespace(device_address=at + page - len(raw))


n = 256
smp = np.zeros((n, 8), np.float32)
smp[:, 6] = 1.0
code = np.zeros((3, ST.INS), np.float32)
code[:, 0] = 1.0  # a layer's start, three times
out = g.buffer(nbytes=4 * ST.CH * n)
g.run("ps_stack", n, None, [g.buffer(smp), g.buffer(smp), ends_at_a_hole(code), g.buffer(smp), out], [3, 8])
g.read(out, np.float32, (n, ST.CH))
print("stack")
dabs = np.tile(np.float32([0, 0, 0, 1, 0.5, 1, 0, 0]), (3, 1))
cov = g.buffer(nbytes=4 * n)
g.run("ps_dabs", n, None, [g.buffer(smp), ends_at_a_hole(dabs), cov], [3])
assert (g.read(cov, np.float32, (n,)) == 1.0).all()
print("ok")
"""


@pytest.mark.skipif(sys.platform != "linux", reason="needs mmap/mprotect and lavapipe")
def test_the_kernels_read_nothing_past_their_lists():
    """lavapipe ran one load past the last instruction with no lane left: a stack of exactly 32 instructions (one
    page) crashed now and then. Here the byte after the instructions, and after a stroke's dabs, always faults."""
    r = subprocess.run([sys.executable, "-c", _GUARD], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (r.returncode, r.stdout[-500:], r.stderr[-1500:])
    if r.stdout.startswith("skip"):
        pytest.skip(r.stdout.strip())
    assert r.stdout.strip().endswith("ok")


def test_images_read_ahead_are_the_ones_the_fills_read(tmp_path):
    """Two maps read side by side are what one read gives, and a missing file is still the fill's to report."""
    from orrunfx.paint.core.layers import Layer

    from orrunfx.paint import fills
    from orrunfx.paint.surface import read_image
    from orrunfx.terrain.images import write_png

    paths = [str(tmp_path / f"{k}.png") for k in range(2)]
    for k, p in enumerate(paths):
        write_png(p, np.full((4, 6, 3), 60 * k + 40, np.uint8))
    maps = {"albedo": {"triplanar": {"image": paths[0]}}, "roughness": {"planar": {"image": paths[1]}},
            "metallic": {"value": 1.0}}
    fills._CACHE.clear()
    fills.read_ahead([Layer(channels=maps), Layer(channels={"height": {"triplanar": {"image": str(tmp_path / "no.png")}}})])
    assert {k[0] for k in fills._CACHE} == set(paths)
    for p in paths:
        assert np.array_equal(fills._image(p), read_image(p))
    with pytest.raises(ValueError, match="no image file"):
        fills._image(tmp_path / "no.png")
