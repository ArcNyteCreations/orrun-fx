# SPDX-License-Identifier: GPL-3.0-or-later
"""The field painter (docs/plans/field-painter.md): paint layers made of recorded strokes, folders, the eraser,
symmetry, brush tips, the new channels (emission, height, opacity, coat), generators, fill sources, smart
materials and per-object detail. Gates G1-G4, G6, G8 and G11 of the plan."""

import json

import numpy as np
import pytest

pytest.importorskip("slangpy")

R = 0.05


class _Sphere:
    def bounds(self):
        return np.full(3, -0.06), np.full(3, 0.06)

    def distance(self, p):
        return np.linalg.norm(p, axis=1) - R

    def gradient(self, p):
        return p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)

    def lipschitz(self):
        return 1.0


@pytest.fixture(scope="module")
def vk():
    from orrunfx.paint.gpu import gpu

    try:
        return gpu()
    except Exception as e:  # noqa: BLE001 - no Vulkan device at all
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def sphere(vk):
    from orrunfx.paint.surface import BrickSamples, ensure_layout
    from orrunfx.unified.bricks import BrickStore

    st = BrickStore.from_distance(_Sphere().distance, _Sphere().bounds(), 0.003)
    ensure_layout(st, _Sphere())
    return st, BrickSamples([(st, np.eye(3, 4))])


def _stroke(points, radius, **kw):
    from orrunfx.paint.strokes import encode_dabs

    pts = np.asarray(points, np.float64)
    n = max(int(np.ceil(np.linalg.norm(pts[-1] - pts[0]) / (radius * 0.25))), 1)
    d = np.zeros((n + 1, 6))
    d[:, :3] = pts[0] + (pts[-1] - pts[0]) * np.linspace(0, 1, n + 1)[:, None]
    d[:, 3], d[:, 4], d[:, 5] = radius, kw.pop("hardness", 0.5), kw.pop("flow", 1.0)
    return {"d64": encode_dabs(d), **kw}


def _seg_dist(p, a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    t = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * (b - a)), axis=1)


def test_g1_folders_and_new_channels_match_the_reference(sphere):
    """G1: the Slang stack with folders (two deep), paint layers and the new channels == the numpy reference."""
    from orrunfx.paint import node as PN
    from orrunfx.paint import stack as S
    from orrunfx.paint.strokes import rasterise

    _st, s = sphere
    stack = [
        {"name": "base", "channels": {"albedo": {"value": [0.4, 0.3, 0.2]}, "roughness": {"value": 0.6}}},
        {"kind": "folder", "name": "wear", "opacity": 0.8,
         "masks": [{"kind": "height", "params": {"axis": [0, 0, 1]}, "contrast": 0.3}],
         "layers": [
             {"name": "glow", "channels": {"emission": {"value": [2.0, 0.5, 0.1]}, "height": {"value": 0.4},
                                           "coat": {"value": 0.3}, "opacity": {"value": 0.7}},
              "masks": [{"kind": "noise", "params": {"scale": 0.02, "seed": 3}}]},
             {"kind": "folder", "name": "inner", "opacity": 0.6,
              "masks": [{"kind": "facing", "params": {"direction": [1, 0, 0]}}],
              "layers": [{"name": "blue", "channels": {"albedo": {"value": [0.1, 0.2, 0.9]},
                                                       "metal": {"value": 1.0}}}]},
             {"kind": "paint", "name": "hand", "strokes": [
                 _stroke([[-0.03, -R, 0], [0.03, -R, 0]], 0.012, channels={"albedo": [0.9, 0.1, 0.1],
                                                                          "height": -0.3})]},
         ]},
    ]
    layers = PN.parse(json.dumps(stack))
    for ly in S.flat_layers(layers):  # the reference has no rasteriser: hand both the same painted values
        if ly.kind == "paint":
            ly.painted, ly.alpha = rasterise(s, ly.meta["strokes"])
    g, r = S.evaluate(s, layers), S.evaluate_reference(s, layers)
    for c in ("albedo", "roughness", "metal", "normal", "emission", "height", "coat", "opacity"):
        d = np.abs(np.asarray(g[c]) - np.asarray(r[c])).max()
        assert d < 1e-3, (c, d)
    assert np.asarray(g["emission"]).max() > 0.5 and np.asarray(g["height"]).min() < -0.05


def test_g2_strokes_cover_their_path_and_the_eraser_gives_back_the_layer_below(sphere):
    from orrunfx.paint import node as PN
    from orrunfx.paint import stack as S
    from orrunfx.paint.strokes import rasterise

    _st, s = sphere
    a, b, rad = [-0.03, -R, 0.0], [0.03, -R, 0.0], 0.008
    d = _seg_dist(s.positions, a, b)
    inside, outside = d < 0.9 * rad, d > 1.05 * rad
    hard = _stroke([a, b], rad, hardness=0.9, channels={"albedo": [0.9, 0.05, 0.05]})
    _p, alpha = rasterise(s, [hard])  # a hard brush: full out to 0.9 of its radius, nothing past its rim
    assert (alpha["albedo"][inside] > 0.99).mean() >= 0.99
    assert alpha["albedo"][outside].max() == 0.0
    st = _stroke([a, b], rad, channels={"albedo": [0.9, 0.05, 0.05]})  # soft (hardness 0.5): full to half
    _p, alpha = rasterise(s, [st])
    assert (alpha["albedo"][d < 0.5 * rad] > 0.99).mean() >= 0.99 and alpha["albedo"][outside].max() == 0.0
    # erase the same path: back to the fill below
    stack = [{"name": "base", "channels": {"albedo": {"value": [0.2, 0.6, 0.2]}}},
             {"kind": "paint", "name": "p", "strokes": [st, {**st, "erase": True, "channels": {}}]}]
    out = S.evaluate(s, PN.parse(json.dumps(stack)),
                     strokes=lambda ly, below: rasterise(s, ly.meta["strokes"]))["albedo"]
    core = d < 0.5 * rad
    assert np.abs(out[core] - [0.2, 0.6, 0.2]).max() < 1e-3
    # every tip paints and stays inside its radius
    from orrunfx.paint.strokes import TIPS

    cube = np.abs(s.positions - np.clip(s.positions, [-0.03, -R, 0.0], [0.03, -R, 0.0])).max(1)  # the square tip's rim
    made = {}
    for tip in TIPS:
        _p, al = rasterise(s, [{**st, "tip": tip, "seed": 2}])
        made[tip] = al["albedo"]
        out = cube > 1.05 * rad if tip == "square" else outside
        assert made[tip][out].max() == 0.0 and made[tip][inside].max() > 0.3, tip
        if tip != "round":
            assert np.abs(made[tip] - made["round"]).max() > 0.2, tip
    _p, al = rasterise(s, [{**st, "tip": "spatter", "seed": 9}])
    assert np.abs(al["albedo"] - made["spatter"]).max() > 0.2  # another seed, another pattern


def test_a_generator_goes_on_the_layer_mask_as_one(sphere):
    """A generator of several masks: invert is 1 minus the whole, max keeps the mask before it, off means off."""
    from orrunfx.paint import node as PN
    from orrunfx.paint import stack as S

    _st, s = sphere

    def mask(*ms):
        return S.evaluate(s, PN.parse(json.dumps([{"channels": {"height": {"value": 1.0}}, "masks": list(ms)}])))["height"]

    dust = {"kind": "generator", "params": {"type": "dust", "scale": 0.02}}
    half = {"kind": "constant", "params": {"value": 0.5}}
    d = mask(dust)
    assert d.min() < 0.05 and d.max() > 0.3
    assert np.abs(mask({**dust, "invert": True}) - (1 - d)).max() < 1e-5
    assert np.abs(mask(half, {**dust, "op": "max"}) - np.maximum(d, 0.5)).max() < 1e-5
    assert np.abs(mask(half, {**dust, "opacity": 0.4}) - 0.5 * 0.4 * d).max() < 1e-5
    assert np.abs(mask(half, {**dust, "enabled": False}) - 0.5).max() < 1e-6


def test_triplanar_normals_lean_the_same_way_on_both_sides(sphere, tmp_path):
    from PySide6.QtGui import QColor, QImage

    from orrunfx.paint import fills as F

    _st, s = sphere
    q = QImage(4, 4, QImage.Format.Format_RGBA8888)
    q.fill(QColor(192, 128, 220, 255))  # leans along the image's +u
    q.save(str(tmp_path / "n.png"))
    n, _a = F.evaluate(s, "normal", {"triplanar": {"image": str(tmp_path / "n.png"), "scale": 0.05}})
    for side in (s.normals[:, 1] < -0.98, s.normals[:, 1] > 0.98):  # the image's u is +x on both
        assert (n[side, 0] - s.normals[side, 0]).min() > 0.2


def test_parts_with_other_tile_sizes_keep_their_own(sphere):
    from orrunfx.paint.surface import BrickSamples, ensure_layout, tile_r
    from orrunfx.unified.bricks import BrickStore

    st, _s = sphere
    fine = BrickStore.from_distance(_Sphere().distance, _Sphere().bounds(), 0.004)
    ensure_layout(fine, _Sphere())
    wrote = BrickSamples([(fine, np.eye(3, 4))], r=16)
    big = wrote.write(wrote.base())[0]
    assert tile_r(big) == 16 and tile_r(st) != 16
    both = BrickSamples([(big, np.eye(3, 4)), (st, np.eye(3, 4))])
    assert [p.r for p in both.parts] == [16, tile_r(st)]


def test_g3_mirror_paints_the_mirror_image(sphere):
    from orrunfx.paint.strokes import rasterise

    _st, s = sphere
    st = _stroke([[0.01, -R * 0.7, R * 0.7], [0.04, -R * 0.6, R * 0.5]], 0.008,
                 channels={"roughness": 0.1}, mirror="x", origin=[0, 0, 0])
    _p, al = rasterise(s, [st])
    hit = al["roughness"] > 0.5
    left, right = hit & (s.positions[:, 0] < 0), hit & (s.positions[:, 0] > 0)
    assert left.sum() > 50
    from scipy.spatial import cKDTree

    tree = cKDTree(s.positions)
    _d, j = tree.query(s.positions * [-1, 1, 1])  # each texel's mirror image's nearest texel
    mirrored = right[j] & (s.positions[:, 0] < 0)  # left texels whose mirror image is painted
    iou = (mirrored & left).sum() / (mirrored | left).sum()
    assert iou >= 0.97, iou


def test_g4_painted_tiles_meet_across_facings_and_bricks(sphere):
    """G4: inside a flat stroke, written (BC7) texels closer than 1.5 texels across a facing or brick border agree
    within 2/255."""
    from scipy.spatial import cKDTree

    from orrunfx.paint import node as PN
    from orrunfx.paint import stack as S
    from orrunfx.paint.strokes import rasterise
    from orrunfx.paint.surface import BrickSamples

    _st, s = sphere
    a, b, rad = [-0.04, -0.02, 0.0], [0.04, -0.02, 0.0], 0.04
    st = _stroke([a, b], rad, hardness=0.9, channels={"albedo": [0.8, 0.4, 0.1]})
    ch = S.evaluate(s, PN.parse(json.dumps([{"kind": "paint", "strokes": [st]}])),
                    strokes=lambda ly, below: rasterise(s, ly.meta["strokes"]))
    back = BrickSamples([(s.write(ch)[0], np.eye(3, 4))])
    col = back.base()["albedo"]
    f = np.concatenate([np.repeat(pt.f, pt.r * pt.r) for pt in back.parts])
    brick = np.concatenate([np.repeat(pt.bi, pt.r * pt.r) for pt in back.parts])
    read = (np.argmax(np.abs(back.normals), 1) == f // 2) & (_seg_dist(back.positions, a, b) < 0.6 * rad)
    # (0.6: a BC7 block is 4 texels, 12 mm here, and one that holds the soft rim is not flat)
    P, A, F, B = back.positions[read], col[read], f[read], brick[read]
    texel = float(np.median(cKDTree(P).query(P, k=2)[0][:, 1]))
    pairs = np.array(sorted(cKDTree(P).query_pairs(1.5 * texel)))
    srgb = lambda x: np.clip(x, 0, 1) ** (1 / 2.2)  # noqa: E731 - display-referred compare
    for what, key in (("facing", F), ("brick", B)):
        q = pairs[key[pairs[:, 0]] != key[pairs[:, 1]]]
        assert len(q) > 20, what
        assert np.abs(srgb(A[q[:, 0]]) - srgb(A[q[:, 1]])).max() < 2 / 255, what


def test_faint_old_paint_counts_faintly(sphere):
    """A stroke over another's faint rim: the new colour wins by coverage ("over"), no half-and-half fringe."""
    from orrunfx.paint.strokes import rasterise

    _st, s = sphere
    seg = [[-0.02, -R, 0], [0.02, -R, 0]]
    red = _stroke(seg, 0.01, hardness=0.9, flow=0.01, channels={"albedo": [1.0, 0.0, 0.0]})
    green = _stroke(seg, 0.01, hardness=0.9, flow=0.5, channels={"albedo": [0.0, 1.0, 0.0]})
    p, al = rasterise(s, [red, green])
    core = _seg_dist(s.positions, *seg) < 0.005
    assert p["albedo"][core, 0].max() < 0.05 and p["albedo"][core, 1].min() > 0.95
    assert al["albedo"][core].min() > 0.45


def test_g6_detail_32_paints_a_sharper_edge_than_detail_8(vk):
    """A hard stroke's edge lies on the texel grid: how far it strays from the brush's true rim (its staircase, which
    a filter shows as blur of the same width) is at least 3 times less at detail 32 than at 8."""
    from orrunfx.core.commands import Engine
    from orrunfx.core.import_nodes import store_of

    off = {}
    for detail in (8, 32):
        e = Engine()
        e.create_node("field_box", "slab", {"size": [0.1, 0.1, 0.02]})
        e.paint_add_layer("slab", {"channels": {"albedo": {"value": [0.0, 0.0, 0.0]}}})
        a, b = np.array([-0.03, -0.011, 0.01]), np.array([0.03, 0.013, 0.01])  # not along the texels
        e.paint_stroke("slab", [a.tolist(), b.tolist()], 0.01, color=[1, 1, 1], hardness=1.0, spacing=0.0005)
        e.paint_detail("slab", detail)
        st = store_of(e.field("slab_paint"))
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0], 0.0])
        t = np.linspace(-0.004, 0.004, 401)  # metres past the rim, across it
        rows = []
        for u in np.linspace(0.2, 0.8, 60):
            P = a + (b - a) * u + n * (0.01 + t)[:, None]
            v = np.asarray(st.sample("colour", P), np.float64)[:, 0]
            v = v / v.max()
            rows.append(t[v > 0.5].max())
        off[detail] = float(np.percentile(rows, 90) - np.percentile(rows, 10))
    assert off[8] > 0 and off[32] * 3 <= off[8], off


def test_g8_generators_smart_materials_and_fills(sphere, tmp_path):
    from PySide6.QtGui import QColor, QImage

    from orrunfx.paint import node as PN
    from orrunfx.paint import stack as S
    from orrunfx.paint import fills as F

    _st, s = sphere
    # position generator: the top half only
    layers = PN.parse(json.dumps([{"channels": {"metal": {"value": 1.0}},
                                   "masks": [{"kind": "generator", "params": {"type": "position", "start": 0.0,
                                                                              "end": 0.001}}]}]))
    m = S.evaluate(s, layers)["metal"]
    z = s.positions[:, 2]
    assert m[z > 0.002].min() > 0.99 and m[z < -0.002].max() < 0.01
    # triplanar image fill: a red image paints red everywhere; a planar one only the side it faces
    q = QImage(4, 4, QImage.Format.Format_RGBA8888)
    q.fill(QColor(255, 0, 0, 255))
    q.save(str(tmp_path / "red.png"))
    for mapping, want in (("triplanar", None), ("planar", "front")):
        spec = {mapping: {"image": str(tmp_path / "red.png"), "scale": 0.05}} if mapping == "triplanar" else \
            {"planar": {"image": str(tmp_path / "red.png"), "origin": [-0.05, -0.1, -0.05], "u": [0.1, 0, 0],
                        "v": [0, 0, 0.1], "tile": False}}
        layers = PN.parse(json.dumps([{"channels": {"albedo": {"value": [0, 0, 1]}}},
                                      {"channels": {"albedo": spec}}]))
        a = S.evaluate(s, layers, fills=lambda c, sp: F.evaluate(s, c, sp))["albedo"]
        if want is None:
            assert (a[:, 0] > 0.5).mean() > 0.99
        else:
            front = (s.positions[:, 1] < -0.03) & (np.abs(s.positions[:, 0]) < 0.04) & (np.abs(s.positions[:, 2]) < 0.04)
            back = s.positions[:, 1] > 0.01
            assert (a[front, 0] > 0.5).mean() > 0.95 and a[back, 0].max() < 0.01


def test_g8_every_generator_masks_where_it_should(vk):
    """On an L of two boxes (convex edges, one inner corner, a thin fin): each generator lays paint somewhere and
    leaves some alone, and where it paints is the right place."""
    from orrunfx.core.commands import Engine
    from orrunfx.core.import_nodes import store_of
    from orrunfx.paint.generators import GENERATORS
    from orrunfx.paint.surface import BrickSamples

    e = Engine()
    e.create_node("field_box", "base", {"size": [0.10, 0.06, 0.02]})
    e.create_node("field_box", "fin", {"size": [0.003, 0.06, 0.06]})
    e.create_node("field_transform", "up", {"translate": [0.0, 0.0, 0.035]})
    e.connect("fin", "field", "up", "field")
    e.create_node("field_boolean", "ell", {})
    e.connect("base", "field", "ell", "a")
    e.connect("up", "field", "ell", "b")
    e.paint_add_layer("ell", {"channels": {"roughness": {"value": 0.0}}})
    e.paint_add_layer("ell", {"name": "g", "channels": {"roughness": {"value": 1.0}}})
    names = [x["name"] for x in e.field_features("ell")["features"]]
    settings = {"id": {"name": next(n for n in names if n.endswith("+z")), "width": 0.002}}
    got = {}
    for t in GENERATORS:
        p = {"type": t, **settings.get(t, {}), **({"breakup": 0.0} if "breakup" in GENERATORS[t][1] else {})}
        e.paint_set_layer("ell", 1, {"masks": [{"kind": "generator", "params": p}]})
        s = BrickSamples([(store_of(e.field(e.paint_layers("ell")["node"])), np.eye(3, 4))])
        r = s.base()["roughness"]
        assert r.max() > 0.3 and r.min() < 0.1 and 0.0005 < (r > 0.3).mean() < 0.9995, (t, r.min(), r.max())
        got[t] = (s.positions, s.normals, r)
    # the 20 built-in smart materials change it too (dirt needs the corner a ball lacks)
    from orrunfx.paint import node as PN
    from orrunfx.paint import stack as S
    from orrunfx.paint.smart import builtin_names, material_layers

    assert len(builtin_names()) >= 20
    plain = S.evaluate(s, [])
    for name in builtin_names():
        out = S.evaluate(s, PN.parse(json.dumps(material_layers(name))))
        assert any(np.abs(np.asarray(out[c]) - np.asarray(plain[c])).max() > 0.02
                   for c in ("albedo", "roughness", "metal", "normal")), name
    P, N, r = got["world_normal"]
    assert r[N[:, 2] > 0.95].mean() > 0.9 and r[N[:, 2] < -0.95].max() < 0.05
    P, N, r = got["dirt"]  # the inner corner, where the fin meets the base, is dirtier than the open base top
    top = (N[:, 2] > 0.9) & (np.abs(P[:, 2] - 0.01) < 0.002) & (np.abs(P[:, 1]) < 0.02)
    near, far = top & (np.abs(P[:, 0]) < 0.006), top & (np.abs(np.abs(P[:, 0]) - 0.03) < 0.005)
    assert r[near].mean() > r[far].mean() + 0.1
    P, N, r = got["thickness"]  # the fin's sides are thin, the base's top is not
    fin = (np.abs(N[:, 0]) > 0.9) & (P[:, 2] > 0.03) & (P[:, 2] < 0.05)
    assert r[fin].mean() > r[top].mean() + 0.1


def test_g8_cylindrical_text_and_material_folder_fills(vk, tmp_path, monkeypatch):
    from PySide6.QtGui import QColor, QImage

    from orrunfx.core.commands import CommandError, Engine
    from orrunfx.core.import_nodes import store_of
    from orrunfx.paint.surface import BrickSamples

    monkeypatch.setenv("ORRUNFX_PAINT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("ORRUNFX_PAINT_SHELF", str(tmp_path / "shelf"))

    def image(name, rgb):
        q = QImage(8, 8, QImage.Format.Format_RGBA8888)
        q.fill(QColor(*rgb))
        assert q.save(str(tmp_path / name))
        return str(tmp_path / name)

    def read(e):
        s = BrickSamples([(store_of(e.field(e.paint_layers("ball")["node"])), np.eye(3, 4))])
        return s.positions, s.base()

    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": R})
    e.paint_add_layer("ball", {"channels": {"albedo": {"value": [0.0, 0.0, 1.0]}, "roughness": {"value": 0.9}}})
    # a cylindrical band: red between z = -1 and 1 cm, blue outside
    e.paint_fill_image("ball", image("red.png", (255, 0, 0)), "cylindrical",
                       settings={"axis": [0, 0, 1], "height": 0.02, "tile": False})
    P, b = read(e)
    band = np.abs(P[:, 2])
    assert (b["albedo"][band < 0.008, 0] > 0.4).mean() > 0.95 and b["albedo"][band > 0.013, 0].max() < 0.05
    e.undo()
    # words on the front only: some letters, not a filled box, nothing at the back
    e.paint_text("ball", "ORRUN", [-0.03, -0.06, -0.01], [0.06, 0, 0], [0, 0, 0.02], color=[1, 1, 1])
    P, b = read(e)
    white = b["albedo"][:, 1] > 0.3
    front = (P[:, 1] < -0.03) & (np.abs(P[:, 0]) < 0.028) & (np.abs(P[:, 2]) < 0.009)
    assert 0.05 < white[front].mean() < 0.8 and not white[P[:, 1] > 0].any()
    e.undo()
    # a folder of PBR maps: one layer, each map in its channel
    (tmp_path / "Metal01").mkdir()
    image("Metal01/metal01_diff_4k.png", (0, 255, 0))  # Poly Haven's name for the colour map
    image("Metal01/Metal01_Roughness.png", (51, 51, 51))
    image("Metal01/Metal01_Metalness.png", (255, 255, 255))
    e.paint_material_folder("ball", str(tmp_path / "Metal01"), scale=0.05)
    _P, b = read(e)
    assert np.median(b["albedo"][:, 1]) > 0.4 and abs(np.median(b["roughness"]) - 0.2) < 0.02
    assert np.median(b["metal"]) > 0.95
    with pytest.raises(CommandError):
        e.paint_material_folder("ball", str(tmp_path / "nowhere"))


def test_g13_mask_edits_and_the_shelf(vk, tmp_path, monkeypatch):
    from orrunfx.core.commands import CommandError, Engine

    monkeypatch.setenv("ORRUNFX_PAINT_SHELF", str(tmp_path))
    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": R})
    e.paint_add_layer("ball", {"name": "Rusty", "channels": {"roughness": {"value": 0.9}}})
    e.paint_add_mask("ball", 0, {"kind": "generator", "params": {"type": "dirt", "amount": 0.3}})
    e.paint_set_mask("ball", 0, 0, {"params": {"amount": 0.8}, "invert": True})
    m = e.paint_layers("ball")["layers"][0]["masks"][0]
    assert {"type": "dirt", "amount": 0.8}.items() <= m["params"].items() and m["invert"] is True
    with pytest.raises(CommandError):
        e.paint_set_mask("ball", 0, 3, {"invert": True})
    e.paint_save_smart("ball", "my-rust")
    e.paint_save_smart("ball", "my-dirt", mask_of=0)
    shelf = e.paint_shelf()
    assert {"my-rust", "my-dirt"} <= set(shelf["shelf"]) and "edge_wear" in shelf["generators"]
    f = e.paint_add_folder("ball", "Set", layers=[0])["index"]  # strokes in a folder stay out of a saved material
    e.paint_stroke("ball", [[0, -0.05, 0]], 0.01, color=[1, 0, 0])
    e.paint_move_layer("ball", 1, f"{f}.1")
    e.paint_save_smart("ball", "my-set")
    saved = json.loads((tmp_path / "my-set.json").read_text())["layers"]
    assert [x.get("kind", "fill") for x in saved[0]["layers"]] == ["fill"]
    for _ in range(3):
        e.undo()
    e.paint_remove_mask("ball", 0, 0)
    assert not e.paint_layers("ball")["layers"][0]["masks"]
    e.paint_smart_material("ball", "my-rust")
    e.paint_add_mask("ball", 0, "my-dirt")
    lay = e.paint_layers("ball")["layers"]
    assert lay[1]["name"] == "Rusty" and lay[0]["masks"][0]["params"]["amount"] == 0.8


def test_a_folder_of_existing_layers_stays_where_they_were(vk):
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": R})
    for n in "abcd":
        e.paint_add_layer("ball", {"name": n, "channels": {"roughness": {"value": 0.5}}})
    r = e.paint_add_folder("ball", "F", layers=[1, 2])
    lay = e.paint_layers("ball")["layers"]
    assert r["index"] == 1 and [x["name"] for x in lay] == ["a", "F", "d"]
    assert [x["name"] for x in lay[1]["layers"]] == ["b", "c"]


def test_text_fill_works_without_a_qt_application(tmp_path):
    """A headless engine (an agent's server) has no Qt application: drawing words must not end the process."""
    import os
    import subprocess
    import sys

    code = "from orrunfx.paint.fills import text_image; print(text_image({'text': 'A1'}))"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                       env={**os.environ, "ORRUNFX_PAINT_CACHE_DIR": str(tmp_path)})
    assert r.returncode == 0 and r.stdout.strip().endswith(".png"), r.stderr[-500:]


def test_g11_a_stroke_recook_is_fast(vk):
    """G11: a brush stroke on a 5 cm ball re-cooks (strokes rasterised, stack run, tiles written) quickly."""
    from orrunfx.core.commands import Engine
    import time

    from orrunfx_testing import assert_fast

    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": 0.05})
    e.paint_stroke("ball", [[-0.03, -0.05, 0], [0.03, -0.05, 0]], 0.01, color=[1, 0, 0])
    e.field("ball_paint")
    best = 1e9
    for i in range(3):
        t = time.perf_counter()
        e.paint_stroke("ball", [[-0.03, -0.05, 0.002 * i], [0.03, -0.05, 0]], 0.01, color=[0, 1, 0], layer=0)
        e.field("ball_paint")
        best = min(best, time.perf_counter() - t)
    assert_fast(best, 4.0, "a paint stroke's re-cook on a 5 cm ball")


def test_paint_commands_cover_layers_folders_and_erase(vk):
    from orrunfx.core.commands import CommandError, Engine

    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": 0.05})
    e.paint_smart_material("ball", "gold")
    fi = e.paint_add_folder("ball", "Grime")["index"]
    e.paint_add_layer("ball", {"channels": {"roughness": {"value": 0.9}}}, folder=fi)
    e.paint_add_mask("ball", fi, {"kind": "generator", "params": {"type": "dirt", "amount": 0.7}})
    r = e.paint_stroke("ball", [[-0.03, -0.05, 0], [0.03, -0.05, 0]], 0.01, color=[0.1, 0.2, 0.9], mirror="y",
                       tip="chalk", pressure=[0.2, 1.0])
    pi = r["index"]
    e.paint_erase("ball", [[0, -0.05, 0], [0.01, -0.05, 0]], 0.01, layer=pi)
    e.paint_move_layer("ball", pi, f"{fi}.1")
    lay = e.paint_layers("ball")["layers"]
    assert lay[fi]["kind"] == "folder" and lay[fi]["layers"][1]["kind"] == "paint"
    assert len(lay[fi]["layers"][1]["strokes"]) == 2
    e.undo()
    assert e.paint_layers("ball")["layers"][pi]["kind"] == "paint"
    assert "Grime" in e.paint_describe("ball")["text"]
    for bad in (lambda: e.paint_erase("ball", [[0, 0, 0.05]], 0.01, layer=0),  # a fill layer
                lambda: e.paint_stroke("ball", [[0, 0, 0.05]], 0.01, color=[1, 0, 0], tip="star"),
                lambda: e.paint_stroke("ball", [[0, 0, 0.05]], 0.01, color=[1, 0, 0], mirror="w"),
                lambda: e.paint_add_mask("ball", 0, {"kind": "generator", "params": {"type": "rain"}}),
                lambda: e.paint_detail("ball", 12)):
        with pytest.raises(CommandError):
            bad()


def test_a_stroke_does_not_rebuild_the_shape_for_the_view(vk, monkeypatch):
    """Paint never moves the surface, so the view's bricks are the unpainted field's: a stroke must not bake the shape
    again (that took 8 s a stroke in the app), and an edit of the shape under the paint must."""
    from orrunfx.core.commands import Engine
    from orrunfx.core.field_nodes import view_bricks
    from orrunfx.unified.bricks import BrickStore

    e = Engine()
    e.create_node("field_box", name="b", params={"size": [0.1, 0.1, 0.1]})
    e.set_node_flag("b", "display")
    e.paint_stroke("b", [[-0.02, 0, 0.05], [0.02, 0, 0.05]], 0.01, color=[1, 0, 0])
    shown = e.scene.graph["display"]
    assert shown != "b"
    first = view_bricks(e.field(shown), 48, False)
    bakes = []
    plain = BrickStore.from_field.__func__
    monkeypatch.setattr(BrickStore, "from_field", classmethod(lambda cls, *a, **k: (bakes.append(1), plain(cls, *a, **k))[1]))
    e.paint_stroke("b", [[0, -0.02, 0.05], [0, 0.02, 0.05]], 0.01, color=[0, 1, 0])
    assert view_bricks(e.field(shown), 48, False) is first and not bakes
    e.set_node_param("b", "size", [0.1, 0.1, 0.2])
    taller = view_bricks(e.field(shown), 48, False)
    assert bakes and np.ptp(np.asarray(taller.bounds()), axis=0)[2] > 0.18


def test_rendered_sees_every_stroke(vk):
    """A stroke keeps the shape's bricks (above), so the Rendered view's key must change with the paint: else the view
    keeps drawing the old paint whenever the full bake is already made. The same paint keeps the same key."""
    from types import SimpleNamespace

    from orrunfx.app.field_store import live_field
    from orrunfx.app.vk import rendered as R
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_box", name="b", params={"size": [0.1, 0.1, 0.1]})
    e.set_node_flag("b", "display")
    look = object()

    def key():
        node = e.scene.graph["display"]
        live = live_field(node, e.field(node), fine=False)
        view = SimpleNamespace(snapshot=None, traced_field=lambda: live, render_look=lambda: look)
        return R.RenderedView.scene_spec(SimpleNamespace(), view, 64, 64)[0]

    plain = key()
    e.paint_stroke("b", [[-0.02, 0, 0.05], [0.02, 0, 0.05]], 0.01, color=[1, 0, 0])
    one = key()
    assert not R._same_key(plain, one) and R._same_key(one, key())
    e.paint_stroke("b", [[0, -0.02, 0.05], [0, 0.02, 0.05]], 0.01, color=[0, 1, 0])
    assert not R._same_key(one, key())


def _bytes_apart(a, b) -> int:
    """How far apart two painted stores' decoded tiles are, over every channel and level (stored values)."""
    assert set(a.tile_channels) == set(b.tile_channels)
    worst = 0.0
    for la, lb in zip(a.levels, b.levels, strict=True):
        for name, ch in a.tile_channels.items():
            if name in la.tiles and len(la.tiles[name]):
                worst = max(worst, float(np.abs(la.decoded(ch).astype(np.float64) - lb.decoded(ch)).max()))
    return worst


@pytest.mark.parametrize("detail", [0, 16])
def test_a_stroke_paints_its_own_tiles_as_the_whole_stack_would(vk, monkeypatch, detail):
    """A stack that changed by brush strokes runs only on the tiles they reach: the result is the whole cook's, for
    strokes added, taken back, erased, mirrored, in a folder, under a fill, on a new layer; other edits run it all."""
    import copy

    from orrunfx.core.commands import Engine
    from orrunfx.paint import node as PN
    from orrunfx.paint.smart import material_layers
    from orrunfx.paint.surface import TileSamples

    e = Engine()
    e.create_node("field_box", name="b", params={"size": [0.2, 0.16, 0.1], "corner_radius": 0.01})
    f = e.field("b")

    def dab(x, y, r=0.012, **kw):
        return {"dabs": [[x, y, 0.05, r, 0.6, 1.0]], "channels": {"albedo": [0.9, 0.1, 0.1], "roughness": 0.2}, **kw}

    base = [*material_layers("chipped_paint"), {"kind": "paint", "name": "p", "strokes": [dab(0, 0)]},
            {"kind": "folder", "name": "f", "opacity": 0.8, "layers": [{"kind": "paint", "strokes": [dab(-0.05, 0)]}]},
            {"channels": {"metal": {"value": 0.3}}, "opacity": 0.5, "masks": [{"kind": "noise"}]}]
    at = len(base) - 3

    def add(s):
        s[at]["strokes"].append(dab(0.05, 0.03, mirror="x"))

    def erase(s):
        s[at]["strokes"].append({"dabs": [[0.05, 0.03, 0.05, 0.008, 0.9, 1.0]], "erase": True, "tip": "square"})

    def undo(s):
        del s[at]["strokes"][-2:]

    def inside(s):
        s[at + 1]["layers"][0]["strokes"].append(dab(-0.06, -0.04, tip="spatter"))

    def fresh(s):
        s.insert(at + 1, {"kind": "paint", "opacity": 0.7, "strokes": [dab(0.02, -0.05)]})

    def fade(s):
        s[at + 1]["opacity"] = 0.3

    ran = []
    init = TileSamples.__init__

    def counted(self, w, t):
        if not isinstance(t, slice):  # (a slice is one batch of a whole cook)
            ran.append((len(t), len(w.tile_starts())))
        init(self, w, t)

    monkeypatch.setattr(TileSamples, "__init__", counted)
    PN._DONE.clear()
    stack = base
    PN.paint_field(f, PN.parse(stack), 96, detail, stack)
    for k, edit in enumerate((add, erase, undo, inside, fresh, fade)):
        stack = copy.deepcopy(stack)
        edit(stack)
        quick = PN.paint_field(f, PN.parse(stack), 96, detail, stack)
        assert len(ran) == k + 1 and 0 < ran[-1][0] < 0.3 * ran[-1][1], (edit.__name__, ran)
        whole = PN.paint_field(f, PN.parse(stack), 96, detail)
        assert _bytes_apart(quick, whole) <= 1.0, edit.__name__
    stack = copy.deepcopy(stack)
    stack[0]["opacity"] = 0.5  # a fill: everywhere
    PN.paint_field(f, PN.parse(stack), 96, detail, stack)
    assert len(ran) == 6


def test_patched_tiles_are_the_bytes_a_full_write_gives():
    """BrickStore.patch_texels against put_texels of the whole channel: every codec, every level, bit for bit; the
    store it was copied from keeps its own."""
    from orrunfx.core.commands import Engine
    from orrunfx.paint.surface import _copy_store, ensure_layout
    from orrunfx.unified.bricks import BrickStore, TileChannel

    e = Engine()
    e.create_node("field_box", name="b", params={"size": [0.1, 0.08, 0.1], "corner_radius": 0.02})
    st = BrickStore.from_field(e.field("b"), 0.1 / 64)
    ensure_layout(st, e.field("b"), 8)
    bi, f = st.tile_layout()
    rng = np.random.default_rng(3)
    a = rng.uniform(0, 255, (len(bi), 64, 3)).astype(np.float32)
    ti = np.sort(rng.choice(len(bi), 20, replace=False))
    b = a.copy()
    b[ti] = rng.uniform(0, 255, (20, 64, 3))
    for ch in (TileChannel("colour", "bc7", 8, "srgb"), TileChannel("roughmetal", "bc5", 8, "linear"),
               TileChannel("normal", "bc5", 8, "normal-axis", (128.0, 128.0, 255.0)),
               TileChannel("emission", "f16", 8, "physical", (0.0, 0.0, 0.0))):
        was, full = _copy_store(st), _copy_store(st)
        was.put_texels(ch, bi, f, a)
        full.put_texels(ch, bi, f, b)
        before = [np.array(L.tiles[ch.name]) for L in was.levels]
        got = _copy_store(was)
        got.patch_texels(ch.name, ti, b[ti])
        for L, G, W, B in zip(full.levels, got.levels, was.levels, before, strict=True):
            assert np.array_equal(L.tiles[ch.name], G.tiles[ch.name]), ch.name
            assert np.array_equal(W.tiles[ch.name], B), ch.name
