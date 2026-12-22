# SPDX-License-Identifier: GPL-3.0-or-later
"""The brushes that move paint, paths and region fills (docs/plans/painter-2.md, gates T1 to T3)."""

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine

pytest.importorskip("slangpy")
RED, BLUE = [0.8, 0.05, 0.05], [0.05, 0.1, 0.8]


@pytest.fixture(scope="module", autouse=True)
def vk():
    from orrunfx.paint.gpu import gpu

    try:
        return gpu()
    except Exception as e:  # noqa: BLE001 - no Vulkan device at all
        pytest.skip(str(e))


def _scene(kind="field_box", res=64, **p):
    """A field, red where x < 0 and blue elsewhere, with sharp edges between."""
    e = Engine()
    e.create_node(kind, "it", p or ({"size": [0.1, 0.1, 0.1]} if kind == "field_box" else {}))
    e.paint_add_layer("it", {"name": "red", "channels": {"albedo": {"value": RED}, "roughness": {"value": 0.2}}})
    r = e.paint_add_layer("it", {"name": "blue", "channels": {"albedo": {"value": BLUE}, "roughness": {"value": 0.8}},
                                 "masks": [{"kind": "region", "params": {"min": [0, -1, -1], "max": [1, 1, 1]}}]})
    e.set_node_param(r["node"], "resolution", res)
    return e, r["node"]


def _look(e, node):
    """(positions, normals, roughness 0..1) of the painted surface."""
    from orrunfx.core.import_nodes import textured_parts
    from orrunfx.paint.surface import BrickSamples

    st = textured_parts(e.field(node))[0][0]
    s = BrickSamples([(st, np.eye(3, 4))])
    return s.positions, s.normals, s.base()["roughness"]


def test_t1_smudge_carries_paint_the_way_the_brush_goes():
    e, n = _scene()
    p, nn, was = _look(e, n)
    e.paint_stroke("it", [[-0.03, 0, 0.05], [0.03, 0, 0.05]], 0.012, brush="smudge", hardness=0.9)
    _p, _n, now = _look(e, n)
    top = nn[:, 2] > 0.9
    row = top & (np.abs(p[:, 1]) < 0.006)
    assert now[row & (p[:, 0] > 0.004) & (p[:, 0] < 0.02)].max() < 0.3  # red's roughness carried over the blue
    assert np.abs(now[top & (np.abs(p[:, 1]) > 0.016)] - was[top & (np.abs(p[:, 1]) > 0.016)]).max() < 1e-6
    assert np.array_equal(now[p[:, 0] > 0.045], was[p[:, 0] > 0.045])
    e.undo()
    e.paint_stroke("it", [[0.03, 0, 0.05], [-0.03, 0, 0.05]], 0.012, brush="smudge", hardness=0.9)
    _p, _n, back = _look(e, n)
    assert back[row & (p[:, 0] < -0.004) & (p[:, 0] > -0.02)].min() > 0.7  # and blue's the other way


def test_t1_soften_is_a_gaussian_and_goes_round_edges_without_a_step():
    e, n = _scene()
    p, nn, _was = _look(e, n)
    r = 0.03
    e.paint_stroke("it", [[0, -0.05, 0.05], [0, 0.05, 0.05]], r, brush="soften", hardness=0.99, strength=0.5)
    _p, _n, now = _look(e, n)
    from scipy.special import erf

    sigma = 0.35 * 0.5 * r
    row = (nn[:, 2] > 0.9) & (np.abs(p[:, 0]) < 0.02) & (np.abs(p[:, 1]) < 0.03)
    want = 0.2 + 0.6 * 0.5 * (1 + erf(p[row, 0] / (sigma * np.sqrt(2))))
    assert np.abs(now[row] - want).max() < 0.03
    from scipy.spatial import cKDTree

    near = np.nonzero((np.abs(p[:, 0]) < 0.015) & (p[:, 1] < -0.044) & (p[:, 2] > 0.044))[0]  # both sides of the box's edge
    d, i = cKDTree(p[near]).query(p[near], k=5)
    step = np.abs(now[near][i] - now[near][:, None]).max(1)
    assert step.max() < 0.12  # the painted edge is a step of 0.6


def test_t1_clone_copies_what_is_at_the_source():
    e, n = _scene()
    e.paint_stroke("it", [[-0.03, 0.02, 0.05]], 0.006, roughness=1.0, hardness=0.99)  # a spot to copy
    p, nn, was = _look(e, n)
    e.paint_stroke("it", [[0.02, -0.02, 0.05], [0.03, -0.02, 0.05]], 0.012, brush="clone", source=[-0.04, 0.02, 0.05], hardness=0.95)
    _p, _n, now = _look(e, n)
    top = nn[:, 2] > 0.9
    spot = top & (np.linalg.norm(p - [0.03, -0.02, 0.05], axis=1) < 0.004)
    ring = top & (np.abs(np.linalg.norm(p - [0.03, -0.02, 0.05], axis=1) - 0.009) < 0.001)
    assert now[spot].min() > 0.9 and np.abs(now[ring] - 0.2).max() < 0.1
    far = np.linalg.norm(p - [0.025, -0.02, 0.05], axis=1) > 0.02
    assert np.array_equal(now[far], was[far])


@pytest.mark.parametrize("brush", ["smudge", "soften", "clone"])
def test_a_brush_that_moves_paint_repaints_its_own_tiles_as_the_whole_stack_would(brush):
    """The partial cook (a stroke's tiles) gives the texels of a full one, also when a stroke under a smudge changes."""
    from orrunfx.core.import_nodes import textured_parts
    from orrunfx.paint import node as PN

    def tiles():
        t = textured_parts(e.field(n))[0][0].levels[0].tiles
        return {k: np.asarray(v).copy() for k, v in t.items()}

    e, n = _scene()
    tiles()
    kw = {"source": [0.0, 0.03, 0.05]} if brush == "clone" else {}
    e.paint_stroke("it", [[-0.02, 0.0, 0.05], [0.02, 0.01, 0.05]], 0.01, brush=brush, **kw)
    a = e.paint_layers("it")["layers"]
    e.paint_add_layer("it", {"kind": "paint", "name": "under"}, index=2)
    tiles()
    e.paint_stroke("it", [[-0.02, -0.004, 0.05], [-0.018, 0.03, 0.05]], 0.004, color=[0.1, 0.9, 0.1], roughness=0.5, layer=2)
    part = tiles()
    PN._DONE.clear()
    PN._SAMPLES.clear()
    e.set_node_param(n, "detail", 8)  # another key: cooked whole
    whole = tiles()
    assert len(a) == 3 and all(np.array_equal(part[k], whole[k]) for k in whole)


def test_t2_moved_paint_follows_its_part():
    e = Engine()
    e.create_node("field_box", "it", {"size": [0.1, 0.1, 0.1]})
    e.create_node("field_transform", "at", {})
    e.connect("it", "field", "at", "field")
    r = e.paint_add_layer("at", {"name": "red", "channels": {"roughness": {"value": 0.2}}})
    n = r["node"]
    e.set_node_param(n, "resolution", 64)
    e.paint_stroke("at", [[-0.02, 0, 0.05]], 0.008, roughness=0.9, hardness=0.95)
    e.paint_stroke("at", [[0.02, 0, 0.05]], 0.012, brush="clone", source=[-0.02, 0, 0.05], hardness=0.95)
    e.paint_path("at", [[-0.03, 0.03, 0.05], [0, 0.035, 0.05], [0.03, 0.03, 0.05]], 0.004, channels={"roughness": 0.6})
    e.paint_fill_region("at", [0.05, 0, 0], by="flat", channels={"roughness": 1.0})
    p, nn, was = _look(e, n)
    e.set_node_param("at", "translate", [0.2, 0.0, 0.0])
    q, mm, now = _look(e, n)
    from scipy.spatial import cKDTree

    d, i = cKDTree(q - [0.2, 0, 0]).query(p)
    close = (d < 0.0004) & ((nn * mm[i]).sum(1) > 0.99)
    assert close.mean() > 0.5
    assert np.quantile(np.abs(now[i][close] - was[close]), 0.99) < 0.15 and np.abs(now[i][close] - was[close]).mean() < 0.01


def test_t2_paint_stays_on_a_body_that_is_posed():
    """Each tool's paint, by where it lies in the rest pose, is the same before and after the forearm bends."""
    from scipy.spatial import cKDTree

    from orrunfx.core.sculpt_nodes import body_of
    from orrunfx.sculpt.body import Frames

    e = Engine()
    e.create_node("character_body", "arm", {"template": "arm"})
    n = e.paint_add_layer("arm", {"name": "base", "channels": {"roughness": {"value": 0.2}}})["node"]
    p, nn, _r = _look(e, n)
    body = body_of(e.field("arm"))
    names, a, b, _rad = body.state.bone_rows(posed=False)
    k = list(names).index("lowerarm01.L")
    mid = (a[k] + b[k]) / 2
    i = int(np.argmin(((p - mid) ** 2).sum(1)))
    c = p[i]
    t = np.cross(nn[i], [0.3, 0.8, 0.5])
    t /= np.linalg.norm(t)
    tools = {"stroke": lambda: e.paint_stroke("arm", [c.tolist()], 0.012, roughness=0.9, hardness=0.95),
             "path": lambda: e.paint_path("arm", [(c - 0.02 * t).tolist(), (c + 0.02 * t).tolist()], 0.006, channels={"roughness": 0.9}),
             "fill": lambda: e.paint_fill_region("arm", c.tolist(), by="flat", angle=25.0, channels={"roughness": 0.9})}  # fmt: skip
    for name, put in tools.items():
        e.set_node_param("arm", "pose", "{}")
        put()
        mean = []
        for pose in ("{}", '{"lowerarm01.L": [0, 60, 0]}'):
            e.set_node_param("arm", "pose", pose)
            q, _m, r = _look(e, n)
            state = body_of(e.field("arm")).state
            rest = Frames.capture(state, "skin").map(state, q, to_rest=True)
            on = r > 0.55
            mean.append(rest[on])
        d = cKDTree(mean[0]).query(mean[1])[0]
        assert len(mean[0]) > 20 and np.quantile(d, 0.95) < 0.006, name
        back = cKDTree(mean[1]).query(mean[0])[0]
        assert np.quantile(back, 0.95) < 0.006, name  # none of it lost
        e.paint_remove_layer("arm", -1)


@pytest.mark.parametrize("brush", ["smudge", "soften", "clone"])
def test_a_stroke_along_the_mirror_line_is_laid_down_once(brush):
    looks = []
    for mirror in ("", "y"):
        e, n = _scene()
        e.paint_stroke("it", [[-0.03, 0, 0.05], [0.03, 0, 0.05]], 0.012, brush=brush, strength=0.5, mirror=mirror,
                       **({"source": [0.03, 0.02, 0.05]} if brush == "clone" else {}))  # fmt: skip
        looks.append(_look(e, n)[2])
    if brush == "clone":  # its mirror image copies from the other side: the same here, both sources are alike
        assert np.abs(looks[0] - looks[1]).max() < 0.02
    else:
        assert np.abs(looks[0] - looks[1]).max() < 1e-6


def test_t1_smudge_and_clone_show_no_brick_edges():
    """Paint that only changes along x stays so, whichever brick a sample is in: neighbours across y agree."""
    from scipy.spatial import cKDTree

    for brush, more in (("smudge", {}), ("clone", {"source": [-0.03, 0, 0.05]})):
        e, n = _scene()
        e.paint_stroke("it", [[-0.02, 0, 0.05], [0.02, 0, 0.05]], 0.02, brush=brush, hardness=0.5, strength=0.8, **more)
        p, nn, r = _look(e, n)
        tile_n = 8 * 8
        top = (nn[:, 2] > 0.99) & (np.abs(p[:, 0]) < 0.045) & (np.abs(p[:, 1]) < 0.045)
        q, v = p[top], r[top]
        tile = np.arange(len(p))[top] // tile_n  # a tile's samples are next to each other
        d, i = cKDTree(q).query(q, k=9)
        near = np.median(d[:, 1])  # one sample apart
        pair = (d > 0) & (d < 1.2 * near) & (np.abs(q[i][..., 0] - q[:, None, 0]) < 0.2 * near)
        step, over = np.abs(v[i] - v[:, None]), tile[i] != tile[:, None]
        inside, across = step[pair & ~over], step[pair & over]
        assert len(across) > 300 and inside.max() > 0.05
        assert across.max() < 1.2 * inside.max() and np.quantile(across, 0.99) < 1.2 * np.quantile(inside, 0.99) + 0.02, brush


def test_a_path_goes_along_its_points_on_the_surface_and_can_be_edited():
    e, n = _scene("field_sphere", radius=0.05)
    a = [0.05, 0.0, 0.0]
    b = [0.0, 0.05, 0.0]
    e.paint_path("it", [a, b], 0.004, channels={"roughness": 1.0}, hardness=0.95, smooth=False)
    p, _nn, now = _look(e, n)
    on = (np.abs(p[:, 2]) < 0.002) & (p[:, 0] > 0.002) & (p[:, 1] > 0.002)  # the arc between them, not the chord under it
    assert now[on].min() > 0.95 and now[np.abs(p[:, 2]) > 0.008].max() < 0.81
    ly = e.paint_layers("it")["layers"][-1]
    assert e.scene.graph["nodes"][ly["node"]]["type"] == "paint_path"
    e.paint_set_path("it", -1, {"points": [a, [0.0, 0.0, 0.05]], "radius": 0.006})
    assert e.paint_layers("it")["layers"][-1]["node"] == ly["node"]
    p, _nn, now = _look(e, n)
    assert now[(np.abs(p[:, 1]) < 0.002) & (p[:, 0] > 0.002) & (p[:, 2] > 0.002)].min() > 0.95
    with pytest.raises(CommandError, match="not a path"):
        e.paint_set_path("it", 0, {"radius": 0.01})


def test_t3_a_region_fill_takes_exactly_its_face():
    e, n = _scene("field_cylinder")
    size = e.scene.graph["nodes"]["it"]["params"]
    lo, hi = (np.asarray(v) for v in e.field("it").bounds())
    e.paint_fill_region("it", [0.0, 0.0, float(hi[2])], by="flat", channels={"metal": 1.0, "roughness": 1.0})
    p, nn, now = _look(e, n)
    cap = nn[:, 2] > 0.95
    side = np.abs(nn[:, 2]) < 0.5
    assert now[cap].mean() > 0.99 and now[side].max() < 0.81 and now[nn[:, 2] < -0.95].max() < 0.81, size
    e.undo()
    e.paint_fill_region("it", [float(hi[0]), 0.0, 0.5 * float(lo[2] + hi[2])], by="angle", angle=25.0, channels={"roughness": 1.0})
    p, nn, now = _look(e, n)
    assert now[side].mean() > 0.99 and now[np.abs(nn[:, 2]) > 0.95].mean() < 0.81  # round the whole side, not the caps
    e.undo()
    e.paint_fill_region("it", [0, 0, float(hi[2])], by="connected", channels={"roughness": 1.0})
    p, nn, now = _look(e, n)
    assert now[np.abs(nn).sum(1) > 0].min() > 0.99  # (a tile's corner texel past the surface has no normal)


def test_radial_copies_and_a_duplicate():
    e, n = _scene("field_sphere", radius=0.05)
    e.paint_stroke("it", [[0.05, 0, 0]], 0.006, roughness=1.0, hardness=0.95, radial={"count": 5, "axis": "z"})
    p, _nn, now = _look(e, n)
    for k in range(5):
        c = 0.05 * np.array([np.cos(2 * np.pi * k / 5), np.sin(2 * np.pi * k / 5), 0])
        assert now[np.linalg.norm(p - c, axis=1) < 0.004].min() > 0.95
    assert e.paint_duplicate_layer("it", 1)["index"] == 2
    ls = e.paint_layers("it")["layers"]
    assert len(ls) == 4 and ls[2]["name"] == "blue copy" and ls[2]["node"] != ls[1]["node"]


def test_wrong_asks_say_what_is_wrong():
    e, _n = _scene()
    for kw, word in (({"brush": "smear"}, "brush is"), ({"brush": "clone"}, "source"), ({"brush": "smudge", "color": RED}, "touch"),
                     ({"brush": "smudge", "touch": ["shine"]}, "touch"), ({"roughness": 1.0, "radial": {"count": 0}}, "radial"),
                     ({"brush": "soften", "strength": 2.0}, "strength")):
        with pytest.raises(CommandError, match=word):
            e.paint_stroke("it", [[0, 0, 0.05]], 0.01, **kw)


def test_kept_strokes_give_what_a_replay_from_the_start_gives():
    """Random strokes, undos, hidden layers and edits under a smudge: what is kept between cooks never shows."""
    from orrunfx.core.import_nodes import textured_parts
    from orrunfx.paint import node as PN

    def tiles():
        return {k: np.asarray(v).copy() for k, v in textured_parts(e.field(n))[0][0].levels[0].tiles.items()}

    e, n = _scene()
    r = np.random.default_rng(3)
    for name in ("one", "two"):
        e.paint_add_layer("it", {"kind": "paint", "name": name})
    for k in range(60):
        a = r.uniform(-0.04, 0.04, 2)
        seg = [[*a, 0.05], [*(a + r.uniform(-0.015, 0.015, 2)), 0.05]]
        what = int(r.integers(10))
        if what < 3:
            e.paint_stroke("it", seg, 0.005, roughness=float(r.random()), layer=int(r.integers(2, 4)))
        elif what < 7:
            e.paint_stroke("it", seg, 0.006, brush=["smudge", "soften"][what % 2], layer=int(r.integers(2, 4)))
        elif what == 7:
            e.undo()
        elif what == 8:
            i = int(r.integers(2, 4))
            e.paint_set_layer("it", i, {"enabled": not e.paint_layers("it")["layers"][i].get("enabled", True)})
        else:
            e.paint_erase("it", seg, 0.005, int(r.integers(2, 4)))
        got = tiles()
        if k % 6 == 5:
            keep = PN._DONE[:], PN._SAMPLES[:]
            PN._DONE.clear()
            PN._SAMPLES.clear()
            e.set_node_param(n, "detail", 8)
            whole = tiles()
            e.undo()
            PN._DONE[:], PN._SAMPLES[:] = keep
            assert all(np.array_equal(got[c], whole[c]) for c in whole), k


def test_every_paint_command_is_a_command():
    """A method that is not in PAINT_COMMANDS is not an undo step, and neither agents nor the window hear of it."""
    from orrunfx.paint import commands as C

    made = {k for k in vars(C.PaintCommands) if k.startswith("paint_")}
    assert made == set(C.PAINT_COMMANDS)
    assert set(C.PAINT_READS) <= made


def test_t2_a_path_drawn_on_a_bent_arm_lies_where_it_was_drawn():
    e = Engine()
    e.create_node("character_body", "arm", {"template": "arm", "pose": '{"lowerarm01.L": [0, 60, 0]}'})
    n = e.paint_add_layer("arm", {"name": "base", "channels": {"roughness": {"value": 0.2}}})["node"]
    from orrunfx.core.sculpt_nodes import body_of

    names, a, b, _rad = body_of(e.field("arm")).state.bone_rows(posed=True)
    k = list(names).index("lowerarm01.L")
    p, nn, _r = _look(e, n)
    i = int(np.argmin(((p - (a[k] + b[k]) / 2) ** 2).sum(1)))
    t = np.cross(nn[i], [0.3, 0.8, 0.5])
    t *= 0.02 / np.linalg.norm(t)
    e.paint_path("arm", [(p[i] - t).tolist(), (p[i] + t).tolist()], 0.006, channels={"roughness": 0.9})
    for _ in range(2):
        q, _m, r = _look(e, n)
        on = q[r > 0.55]
        assert len(on) > 20 and np.linalg.norm(on - p[i], axis=1).max() < 0.035
        e.paint_set_path("arm", -1, {"points": [(p[i] - t).tolist(), (p[i] + t).tolist()]})


def test_t1_clone_lays_down_no_more_than_its_strength():
    from orrunfx.paint.pickup import play

    x, y = (v.ravel() for v in np.meshgrid(np.linspace(-0.1, 0.1, 101), np.linspace(-0.1, 0.1, 101)))

    class Flat:
        positions, normals = np.stack([x, y, 0 * x], 1), np.tile([0.0, 0.0, 1.0], (len(x), 1))
        median_radius = 0.001

        def __len__(self):
            return len(x)

    s = Flat()
    look = {"roughness": (s.positions[:, 0] > 0).astype(float)[:, None]}
    d = np.array([[-0.05 + 0.002 * k, 0.0, 0.0, 0.01, 1.0, 1.0] for k in range(10)])
    src = d.copy()
    src[:, 0] += 0.1
    _c, out = play(s, "clone", d, src, 0.3, look)
    assert abs(out["roughness"].max() - 1.0) < 1e-9
    at = np.linalg.norm(s.positions - [-0.04, 0.0, 0.0], axis=1).argmin()
    assert abs(out["roughness"][at, 0] - 0.3) < 0.02


def test_t2_painting_again_after_a_smudge_uses_the_last_paint():
    e = Engine()
    e.create_node("field_box", "it", {"size": [0.1, 0.1, 0.1]})
    a, b = [0.0, 0.0, 0.05], [0.01, 0.0, 0.05]
    e.paint_stroke("it", [a], 0.01, color=[1.0, 0.0, 0.0])
    e.paint_stroke("it", [a, b], 0.01, brush="smudge", layer=0)
    e.paint_stroke("it", [b], 0.01, layer=0)
    st = e.paint_layers("it")["layers"][0]["strokes"]
    assert st[-1]["channels"] == st[0]["channels"]


def test_t2_a_stroke_does_not_turn_a_path_into_strokes():
    e = Engine()
    e.create_node("field_box", "it", {"size": [0.1, 0.1, 0.1]})
    e.paint_path("it", [[0.0, 0.0, 0.05], [0.01, 0.0, 0.05]], 0.004, channels={"roughness": 1.0})
    for kw in ({"color": [1.0, 0.0, 0.0]}, {"erase": True}, {"brush": "smudge"}):
        with pytest.raises(CommandError, match="is a path"):
            e.paint_stroke("it", [[0.0, 0.0, 0.05], [0.01, 0.0, 0.05]], 0.01, layer=0, **kw)
    e.paint_set_path("it", 0, {"radius": 0.01})


def _as_new(e, node):
    """The painted texels now, and those of a cook with nothing kept from before."""
    from orrunfx.core.import_nodes import textured_parts
    from orrunfx.paint import node as PN
    from orrunfx.paint.surface import BrickSamples

    def texels():
        b = BrickSamples([(textured_parts(e.field(node))[0][0], np.eye(3, 4))]).base()
        return np.concatenate([b["albedo"], b["roughness"].reshape(-1, 1)], 1)

    now, keep = texels(), (PN._DONE[:], PN._SAMPLES[:])
    PN._DONE.clear()
    PN._SAMPLES.clear()
    e.set_node_param(node, "detail", 8)  # another key: cooked again, from nothing
    want = texels()
    e.undo()
    PN._DONE[:], PN._SAMPLES[:] = keep
    return now, want


def _line(r):
    a = r.uniform(-0.04, 0.04, 2)
    return [[float(a[0]), float(a[1]), 0.05], [float(a[0]) + 0.008, float(a[1]), 0.05]]


@pytest.mark.parametrize("seed", range(4))
def test_nothing_of_a_layer_stays_when_layers_come_go_and_move(seed):
    """Strokes with layers added, removed, moved and undone under them, and a filter on top: always as a clean cook."""
    r = np.random.default_rng(seed)
    e, n = _scene()
    e.paint_add_layer("it", {"kind": "paint", "name": "a", "strokes": []})
    if seed % 2:
        e.paint_add_filter("it", "blur", {"size": 0.002})
    for _ in range(5):
        e.paint_stroke("it", _line(r), 0.006, roughness=float(r.random()), layer=2)
    _look(e, n)
    for _step in range(12):
        ls = e.paint_layers("it")["layers"]
        paint = [i for i, d in enumerate(ls) if d.get("kind") == "paint"]
        k = int(r.integers(6))
        if k == 0 or not paint:
            e.paint_add_layer("it", {"kind": "paint", "name": "a", "strokes": []}, index=int(r.integers(len(ls) + 1)))
        elif k == 1 and len(paint) > 1:
            e.paint_remove_layer("it", int(r.choice(paint)))
        elif k == 2:
            e.paint_move_layer("it", int(r.choice(paint)), int(r.integers(len(ls))))
        elif k == 3:
            e.undo()
        else:
            e.paint_stroke("it", _line(r), 0.006, roughness=float(r.random()), layer=int(r.choice(paint)))
        now, want = _as_new(e, n)
        assert np.abs(now - want).max() < 1.5 / 255, k


def test_a_removed_layer_leaves_nothing_in_the_one_that_took_its_place():
    e = Engine()
    e.create_node("field_sphere", "it", {"radius": 0.05})
    up = [[0.0, 0.0, 0.05], [0.004, 0.0, 0.05]]
    n = e.paint_stroke("it", up, 0.01, roughness=0.9)["node"]
    e.set_node_param(n, "resolution", 64)
    for k in range(4):
        e.paint_stroke("it", up, 0.01, roughness=0.1 * k, layer=0)
    _look(e, n)
    e.paint_add_layer("it", {"kind": "paint", "name": "new", "strokes": []}, index=0)
    _look(e, n)
    e.paint_stroke("it", [[0.0, 0.0, -0.05]], 0.01, roughness=0.7, layer=0)
    _look(e, n)
    e.paint_remove_layer("it", 1)
    now, want = _as_new(e, n)
    assert np.abs(now - want).max() < 1.5 / 255


def test_an_image_put_in_and_taken_out_leaves_nothing_under_a_filter(tmp_path):
    from orrunfx.terrain.images import write_png

    f = write_png(tmp_path / "a.png", np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8))
    e, n = _scene()
    e.paint_add_filter("it", "blur", {"size": 0.003})
    e.paint_stroke("it", [[0.0, 0.0, 0.05]], 0.006, roughness=0.9)
    e.paint_move_layer("it", 3, 2)
    _look(e, n)
    e.paint_set_layer("it", 1, {"channels": {"roughness": {"triplanar": {"image": str(f), "scale": 0.05}}}})
    _look(e, n)
    e.undo()
    _look(e, n)
    e.paint_stroke("it", [[0.02, 0.01, 0.05]], 0.006, roughness=0.1, layer=2)
    now, want = _as_new(e, n)
    assert np.abs(now - want).max() < 1.5 / 255


def test_a_whole_cook_gives_its_gpu_memory_back_before_the_next_stroke(monkeypatch):
    from orrunfx.paint import gpu as PG
    from orrunfx.paint import node as PN

    e, n = _scene()
    PN._DONE.clear()
    PN._SAMPLES.clear()
    monkeypatch.setattr(PG, "KEEP_BYTES", 1 << 20)
    left = []
    settle = PG.PaintGpu.settle
    monkeypatch.setattr(PG.PaintGpu, "settle", lambda self, most=0: (settle(self, most), left.append(self._made))[0])
    e.set_node_param(n, "resolution", 72)  # not cooked before
    e.field(n)
    assert left[-1] == 0 and max(left) <= 1 << 20 and len(left) > 5
