# SPDX-License-Identifier: GPL-3.0-or-later
"""Skin tone, marks, peoples and the nodes that carry them (docs/plans/skin-traits.md, A2 to A9)."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pytest

from orrunfx.character import peoples as PE
from orrunfx.character import skin_body as SB
from orrunfx.character import skin_nodes as SN
from orrunfx.character import skin_optics as SO
from orrunfx.character import skin_recipe as R
from orrunfx.core import nodegraph as G
from orrunfx.core.commands import CommandError, Engine



@pytest.fixture(scope="module", autouse=True)
def folders(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    d = tmp_path_factory.mktemp("skin")
    mp.setenv("ORRUNFX_CHARACTER_DIR", str(d / "characters"))
    mp.setenv("ORRUNFX_PEOPLES_DIR", str(d / "peoples"))
    mp.setenv("ORRUNFX_SKIN_CACHE", str(d / "cache"))
    yield d
    mp.undo()


@pytest.fixture(scope="module")
def ref():
    return SB.reference()


@pytest.fixture(scope="module")
def body():
    """(package, one in seven of its smooth skin's triangles as points ``values`` reads)."""
    from splatchar.grown.creator import random_genome
    from splatchar.package import read_character

    from orrunfx.character.creator_commands import build_package

    p = build_package("body", random_genome(3, 0.5))
    src = SB.source_of(read_character(p))
    s, face = src.surface, np.arange(0, len(src.surface.faces), 7)
    third = np.full((len(face), 3), 1 / 3)
    n = np.einsum("mk,mkc->mc", third, src.vertex_normals[s.faces[face]])
    c = s.points[s.faces[face]].mean(1)
    return p, SB._points(src, c, n, R.part_weights(src, src.probe(c, face, third), n, SB.nails(src)), None)


def mark(kind: str, **p) -> R.Layer:
    return R.Layer(kind, {**R.MARK[kind], **p})


def tone(part="whole body", **p) -> R.Layer:
    return R.Layer("tone", {**R.TONE, "unevenness": 0.0, "veins": 0.0, "tan": 0.0, **p}, part)


# -- tone ----------------------------------------------------------------------------------------------------------------
def test_tone_runs_in_even_steps_from_the_lightest_to_the_darkest():
    light = np.array([SO.lab(R.tone_values(t))[0] for t in np.linspace(0, 1, 11)])
    assert light[0] == pytest.approx(74, abs=0.5) and light[-1] == pytest.approx(20, abs=0.5)
    assert np.allclose(np.diff(light), -5.4, atol=1.0)
    for t in (0.1, 0.5, 0.9):
        assert R.tone_of(R.tone_values(t)) == pytest.approx(t, abs=0.01)


def test_undertone_and_redness_turn_the_hue():
    cool, warm = (SO.lab(R.tone_values(0.3, u)) for u in (-1, 1))
    assert warm[2] > cool[2] or warm[1] > cool[1]
    assert SO.lab(R.tone_values(0.3, 0, 2.0))[1] > SO.lab(R.tone_values(0.3, 0, 0.5))[1] + 2


def test_palms_stay_light_on_dark_skin(body):
    _p, at = body
    palm, back = at.weights["palm"] > 0.95, (at.weights["arm"] > 0.95) & (at.weights["hand"] < 0.05)
    for t, least in ((0.1, -8), (0.85, 12)):
        v = R.values(R.Skin((tone(tone=t),)), at).v[:, :6]
        light = [np.median(SO.lab(v[np.nonzero(on)[0][:500]])[:, 0]) for on in (palm, back)]
        assert light[0] - light[1] > least, t


@pytest.mark.parametrize("part", ["face", "nose", "hands", "palms", "legs", "elbows", "lips"])
def test_a_part_changes_itself_and_nothing_else(body, part):
    _p, at = body
    a = R.values(R.Skin((tone(tone=0.2),)), at).v
    b = R.values(R.Skin((tone(tone=0.2), tone(part, tone=0.8))), at).v
    w = R.PARTS[part](at.weights)
    much = w > 0.9 * w.max()
    assert w.max() > 0.9 and np.array_equal(a[w == 0], b[w == 0]) and (b[much, 0] > 1.05 * a[much, 0]).all()


def test_every_part_is_somewhere(ref):
    for k, f in R.PARTS.items():
        w = f(ref.weights)
        assert w.min() >= 0 and w.max() <= 1 + 1e-9 and w.max() > 0.99 and (w * ref.area).sum() > 1e-5, k


# -- marks -----------------------------------------------------------------------------------------------------------------
def test_a_count_is_a_count(ref):
    for kind in ("moles", "age spots"):
        for n in (1, 28, 700):
            assert len(R.place(mark(kind, count=n), ref)) == n
    assert 12 <= R.MARK["moles"]["count"] <= 58  # what whole-body counts of adults find
    assert len(R.place(mark("moles", count=0), ref)) == 0


def test_more_marks_keep_the_ones_there(ref):
    few, many = (R.place(mark("freckles", density=d), ref) for d in (0.5, 3.0))
    assert len(many) > 4 * len(few) > 0
    assert np.array_equal(many.face[: len(few)], few.face) and np.array_equal(many.radius[: len(few)], few.radius)
    other = R.place(mark("freckles", density=0.5, seed=1), ref)
    assert not np.array_equal(other.face, few.face)


def test_marks_keep_to_their_part_and_off_the_palms(ref):
    on = R.place(R.Layer("moles", {**R.MARK["moles"], "count": 200}, "face"), ref)
    assert (R.PARTS["face"](ref.weights)[on.face] > 0).all()
    anywhere = R.place(mark("moles", count=2000), ref)
    assert (ref.weights["palm"][anywhere.face] < 1).all()


def test_marks_show_on_every_tone(body):
    """Each mark is darker than the skin round it, on light and on dark skin."""
    _p, at = body
    for t in (0.05, 0.5, 0.9):
        plain = R.Skin((tone(tone=t),))
        for kind in R.MARKS:
            many = {"density": 40.0} if kind == "freckles" else {"count": 4000}
            a = R.values(plain, at)
            b = R.values(plain.with_layer(mark(kind, size=8.0, variation=0.0, **many)), at)
            hit = np.nonzero(b.v[:, 0] * b.v[:, 4] > 1.5 * a.v[:, 0] * a.v[:, 4])[0][:500]
            assert len(hit), (kind, t)
            assert (SO.lab(b.v[hit, :6])[:, 0] < SO.lab(a.v[hit, :6])[:, 0] - 0.5).all(), (kind, t)


# -- peoples -------------------------------------------------------------------------------------------------------------
def test_the_peoples_files_are_sound():
    names = PE.names()
    assert {"african", "east_asian", "european", "middle_eastern", "south_asian", "southeast_asian", "human", "elf", "orc"} <= set(names)
    for n in names:
        d = PE.load(n)
        assert d["label"] and d["note"], n
        for s in range(20):
            PE.skin_of(PE.draw(d, s), s, 60.0)


def test_a_blend_lies_between_and_a_seed_is_one_person():
    a, b = PE.load("african"), PE.load("elf")
    mid = PE.blend([(a, 1.0), (b, 1.0)])
    for k in PE.SPREADS:
        lo, hi = sorted((a[k]["mean"], b[k]["mean"]))
        assert lo <= mid[k]["mean"] <= hi
    assert PE.draw_mix([("elf", 1.0), ("orc", 2.0)], 5) == PE.draw_mix([("elf", 2.0), ("orc", 4.0)], 5)
    assert PE.draw(a, 1) != PE.draw(a, 2)
    assert PE.draw(a, 1, 0.0) == {**PE.draw(a, 2, 0.0)}
    only = PE.draw_mix([("orc", 1.0), ("elf", 0.0)], 3)
    assert {**only, **PE.draw(PE.blend([(PE.load("orc"), 1.0)]), 3)} == only


def test_a_people_of_ones_own(folders):
    d = json.loads((PE.HERE / "elf.json").read_text())
    d["label"], d["tone"]["mean"] = "Dark elf", 0.8
    e = Engine()
    got = e.save_people("dark_elf", d)
    assert got["file"].startswith(str(folders))
    assert e.list_peoples()["peoples"]["dark_elf"]["own"] is True
    for name, broken in (("../x", d), ("Bad Name", d), ("x", {**d, "tone": 3}), ("x", {**d, "eyes": []}), ("x", {**d, "shape": {"tail": [1, 1]}})):
        with pytest.raises(CommandError):
            e.save_people(name, broken)
    (PE.peoples_dir() / "torn.json").write_text("{")
    assert "torn" in e.list_peoples()["errors"]
    (PE.peoples_dir() / "torn.json").unlink()


# -- nodes ----------------------------------------------------------------------------------------------------------------
def chain(*steps, **out) -> G.Graph:
    g = G.Graph({"version": 1, "nodes": {}, "links": []})
    last = None
    for i, (kind, p) in enumerate([*steps, ("skin_output", {"character": "a", **out})]):
        k = g.add_node(kind, f"n{i}", p)
        if last:
            g.connect(last, "skin", k, "skin")
        last = k
    return g


def test_a_later_node_overrides_a_people():
    g = chain(("skin_people", {"people_1": "european"}), ("skin_tone", {"tone": 0.9}), ("skin_eyes", {"colour": [0, 1, 0]}))
    got = SN.worn(g.data, ["a", "b"])
    assert set(got) == {"a"}
    s = got["a"].skin
    assert s.layers[-1].p["tone"] == 0.9 and tuple(s.eyes["colour"]) == (0, 1, 0) and s.hair == dict(PE.draw_mix([("european", 1)], 0)["hair"])


def test_one_skin_for_many_and_everyone_different():
    g = chain(("skin_people", {"people_1": "human"}), character="crowd*, a")
    names = ["a", "crowd1", "crowd2", "hero"]
    same = SN.worn(g.data, names)
    assert set(same) == {"a", "crowd1", "crowd2"} and same["a"].skin == same["crowd1"].skin
    g.set_param("n1", "each", True)
    each = SN.worn(g.data, names)
    assert len({w.skin.who["tone"] for w in each.values()}) == 3
    assert SN.worn(g.data, names)["a"].skin == each["a"].skin
    lone = g.add_node("skin_output", "own", {"character": "a"})  # the node that dresses the fewest wins
    g.connect("n0", "skin", lone, "skin")
    assert SN.worn(g.data, names)["a"].node == "own"


def test_what_is_wrong_is_said():
    got = SN.worn(chain(("skin_people", {"people_1": "martian"})).data, ["a"])["a"]
    assert isinstance(got, G.GraphError) and "martian" in str(got) and "elf" in str(got)


def test_a_mask_places_and_keyframes_move(ref):
    g = chain(("skin_tone", {"tone": 0.2}), ("skin_tone", {"tone": 0.9}))
    v = g.add_node("value_noise", "v", {})
    g.connect(v, g.type_of(v).outputs[0].name, "n1", "mask")
    a = SN.worn(g.data, ["a"])["a"]
    assert a.skin.masked and a.extra
    g.set_param("v", "scale", 9.0)
    assert SN.worn(g.data, ["a"])["a"].extra != a.extra
    g.set_keyframe("n0", "tone", 0.0, 0.1)
    g.set_keyframe("n0", "tone", 24.0, 0.7)
    late = SN.worn(g.data, ["a"], 24.0)["a"].skin
    assert late.layers[0].p["tone"] == pytest.approx(0.7) and a.skin.layers[0].p["tone"] == 0.2


def test_skin_nodes_never_touch_a_simulation():
    from orrunfx.camera.nodes import without

    g = chain(("skin_people", {}), ("skin_tone", {}))
    assert without(g.data)["nodes"] == {}
    h = g.add_node("hair_colour", "h", {})
    g.connect("n0", "skin", h, "skin")
    assert set(without(g.data)["nodes"]) == {"n0", "h"}  # what a groom reads stays, with what it hangs on


def test_hair_colour_reads_the_skin():
    from orrunfx.core.geometry import Geometry

    fibres = Geometry.from_polys(np.array([[0, 0, 0], [0, 0, 1.0], [1, 0, 0], [1, 0, 1.0]]), [[0, 1], [2, 3]], closed=False)
    cook = G.NODE_TYPES["hair_colour"].cook
    p = {**G.NODE_TYPES["hair_colour"].defaults, "random_colour": 0.0}
    ctx = type("C", (), {"node_id": "h"})
    own = cook(ctx, {"fibres": fibres}, p)["fibres"]
    skin = R.Skin(hair={"melanin": 0.95, "redness": 0.1})
    dark = cook(ctx, {"fibres": fibres, "skin": skin}, p)["fibres"]
    assert np.allclose(own.attrib("prim", "melanin"), 0.5) and np.allclose(dark.attrib("prim", "melanin"), 0.95)
    assert dark.attrib("point", "Cd").mean() < own.attrib("point", "Cd").mean()
    assert not fibres.has_attrib("prim", "melanin")
    grey = cook(ctx, {"fibres": fibres, "skin": skin}, {**p, "grey": 1.0})["fibres"]
    assert grey.attrib("prim", "melanin").max() < 0.05


# -- characters --------------------------------------------------------------------------------------------------------------
def test_new_characters_wear_a_skin_and_one_undo_takes_it_back(tmp_path):
    e = Engine()
    nodes, steps = len(e.scene.graph["nodes"]), len(e._undo)
    e.new_character("hero", seed=4, people={"elf": 1, "european": 1})
    assert len(e._undo) == steps + 1
    s = e.character_skin("hero")
    val = {r["id"]: r["value"] for r in s["sliders"]}
    assert s["node"] and not s["shared_with"] and all(r["node"] for r in s["sliders"])
    e.set_character_skin("hero", {"tone": 0.7, "moles": 12, "eye_colour": [0.1, 0.5, 0.1]})
    now = {r["id"]: r["value"] for r in e.character_skin("hero")["sliders"]}
    assert now == {**val, "tone": 0.7, "moles": 12, "eye_colour": [0.1, 0.5, 0.1]}
    g = e.scene.graph["nodes"]
    assert [n["params"]["tone"] for n in g.values() if n["type"] == "skin_tone"] == [0.7]  # the slider is the node's
    e.save_scene(str(tmp_path / "s.orrun"))
    other = Engine()
    other.load_scene(str(tmp_path / "s.orrun"))
    assert {r["id"]: r["value"] for r in other.character_skin("hero")["sliders"]} == now
    e.undo()
    assert {r["id"]: r["value"] for r in e.character_skin("hero")["sliders"]} == val
    e.undo()
    assert len(e.scene.graph["nodes"]) == nodes and not e.scene.characters
    for bad in ({}, {"tone": 2.0}, {"tone": "x"}, {"horns": 1}, {"eye_colour": [1, 2]}):
        e.new_character("x", people="") if not e.scene.characters else None
        with pytest.raises(CommandError):
            e.set_character_skin("x", bad)
    with pytest.raises(CommandError, match="martian"):
        e.new_character("y", people="martian")
    assert [c.name for c in e.scene.characters] == ["x"]


def test_a_batch_shares_its_nodes_until_one_is_changed():
    e = Engine()
    e.create_character_batch(3, "bg", seed=2, people={"orc": 1})
    assert sum(n["type"].startswith("skin_") for n in e.scene.graph["nodes"].values()) == 2
    before = {n: e._worn(n)[2].skin for n in ("bg1", "bg2", "bg3")}
    assert len({s.who["tone"] for s in before.values()}) == 3
    e.set_character_skin("bg2", {"moles": 3})
    after = {n: e._worn(n)[2].skin for n in before}
    assert after["bg1"] == before["bg1"] and after["bg3"] == before["bg3"] and not e._worn("bg2")[1]
    assert after["bg2"].layers[0] == before["bg2"].layers[0] and after["bg2"].layers[-1].p["count"] == 3


def test_a_published_package_carries_its_skin(tmp_path):
    e = Engine()
    e.new_character("hero", people="orc", seed=1)
    p = e.publish_character("hero", str(tmp_path))["package"]
    other = Engine()
    other.create_object("character", "guest", package=p)
    skin = other._worn("guest")
    assert skin == ("", [], None)
    from orrunfx.character.skin_look import looks

    look = looks(other)["guest"]
    assert look.on.skin.key() == e._worn("hero")[2].skin.key()
    assert len(pickle.dumps(look)) < 20_000
    assert {r["id"]: r["value"] for r in other.character_skin("guest")["sliders"]}["pigment"] > 0


def test_the_live_view_shows_the_tone_and_old_characters_stay_as_they_were():
    from orrunfx.core import character_view as CV

    e = Engine()
    e.new_character("dark", people="", position=[0, 0, 0])
    e.build()
    assert "look" not in CV.gather(e)["dark"] and "look_error" not in CV.gather(e)["dark"]
    e.set_character_skin("dark", {"tone": 0.85})
    if e.sim is None:
        e.build()
    entry = CV.gather(e)["dark"]
    rgb = entry["look"].rgb
    assert rgb.shape == (len(entry["mesh"]["points"]), 3) and rgb.dtype == np.uint8
    e.set_character_skin("dark", {"tone": 0.05})
    assert CV.gather(e)["dark"]["look"].rgb.mean() > rgb.mean() + 60


def test_the_store_holds_what_was_asked(body):
    """A coarse bake: the skin's tiles are the recipe's values, an unchanged skin comes from the cache, and a cache that
    lost its files is baked again."""
    import shutil

    b = SB.SkinBody(body[0], 4.0)
    skin = R.Skin((tone(tone=0.6),))
    st = b.store(skin)
    want = R.values(skin, b.shape()[1]).v
    epi = np.asarray(st.tile_channels["skin_epi"].default, float)
    assert np.allclose(epi, np.median(want[:, [R.NAMES.index(c) for c in SB.CHANNELS["skin_epi"]]], 0), rtol=1e-3)
    assert "colour" not in st.tile_channels
    # what a renderer reads, the bricks alone, is open in front of the eyes and closed beside them
    assert not st.layers
    from orrunfx.character.stores import EYE_R, SIDES, eye_frame

    for side in SIDES:
        xf = eye_frame(b.src, side)
        for x, free in ((0.0, True), (0.022, False)):
            q = np.stack([np.full(40, x), np.zeros(40), np.linspace(EYE_R - 0.002 if free else -0.01, 0.03, 40)], 1) @ xf[:, :3].T + xf[:, 3]
            assert (st.distance(q).min() > 0) == free, (side, x)
    green = b.store(skin.with_layer(R.Layer("pigment", {"colour": (0.2, 0.8, 0.2), "strength": 1.0})))
    assert "colour" in green.tile_channels
    key = b.key(skin, 0)
    assert SB.SkinBody(body[0], 4.0).ready(key)
    shutil.rmtree(b.folder)
    again = SB.SkinBody(body[0], 4.0)
    assert not again.ready(key) and len(again.store(skin).levels[0]) == len(st.levels[0])


def test_eyes_have_the_colour_asked():
    from orrunfx.character import skin_eyes as SE
    from orrunfx.character import stores as S

    z = S._limbus_z()
    q = np.array([[0.004, 0, z], [0, 0, z], [0.0, 0, -S.EYE_R]])
    c = SE.iris(q, (0.1, 0.4, 0.1), (0.8, 0.8, 0.8), 3.6)
    assert c[0, 1] > 2 * c[0, 0] and c[1].max() < 0.01 and c[2].min() > 0.5
    assert SE.iris(np.array([[0.0025, 0, z]]), (0.1, 0.4, 0.1), (1, 1, 1), 7.0).max() < 0.01  # a wide pupil


# -- a people's details and curl -----------------------------------------------------------------------------------------
def test_an_orc_is_blotchy_with_pale_palms_and_dark_lips(body):
    _p, at = body
    who = PE.draw_mix([("orc", 1)], 3)
    got = R.values(PE.skin_of(who), at).pigment
    green = got[:, 1] / np.maximum(got[:, 0], 1e-3)
    assert np.median(green) > 1.3  # green, not grey
    dark = got.mean(1)
    trunk, palm, lips = (dark[R.PARTS[k](at.weights) > 0.9] for k in ("torso", "palms", "lips"))
    assert trunk.std() > 0.1 * trunk.mean() and palm.mean() > trunk.mean() + 0.1 and lips.mean() < trunk.mean()


def test_details_go_with_the_pigment_they_belong_to(body):
    _p, at = body
    skin = PE.skin_of(PE.draw_mix([("orc", 1)], 3))
    off = skin.with_layer(R.Layer("pigment", {**R.PIGMENT, "strength": 0.0}), over=False)
    assert np.allclose(R.values(off, at).pigment, 1.0)
    blue = skin.with_layer(R.Layer("pigment", {**R.PIGMENT, "colour": (0.2, 0.3, 0.8)}), over=False)
    got = R.values(blue, at).pigment
    assert got[:, 2].mean() > got[:, 0].mean() and len(blue.layers) == len(skin.layers)


def test_a_new_orc_and_an_applied_one_have_the_details():
    e = Engine()
    e.new_character("a", seed=1, people="orc")
    e.new_character("b", seed=1, people="elf")
    kinds = {n["type"] for n in e.scene.graph["nodes"].values()}
    assert "skin_details" in kinds
    on = SN.worn(e.scene.graph, ["a", "b"])
    n = len(json.loads((PE.HERE / "orc.json").read_text())["details"])
    count = lambda s: sum(bool(y.p.get("detail")) for y in s.skin.layers)  # noqa: E731
    assert count(on["a"]) == n and count(on["b"]) == 0
    e.apply_people("b", "orc", seed=2)
    assert count(SN.worn(e.scene.graph, ["b"])["b"]) == n
    e.set_character_skin("a", {"pigment": 0.0})
    assert SN.worn(e.scene.graph, ["a"])["a"].skin.base("pigment").p["strength"] == 0.0


def test_broken_details_are_refused():
    d = json.loads((PE.HERE / "orc.json").read_text())
    for bad in ({"kind": "horns"}, {"kind": "pigment", "part": "tail"}, {"kind": "pigment", "strength": 7}, {"kind": "shine", "gloss": 1}):
        with pytest.raises(ValueError):
            PE.check({**d, "details": [bad]})
    del d["details"], d["curl"]
    assert PE.check(d)["details"] == [] and PE.check(d)["curl"]["mean"] == 0


def test_curl_keeps_length_root_and_skin():
    from orrunfx.hair.curl import curl, diameter
    from orrunfx.hair.strands import Strands

    n, k = 40, 17
    root = np.stack([np.linspace(0, 0.1, n), np.zeros(n), np.zeros(n)], 1)
    path = root[:, None] + np.linspace(0, 0.12, k)[None, :, None] * [0.0, 0.0, 1.0]
    counts = np.full(n, k, np.int32)
    st = Strands(points=path.reshape(-1, 3).astype(np.float32), counts=counts, width=np.full(n * k, 4e-5, np.float32),
                 normal=np.tile([0, 1, 0], (n * k, 1)).astype(np.float32), kind=np.full(n, "hair", object),
                 root_tri=np.full((n, 3), -1), root_uvw=np.zeros((n, 3), np.float32), ids=np.arange(n))  # fmt: skip
    assert curl(st, 0.0) is st
    reach = []
    for a in (0.3, 0.6, 1.0):
        c = curl(st, a)
        first = c.points[c.offsets[:-1]]
        assert np.allclose(first, root, atol=1e-6)
        assert np.allclose(c.arc_lengths(), 0.12, rtol=0.1)
        assert c.points[:, 1].min() > -1e-6  # never under the skin it grew from
        assert c.points[:, 1].max() < 1.1 * diameter(a)
        reach.append(np.linalg.norm(c.points[c.offsets[1:] - 1] - first, axis=1).mean())
    assert reach[0] > reach[1] > reach[2] > 0.05
    some = curl(st, np.r_[np.zeros(n - 1), 1.0])
    assert np.allclose(some.points[: (n - 1) * k], st.points[: (n - 1) * k], atol=1e-6)


def test_every_tone_reaches_the_face(body):
    _p, at = body
    on = R.PARTS["face"](at.weights) * (1 - at.weights["lips"]) * (1 - at.weights["eyelid"]) * (1 - at.weights["nose"]) > 0.9
    for t in (0.0, 0.3, 0.8, 1.0):
        got = SO.lab(R.values(R.Skin((tone(tone=t),)), at).v[on][:, :6])[:, 0]
        assert abs(np.median(got) - SO.lab(R.tone_values(t))[0]) < 3, t
