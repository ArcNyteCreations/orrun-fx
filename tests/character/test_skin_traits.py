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
    assert sum(n["type"].startswith("skin_") for n in e.scene.graph["nodes"].values()) == 3  # People, Surface, Character Skin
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


def test_curl_keeps_length_root_and_skin(monkeypatch):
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
    whole = curl(st, 1.0)
    monkeypatch.setattr("orrunfx.hair.curl.A_TIME", 500)  # a few fibres at a time makes the same ones
    assert np.array_equal(curl(st, 1.0).points, whole.points) and len(whole.points) > 2000
    monkeypatch.setattr("orrunfx.hair.curl.MAX_TOTAL", 1000)
    with pytest.raises(ValueError, match="need"):
        curl(st, 1.0)
    monkeypatch.undo()
    some = curl(st, np.r_[np.zeros(n - 1), 1.0])
    assert np.allclose(some.points[: (n - 1) * k], st.points[: (n - 1) * k], atol=1e-6)


def test_every_tone_reaches_the_face(body):
    _p, at = body
    on = R.PARTS["face"](at.weights) * (1 - at.weights["lips"]) * (1 - at.weights["eyelid"]) * (1 - at.weights["nose"]) > 0.9
    for t in (0.0, 0.3, 0.8, 1.0):
        got = SO.lab(R.values(R.Skin((tone(tone=t),)), at).v[on][:, :6])[:, 0]
        assert abs(np.median(got) - SO.lab(R.tone_values(t))[0]) < 3, t


# -- what the review found -------------------------------------------------------------------------------------------------
def values(e: Engine, name: str) -> dict:
    return {r["id"]: r["value"] for r in e.character_skin(name)["sliders"]}


def test_a_new_shape_keeps_the_skin_of_a_package(tmp_path):
    from orrunfx.character.skin_look import kept

    e = Engine()
    e.new_character("hero", people="orc", seed=1)
    p = e.publish_character("hero", str(tmp_path))["package"]
    other = Engine()
    other.create_object("character", "guest", package=p)
    other.set_character_sliders("guest", {"height": 1})
    now = other.scene.characters[0].package
    assert now != p and kept(now).key() == kept(p).key()


def test_a_body_with_a_look_of_its_own_keeps_it(monkeypatch):
    from orrunfx.character import skin_look
    from orrunfx.core import character_view as CV

    e = Engine()
    e.new_character("scan", seed=1)
    monkeypatch.setattr(skin_look, "_wearable", lambda *_a: False)
    assert isinstance(skin_look.looks(e)["scan"], skin_look.NotOurs) and CV._skins(e) == {}
    for edit in (lambda: e.set_character_skin("scan", {"tone": 0.5}), lambda: e.apply_people("scan", "elf")):
        with pytest.raises(CommandError, match="its file's skin"):
            edit()


def test_another_people_leaves_nothing_of_the_last_one():
    e = Engine()
    e.create_character_batch(2, "bg", people="orc")
    e.apply_people("bg1", "elf", shape=False)
    skin = e._worn("bg1")[2].skin
    assert len([y for y in skin.layers if y.p.get("detail")]) == len(PE.load("elf")["details"])
    e.apply_people("bg1", "orc", shape=False)
    assert len([y for y in e._worn("bg1")[2].skin.layers if y.p.get("detail")]) == len(PE.load("orc")["details"])


def test_names_of_any_kind_and_a_full_crowd():
    names = [f"a_rather_long_name_for_a_guard_{i}" for i in range(32)]
    assert SN.wearers({"character": ", ".join(names)}, names) == names
    SN.G.NODE_TYPES[SN.OUTPUT].params["character"].check("character", ", ".join(names))
    assert SN.wearers({"character": "Smith, Jo"}, ["Smith, Jo", "Jo"]) == ["Smith, Jo"]
    assert SN.wearers({"character": "a, Smith, Jo"}, ["Smith, Jo", "b"]) == ["Smith, Jo"]
    assert SN.wearers({"character": "x[1], crowd*"}, ["x[1]", "x1", "crowd7"]) == ["x[1]", "x1", "crowd7"]
    e = Engine()
    for n in ("Dr. Smith", "Smith, Jo"):
        e.new_character(n)
        assert e.set_character_skin(n, {"tone": 0.7, "coat": 0.2})["node"]
        assert values(e, n)["tone"] == 0.7


def test_a_batch_keeps_to_its_ranges_whatever_the_people():
    e = Engine()
    e.create_character_batch(2, "o", people="orc", ranges={"height": [-1, 0]})
    for c in e.scene.characters:
        h = next(s["value"] for s in e.character_sliders(c.name)["sliders"] if s["id"] == "height")
        assert -1.05 <= h <= 0.05


@pytest.mark.parametrize("pattern", ["bg1", "bg*"])
def test_the_only_one_of_a_crowd_keeps_its_marks(pattern):
    e = Engine()
    e.create_character_batch(1, "bg", people="european", seed=3)
    out = e.character_skin("bg1")["node"]
    e.set_node_param(out, "character", pattern)
    before = e._worn("bg1")[2]
    moles = before.skin.base("moles").p
    e.set_character_skin("bg1", {"moles": 40})
    after = e._worn("bg1")[2]
    assert after.skin.base("moles").p == {**moles, "count": 40} and after.seed == before.seed
    e.set_character_skin("bg1", {"mole_seed": 5})
    assert values(e, "bg1")["mole_seed"] == 5


def test_one_undo_step_with_a_full_history(monkeypatch):
    e = Engine()
    for i in range(6):
        e.create_object("force", f"n{i}") if i % 2 == 0 else e.delete_object(f"n{i - 1}")
    full = len(e._undo)
    trim = e._trim_undo
    monkeypatch.setattr(e, "_trim_undo", lambda: (trim(), e._undo.__delitem__(slice(0, max(len(e._undo) - full, 0)))))
    e.new_character("hero")
    e.undo()
    assert not e.scene.characters and "hero_skin" not in (e.scene.graph.get("nets") or {})
    assert sum("hero" in s[0] for s in e._undo) == 0


def test_a_skin_and_what_only_feeds_it_leave_the_simulation_alone():
    from orrunfx.camera.nodes import without

    e = Engine()
    e.new_character("hero", people="")
    plain = without(e.scene.graph)
    e.set_character_skin("hero", {"moles": 5})
    assert without(e.scene.graph) == plain
    kind = next(k for k, t in G.NODE_TYPES.items() if any(o.type == "value" for o in t.outputs) and not any(i.required for i in t.inputs)
                and t.category not in ("skin", "camera"))  # fmt: skip
    e.create_node(kind, "patchy")
    kept = without(e.scene.graph)
    assert "patchy" in kept["nodes"]
    mole = next(r["node"] for r in e.character_skin("hero")["sliders"] if r["id"] == "moles")
    e.connect("patchy", next(o.name for o in G.NODE_TYPES[kind].outputs if o.type == "value"), mole, "mask")
    assert "patchy" not in without(e.scene.graph)["nodes"]


def test_a_changed_people_file_changes_who_is_drawn_from_it():
    d = PE.load("elf")
    PE.save("wood_elf", d)
    g = chain(("skin_people", {"people_1": "wood_elf", "variation": 0.0}))
    before = SN.worn(g.data, ["a"])["a"].skin.base("tone").p["tone"]
    PE.save("wood_elf", {**d, "note": "darker", "tone": {"mean": 0.9, "spread": 0, "low": 0, "high": 1}})
    assert SN.worn(g.data, ["a"])["a"].skin.base("tone").p["tone"] == pytest.approx(0.9) != before


def test_a_driven_setting_is_keyed_or_refused():
    e = Engine()
    e.new_character("hero")
    node = next(r["node"] for r in e.character_skin("hero")["sliders"] if r["id"] == "tone")
    e.set_keyframe(node, "tone", 0, 0.1)
    e.set_keyframe(node, "tone", 24, 0.7)
    e.set_character_skin("hero", {"tone": 0.4})
    assert values(e, "hero")["tone"] == pytest.approx(0.4) and len(e.scene.graph["nodes"][node]["anim"]["tone"]) == 2
    e.set_expression(node, "redness", "1 + 0.5")
    with pytest.raises(CommandError, match="an expression sets Redness"):
        e.set_character_skin("hero", {"redness": 2.0})


def test_a_slider_skips_nodes_that_reach_a_part_of_the_body():
    e = Engine()
    e.new_character("hero")
    first = next(r["node"] for r in e.character_skin("hero")["sliders"] if r["id"] == "tone")
    out = e.character_skin("hero")["node"]
    last = next(x["from"] for x in e.scene.graph["links"] if x["to"] == out)
    e.create_node("skin_tone", "half", params={"tone": 0.9, "amount": 0.5})
    e.connect(last, "skin", "half", "skin")
    e.connect("half", "skin", out, "skin")
    got = e.set_character_skin("hero", {"tone": 0.2})
    assert next(r for r in got["sliders"] if r["id"] == "tone") | {"node": first, "value": 0.2} == next(r for r in got["sliders"] if r["id"] == "tone")
    assert e.scene.graph["nodes"]["half"]["params"]["tone"] == 0.9


def test_a_wrong_people_file_is_named(folders):
    d = PE.load("elf")
    for bad in ({"pigment": "green"}, {"details": 5}, {"eyes": 3}, {"shape": [1]}, {"tone": 1}):
        with pytest.raises(ValueError):
            PE.check({**d, **bad})
    (folders / "peoples").mkdir(parents=True, exist_ok=True)  # it is only there once a people was saved
    (folders / "peoples" / "broken.json").write_text(json.dumps({**d, "pigment": "green"}))
    got = Engine().list_peoples()
    (folders / "peoples" / "broken.json").unlink()
    assert "broken" in got["errors"] and "orc" in got["peoples"]


def test_a_new_character_never_wears_an_old_ones_skin():
    e = Engine()
    e.new_character("hero", people="orc")
    e.delete_object("hero")
    e.new_character("hero", people="")
    assert e._worn("hero") == ("", [], None) and not e.scene.graph["nodes"] and not e.scene.graph.get("nets")
    e.create_character_batch(2, "bg", people="orc")
    e.delete_object("bg1")
    e.new_character("bg1", people="")
    assert e._worn("bg1")[0] == "" and e._worn("bg2")[0]


def test_pores_wrinkles_and_fingerprints(body, monkeypatch):
    """A close skin has the recipe's relief, its sliders scale it, and a skin for characters far away goes without."""
    monkeypatch.setattr(SB.RL, "FINEST", 3.9e-3)  # as a hero's skin is baked, on coarser bricks: 1 mm takes minutes
    b = SB.SkinBody(body[0], 3.9)
    look = {k: b.store(R.Skin((tone(),), surface={"pores": v, "wrinkles": v})) for k, v in (("none", 0.0), ("real", 1.0), ("strong", 2.0))}

    def top(st, name: str, c: int) -> float:
        return float(st.levels[0].decoded(st.tile_channels[name])[..., c].max())

    for name in ("ridge_phase", "ridge_depth", "tension_dir", "pores", "relief"):
        assert name in look["real"].tile_channels, name
    assert top(look["none"], "pores", 0) == 0 < top(look["real"], "pores", 0)
    assert top(look["strong"], "pores", 0) >= top(look["real"], "pores", 0)
    assert top(look["none"], "relief", 0) == 0 < top(look["real"], "relief", 0) < top(look["strong"], "relief", 0)
    assert "creases" in look["real"].recipe and "creases" not in look["none"].recipe
    assert np.allclose(look["strong"].recipe["creases"]["depth_mm"], 2 * np.asarray(look["real"].recipe["creases"]["depth_mm"]))
    assert not {"pores", "relief"} & set(SB.SkinBody(body[0], 4.0).store(R.Skin((tone(),))).tile_channels)


def test_inside_a_fold_is_counted_as_every_triangle_would():
    r = np.random.default_rng(3)
    tri = r.uniform(-0.01, 0.01, (300, 1, 3)) + r.normal(0, 8e-4, (300, 3, 3))
    q = r.uniform(-0.01, 0.01, (500, 3))
    a, b, c = np.swapaxes(tri, 0, 1)
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    want = np.zeros(len(q), int)
    for i, (x, y, z) in enumerate(q):
        u = ((b[:, 0] - x) * (c[:, 1] - y) - (b[:, 1] - y) * (c[:, 0] - x)) / area
        v = ((c[:, 0] - x) * (a[:, 1] - y) - (c[:, 1] - y) * (a[:, 0] - x)) / area
        on = (u >= 0) & (v >= 0) & (u + v < 1) & (u * a[:, 2] + v * b[:, 2] + (1 - u - v) * c[:, 2] > z)
        want[i] = np.sign(area[on]).sum()
    assert want.any() and (SB._depth_in_skin(q, tri) == want).all()


def test_a_keyed_setting_is_keyed_where_the_playhead_is():
    """In the app the simulation runs elsewhere, so the frame comes with the command; a whole number is still a plain value."""
    e = Engine()
    e.new_character("ada", seed=1)
    node = next(r["node"] for r in e.character_skin("ada")["sliders"] if r["id"] == "tone")
    e.set_keyframe(node, "tone", 0, 0.2)
    e.set_keyframe(node, "tone", 10, 0.8)
    e.set_character_skin("ada", {"tone": 1}, frame=8)
    at = {f: next(r["value"] for r in e.character_skin("ada", f)["sliders"] if r["id"] == "tone") for f in (0, 8, 10)}
    assert at == pytest.approx({0: 0.2, 8: 1.0, 10: 0.8}) and isinstance(at[8], float)
    e.set_character_skin("ada", {"redness": 1})
    assert isinstance(e.scene.graph["nodes"][node]["params"]["redness"], float)


def test_definition_shows_more_of_the_skin(body, monkeypatch):
    """Definition deepens the fine lines and makes a face uneven at a few millimetres; at 0 the skin is what it was before."""
    monkeypatch.setattr(SB.RL, "FINEST", 3.9e-3)
    b = SB.SkinBody(body[0], 3.9)
    old, flat, on = (b.store(R.Skin((tone(unevenness=1.0),), surface=s)) for s in ({}, {"definition": 0.0}, {"definition": 1.0}))

    def of(st, name):
        return st.levels[0].decoded(st.tile_channels[name])

    for name in ("skin_epi", "skin_derm", "relief", "pores"):
        assert np.array_equal(of(old, name), of(flat, name)), name
    assert 1.5 < of(on, "relief")[..., 0].max() / of(flat, "relief")[..., 0].max() < 2.6
    size = {k: st.tile_channels["pores"].physical(of(st, "pores"))[..., 1] for k, st in (("flat", flat), ("on", on))}
    assert size["flat"].max() <= 0.2501 and 0.4 < size["on"].max() <= 0.6  # measured cheek pores are 0.45 to 0.53 mm wide
    assert size["on"].mean() > size["flat"].mean() and np.quantile(size["flat"] - size["on"], 0.99) < 0.01  # none get smaller
    assert not np.array_equal(of(on, "skin_derm"), of(flat, "skin_derm"))


def test_definition_on_a_face_swings_as_the_scans_measured(body):
    at, face = body[1], body[1].weights["face"] > 0.9
    face &= at.weights["lips"] < 0.05
    a, b, c = (R.values(R.Skin((tone(unevenness=1.0),), surface={"definition": d}), at).v.astype(float) for d in (0.0, 1.0, 2.0))
    for k in ("melanin", "blood"):
        i = R.NAMES.index(k)
        swing = np.log(b[face, i] / a[face, i])
        f = R.FACE_FINE
        most = f[k + "_1200um"] + f[k + "_3mm"]
        assert abs(np.median(swing)) < 0.04 and 0.2 * most < swing.std() < 0.5 * most and abs(swing).max() <= most + 1e-3
        assert np.log(c[face, i] / a[face, i]).std() == pytest.approx(2 * swing.std(), rel=0.05)
    away, lips = at.weights["face"] == 0, at.weights["lips"]
    assert np.allclose(a[away & (lips < 1e-6)], b[away & (lips < 1e-6)], rtol=1e-5, atol=0)
    thin = R.NAMES.index("epidermis_mm")  # and the lips' skin is thinner, so they are redder
    assert b[lips > 0.99, thin] == pytest.approx(R.LIPS_MM, abs=1e-3) and (a[lips > 0.99, thin] > 1.2 * R.LIPS_MM).all()
    even = [R.values(R.Skin((tone(unevenness=0.0),), surface={"definition": d}), at).v[face, R.NAMES.index("blood")] for d in (0.0, 1.0)]
    assert np.array_equal(*even)  # no unevenness means none at any definition


def test_older_surface_nodes_keep_their_look_until_definition_is_set():
    from orrunfx.core.nodegraph import NODE_VERSIONS

    e = Engine()
    e.new_character("hero")
    node = next(k for k, n in e.scene.graph["nodes"].items() if n["type"] == "skin_surface")
    assert e.scene.graph["nodes"][node]["params"]["definition"] == 1.0
    n = e.scene.graph["nodes"][node]  # as a scene saved before has it
    n["version"] = 1
    n["params"] = {k: v for k, v in n["params"].items() if k in NODE_VERSIONS["skin_surface"][1].params}

    def now():
        return next(s["value"] for s in e.character_skin("hero")["sliders"] if s["id"] == "definition")

    assert now() == 0.0
    e.set_character_skin("hero", {"pores": 1.5})
    assert now() == 0.0 and e.scene.graph["nodes"][node]["version"] == 1
    e.set_character_skin("hero", {"definition": 0.7})
    assert now() == 0.7 and e.scene.graph["nodes"][node]["params"]["pores"] == 1.5


def test_a_copy_of_an_older_node_keeps_its_look():
    """A skin two characters share becomes each one's own as it was, also when its Surface node is of the first version."""
    from orrunfx.core.nodegraph import NODE_VERSIONS

    e = Engine()
    e.new_character("a1")
    e.new_character("a2", people="")
    nodes = e.scene.graph["nodes"]
    n = next(n for n in nodes.values() if n["type"] == "skin_surface")
    n["version"], n["params"] = 1, {k: v for k, v in n["params"].items() if k in NODE_VERSIONS["skin_surface"][1].params}
    e.set_node_param(next(k for k, n in nodes.items() if n["type"] == "skin_output"), "character", "a1, a2")
    e.set_character_skin("a2", {"pores": 1.2})
    for name in ("a1", "a2"):
        assert next(s["value"] for s in e.character_skin(name)["sliders"] if s["id"] == "definition") == 0.0, name


def test_new_crowds_start_at_definition_one_and_the_live_view_leaves_it_out():
    from orrunfx.character.skin_look import SkinLook

    e = Engine()
    e.create_character_batch(2, "ext")
    on = e._worn("ext1")[2]
    assert on.skin.surface["definition"] == 1.0
    pkg = next(c.package for c in e.scene.characters if c.name == "ext1")
    less = SN.replace(on, skin=SN.replace(on.skin, surface={**on.skin.surface, "definition": 0.0}))
    assert np.array_equal(SkinLook(pkg, on).rgb, SkinLook(pkg, less).rgb)


def test_the_skin_under_an_outfit_is_left_out(body):
    """A creator character's skin goes round a ready outfit in a render: no shell under the clothes, all of it elsewhere."""
    ShellMap = pytest.importorskip("orrunrender.shell").ShellMap
    from orrunfx.character import wardrobe as WD

    package = body[0]
    outfit = WD.make(package, {"outfit": "shirt and trousers"})
    b = SB.body(str(package), 4.0)
    rest = np.asarray(b.src.mesh_points, float)
    whole, bare = b.posed_shell(rest, ShellMap), b.posed_shell(rest, ShellMap, outfit.hidden)
    assert outfit.hidden.shape == (len(rest),)
    assert 0.1 * len(whole.tets) < len(bare.tets) < 0.7 * len(whole.tets)
    head = lambda sh: (sh.posed_shell[sh.tets].mean(1)[:, 2] > rest[:, 2].max() - 0.15).sum()  # noqa: E731
    assert head(bare) == head(whole) > 0
