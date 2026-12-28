# SPDX-License-Identifier: GPL-3.0-or-later
"""Tailored pieces (cloth/tailor.py): they start clear of the body and of each other, close, open, and go into a file."""

import copy
import json
import math
from collections import Counter

import numpy as np
import pytest


from orrunfx.character import person as P
from orrunfx.cloth import outfit as O
from orrunfx.cloth import worn as W
from orrunfx.cloth.describe import parse_outfit
from orrunfx.cloth.finish import finished
from orrunfx.cloth.outfit import Outfit, OutfitError
from orrunfx.cloth.pattern import build_garment
from orrunfx.core.commands import CommandError, Engine

TOP = {"kind": "top"}
COAT = {**TOP, "name": "coat", "material": "wool", "length": "knee", "opening": "front", "closure": "buttons", "collar": "shirt", "cuffs": "turned", "pockets": 2}
JACKET = {**TOP, "name": "jacket", "material": "canvas", "opening": "front", "closure": "zipper", "collar": "stand"}
LAYERS = [{**TOP, "name": "shirt"}, {**TOP, "name": "gambeson", "material": "canvas", "length": "thigh", "quilt": 0.035, "opening": "front", "closure": "buttons"},
          {"kind": "belt"}, {**TOP, "name": "coat", "material": "wool", "length": "calf", "opening": "front"}]  # fmt: skip
PIECES = {
    "coat": [COAT], "layers": LAYERS, "jacket": [JACKET],
    "tabard": [{**TOP, "name": "shirt", "cuffs": "band"}, {**TOP, "name": "tabard", "sides": "open", "sleeves": "none", "length": "knee"}, {"kind": "belt"}],
    "kilt": [{"kind": "skirt", "pleats": "knife"}], "box": [{"kind": "skirt", "pleats": "box"}],
    "cape": [{"kind": "top", "length": "calf"}, {"kind": "cape", "length": "knee"}],
    "cloak": [{"kind": "cape", "around": True, "hood": True, "length": "ankle"}],
}  # fmt: skip


@pytest.fixture(scope="module")
def people(tmp_path_factory):
    at = tmp_path_factory.mktemp("tailor")
    return {n: P.build(n, P.Spec(age=a, sex=s), at, look=False)[0] for n, a, s in (("Ann", 30, "female"), ("Bo", 9, "male"), ("Cal", 40, "male"))}


def engine_with(people, *who):
    e = Engine()
    for i, n in enumerate(who):
        e.create_object("character", n, package=people[n], tier="far", position=[2.0 * i, 0.0, 0.0])
    return e


def build(g):
    return build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)


def crossings(x, tx, y, ty) -> int:
    """How many triangle pairs of two meshes (or of one) run through each other."""
    if len(tx) > 400:  # in shares: all the pairs at once would fill the memory
        return sum(_crossings(x, tx, y, ty, np.arange(k, min(k + 400, len(tx)))) for k in range(0, len(tx), 400))
    return _crossings(x, tx, y, ty, np.arange(len(tx)))


def _crossings(x, tx, y, ty, mine) -> int:
    from scipy.spatial import cKDTree

    def size(p, t):
        return np.linalg.norm(p[t] - p[t].mean(1)[:, None], axis=2).max()

    near = cKDTree(y[ty].mean(1)).query_ball_point(x[tx[mine]].mean(1), size(x, tx[mine]) + size(y, ty))
    i = np.repeat(mine, [len(n) for n in near])
    j = np.array([k for n in near for k in n], int)
    if x is y:
        keep = (i < j) & ~(tx[i][:, :, None] == ty[j][:, None, :]).any((1, 2))
        i, j = i[keep], j[keep]

    def through(p, q, a, b, c):
        n = np.cross(b - a, c - a)
        dp, dq = ((p - a) * n).sum(-1), ((q - a) * n).sum(-1)
        h = p + (q - p) * (dp / np.where(dp * dq < 0, dp - dq, 1.0))[:, None]
        return (dp * dq < 0) & np.logical_and.reduce([(np.cross(v - u, h - u) * n).sum(-1) >= 0 for u, v in ((a, b), (b, c), (c, a))])

    hit = np.zeros(len(i), bool)
    for k in range(3):
        hit |= through(x[tx[i, k]], x[tx[i, (k + 1) % 3]], *(y[ty[j, m]] for m in range(3)))
        hit |= through(y[ty[j, k]], y[ty[j, (k + 1) % 3]], *(x[tx[i, m]] for m in range(3)))
    return int(hit.sum())


@pytest.mark.parametrize("what", PIECES)
def test_every_piece_starts_clear_of_the_body(people, what):
    e = engine_with(people, "Ann")
    e.dress(outfit={"name": "o", "resolution": 0.03 if what == "coat" else 0.04, "pieces": PIECES[what]}, character="Ann")  # (0.03: its cuffs lie closest)
    body = W.body_mesh(e.scene.characters[0])
    for g in e.scene.garments:
        gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
        assert crossings(gm.positions, np.asarray(gm.triangles), gm.positions, np.asarray(gm.triangles)) == 0
        assert crossings(gm.positions, np.asarray(gm.triangles), *body) == 0  # (each goes on once the ones under it are sewn close to the body)


def test_layers_go_on_in_order_and_an_open_coat_goes_over_the_belt(people):
    e = engine_with(people, "Ann")
    e.dress(outfit={"name": "o", "resolution": 0.04, "pieces": LAYERS}, character="Ann")
    by = {g.name: g.layer for g in e.scene.garments}
    assert by["o_shirt"] < by["o_gambeson"] < by["o_belt"] < by["o_coat"]


def test_words_make_the_pieces():
    o, said = parse_outfit("a linen shirt with a collar and cuffs, a quilted canvas gambeson with six horn buttons, a leather belt with a brass buckle "
                           "and an open wool coat edged with leather")  # fmt: skip
    shirt, gambeson, belt, coat = o.pieces
    assert (shirt.collar, shirt.cuffs) == ("shirt", "band") and (gambeson.quilt, gambeson.buttons, gambeson.button_style) == (0.035, 6, "horn_button")
    assert belt.kind == "belt" and (coat.opening, coat.closure, coat.binding, coat.material) == ("front", "none", "leather", "wool")
    assert not said["ignored"]
    o, _ = parse_outfit("an ankle length hooded wool cloak with a steel clasp, a wool skirt with box pleats")
    assert o.pieces[0].around and o.pieces[0].hood and o.pieces[0].button_style == "steel_clasp" and o.pieces[1].pleats == "box"
    o, said = parse_outfit("a shirt and a shirt")
    assert len(o.pieces) == 1 and said["notes"]


@pytest.mark.parametrize("bad, why", [
    ({**TOP, "closure": "zipper"}, "opening"), ({**TOP, "sides": "open"}, "open sides"), ({**TOP, "sleeves": "none", "cuffs": "band"}, "cuffs"),
    ({"kind": "skirt", "pockets": 2}, "tops"), ({**TOP, "pleats": "box"}, "skirts"), ({**TOP, "quilt": 0.5}, "quilt"), ({**TOP, "binding": "steel"}, "binding"),
    ({**TOP, "buttons": 1, "opening": "front", "closure": "buttons"}, "buttons"), ({"kind": "skirt", "pleats": "box", "flare": 0.3}, "flare"),
])  # fmt: skip
def test_settings_that_make_no_sense_are_refused(bad, why):
    with pytest.raises(OutfitError, match=why):
        Outfit.from_dict({"pieces": [bad]})


@pytest.mark.parametrize("piece, kind", [(COAT, "buttons"), (JACKET, "zipper")])
def test_a_front_opens_and_closes_without_a_new_fitting(people, piece, kind):
    e = engine_with(people, "Ann")
    e.dress(outfit={"name": "o", "resolution": 0.04, "pieces": [piece]}, character="Ann")
    r, name = e.scene.outfits[0], e.scene.garments[0].name
    key, before = W.key_of(e.scene, r), copy.deepcopy(e.scene.garments[0])
    assert e.list_closures(name) == [{"name": "front", "kind": kind, "opens": None, "closes": None, "start": "top"}]
    e.set_closure(name, opens=[1.0, 2.0])
    g, snaps = e.scene.garments[0], e.scene.snaps
    assert W.key_of(e.scene, e.scene.outfits[0]) == key
    assert [s.engage_time for s in snaps] == [0.0] * len(snaps) and [snaps[0].release_time, snaps[-1].release_time] == [1.0, 2.0]
    gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
    assert len(gm.positions) == len(build_garment(before.panels, before.seams, before.resolution, before.tacks, before.fasteners).positions)
    e.set_closure(name, opens=[1.0, 2.0], closes=[3.0, 4.0], start="bottom")
    assert Counter(s.engage_time == 0.0 for s in e.scene.snaps) == {True: len(snaps), False: len(snaps)}
    e.set_closure(name)
    now = e.scene.garments[0]
    assert not e.scene.snaps and now.seams == before.seams and now.fasteners == before.fasteners
    for bad in ({"opens": [2.0, 1.0]}, {"opens": [1.0, 3.0], "closes": [2.0, 4.0]}, {"closure": "back"}, {"opens": [0, 1], "start": "side"}):
        with pytest.raises(CommandError):
            e.set_closure(name, **bad)


def test_quilting_binding_and_zipper_are_drawn(people):
    e = engine_with(people, "Ann")
    e.dress(outfit={"name": "o", "resolution": 0.05, "pieces": [JACKET]}, character="Ann")
    g = e.scene.garments[0]
    x = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners).positions
    plain = finished(g, x)
    assert [t[0] for t in plain.trims] == ["front_zipper"] and plain.trims[0][3] == "brass"
    e.set_garment_trim(g.name, quilting=0.04, binding="leather", binding_width=0.02)
    g = e.scene.garments[0]
    d = finished(g, x)
    assert len(d.threads) > len(plain.threads) and any(t[3] == "leather" for t in d.trims)
    for _, v, t, _ in d.trims:
        assert np.isfinite(v).all() and t.min() >= 0 and t.max() < len(v)
        assert np.linalg.norm(v[:, None] - x[None], axis=2).min(1).max() < 0.06  # on the garment
    # the sheet under the quilting is where it was: only its outer face stands up, by no more than a channel does
    level = finished(copy.deepcopy(g), x)
    g.quilt = None
    flat = finished(g, x)
    move = np.linalg.norm(level.points - flat.points, axis=1)
    assert 0.003 < move.max() <= 0.0061
    e.set_garment_trim(g.name, quilting=0, binding="none")
    assert e.scene.garments[0].quilt is None and not e.scene.garments[0].bindings
    with pytest.raises(CommandError):
        e.set_garment_trim(g.name, quilting=1.0)


def test_an_outfit_file_fits_somebody_else(people, tmp_path):
    e = engine_with(people, "Ann", "Bo")
    e.dress(outfit={"name": "o", "resolution": 0.05, "pieces": [COAT]}, character="Ann")
    name = e.scene.garments[0].name
    e.set_fabric(name, material="silk")
    e.set_cloth_finish(name, thickness=0.004)
    e.set_garment_trim(name, binding="leather")
    e.set_closure(name, opens=[1.0, 2.0])
    f = tmp_path / "coat.outfit.json"
    assert e.save_outfit("Ann", str(f))["edited"] == []
    d = json.loads(f.read_text())
    f.write_text(json.dumps({**d, "armor": {"cuirass": 1}}))
    e.save_outfit("Ann", str(f))
    assert json.loads(f.read_text())["armor"] == {"cuirass": 1}  # what another tool keeps there stays
    got = e.load_outfit(str(f), "Bo")
    ann, bo = (next(g for g in e.scene.garments if g.name == n) for n in (name, got["garments"][0]))
    assert {p.material for p in bo.panels} == {"silk"} and bo.solid_thickness == 0.004 and bo.bindings and bo.closures[0]["opens"] == [1.0, 2.0]
    tall = [max(q[1] for q in next(p for p in g.panels if p.name == "back").outline) for g in (ann, bo)]
    assert tall[1] < 0.85 * tall[0]  # cut to the child
    assert not got["notes"]


def test_hand_changed_patterns_stay_on_the_same_body_only(people, tmp_path):
    e = engine_with(people, "Ann", "Bo")
    e.dress("a linen tunic", character="Ann")
    g = e.scene.garments[0]
    p = g.panels[0]
    e.set_pattern_point(g.name, p.name, 0, [p.outline[0][0] - 0.03, p.outline[0][1]])
    f = tmp_path / "x.outfit.json"
    assert e.save_outfit("Ann", str(f))["edited"] == ["top"]
    want = [list(q) for q in e.scene.garments[0].panels[0].outline]
    assert any("by hand" in n for n in e.load_outfit(str(f), "Bo")["notes"])
    assert not any("by hand" in n for n in e.load_outfit(str(f), "Ann")["notes"])
    mine = next(g for g in e.scene.garments if g.name == "Ann_outfit_top")
    assert np.allclose(mine.panels[0].outline, want, atol=1e-6)
    f.write_text("{}")
    with pytest.raises(CommandError, match="not an outfit file"):
        e.load_outfit(str(f), "Ann")


def test_a_name_with_a_space_wears_clothes_too(people):
    e = Engine()
    for n in ("Person 1", "Person_1"):
        e.create_object("character", n, package=people["Ann"], tier="far")
        e.dress("a wool tunic", character=n)
    assert [(r["name"], r["character"]) for r in e.list_worn()] == [("Person_1_outfit", "Person 1"), ("Person_1_outfit2", "Person_1")]


def test_clothes_placed_by_hand_stay_when_an_outfit_is_put_on(people, tmp_path):
    e = engine_with(people, "Ann")
    e.create_object("garment", "scarf", panels=[{"name": "p", "outline": [[0, 0], [0.2, 0], [0.2, 0.5], [0, 0.5]]}])
    point = e.arrangement_points()["points"][0]
    e.arrange_panel("scarf", "p", point["name"])
    with pytest.raises(CommandError, match="by hand"):
        e.save_outfit("Ann", str(tmp_path / "a.outfit.json"))
    out = e.dress("a wool tunic", character="Ann")
    assert any("scarf" in n for n in out["notes"]) and "scarf" in e.scene.object_names()
    e.dress("a wool dress", character="Ann")
    (r,) = e.list_worn()
    assert "scarf" in r["pieces"] and len(e.scene.garments) == 2


def test_added_buttons_and_ring_sizes_come_along_in_a_file(people, tmp_path):
    e = engine_with(people, "Ann")
    e.dress("a mail hauberk", character="Ann")
    g = e.scene.garments[0].name
    e.set_garment_trim(g, ring_inner=0.010, ring_wire=0.0015)
    e.save_outfit("Ann", str(tmp_path / "m.outfit.json"))
    e.load_outfit(str(tmp_path / "m.outfit.json"), "Ann")
    assert e.scene.garments[0].rings["inner"] == 0.010
    e.dress("a wool tunic", character="Ann")
    g = e.scene.garments[0]
    e.add_fastener(g.name, "front", [0.0, 0.3], "button", "horn_button")
    assert e.save_outfit("Ann", str(tmp_path / "t.outfit.json"))["edited"]
    here = np.asarray(g.panels[0].position)
    e.scene.characters[0].position = (1.0, 2.0, 0.0)
    e.load_outfit(str(tmp_path / "t.outfit.json"), "Ann")
    g = e.scene.garments[0]
    assert len(g.fasteners) == 1 and np.allclose(np.asarray(g.panels[0].position) - here, (1.0, 2.0, 0.0), atol=1e-6)


def test_a_closure_follows_its_edited_pattern(people):
    e = engine_with(people, "Ann")
    e.dress(outfit={"pieces": [JACKET | {"binding": "leather"}]}, character="Ann")
    name = e.scene.garments[0].name
    x = build(e.scene.garments[0]).positions
    e.set_closure(name, opens=[1.0, 2.0])
    e.set_panel(name, "front_l", name="fl")
    g = e.scene.garments[0]
    c = g.closures[0]
    assert c["a"] == "fl" and any(b["panel"] == "fl" for b in g.bindings) and not any(b["panel"] == "front_l" for b in g.bindings)
    assert all(s.a_where.startswith("fl:") for s in e.scene.snaps)
    assert finished(g, x).trims
    e.insert_pattern_point(name, "fl", 0, 0.5)
    assert e.scene.garments[0].closures[0]["a_edge"] == c["a_edge"] + 1
    e.set_closure(name)
    e.set_closure(name, opens=[1.0, 2.0])
    e.remove_panel(name, "fl")
    assert not e.scene.garments[0].closures and not e.scene.snaps


def test_a_button_taken_off_a_timed_front_holds_nothing(people):
    e = engine_with(people, "Ann")
    e.dress(outfit={"pieces": [COAT | {"buttons": 5}]}, character="Ann")
    name = e.scene.garments[0].name
    e.set_closure(name, opens=[1.0, 2.0])
    e.remove_fastener(name, "button3")
    assert len(e.scene.snaps) == 4 and e.scene.snaps[-1].release_time == 2.0


def test_a_library_copy_of_a_timed_front_has_its_own_buttons(people, tmp_path, monkeypatch):
    from orrunfx.library import objects as L

    e = engine_with(people, "Ann")
    e.dress(outfit={"pieces": [COAT | {"buttons": 5}]}, character="Ann")
    name = e.scene.garments[0].name
    e.set_closure(name, opens=[1.0, 2.0])
    data, _ = L.capture(e, [name], tmp_path)
    copy_of = L.put(e, json.loads(json.dumps(data, default=list)), [2.0, 0.0, 0.0], tmp_path, lambda g, n: None)["names"][name]
    assert len(e.scene.snaps) == 10
    e.set_closure(copy_of)
    assert len(e.scene.snaps) == 5 and {s.a for s in e.scene.snaps} == {name}


def test_buttons_and_pockets_mesh_at_every_resolution(people):
    e = engine_with(people, "Ann")
    for res in (0.02, 0.05, 0.08):
        for pieces in ([COAT], [{**TOP, "sides": "open", "sleeves": "none", "length": "knee", "pockets": 4}]):
            e.dress(outfit={"pieces": pieces, "resolution": res}, character="Ann")
            assert len(build(e.scene.garments[0]).positions) > 100


def test_a_pocket_is_stitched_down_right_at_its_edge(people):
    """Every stitch joins two points that lie on each other: one a centimetre off pulls the corner into a spike."""
    e = engine_with(people, "Ann")
    for res in (0.02, 0.03, 0.05):
        e.dress(outfit={"pieces": [{**COAT, "pockets": 2}], "resolution": res}, character="Ann")
        g = e.scene.garments[0]
        gm = build(g)
        pocket = next(i for i, p in enumerate(g.panels) if p.name == "pocket1")
        joins = np.asarray(gm.seam_pairs)
        of = np.asarray(gm.vertex_panel)[joins[:, :2]]
        joins = joins[(of == pocket).any(1)]
        off = np.linalg.norm(np.diff(gm.rest[joins[:, :2]], axis=1)[:, 0], axis=1)
        assert len(joins) >= 6 and off.max() < 1e-6, (res, off)


def test_how_cloth_is_drawn_keeps_the_frames(people):
    from orrunfx.core.simcache import first_changed_frame

    e = engine_with(people, "Ann")
    e.dress("a wool tunic", character="Ann")
    was = json.loads(json.dumps(e.scene.to_dict(), default=list))
    name = e.scene.garments[0].name
    e.set_cloth_finish(name, thickness=0.003)
    e.set_garment_trim(name, quilting=0.03)
    assert first_changed_frame(was, e.scene, 24.0) is None
    e.set_fabric(name, "leather")
    assert first_changed_frame(was, e.scene, 24.0) == 0


@pytest.mark.parametrize("words, want", [
    ("a linen shirt, a wool coat with a collar", {"coat": {"collar": "shirt"}}),
    ("wool trousers and a linen shirt with a collar", {None: {"collar": "shirt"}}),
    ("a tunic with a collar", {None: {"collar": "stand"}}),
    ("a wool tunic with open sides", {None: {"sides": "open", "opening": "none", "sleeves": "none"}}),
    ("a coat edged in red leather", {None: {"binding": "leather", "material": "wool"}}),
])  # fmt: skip
def test_words_reach_the_right_piece(words, want):
    o, _ = parse_outfit(words)
    tops = {p.name: p for p in o.pieces if p.kind == "top"}
    for name, d in want.items():
        assert {k: getattr(tops[name], k) for k in d} == d


def test_a_dressed_outfit_shows_its_seams(people):
    e = engine_with(people, "Ann")
    e.character_outfit("Ann", "villager")
    out = e.dress(outfit={"pieces": [JACKET]}, character="Ann")
    assert any("ready outfit" in n for n in out["notes"])
    g = e.scene.garments[0]
    plain = [s for s in g.seams if s.stitch is None]
    assert len(plain) == 1 and plain[0].a_edge == g.closures[0]["a_edge"]  # all but the zipper
    d = finished(g, build(g).positions)
    assert [rgb for _, _, rgb in d.threads] == [tuple(plain[0].stitch or g.seams[0].stitch["color"])]


def test_a_cloak_thrown_back_is_pinned_round_the_neck(people):
    """With nothing of it in front, it slid off its wearer's back before its neckband was shut."""
    for words, swept in (("a wool cloak with a steel clasp", False), ("a wool cloak thrown back behind the shoulders", True)):
        e = engine_with(people, "Ann")
        e.dress(words, character="Ann")
        pins = [a for a in e.scene.attachments if ":" in a.where and a.where.startswith("neckband")]
        assert (len(pins) > 8) == swept
    skin, _ = W.at_rest(e.scene.characters[0])
    at = np.array([a.slide_to for a in pins])
    assert all(a.target == "Ann" and a.stiffness and a.release is None for a in pins)
    neck = skin[(np.abs(skin[:, 2] - at[:, 2].mean()) < 0.02) & (np.abs(skin[:, 0]) < 0.1)]
    mid = at.mean(axis=0)
    assert 0.05 < np.linalg.norm(at[:, :2] - mid[:2], axis=1).max() < 0.10  # a ring as wide as the band is long
    assert np.linalg.norm(mid[:2] - 0.5 * (neck.min(axis=0) + neck.max(axis=0))[:2]) < 0.05  # round the neck
    assert at[np.argmax(at[:, 1]), 2] > at[np.argmin(at[:, 1]), 2]  # lower in front
    g = next(g for g in e.scene.garments if g.name.endswith("_cape"))
    gm = build(g)
    k = [q.name for q in g.panels].index("neckband")
    start = np.array([gm.positions[gm.panel_edges[k][int(a.where.split(":")[1])][0]] for a in pins])
    way = [start + u * (at - start) for u in np.linspace(0.0, 1.0, 21)]
    assert min(np.linalg.norm(p[:, None] - skin[None], axis=2).min() for p in way) > 0.012  # drawn in below the chin, not through the jaw
    from orrunfx.solvers.skin_folds import folded_over

    assert not np.any(folded_over(np.asarray(gm.positions), np.asarray(gm.triangles), np.ones(len(gm.positions), bool)))  # nor through the cloak


def test_a_knights_cloth(people):
    words = "a mail hauberk to the thigh, a wool tabard to the knee, a leather belt, a long ragged wool cloak with a steel clasp, a wool scarf"
    o, said = parse_outfit(words)
    assert said["ignored"] == [] and [p.hem for p in o.pieces if p.kind == "cape"] == ["ragged"]
    made = []
    for _ in range(2):
        e = engine_with(people, "Ann")
        e.dress(words, character="Ann")
        made.append({g.name.split("_")[-1]: g for g in e.scene.garments})
    cloak, scarf = made[0]["cape"], made[0]["scarf"]
    assert [q.outline for q in cloak.panels] == [q.outline for q in made[1]["cape"].panels]  # it tears the same way every time
    q = cloak.panels[0]
    for s in cloak.seams:  # the neckband still sits on the top edge, each part as long as the one it was cut for
        assert s.b == "cloak"
        a, b = (np.asarray(q.outline[(s.b_edge + k) % len(q.outline)]) for k in (0, 1))
        assert 0.02 < np.linalg.norm(b - a) < 0.08
    assert len(q.outline) > 60 and len(build(cloak).triangles) > 1000
    x = build(scarf).positions
    tall = e.scene.outfits[0]["spec"]["body"]["height"]
    assert x[:, 2].min() > 0.78 * tall  # its lower edge starts on the shoulders
    ring = np.array([a.slide_to for a in e.scene.attachments if a.object == scarf.name and a.slide_to])
    assert len(ring) == 16 and np.ptp(ring[:, 0]) > 0.12  # its upper edge is drawn in all round the neck
    assert np.ptp(x[:, 2]) > 0.11 * tall  # and far enough down that the cloth between folds
    assert scarf.shrink_weft < 0.9  # cut wide enough for the chin, it draws in round the neck
    e.dress(words.replace("cloak", "cloak thrown back"), character="Ann")
    back = next(g for g in e.scene.garments if g.name.endswith("_cape"))
    y = build(back).positions[np.asarray(build(back).vertex_panel) == 0]
    chest = np.concatenate([build(g).positions for g in e.scene.garments if g.name.endswith("_hauberk")])
    assert y[:, 1].min() > np.median(chest[:, 1])  # behind the arms, the front free


@pytest.mark.parametrize("pieces", [
    [{"kind": "scarf"}, {"kind": "top", "hood": True}],
    [{"kind": "skirt", "pleats": "knife", "hem": "ragged"}],
    [{"kind": "belt", "hem": "ragged"}],
])  # fmt: skip
def test_scarves_and_torn_hems_refuse_what_they_cant_do(pieces):
    with pytest.raises(OutfitError):
        Outfit.from_dict({"pieces": pieces})


def test_a_coats_front_is_interfaced(people):
    """The strip beside the buttons is stiffened, from neck to hem and on both halves, and nothing else of the fronts; 0 takes it out."""
    from orrunfx.cloth.closures import interfaced

    e = engine_with(people, "Ann")
    e.dress(outfit={"name": "o", "resolution": 0.03, "pieces": [COAT]}, character="Ann")
    g = e.scene.garments[0]
    gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
    assert g.interfacing == 0.08 and next(p for p in g.panels if p.name.startswith("collar")).stiffness > 1
    strip, name = interfaced(g, gm), np.array([p.name for p in g.panels])[np.asarray(gm.vertex_panel)]
    for side in ("front_l", "front_r"):
        u = np.abs(np.asarray(gm.rest)[name == side, 0])
        assert np.array_equal(strip[name == side], u < 0.08)
    assert not strip[(name != "front_l") & (name != "front_r")].any()
    e.set_closure(g.name, opens=[1.0, 2.0])
    timed = e.scene.garments[0]
    assert np.array_equal(interfaced(timed, gm), strip)  # stiffened as it was fitted
    before = [to[2] for to in timed.closures[0]["held"]["fasteners"].values()]
    e.transform_panel(g.name, "front_r", scale=[1.0, 0.9])
    now = [to[2] for to in e.scene.garments[0].closures[0]["held"]["fasteners"].values()]
    assert np.ptp(now) == pytest.approx(0.9 * np.ptp(before))  # the buttonholes go along
    e.dress(outfit={"name": "o", "resolution": 0.03, "pieces": [{**COAT, "interfacing": 0.0}]}, character="Ann")
    assert e.scene.garments[0].interfacing == 0.0
    with pytest.raises(OutfitError, match="interfacing"):
        Outfit.from_dict({"pieces": [{**COAT, "interfacing": 0.5}]})


def test_a_coat_is_cut_wider_for_what_is_under_it(people):
    e = engine_with(people, "Ann")

    def coat(under):
        e.dress(outfit={"pieces": [*under, {**COAT, "name": "coat"}]}, character="Ann")
        g = next(g for g in e.scene.garments if g.name.endswith("_coat"))
        return {p.name: np.ptp(np.asarray(p.outline), axis=0)[0] for p in g.panels}

    alone, over = coat([]), coat([{"kind": "top", "name": "gambeson", "quilt": 0.04, "material": "canvas", "sleeves": "long"}])
    assert 0.02 < over["back"] - alone["back"] < 0.08 and 0.03 < over["sleeve_l"] - alone["sleeve_l"] < 0.14


@pytest.mark.parametrize("cuffs", ["none", "turned", "band"])
def test_a_sleeve_starts_all_but_closed(people, cuffs):
    """Half open, a narrow sleeve slid off beside the wrist, and a loose one under it hung out and was sewn in outside."""
    e = engine_with(people, "Bo")

    def slits(under):
        e.dress(outfit={"pieces": [*under, {**COAT, "name": "coat", "cuffs": cuffs}]}, character="Bo")
        g = next(g for g in e.scene.garments if g.name.endswith("_coat"))
        m = build(g)
        names = [p.name for p in g.panels]
        found = {}
        for p in ("sleeve_l", "cuff_l"):
            if p in names:
                k = m.vertex_panel[m.seam_pairs] == names.index(p)
                low = m.seam_pairs[k.all(1)]
                low = low[m.rest[low[:, 0], 1] < 0.15]  # the seam under the arm, up to the elbow
                found[p] = np.linalg.norm(m.positions[low[:, 0]] - m.positions[low[:, 1]], axis=1).max()
        return found

    alone = slits([])
    over = slits([{"kind": "top", "name": "shirt", "sleeves": "long"}])
    assert len(over) == (1 if cuffs == "none" else 2)
    # (alone too: half open, a narrow sleeve slid off the wrist and was sewn shut beside it)
    assert all(0.005 < v < 0.03 for v in (*alone.values(), *over.values())), (alone, over)


def test_a_top_starts_all_but_closed_round_the_trousers_under_it(people):
    """Wide trousers hung out through the open sides of a quilted coat, and were sewn in outside it."""
    e = engine_with(people, "Ann")

    def sides(under, **more):
        e.dress(outfit={"pieces": [*under, {**COAT, "name": "coat", **more}]}, character="Ann")
        g = next(g for g in e.scene.garments if g.name.endswith("_coat"))
        m, one = build(g), g.panels[0].name  # its side seam, in two parts where it turns at the waist
        p = m.seam_pairs[np.isin(m.seam_of_pair, [i for i, s in enumerate(g.seams) if s.a == one and s.b == "back" and s.a_edge in (1, 2)])]
        gap = np.linalg.norm(m.positions[p[:, 0]] - m.positions[p[:, 1]], axis=1)
        v = m.rest[p[:, 0], 1]
        return gap[v < 0.1].max(), gap[v > 0.95 * v.max()].max()

    trousers = [{"kind": "pants"}]
    low, high = sides(trousers)
    assert low < 0.04 < 0.10 < high  # closed below, open where the arm comes out
    assert sides([])[0] > 0.08
    assert sides(trousers, material="mail")[0] < 0.04  # mail too: left as open as its rings allow, a padded coat was caught in its sides
    # a plain shirt too: a fold of the trousers was sewn into its side seam
    plain = {"opening": "none", "closure": "none", "cuffs": "none", "pockets": 0, "collar": "none", "material": "linen", "length": "thigh"}
    low, high = sides(trousers, **plain)
    assert low < 0.04 < 0.10 < high


def test_the_tape_from_shoulder_to_waist_ends_at_the_waist(people):
    """It ran on under a hollow waist, and a woman's coat hung 11 cm too low."""
    e = engine_with(people, "Ann", "Cal")
    for who in ("Ann", "Cal"):
        e.dress("a wool coat with a collar", character=who)
        f = O.character_frame(e.scene, O.Outfit.from_dict(e.scene.outfits[-1]["spec"]))
        for x in (0.09, 0.12):
            straight = f.shoulder_top(x) - f.z_waist
            assert straight < f.over_shoulder(x) < 1.3 * straight, (who, x)


def test_an_armhole_reaches_below_the_armpit(people):
    """On a woman it was cut level with it, and a coat was strained there once the arms came down."""
    e = engine_with(people, "Ann", "Bo", "Cal")
    for who in ("Ann", "Bo", "Cal"):
        e.dress("a wool coat with a collar", character=who)
        o = O.Outfit.from_dict(e.scene.outfits[-1]["spec"])
        f = O.character_frame(e.scene, o)
        b = O.block(o, o.pieces[0], f)
        assert f.z_chest + 0.04 - (f.z_waist + b.va - b.v_waist) >= 0.99 * O.EASE["underarm"]["regular"] * b.scale, who
        assert abs(math.hypot(b.wc / 2, b.cap_h) - math.hypot(b.tip[1] - b.va, b.inset)) < 0.004, who  # the sleeve's cap still fits it


def test_trousers_go_in_from_the_hips_to_the_waist(people):
    """Cut straight up from the hips, a woman's were 34 cm wider than she is under the waist, bunched up beneath her shirt."""
    e = engine_with(people, "Ann", "Cal")
    for who in ("Ann", "Cal"):
        e.dress("wool trousers", character=who)
        g = next(g for g in e.scene.garments if g.name.startswith(who))
        f = O.character_frame(e.scene, O.Outfit.from_dict(e.scene.outfits[-1]["spec"]))
        m = build(g)
        rest, of = np.asarray(m.rest), np.asarray(m.vertex_panel)
        z_top = np.asarray(m.positions)[:, 2].max()
        for z in np.linspace(f.z_seat, f.z_waist, 6):
            on = np.abs(rest[:, 1] - (rest[:, 1].max() - (z_top - z))) < 0.022
            cut = sum(np.ptp(rest[on & (of == i), 0]) for i in range(4))
            assert f.girth(z) < cut < f.girth(z) + 0.16, (who, z)


def test_each_layer_goes_over_the_one_below(people):
    """Cut from the body alone, a mail shirt was too narrow for the quilted coat under it, which came out through its side seam; and a
    loose shirt was strained inside a close coat."""
    from orrunfx.cloth import tailor

    e = engine_with(people, "Ann")
    for words in ("a linen shirt, a quilted canvas gambeson", "a quilted canvas gambeson, a mail hauberk"):
        e.dress(words, character="Ann")
        o = O.Outfit.from_dict(e.scene.outfits[-1]["spec"])
        f = O.character_frame(e.scene, o)
        rows, cuffs = [], []
        for g in [g for g in e.scene.garments if any(q.name == "back" for q in g.panels)]:
            p = next(p for p in o.pieces if g.name.endswith("_" + (p.name or "top")))
            gm = build(g)
            k = np.asarray(gm.vertex_panel) == [q.name for q in g.panels].index("back")
            rest, hem = np.asarray(gm.rest)[k], f.hem_z(p.length)
            opens = O.MAIL_OPENS if (p.material or "").startswith("mail") else 1.0
            rows.append((p, [2 * opens * np.ptp(rest[np.abs(rest[:, 1] - (z - hem)) < 0.022, 0]) for z in (f.z_waist, f.z_waist + 0.04)]))
            hem = next(np.asarray(q.outline) for q in g.panels if q.name == "sleeve_l")
            cuffs.append(opens * np.ptp(hem[hem[:, 1] < 0.001, 0]))
        (inner, a), (_, b) = rows
        assert cuffs[0] + 2 * math.pi * tailor.thick(inner) + 0.01 < cuffs[1] < cuffs[0] + 0.14, words
        for x, y in zip(a, b, strict=True):
            assert x + 2 * math.pi * tailor.thick(inner) < y < x + 0.18, words


@pytest.mark.parametrize("who", ["Ann", "Bo", "Cal"])
def test_the_hand_cloth_meets_starts_at_the_wrist(people, who):
    """It stood 20 cm round a 13 cm wrist, so no cuff could close; and a man's arms hang too steeply for his hands to be found by their reach."""
    from orrunfx.solvers.skin_folds import mittens

    e = engine_with(people, who)
    e.dress("a linen shirt", character=who)
    r = e.scene.outfits[-1]
    f = O.character_frame(e.scene, O.Outfit.from_dict(r["spec"]))
    skin, tris = W.at_rest(W.person(e.scene, r))
    gloves = np.asarray(mittens(skin[None], tris, skin)[0][0])[len(skin) :]
    assert len(gloves)
    for side, way in (("l", 1.0), ("r", -1.0)):
        path = f.arm_path(side)
        wrist, on = (np.array([np.interp(t, path[:, 0], path[:, k]) for k in (1, 2, 3)]) for t in (f.arm_len, f.arm_len + 0.02))
        along = (gloves[way * gloves[:, 0] > 0] - wrist) @ ((on - wrist) / np.linalg.norm(on - wrist))
        assert -0.035 < along.min() < 0.02 and along.max() > 0.1


def test_side_seams_turn_at_a_narrow_waist(people):
    """Bent once from hem to armpit, a long robe was cut wider at the waist than at the chest."""
    e = engine_with(people, "Ann")
    e.dress("a linen robe to the calf", character="Ann")
    r, g = e.scene.outfits[-1], e.scene.garments[0]
    o = O.Outfit.from_dict(r["spec"])
    f = O.character_frame(e.scene, o)
    b = O.block(o, o.pieces[0], f, 0.004, 0.004)
    v = np.linspace(0.0, b.va, 80)
    wide = np.array([b.sewn(x) for x in v])
    assert b.nip and abs(v[np.argmin(wide)] - b.nip[1]) < 0.02
    assert wide.min() < 0.94 * b.sewn(b.va - 0.02) and wide.min() < 0.9 * wide[0]  # in at the waist, out over the hips
    assert wide.min() > f.girth(f.z_waist) + 0.05  # with room to breathe
    pts = np.asarray(next(q for q in g.panels if q.name == "back").outline)
    assert len([s for s in g.seams if s.b == "back" and s.a.startswith("front")]) == 6  # two shoulders, and each side above and below the waist
    assert np.allclose(np.sort(pts[:, 0]), np.sort(-pts[:, 0]))


@pytest.mark.parametrize("who", ["Ann", "Bo"])
def test_a_cuff_starts_all_but_closed_round_the_wrist(people, who):
    """Half open, a narrow cuff slid off the wrist sideways, and was sewn shut beside it."""
    e = engine_with(people, who)
    e.dress(outfit={"pieces": [{**TOP, "name": "shirt", "cuffs": "band"}]}, character=who)
    g = e.scene.garments[0]
    m = build(g)
    for k in [i for i, s in enumerate(g.seams) if s.a == s.b and s.a.startswith("cuff_")]:
        p = m.seam_pairs[m.seam_of_pair == k]
        assert len(p) and np.linalg.norm(m.positions[p[:, 0]] - m.positions[p[:, 1]], axis=1).max() < 0.04


@pytest.mark.parametrize("kind", ["knife", "box"])
@pytest.mark.parametrize("who", ["Ann", "Bo"])
def test_a_pleated_waist_is_drawn_to_its_own_side_and_its_folds_stay_apart(people, who, kind):
    from orrunfx.cloth.tailor import _clearance

    e = engine_with(people, who)
    e.dress(outfit={"name": "o", "pieces": [{"kind": "skirt", "pleats": kind}]}, character=who)
    s = e.scene
    g = s.garments[0]
    m = build(g)
    at = {a.where: a.slide_to for a in s.attachments if a.object == g.name}
    for i, side in enumerate(("front", "back")):
        ids = np.asarray(m.panel_edges[i][2])
        goal = np.array([at[f"{side}:2:{j}"] for j in range(len(ids))])[:, :2]  # the ends by the side seams are held too
        start, cut = m.positions[ids][:, :2], np.linalg.norm(np.diff(m.rest[ids], axis=0), axis=1)
        for share in (0.0, 0.25, 0.5, 0.75, 1.0):
            assert _clearance(start + share * (goal - start)) > (0.0028 if share == 1.0 else 0.001)  # wool is 3 mm thick: pinned closer, the kilt burst
        assert (np.linalg.norm(np.diff(goal, axis=0), axis=1) / cut).max() < 1.03


@pytest.mark.parametrize("piece", [{"kind": "pants"}, {**TOP, "cuffs": "band"}, TOP])
def test_a_grown_mans_clothes_start_clear_of_themselves_and_his_hands(people, piece):
    from orrunfx.cloth.layers import closest_on_triangles
    from orrunfx.solvers.skin_folds import folded_over, mittens

    e = engine_with(people, "Cal")
    e.dress(outfit={"name": "o", "pieces": [piece]}, character="Cal")
    m = build(e.scene.garments[0])
    assert not folded_over(m.positions, np.asarray(m.triangles), np.ones(len(m.positions), bool)).any()
    skin, tris = W.at_rest(W.person(e.scene, e.scene.outfits[-1]))
    skin = mittens(skin[None], tris, skin)[0][0]
    hands = skin[np.abs(skin[:, 0]) > 0.8 * np.abs(skin[:, 0]).max()]
    assert np.linalg.norm(hands - closest_on_triangles(hands, m.positions, np.asarray(m.triangles)), axis=1).min() > 0.004


@pytest.mark.parametrize("who", ["Ann", "Bo", "Cal"])
def test_clothes_are_cut_close_to_the_body(people, who):
    """Straight from the armpits and the thighs down, a knight's layers bunched up like clothes made for someone twice as big."""
    from orrunfx.cloth.outfit import EASE, Outfit, character_frame
    from orrunfx.cloth.pattern import _row_extent, outline_polygon

    e = engine_with(people, who)
    e.dress("fitted wool trousers, a fitted linen shirt", character=who)
    f = character_frame(e.scene, Outfit.from_dict(e.scene.outfits[0]["spec"]))
    made = {g.name.split("_")[-1]: {p.name: outline_polygon(p.outline, p.curves) for p in g.panels} for g in e.scene.garments}

    def wide(piece, names, v):
        return sum(np.subtract(*_row_extent(made[piece][n], v)[::-1]) for n in names)

    def darts(v):  # what they take in there
        return sum(w * max(0.0, 1.0 - abs(v - at) / (long / 2)) for g in e.scene.garments for p in g.panels for _u, at, w, long in p.inner_darts or ())

    hem = f.hem_z("ankle") - 0.02
    for z in np.linspace(f.z_ankle + 0.05, f.z_crotch - 0.25, 8):  # (above, the cloth goes under the body)
        assert -0.001 < wide("pants", ("front_l", "back_l"), z - hem) - f.leg_girth(z) < EASE["leg"]["fitted"] + 0.10, z  # (widest over the ankle: the seam runs straight down from the calf)
    top, hem = "top" if "top" in made else "shirt", f.hem_z("hip")
    for z in np.linspace(f.z_hip - 0.03, f.z_chest, 6):
        assert 0.02 < wide(top, ("front", "back"), z - hem) - darts(z - hem) - f.girth(z) < 0.17, z  # (most just under a narrow waist, where one seam and one dart can't follow the hips)


def test_a_narrow_tabard_is_a_strip_that_leaves_the_sides_to_be_seen(people):
    e = engine_with(people, "Ann")
    wide = {}
    for words in ("a wool tabard to the knee", "a narrow wool tabard to the knee"):
        e.dress(words, character="Ann")
        o = np.asarray(next(g for g in e.scene.garments if "tabard" in g.name or "top" in g.name).panels[0].outline)
        wide[words] = float(np.ptp(o[o[:, 1] < 0.01, 0]))
    regular, narrow = wide.values()
    assert 0.2 < narrow < 0.34 < regular


def test_a_narrow_waist_over_wide_hips_is_taken_in_with_darts(people):
    e = engine_with(people, "Ann")
    e.dress("a linen robe to the calf", character="Ann")
    front, back = e.scene.garments[0].panels[:2]
    assert len(front.inner_darts) == len(back.inner_darts) == 2
    (u0, v0, wide, long), (u1, v1, *_) = front.inner_darts
    assert u0 == -u1 and v0 == v1 and 0.012 < wide <= 0.05 and wide < 0.25 * long
    build(e.scene.garments[0])  # (they fit in the panel)
