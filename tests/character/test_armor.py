# SPDX-License-Identifier: GPL-3.0-or-later
"""Plate armor (docs/plans/plate-armor.md): what it is made of, that it slides without cutting itself, and that the scene,
the views, the renderer and exports have it. Bodies are checked by numbers; no pictures."""

from __future__ import annotations

import json

import numpy as np
import pytest

from orrunfx.character import armor as AR
from orrunfx.character import armory as AY
from orrunfx.character import person as P
from orrunfx.core.commands import CommandError, Engine

OPEN = (" glove",)  # leather, open where the hand goes in


@pytest.fixture(scope="module")
def man(tmp_path_factory):
    return P.build("Man", P.Spec(age=40, sex="male"), tmp_path_factory.mktemp("armor"), look=False)[0]


@pytest.fixture(scope="module")
def knight(man):
    return AY.make(man, {"armor": "knight"})


@pytest.fixture
def scene(man):
    e = Engine()
    e.create_object("character", "Man", package=man, tier="far")
    e.character_outfit("Man", "villager")
    return e


def edges_cut(armor, frames, only=None, step: int = 1) -> dict:
    """{(group, group): how many plate edges pass through a plate of the other}, and "share", of all edges: each edge
    against every triangle of another plate near it."""
    import warp as wp

    wp.init()
    X, T, own = [], [], []
    at = 0
    for i, p in enumerate(armor.plates):
        if p.weights is not None or only is not None and p.group not in only:
            continue
        t = p.solid.tris[p.solid.parts <= 1]
        u, inv = np.unique(t, return_inverse=True)
        X.append(p.solid.points[u] @ frames[i, :3, :3].T + frames[i, :3, 3])
        T.append(inv.reshape(-1, 3) + at)
        own.append(np.full(len(t), i))
        at += len(u)
    x, t, own = np.concatenate(X).astype(np.float32), np.concatenate(T).astype(np.int32), np.concatenate(own).astype(np.int32)
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])[::step]
    eo = np.concatenate([own, own, own])[::step]
    mesh = wp.Mesh(wp.array(x, dtype=wp.vec3, device="cpu"), wp.array(t.ravel(), dtype=int, device="cpu"))
    out = wp.zeros(len(e), dtype=int, device="cpu")
    wp.launch(_cut(), len(e), device="cpu", inputs=[
        mesh.id, wp.array(x[e[:, 0]], dtype=wp.vec3, device="cpu"), wp.array(x[e[:, 1]], dtype=wp.vec3, device="cpu"),
        wp.array(eo, dtype=int, device="cpu"), wp.array(own, dtype=int, device="cpu"), out])  # fmt: skip
    hit = out.numpy()
    got: dict = {}
    for a, b in zip(eo[hit >= 0], hit[hit >= 0], strict=True):
        key = tuple(sorted((armor.plates[a].group, armor.plates[b].group)))
        got[key] = got.get(key, 0) + 1
    got["share"] = float((hit >= 0).mean())
    return got


_kernel = None


def _cut():
    global _kernel
    if _kernel is None:
        import warp as wp

        def cut(mesh: wp.uint64, a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3), own: wp.array(dtype=int), face: wp.array(dtype=int),
                out: wp.array(dtype=int)):  # fmt: skip
            i = wp.tid()
            p, q = a[i], b[i]
            e = q - p
            it = wp.mesh_query_aabb(mesh, wp.min(p, q), wp.max(p, q))
            f = int(0)
            got = int(-1)
            while wp.mesh_query_aabb_next(it, f):
                if face[f] == own[i] or got >= 0:
                    continue
                v0 = wp.mesh_eval_position(mesh, f, 1.0, 0.0)
                e1 = wp.mesh_eval_position(mesh, f, 0.0, 1.0) - v0
                e2 = wp.mesh_eval_position(mesh, f, 0.0, 0.0) - v0
                h = wp.cross(e, e2)
                d = wp.dot(e1, h)
                if wp.abs(d) < 1e-16:
                    continue
                s = p - v0
                c = wp.cross(s, e1)
                u, v, t = wp.dot(s, h) / d, wp.dot(e, c) / d, wp.dot(e2, c) / d
                if u >= 0.0 and v >= 0.0 and u + v <= 1.0 and t >= 0.0 and t <= 1.0:
                    got = face[f]
            out[i] = got

        _kernel = wp.Kernel(cut)
    return _kernel


# -- the choices ----------------------------------------------------------------------------------------------------
def test_settings():
    s = AR.settings_of({"armor": "knight", "all": {"metal": "bronze", "points": 0.5}, "pieces": {"pauldrons": {"size": 1.4}, "left pauldron": {"spikes": 2}},
                        "without": ["helm"]})  # fmt: skip
    p = s["pieces"]
    assert "helm" not in p and {q["metal"] for q in p.values()} == {"bronze"}
    assert p["left pauldron"]["size"] == p["right pauldron"]["size"] == 1.4
    assert (p["left pauldron"]["spikes"], p["right pauldron"]["spikes"]) == (2, 0)
    assert AR.settings_of({}) == {}


@pytest.mark.parametrize("bad, why", [
    ({"armor": "tin"}, "no armor"), ({"armor": "knight", "all": {"shine": 1}}, "no setting"), ({"armor": "knight", "pieces": {"tail": {}}}, "no piece"),
    ({"armor": "knight", "all": {"metal": "cheese"}}, "no metal"), ({"armor": "knight", "all": {"thickness": 1.0}}, "thickness must be"),
    ({"armor": "knight", "pieces": {"helm": {"style": "bucket"}}}, "style must be"), ({"armor": "knight", "all": {"keel": float("nan")}}, "number"),
    ({"armor": "knight", "arms_out": "no"}, "true or false"), ({"armor": "knight", "extra": 1}, "no setting"), (["knight"], "by name"),
])  # fmt: skip
def test_wrong_settings_say_why(bad, why):
    with pytest.raises(ValueError, match=why):
        AR.settings_of(bad)


# -- the plates -----------------------------------------------------------------------------------------------------
def sound(armor) -> None:
    for p in armor.plates:
        s = p.solid
        e = np.sort(np.concatenate([s.tris[:, [0, 1]], s.tris[:, [1, 2]], s.tris[:, [2, 0]]]), 1)
        _u, uses = np.unique(e, axis=0, return_counts=True)
        assert np.isfinite(s.points).all()
        if not p.group.endswith(OPEN):
            assert (uses % 2 == 0).all(), f"{p.piece} ({p.group}) is open"
        v = s.points[s.tris]
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        assert np.linalg.norm(n, axis=1).min() > 0, p.piece
        assert np.einsum("ij,ij->i", v[:, 0], n).sum() > 0, f"{p.piece} faces inward"


def test_plates_are_closed_and_face_outward(knight):
    sound(knight)
    assert set(knight.pieces) == set(AR.names())


def test_thickness_is_what_was_asked(man):
    a, b = (AY.make(man, {"armor": "knight", "all": {"thickness": t}, "without": [n for n in AR.PIECES if n != "greaves"]}) for t in (0.0015, 0.004))
    for armor, t in ((a, 0.0015), (b, 0.004)):
        s = next(p for p in armor.plates if p.piece == "left greave").solid
        from scipy.spatial import cKDTree

        inner = np.setdiff1d(np.unique(s.tris[s.parts == 0]), np.flatnonzero((np.abs(s.points[:, None] - s.skin[None, ::97]) < 1e-9).all(2).any(1)))
        far = cKDTree(s.points[inner]).query(s.skin[:: max(len(s.skin) // 300, 1)] - s.normal[:: max(len(s.skin) // 300, 1)] * t * armor.scale)[0]
        assert np.median(far) < 0.0006, t


def test_standing_nothing_cuts(knight):
    got = edges_cut(knight, knight.frames(knight.bind))
    assert got["share"] < 2.5e-4, got  # a few edges at the toes and in the thumb's lames, inside the plates


def test_hinges_never_cut_themselves(knight, man):
    """Elbow and knee: the lames clear each other and the plates either side over the whole range; those two meet each other
    only when the limb is folded all the way, past what a real harness lets it do."""
    f = AY.Form(man, None, 0.01)
    for joint, dof, group, near, folded in (("l_lowarm", "flexion", "l elbow", ("l upper arm", "l forearm"), 75.0),
                                           ("l_lowleg", "flexion", "l knee", ("l thigh", "l shin"), 102.0)):  # fmt: skip
        axis, lo, hi = f.dofs[joint][dof]
        axis = np.asarray(axis, float) / np.linalg.norm(axis)
        i = knight.names.index(joint)
        kids = [n for n, name in enumerate(knight.names) if name.startswith((joint, "l_wrist", "l_foot", "l_talocrural"))]
        moved = []
        for d in np.arange(lo, hi, 12.0):
            R, W = AY._rot(axis * np.radians(d)), knight.bind.copy()
            piv = W[i, :3, 3].copy()
            W[kids, :3, :3] = R @ W[kids, :3, :3]
            W[kids, :3, 3] = (W[kids, :3, 3] - piv) @ R.T + piv
            F = knight._slide(W)[0]
            got = edges_cut(knight, F, only=(group, *near), step=2)
            assert all(group not in pair for pair in got if pair != "share"), (joint, d, got)
            assert d > folded or got["share"] == 0, (joint, d, got)
            moved.append(F[[n for n, p in enumerate(knight.plates) if p.group == near[1]][0]])
        turn = np.degrees(np.arccos(np.clip((np.trace(moved[0][:3, :3].T @ moved[-1][:3, :3]) - 1) / 2, -1, 1)))
        assert turn > 0.8 * (hi - lo - 12.0), "the limb did turn"


@pytest.mark.parametrize("name", ["knight", "crusader"])
def test_a_gauntlets_cuff_follows_the_forearm(man, name):
    """Over a loose sleeve too: a funnel little wider than the forearm's plate, close about the wrist."""
    a = AY.make(man, {"armor": name}, {"outfit": "villager"})
    of = {n: a.bind[i][:3, 3] for i, n in enumerate(a.names)}
    wrist, d = of["l_wrist"], of["l_lowarm"] - of["l_wrist"]
    d = d / np.linalg.norm(d)

    def reach(group):
        q = np.concatenate([p.solid.points for p in a.plates if p.group == group]) - wrist
        s = q @ d
        return s, np.linalg.norm(q - s[:, None] * d, axis=1)

    s, r = reach("l cuff")
    vs, vr = reach("l forearm")
    under = vr[vs < s.max()].max()
    assert r.max() < 1.35 * under
    assert r[s < s.min() + 0.005].max() < 0.055 and np.percentile(r[s < s.min() + 0.25 * np.ptp(s)], 99) < 0.62 * r.max()


def test_an_emblem_lies_on_the_breast_in_the_borders_metal(man):
    plain = AY.make(man, {"armor": "wandering knight", "pieces": {"cuirass": {"emblem": "none"}}})
    for shape in ("star", "cross", "diamond"):
        a = AY.make(man, {"armor": "wandering knight", "pieces": {"cuirass": {"emblem": shape, "emblem_size": 1.0}}})
        new = {n: x for n, x in a.rest.items() if n == "cuirass"}["cuirass"]
        x = new[~np.isin(np.round(new, 6).view("f4,f4,f4"), np.round(plain.rest["cuirass"], 6).view("f4,f4,f4"))[:, 0]]
        assert len(x) > 100, shape
        assert abs(x[:, 0].mean()) < 0.004 and np.ptp(x[:, 2]) == pytest.approx(0.104 * a.scale, rel=0.12), shape
        assert x[:, 1].max() < a.bind[a.names.index("c_neck")][1, 3], shape  # in front


def test_plates_and_borders_can_be_leather(man):
    s = AR.settings_of({"armor": "wandering knight"})["pieces"]
    from orrunfx.character import plates as PL

    assert AY.look_of(s["left vambrace"], PL.METAL)[:2] == ("leather", AR.LEATHERS["brown"])
    assert AY.look_of(s["cuirass"], PL.TRIM)[:2] == ("leather", AR.LEATHERS["black"])
    assert AY.look_of(s["cuirass"], PL.METAL)[0] == AY.look_of(s["cuirass"], PL.RIVET)[0] == "armor_worn"
    assert AY.look_of(s["left vambrace"], PL.RIVET)[0] == "armor_worn"  # rivets are metal


def test_a_breastplate_can_end_higher_and_a_shoulder_lie_flatter(man):
    def points(piece: str, **settings) -> np.ndarray:
        a = AY.make(man, {"armor": "knight", "detail": 0.01, "pieces": {piece.split()[-1] + ("s" if " " in piece else ""): settings}, "without": ["fauld", "tassets"]})
        return np.concatenate([p.solid.points for p in a.plates if p.piece == piece and p.weights is None])

    assert points("cuirass", length=0.1)[:, 2].min() > points("cuirass", length=1.0)[:, 2].min() + 0.03
    flat, round_ = (points("left pauldron", dome=d, size=1.4)[:, 2].max() for d in (0.0, 1.0))
    assert flat < round_ - 0.01


def test_a_gauntlet_with_no_cuff_and_no_fingers_is_a_glove(man):
    a = AY.make(man, {"armor": "knight", "detail": 0.01, "pieces": {"gauntlets": {"cuff": 0.0, "fingers": 0}}})
    assert {p.group for p in a.plates if p.piece == "left gauntlet"} <= {"l glove"} and "left gauntlet" in a.pieces


def test_a_loose_sleeve_stays_even_when_pressed_under_plates(man):
    """Pressing follows a smoothed direction: no spikes, so neighbours' faces don't turn against each other more than they did."""
    from orrunfx.character import plates as PL
    from orrunfx.character import wardrobe as WD

    worn = WD.make(man, {"outfit": "villager"})
    a = AY.make(man, {"armor": "knight"}, {"outfit": "villager"})
    how = [(p, d) for p, d in zip(worn.pieces, a.pressed, strict=True) if d is not None]
    assert how and max(np.abs(d[0]).max() for _, d in how) > 0.004

    def folded(x, t):  # faces that look away from their points' mean direction
        n = PL.normals(x, t)
        f = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
        return (np.einsum("ij,ij->i", f, n[t].sum(1)) < 0).mean()

    for p, d in how:
        assert folded(AY._press(p.points, p.tris, d), p.tris) < folded(np.asarray(p.points, float), p.tris) + 0.005


def test_a_pauldrons_edge_beside_the_helm_is_even(man):
    """It was cut in steps there: no corner of the rim turns sharply."""
    from collections import Counter

    a = AY.make(man, {"armor": "knight"})
    cop = max((p for p in a.plates if p.piece == "left pauldron" and p.weights is None), key=lambda p: len(p.solid.skin)).solid
    seen = Counter(tuple(sorted(e)) for t in cop.faces.tolist() for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])))
    nxt: dict = {}
    for (i, j), c in seen.items():
        if c == 1:
            nxt.setdefault(i, []).append(j)
            nxt.setdefault(j, []).append(i)
    x = cop.skin
    turns = []
    for i, two in nxt.items():
        if len(two) == 2:
            u, v = x[i] - x[two[0]], x[two[1]] - x[i]
            turns.append(np.degrees(np.arccos(np.clip(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12), -1, 1))))
    assert np.mean(np.array(turns) > 60) < 0.03


def test_left_and_right_can_differ_and_pieces_can_go(man):
    a = AY.make(man, {"armor": "shoulder guard"})
    assert "left pauldron" in a.pieces and "right pauldron" not in a.pieces and "cuirass" not in a.pieces
    sound(a)


@pytest.mark.slow
@pytest.mark.parametrize("who", [("Kid", 10, "female", 0.5), ("Heavy", 45, "male", 1.0), ("Thin", 25, "female", 0.0)], ids=lambda w: w[0])
def test_every_armor_on_every_body(who, tmp_path):
    name, age, sex, weight = who
    package = P.build(name, P.Spec(age=age, sex=sex, weight=weight), tmp_path, look=False)[0]
    for n in AR.ARMORS:
        a = AY.make(package, {"armor": n})
        sound(a)
        assert edges_cut(a, a.frames(a.bind))["share"] < 2e-3, n


# -- worn -----------------------------------------------------------------------------------------------------------
def _man(e):
    return next(c for c in e.scene.characters if c.name == "Man")


def test_command_changes_and_undo(scene):
    got = scene.character_armor("Man", "knight", settings={"trim": "gold"}, pieces={"left pauldron": {"size": 1.4}})
    assert got["triangles"] > 100_000 and got["pieces"]["left pauldron"]["size"] == 1.4
    scene.character_armor("Man", pieces={"pauldrons": {"size": 1.2}})  # what is said last counts, for both sides
    p = AR.settings_of(_man(scene).armor)["pieces"]
    assert p["left pauldron"]["size"] == p["right pauldron"]["size"] == 1.2 and p["helm"]["trim"] == "gold"
    scene.character_armor("Man", settings={"size": 1.0}, without=["helm"])
    now = _man(scene).armor
    assert AR.settings_of(now)["pieces"]["left pauldron"]["size"] == 1.0 and now["without"] == ["helm"]
    scene.character_armor("Man", "none")
    assert _man(scene).armor == {}
    scene.undo()
    assert _man(scene).armor == now
    with pytest.raises(CommandError, match="can't wear that: no metal"):
        scene.character_armor("Man", settings={"metal": "cheese"})
    assert _man(scene).armor == now
    assert set(scene.list_armors()["armors"]) == set(AR.ARMORS)


def test_a_skirt_hangs_over_plated_legs(man):
    from orrunfx.character import wardrobe as WD

    fit = {"outfit": "villager"}
    a, worn = AY.make(man, {"armor": "knight"}, fit), WD.make(man, fit)
    i = next(n for n, p in enumerate(worn.pieces) if p.name == "tunic skirt")
    posed = worn.pose(a.bind, np.zeros(3))
    plated = AY.dressed("Man", posed, a.pose(a.bind))[0]["Man.tunic skirt"]
    ids = np.unique(plated["triangles"][np.concatenate([q for _w, _f, q in plated["panels"]])])
    low = ids[ids < worn.pieces[i].outer]
    low = low[worn.pieces[i].loose[low] > 0.9]

    def inside(x):
        """How far the skirt goes into the thighs' capsules."""
        deep = np.full(len(x), -1.0)
        for p, q, ra, rb in a.pose(a.bind).legs():
            u = q - p
            t = np.clip((x - p) @ u / (u @ u), 0, 1)
            deep = np.maximum(deep, ra + t * (rb - ra) - np.linalg.norm(x - p - t[:, None] * u, axis=1))
        return deep.max()

    assert inside(posed.points[i][low]) > 0.004 and inside(plated["points"][low]) < 0.001


def test_rivets_say_how_many(man):
    some = [AY.make(man, {"armor": "knight", "all": {"rivets": r}, "without": [n for n in AR.PIECES if n != "greaves"]}).triangles for r in (0, 0.5, 1, 2)]
    assert some == sorted(set(some))


def character_view_of(scene):
    from orrunfx.core import character_view

    return character_view.gather(scene)["Man"]


def test_saves_and_opens(scene, tmp_path):
    scene.character_armor("Man", "footman", settings={"metal": [0.2, 0.3, 0.4]})
    scene.save_scene(str(tmp_path / "a.orrun"))
    data = json.loads((tmp_path / "a.orrun").read_text())
    assert data["format"]["version"] >= 51 and data["characters"][0]["armor"]["armor"] == "footman"
    e = Engine()
    e.load_scene(str(tmp_path / "a.orrun"))
    assert _man(e).armor == _man(scene).armor


def test_drawn_the_same_live_and_cooked_and_in_exports(scene, tmp_path):
    from orrunfx.core import character_view
    from orrunfx.core.cache import CacheRecorder, outfit_pieces
    from orrunfx.solvers.character import live_outfit, pose_at, worn_pose

    scene.character_armor("Man", "footman")
    scene.character_motion("Man", "walk", seconds=1)
    scene.step(6)
    c, so = _man(scene), scene.sim.solvers["character"]
    entry = character_view.gather(scene)["Man"]
    drawn = entry["outfit"]
    assert {"Man.tunic", "Man.cuirass", "Man.left pauldron"} <= set(drawn) and "armor_error" not in entry
    pose = pose_at(c, 6 / 24)
    pieces, hidden = live_outfit(c, 6 / 24, worn_pose(c, pose, 6 / 24))
    assert hidden.any() and (hidden == entry["hidden"]).all()
    for n, p in pieces.items():
        assert np.abs(p["points"] - drawn[n]["points"]).max() < 2e-3, n
    part = drawn["Man.cuirass"]
    assert np.allclose(np.linalg.norm(part["normals"], axis=1), 1.0, atol=1e-3) and len(part["rest"]) == len(part["points"])
    assert sorted(np.concatenate([ids for _w, _f, ids in part["panels"]]).tolist()) == list(range(len(part["triangles"])))
    assert so.armor_error("Man") == ""
    rec = CacheRecorder()
    rec.record(scene.sim)
    worn = outfit_pieces(scene.scene)
    assert {"Man.cuirass", "Man.tunic"} <= set(worn) <= set(rec.frames[0]["cloth"])
    rec.write_usda(str(tmp_path / "a.usda"), scene.scene)
    assert "Man_cuirass" in (tmp_path / "a.usda").read_text()


def test_a_bake_plays_back_with_what_is_worn_and_exports_all_its_metals(scene, tmp_path):
    from orrunfx.core.baked import BakedFrames
    from orrunfx.core.cache import CacheRecorder
    from orrunfx.interchange.gather import _paint, _recorded

    scene.character_armor("Man", "footman", settings={"trim": "gold"})
    scene.step(1)
    rec = CacheRecorder(tmp_path / "a.cache")
    rec.record(scene.sim)
    rec.close()
    live = character_view_of(scene)["outfit"]
    snap = BakedFrames(tmp_path / "a.cache").snapshot(scene, scene.sim.frame)
    man = snap.characters["Man"]
    assert np.allclose(man["mesh"]["points"], scene.sim.solvers["character"].skin_mesh("Man")[0], atol=1e-5), "the skin plays back too"
    got = man["outfit"]
    assert set(got) <= set(snap.cloth), "the views draw it"
    assert set(got) == set(live)
    for n in ("Man.cuirass", "Man.tunic"):
        a, b = got[n], live[n]
        assert np.allclose(a["points"], b["points"], atol=1e-6)
        assert {w: tuple(rgb) for w, rgb in a["colours"].items()} == {w: tuple(rgb) for w, rgb in b["colours"].items()}
        for (what, fabric, ids), (what2, fabric2, ids2) in zip(a["panels"], b["panels"], strict=True):
            assert (what, fabric) == (what2, fabric2) and (a["triangles"][ids] == b["triangles"][ids2]).all()
    a, b = got["Man.cuirass"], live["Man.cuirass"]
    assert a["rough"] == b["rough"] and a["finish"] == b["finish"] and np.allclose(a["rest"], b["rest"])
    assert (a["normals"] * b["normals"]).sum(1).min() > 0.99
    # the tunic under the breastplate is out of the recording, as it is out of the views
    assert len(got["Man.tunic"]["triangles"]) == sum(len(ids) for _w, _f, ids in live["Man.tunic"]["panels"]) < len(live["Man.tunic"]["triangles"])
    doc = _recorded(rec, scene.scene)
    _paint(doc, scene.scene, rec)
    metals = {m.name: m for m in doc.materials}
    assert metals["Man.cuirass border"].colour != metals["Man.cuirass"].colour and metals["Man.cuirass"].metallic == 1.0
    assert metals["Man.cuirass straps"].metallic == 0.0


def test_a_pair_is_copied_as_far_as_it_is_worn(scene, monkeypatch):
    from orrunfx import interchange

    made = []
    monkeypatch.setattr(interchange, "write", lambda doc, _path: made.append(doc))
    monkeypatch.setattr(scene, "import_scene", lambda _p, kind, name: {"node": name})
    scene.character_armor("Man", "footman", without=["left pauldron"])
    assert list(scene.armor_to_objects("Man", ["pauldrons"])["objects"]) == ["right pauldron"]
    assert {m.metallic for m in made[0].materials if m.name in ("straps", "glove")} <= {0.0}
    with pytest.raises(CommandError, match="doesn't wear left pauldron"):
        scene.armor_to_objects("Man", ["left pauldron"])


def test_shared_measures_fit_the_piece_that_needs_most_room():
    s = AR.settings_of({"armor": "knight", "pieces": {"left vambrace": {"clearance": 0.012}}})
    kit = AY.Kit(None, "left rerebrace", s["pieces"]["left rerebrace"], every=s["pieces"])  # type: ignore[arg-type]
    own = s["pieces"]["left rerebrace"]["clearance"]
    assert kit.roomiest("rerebraces", "vambraces", side="l").p["clearance"] == 0.012 > own
    assert kit.roomiest("rerebraces", "vambraces", side="r").p["clearance"] == own and kit.p["clearance"] == own


def test_arms_keep_clear_and_that_can_be_turned_off(scene):
    from orrunfx.solvers.character import pose_at, worn_pose

    scene.character_armor("Man", "knight")
    scene.character_motion("Man", "stand", seconds=1)
    c = _man(scene)
    pose = pose_at(c, 0.5)
    out = worn_pose(c, pose, 0.5)
    assert {k for k in out if np.abs(np.subtract(out[k], pose.get(k, (0, 0, 0)))).max() > 1e-6} == {"l_uparm", "r_uparm"}
    scene.character_armor("Man", arms_out=False)
    assert worn_pose(_man(scene), pose, 0.5) is pose


def test_what_hangs_on_a_hand_follows_the_arm_as_it_is_drawn(scene):
    from orrunfx.character.core.skinning import world_from_spec
    from orrunfx.core import attach as AT
    from orrunfx.solvers.character import load_character, worn_pose_at

    scene.character_armor("Man", "knight")
    scene.character_motion("Man", "stand", seconds=1)
    c, fps = _man(scene), float(scene.scene.settings.fps)
    got = AT.Places(scene.scene.graph, scene.scene, 12.0, scene.motion).place("Man", "BONE", "r_wrist")
    ch = load_character(c)
    drawn = world_from_spec(ch, worn_pose_at(c, 12.0 / fps))[[str(n) for n in ch.skeleton.joints].index("r_wrist")]
    root = AT.Places(scene.scene.graph, scene.scene, 12.0, scene.motion).place("Man", "BONE")
    assert np.allclose(got, root @ drawn, atol=1e-5)


def test_a_broken_armor_leaves_the_person_drawn(scene, monkeypatch):
    from orrunfx.core import character_view

    scene.character_armor("Man", "footman")
    monkeypatch.setattr(AY, "make", lambda *_a: (_ for _ in ()).throw(ValueError("too small")))
    scene._invalidate()
    scene.step(1)
    entry = character_view.gather(scene)["Man"]
    assert entry["armor_error"] == "too small" and "Man.tunic" in entry["outfit"]


def test_hair_goes_under_a_helm():
    hair = {"style": "bob", "beard": "full", "melanin": 0.4}
    assert "style" not in AY.under_helm({"armor": "knight"}, hair) and AY.under_helm({"armor": "knight"}, hair)["beard"] == "full"
    assert "melanin" not in AY.under_helm({"armor": "knight"}, {"beard": "full"})  # its age still says
    assert AY.under_helm({"armor": "knight", "without": ["helm"]}, hair) is hair and AY.under_helm({}, hair) is hair
    assert AY.under_helm({"armor": "knight", "pieces": {"helm": {"style": "circlet"}}}, hair) is hair


def test_colliders_for_cloth(scene):
    scene.character_armor("Man", "footman")
    scene.character_motion("Man", "walk", seconds=1)
    x, t = AY.colliders(_man(scene), [0.0, 0.25, 0.5])
    assert x.shape[0] == 3 and t.max() < x.shape[1] and np.isfinite(x).all() and np.abs(x[2] - x[0]).max() > 0.01
    v = x[0][t]
    assert np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).min() > 0


def test_plates_become_objects(scene, monkeypatch, tmp_path):
    from orrunfx.character import armor_commands

    monkeypatch.setattr(armor_commands, "characters_dir", lambda: tmp_path)
    scene.character_armor("Man", "footman")
    got = scene.armor_to_objects("Man", ["pauldrons"])["objects"]
    assert set(got) == {"left pauldron", "right pauldron"} and set(got.values()) <= set(scene.scene.graph["nodes"])
    with pytest.raises(CommandError, match="doesn't wear"):
        scene.armor_to_objects("Man", ["greaves"])


def test_looks_compile():
    from orrunfx.character import armor_look

    texts = {n: armor_look.text(n) for n in AR.FINISHES}
    assert len(set(texts.values())) == 4
    a = armor_look.attrs(np.zeros((5, 3)), np.tile([0.0, 0.0, 1.0], (5, 1)), (0.1, 0.2, 0.3), 0.25)
    assert (a["N"] == [0, 0, 1]).all(), "polished plates are shaded smooth"
    assert a["tint"].shape == (5, 4) and a["tint"][0, 3] == pytest.approx(0.25)
