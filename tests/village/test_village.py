# SPDX-License-Identifier: GPL-3.0-or-later
"""Villages, buildings and ruins (docs/VILLAGES.md; what counts as done: docs/plans/village.md)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from orrunfx.core import nodegraph  # noqa: F401  (registers the nodes the looks are made of)
from orrunfx.core.commands import CommandError, Engine
from orrunfx.scatter.ground import Ground, Land
from orrunfx.terrain.core import Terrain
from orrunfx.terrain.grading import graded
from orrunfx.village import age as A
from orrunfx.village import design as D
from orrunfx.village import kit as K
from orrunfx.village import layout as Y
from orrunfx.village import people as P
from orrunfx.village import style as ST
from orrunfx.village.build import build

FLAT = Ground((-1500, -1500, 1500, 1500))


@pytest.fixture(scope="module")
def hills():
    return Land(Terrain({"size": 96, "cell": 30.0, "seed": 4}, {"uplift": 0.35, "steps": 20, "levels": 2}))


# -- who builds what ----------------------------------------------------------------------------------------------------------------
def kinds(**kw) -> dict:
    out: dict = {}
    for n in P.what_they_build(P.Settlement(**kw)):
        out[n.kind] = out.get(n.kind, 0) + 1
    return out


def test_what_they_build_follows_from_who_they_are():
    calm, raided = kinds(count=200, threat=0.1), kinds(count=200, threat=0.8)
    assert "watchtower" not in calm and raided["watchtower"] >= 1 and "barracks" in raided
    assert "keep" in kinds(size="city", count=6000, leader="lord") and "keep" not in kinds(size="city", count=6000, leader="council")
    assert "smokehouse" in kinds(work=(("fishing", 1.0),)) and "barn" not in kinds(work=(("fishing", 1.0),))
    small, large = kinds(count=100), kinds(count=300)
    homes = lambda k: sum(k.get(x, 0) for x in ("hut", "cottage", "house", "farmhouse"))  # noqa: E731
    assert homes(large) == pytest.approx(3 * homes(small), rel=0.1) and large["well"] > small["well"]


def test_every_building_has_a_reason_and_a_name_of_its_own():
    needs = P.what_they_build(P.Settlement(count=300, threat=0.8, leader="lord"))
    assert all(n.why for n in needs) and len({n.name for n in needs}) == len(needs)


def test_even_wealth_makes_even_houses():
    spread = lambda e: float(np.std(P.households(P.Settlement(count=400, evenness=e))))  # noqa: E731
    assert spread(1.0) < 0.02 < 0.1 < spread(0.0)


def test_a_wrong_word_is_told_plainly():
    with pytest.raises(ValueError, match="no work called"):
        P.Settlement(work=(("dancing", 1.0),)).checked()
    with pytest.raises(ValueError, match="no building called"):
        D.design("castle in the air")
    with pytest.raises(ValueError, match="style has no"):
        ST.own("log", colour=1)


# -- buildings ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("people", list(P.PEOPLES))
def test_every_room_can_be_reached_whoever_lives_there(people):
    for kind, wealth, seed in itertools.product(D.KINDS, (0.1, 0.9), (1, 2)):
        d = D.design(kind, people, "", wealth, seed)
        assert D.reachable(d) == set(range(len(d.rooms))), f"{people} {kind}"


def test_doors_and_storeys_fit_the_people():
    for name in ("dwarf", "human", "orc"):
        f = P.PEOPLES[name]
        d = D.design("house", name, "", 0.5, 1)
        doors = [h for p in d.parts for hs in p.holes.values() for h in hs if h.kind == "door"]
        assert doors and all(h.hi - h.lo > f.height for h in doors)
        assert all(s.high > f.height * 1.05 for p in d.parts for s in p.storeys)


def test_the_outside_is_the_same_at_every_detail():
    d = D.design("cottage", seed=3)
    a, b = (build(d, lv).boxes() for lv in ("village", "hero"))
    for low, high in ((a[:, 0].min(0), b[:, 0].min(0)), (a[:, 1].max(0), b[:, 1].max(0))):
        assert np.abs(low - high).max() < 0.12


def test_the_same_seed_gives_the_same_house_and_another_seed_another():
    a, b, c = (build(D.design("house", seed=s), "village") for s in (5, 5, 6))
    assert np.array_equal(a.P, b.P) and np.array_equal(a.which, b.which) and len(a.P) != len(c.P)


def test_doors_and_shutters_turn_on_their_hinges():
    b = build(D.design("cottage", seed=3), "village")
    assert b.hinges
    o = b.opened(1.0)
    moved = np.linalg.norm(o.P - b.P, axis=1) > 0.05
    in_hinge = np.zeros(len(b.P), bool)
    for h in b.hinges:
        in_hinge[h[0] : h[1]] = True
    assert moved.any() and not (moved & ~in_hinge).any()
    assert np.allclose(np.linalg.det(o.A), np.linalg.det(b.A))


# -- age ----------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cause", A.CAUSES)
@pytest.mark.parametrize("kind", ["cottage", "house", "keep", "barn"])
def test_a_ruin_is_lower_and_its_pieces_rest_on_something(kind, cause):
    d = D.design(kind, "human", "stone and slate", 0.5, 3)
    new, old = build(d, "village"), build(d, "village", A.wear(d, 1.0, cause, 3))
    assert old.boxes()[:, 1, 2].max() <= new.boxes()[:, 1, 2].max() + 0.05
    assert len(old.P) and floating(old) == []


def floating(b, gap: float = 0.16) -> list:
    """Pieces that neither touch the ground nor another piece or sheet that leads down to it."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    B = b.boxes()
    sheets = [np.asarray(s.geo.P, float) for s in b.sheets]
    pts = np.concatenate(sheets) if sheets else np.zeros((0, 3))
    n = len(B)
    lo, hi = B[:, 0] - gap / 2, B[:, 1] + gap / 2
    mid, r = 0.5 * (lo + hi), 0.5 * np.linalg.norm(hi - lo, axis=1)
    pairs = []
    tree = cKDTree(mid)
    big = r > np.percentile(r, 95)
    lim = float(np.percentile(r, 95))
    q = tree.query_pairs(2 * lim, output_type="ndarray")
    pairs.append(q)
    for i in np.flatnonzero(big):
        j = np.asarray(tree.query_ball_point(mid[i], r[i] + r.max()), int)
        pairs.append(np.column_stack([np.full(len(j), i), j]))
    E = np.concatenate(pairs)
    ok = ((lo[E[:, 0]] <= hi[E[:, 1]]) & (lo[E[:, 1]] <= hi[E[:, 0]])).all(1)
    E = E[ok]
    parts = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (n, n)), directed=False)[1]
    held = np.zeros(parts.max() + 1, bool)
    held[parts[lo[:, 2] < 0.05]] = True
    if len(pts):
        s = cKDTree(pts)
        for i in range(n):
            if not held[parts[i]]:
                j = s.query_ball_point(mid[i], r[i] + 0.3)
                if len(j) and ((pts[j] > lo[i] - 0.2) & (pts[j] < hi[i] + 0.2)).all(1).any():
                    held[parts[i]] = True
    return [(b.names[b.which[i]], np.round(mid[i], 2).tolist()) for i in np.flatnonzero(~held[parts])][:5]


def test_what_is_looked_after_stays():
    d = D.design("house", "human", "stone and slate", 0.5, 3)

    def slates(keep) -> int:
        b = build(d, "village", A.wear(d, 0.9, "time", 3, keep))
        up = b.P[:, 2] > 2.0  # (not the ones that came down)
        return sum(b.names[i].startswith("slate") for i in b.which[up])

    assert slates(("roof",)) > slates(())


def test_age_nought_is_the_new_house():
    d = D.design("cottage", seed=3)
    assert np.array_equal(build(d, "village").P, build(d, "village", A.wear(d, 0.0)).P)


# -- where it stands ----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [dict(), dict(count=180, threat=0.8, leader="lord", seed=3), dict(people="dwarf", work=(("mining", 1.0),), seed=5), dict(size="town", count=600, work=(("trade", 1.0),))])
def test_everything_finds_a_place_and_nothing_overlaps(hills, kw):
    for ground in (FLAT, hills):
        o = Y.layout(P.Settlement(**kw), ground)
        assert len(o.left_out) <= (0 if ground is FLAT else 0.05 * len(o.places))
        assert Y.overlaps(o) == []
        for w in o.ways:
            assert w.steepest() <= Y.STEEP[w.kind] * 1.25 + 1e-6, (w.kind, w.steepest())


def _along(o):
    """(way, rise over run each metre of it) on the finished land."""
    for w in o.ways:
        q = Y._evenly(w.points[:, :2], 1.0)
        z = o.height(q[:, 0], q[:, 1])
        yield w, np.abs(np.diff(z)) / np.maximum(np.hypot(*np.diff(q, axis=0).T), 1e-6)


@pytest.mark.parametrize("size, count, seed", [("village", 100, 2), ("village", 300, 3), ("town", 600, 3)])
def test_the_finished_land_along_a_way_is_no_steeper_than_people_walk(hills, size, count, seed):
    """Where ways meet, and beside the level place of a house, too: not only the height each way was planned at."""
    o = Y.layout(P.Settlement(count=count, size=size, seed=seed), hills)
    steep = np.concatenate([r > 1.25 * Y.STEEP[w.kind] for w, r in _along(o)])
    assert steep.mean() < 0.001, f"{steep.sum()} of {len(steep)} m"
    assert max(r.max() for _w, r in _along(o)) < 0.6


@pytest.mark.parametrize("land", ["flat", "hills"])
def test_no_way_runs_through_a_building_and_every_door_has_one(land, hills):
    o = Y.layout(P.Settlement(count=600, size="town", seed=1), hills if land == "hills" else Ground((-900, -900, 900, 900)))
    lines = [(w, Y._evenly(w.points[:, :2], 0.3)) for w in o.ways]
    every = np.vstack([q for _w, q in lines])
    assert not o.left_out
    for p in o.places:
        if math.dist((p.x, p.y), o.centre) < o.square:  # the open middle: people walk round the well
            continue
        x0, y0, x1, y1 = p.design.box()
        c, s = math.cos(p.turn), math.sin(p.turn)
        for w, q in lines:
            d = q - (p.x, p.y)
            u, v = d @ [c, s], d @ [-s, c]
            through = (u > x0 + 0.3) & (u < x1 - 0.3) & (v > y0 + 0.3) & (v < y1 - 0.3)
            assert w.to == p.need.name or not through.any(), (w.kind, w.to, p.need.name)
        if p.need.kind != "well":
            assert np.hypot(*(every - p.out(*p.design.door)).T).min() < 4.0, p.need.name


def test_the_floor_plan_has_rooms_and_doors():
    from orrunfx.core.village_nodes import plan

    d = D.design("house", "human", "", 0.5, 3)
    g = plan(d)
    what = list(g.attribs["prim"]["what"])
    assert what.count("room") == len(d.rooms) and what.count("wall") == sum(len(p.storeys) for p in d.parts) and "door" in what
    assert [bool(c) for c in g.prim_closed] == [w != "door" for w in what]


def test_lime_stains_once_the_roof_lets_rain_in():
    from orrunfx.village.build import _Maker

    d = D.design("cottage", "human", "", 0.5, 3)
    new, lived, ruin = (np.mean(_Maker(None, d, A.wear(d, a), True).plaster) for a in (0.0, 0.2, 1.0))
    assert new == pytest.approx(lived, rel=0.02) and ruin < 0.7 * new


def test_houses_stand_level_and_on_the_ground(hills):
    o = Y.layout(P.Settlement(count=100, seed=2), hills)
    for p in o.places:
        c = p.corners(-0.8)
        assert np.ptp(o.height(c[:, 0], c[:, 1])) < 0.02 and abs(o.height(c[:1, 0], c[:1, 1])[0] - p.z) < 0.02


def test_a_pinned_building_stays_where_it_was_put():
    s = P.Settlement(count=80)
    needs = P.what_they_build(s)
    needs[4].pinned = (33.0, -21.0, 45.0)
    for spread in (1.0, 1.4):
        o = Y.layout(s, FLAT, needs, spread=spread)
        p = next(q for q in o.places if q.need.name == needs[4].name)
        assert (p.x, p.y) == (33.0, -21.0) and np.degrees(p.turn) == pytest.approx(45.0)
        assert Y.overlaps(o) == []


def test_a_threatened_place_has_a_wall_with_a_gate_on_every_road():
    o = Y.layout(P.Settlement(count=150, threat=0.8), FLAT)
    assert o.circuit.kind == "palisade" and len(o.circuit.gates) >= sum(w.to == "out" for w in o.ways)
    assert Y.layout(P.Settlement(count=150, threat=0.0), FLAT).circuit is None


def test_the_levelled_land_is_the_old_land_elsewhere(hills):
    o = Y.layout(P.Settlement(count=60), hills)
    t = hills.t.with_feature(o.grading())
    assert t.macro_key() == hills.t.macro_key()
    p = o.places[0]
    assert t.height(np.array([p.x]), np.array([p.y]))[0] == pytest.approx(p.z, abs=0.02)
    far = np.array([o.box[2] + 60.0]), np.array([o.box[3] + 60.0])
    assert t.height(*far)[0] == hills.t.height(*far)[0]


def test_grading_a_tile_is_the_same_as_grading_it_all():
    f = {"pads": [[3, 4, 0.5, 4, 2, 7.0, 2]], "paths": [{"points": [[-20, 0, 1], [0, 2, 3], [25, 5, 2]], "width": 3, "blend": 2}]}
    x, y = np.meshgrid(np.linspace(-30, 30, 61), np.linspace(-15, 15, 31))
    all_ = graded(f, x, y, 0 * x)
    assert np.allclose(all_[5:9, 20:40], graded(f, x[5:9, 20:40], y[5:9, 20:40], 0 * x[5:9, 20:40]), atol=1e-12)
    assert all_[19, 33] == pytest.approx(7.0)


# -- nodes and commands -------------------------------------------------------------------------------------------------------------
def test_a_village_is_built_changed_and_taken_back():
    e = Engine()
    r = e.village_add(count=40, seed=4, settings={"threat": 0.5})
    v = r["nodes"]["village"]
    e.set_node_param(v, "detail", "far")
    n = e.geometry(v).count("point")
    assert n > 100 and r["wall"] == "palisade" and not r["no_room_for"]
    name = r["buildings"][-1]["name"]
    now = e.building_change(v, name, {"wealth": 0.9}, at=[60, 60], turn=30)["now"]
    assert now["at"][:2] == [60.0, 60.0] and now["turn"] == 30.0
    e.village_set(v, {"count": 70})
    assert next(b for b in e.village_read(v)["buildings"] if b["name"] == name)["at"][:2] == [60.0, 60.0]
    e.building_change(v, name, remove=True)
    assert all(b["name"] != name for b in e.village_read(v)["buildings"])
    e.undo()
    assert any(b["name"] == name for b in e.village_read(v)["buildings"])
    with pytest.raises(CommandError, match="no setting"):
        e.building_change(v, name, {"wings": 3})


def test_a_village_on_a_terrain_levels_it_and_keeps_the_plants_off():
    e = Engine()
    e.create_node("terrain_macro", "land", {})
    r = e.village_add(count=40, on="land")
    layout = r["nodes"]["layout"]
    assert any(ln["from"] == "land" and ln["to"] == layout for ln in e.scene.graph["links"])
    o = e._cooked_value(layout, "built")
    p = r["buildings"][0]["at"]
    assert o.at(np.array([p[0]]), np.array([p[1]]))[0] > 0.9


@pytest.mark.parametrize("node,params", [("building_wall", {"kind": k}) for k in ST.WALLS] + [("building_roof", {"cover": k, "shape": s}) for k, s in (("thatch", "hip"), ("tile", "gable"), ("metal", "leanto"))]
                         + [("building_stairs", {"shape": s, "rail": "both"}) for s in ("straight", "L", "U", "winding")] + [("building_fence", {"kind": k}) for k in ("wattle", "rail", "wall", "mud", "pickets")])  # fmt: skip
def test_the_parts_make_something(node, params):
    e = Engine()
    e.create_node(node, "a", params)
    assert e.geometry("a").count("point") >= 2


@pytest.mark.parametrize("pattern", ["square", "offset", "herringbone", "basket", "windmill", "stepping", "boards"])
def test_floors_cover_the_floor_once(pattern):
    from orrunfx.village.town import floor

    k = K.Kit(1)
    k.part("floor")
    floor(k, pattern, 2.4, 2.4, 0.3, 3.0, 0.0, 0.03, 0.0)
    B = k.built().boxes()
    x, y = np.meshgrid(np.linspace(-0.85, 0.85, 83), np.linspace(-0.85, 0.85, 79))
    n = sum(((x > b[0, 0]) & (x < b[1, 0]) & (y > b[0, 1]) & (y < b[1, 1])).astype(int) for b in B)
    if pattern != "stepping":  # (that one lies askew: its boxes are larger than its pieces)
        assert (n == 0).mean() < 0.03 and (n > 1).mean() < 0.05


@pytest.mark.parametrize("kind,style", [("cottage", "log"), ("house", "half timber")])
def test_no_daylight_through_a_closed_house(kind, style):
    """Rays from inside every room end on a wall, roof, floor, door or shutter; only the cracks round doors and shutters let a few by."""
    wp = pytest.importorskip("warp")
    d = D.design(kind, "human", style, 0.5, 3)
    b = build(d, "hero")
    points, faces, n = [], [], 0
    for w, name in enumerate(b.names):
        i = np.flatnonzero(b.which == w)
        if len(i):
            g = K.shape(name, 0.3)
            p, t = np.asarray(g.P, float), triangles(g)
            q = np.einsum("nij,vj->nvi", b.A[i], p) + b.P[i][:, None]
            faces.append((t[None] + (n + np.arange(len(i)) * len(p))[:, None, None]).reshape(-1, 3))
            points.append(q.reshape(-1, 3))
            n += len(i) * len(p)
    for s in b.sheets:
        points.append(np.asarray(s.geo.P, float))
        faces.append(triangles(s.geo) + n)
        n += len(s.geo.P)
    mesh = wp.Mesh(wp.array(np.concatenate(points).astype("f4"), dtype=wp.vec3, device="cpu"), wp.array(np.concatenate(faces).ravel().astype("i4"), dtype=int, device="cpu"))
    rng, rays = np.random.default_rng(0), 50_000
    for r in d.rooms:
        z = d.parts[r.part].storeys[r.storey].z + 1.2
        o = np.column_stack([rng.uniform(r.x0 + 0.3, r.x1 - 0.3, rays), rng.uniform(r.y0 + 0.3, r.y1 - 0.3, rays), np.full(rays, z)])
        v = rng.normal(size=(rays, 3))
        v /= np.linalg.norm(v, axis=1)[:, None]
        hit = wp.zeros(rays, dtype=float, device="cpu")
        wp.launch(_cast(wp), rays, [mesh.id, wp.array(o.astype("f4"), dtype=wp.vec3, device="cpu"), wp.array(v.astype("f4"), dtype=wp.vec3, device="cpu")], [hit], device="cpu")
        out = hit.numpy() < 0
        assert out.mean() < 2e-4, f"{r.use}: {out.sum()} of {rays} rays got out"
        assert (np.abs(v[out, 2]) < 0.6).all(), f"{r.use}: daylight through the roof"


def triangles(g) -> np.ndarray:
    t = g.triangles()
    return np.asarray(t[0] if isinstance(t, tuple) else t, int).reshape(-1, 3)


def _cast(wp):
    @wp.kernel(module="unique")
    def cast(m: wp.uint64, o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), hit: wp.array(dtype=float)):
        i = wp.tid()
        q = wp.mesh_query_ray(m, o[i], d[i], 200.0)
        hit[i] = wp.where(q.result, q.t, -1.0)

    return cast


# -- what the review of 2026-12-24 found -------------------------------------------------------------------------------------------
def test_a_village_goes_on_land_with_plants_and_a_second_one_beside_it():
    e = Engine()
    e.create_node("terrain_macro", "land", {"size": 128, "cell": 12.0, "steps": 10, "uplift": 0.1, "seed": 4})
    plants = e.plants_add("oak", on="land")["nodes"]["plants"]
    a = e.village_add(count=30, on="land", name="a")
    links = e.scene.graph["links"]
    assert any(ln["to"] == plants and ln["from"] == a["nodes"]["layout"] for ln in links)
    assert a["nodes"]["clear"] in e.scene.graph["nodes"]
    e.set_node_param(plants, "reach", 30.0) if "reach" in e.scene.graph["nodes"][plants]["params"] else None
    from orrunfx.terrain.watch import shown_node

    assert shown_node(e.scene.graph) == a["nodes"]["layout"]
    b = e.village_add(count=30, on="land", name="b")
    assert np.hypot(*np.subtract(a["middle"], b["middle"])) > a["radius"] + b["radius"]
    assert any(ln["from"] == a["nodes"]["layout"] and ln["out"] == "land" and ln["to"] == b["nodes"]["layout"] for ln in e.scene.graph["links"])


def test_one_rule_keeps_everything_that_grows_off_a_village():
    e = Engine()
    e.create_node("terrain_macro", "land", {"size": 128, "cell": 12.0, "steps": 10, "uplift": 0.1, "seed": 4})
    plants = [e.plants_add(k, on="land")["nodes"]["plants"] for k in ("oak", "beech", "oak")]
    r = e.village_add(count=30, on="land")
    g = e.scene.graph
    rules = [k for k, n in g["nodes"].items() if k.startswith("off_the_village")]
    assert rules == [r["nodes"]["clear"]]  # not one more, wired to nothing, for each kind of plant
    assert {ln["to"] for ln in g["links"] if ln["from"] == rules[0]} == set(plants)


def test_a_loft_window_stands_beside_every_kind_of_chimney():
    from orrunfx.village.design import design

    seen = set()
    for style in ("shanty", next(k for k, v in ST.STYLES.items() if v.chimney == "stack")):
        for seed in range(8):
            d = design("house", "human", style, 0.6, seed, loft=True)
            for n, p in enumerate(d.parts):
                for side in range(4):
                    holes = p.gable_holes.get(side, [])  # (a low gable has no room beside a chimney, and gets none)
                    c = np.array(p.corners(len(p.storeys) - 1))
                    a, b = c[side], c[(side + 1) % 4]
                    u = (b - a) / np.linalg.norm(b - a)
                    for h in d.hearths:
                        if h.part == n and h.kind != "open" and np.dot(h.way, (u[1], -u[0])) < -0.9:  # it goes up this end
                            at = np.dot(np.array([h.x, h.y]) - a, u)
                            assert all(q.b < at - 0.42 or q.a > at + 0.42 for q in holes), (style, seed, h.kind)
                            seen.add(h.kind)
    assert seen == {"stack", "hood"}


def test_two_villages_on_flat_ground_stand_apart_and_a_mesh_is_refused():
    e = Engine()
    a, b = e.village_add(count=30), e.village_add(count=30)
    assert np.hypot(*np.subtract(a["middle"], b["middle"])) > a["radius"] + b["radius"] + 50
    e.create_node("grid", "floor", {})
    before = dict(e.scene.graph["nodes"])
    with pytest.raises(CommandError, match="needs a terrain"):
        e.village_add(count=30, on="floor")
    assert e.scene.graph["nodes"] == before


def test_what_was_changed_by_hand_is_kept_checked_and_taken_out():
    e = Engine()
    v = e.village_add(count=60, seed=4)["nodes"]
    names = lambda: [b["name"] for b in e.village_read(v["village"])["buildings"]]  # noqa: E731
    last = [n for n in names() if n.startswith("cottage")][-1]
    e.set_node_param(v["village"], "detail", "far")
    e.set_node_param(v["village"], "inside", "hut 1, " + last)
    new = e.geometry(v["village"]).count("point")
    e.building_change(v["village"], last, {"age": 1.0})
    assert e.geometry(v["village"]).count("point") != new  # the village is new, this one is a ruin
    e.village_set(v["village"], {"count": 12})
    assert last in names() and e.geometry(v["village"]).count("point")
    for bad in ({"roof": "dome"}, {"cover": "cheese"}, {"wide": -3}, {"pitch": float("nan")}, {"wing": 7}):
        with pytest.raises(CommandError):
            e.building_change(v["village"], last, bad)
    e.set_node_param(v["buildings"], "extra", '[{"kind": "watchtower", "name": "old tower"}]')
    assert "old tower" in names()
    e.building_change(v["village"], "old tower", remove=True)
    assert "old tower" not in names()
    e.delete_node(v["people"])
    with pytest.raises(CommandError, match="no Village People"):
        e.village_set(v["layout"], {"count": 60})


def test_packed_houses_on_a_slope_stand_level():
    class Slope(Ground):
        def at(self, x, y):
            P, N, know = super().at(x, y)
            P[:, 2] = 0.15 * np.asarray(x)
            return P, N, know

    o = Y.layout(P.Settlement(size="town", count=600), Slope((-1500, -1500, 1500, 1500)))
    off = [np.abs(o.height(*p.corners(-0.25).T) - p.z).max() for p in o.places]
    assert max(off) < 0.05


def test_heights_are_read_where_they_are():
    class Slope(Ground):
        def at(self, x, y):
            P, N, know = super().at(x, y)
            P[:, 2] = 0.1 * np.asarray(x)
            return P, N, know

    L = Y._Land(Slope((-2000, -2000, 2000, 2000)), (0.0, 0.0), 1000.0)
    x = np.array([-900.0, 0.0, 400.0, 950.0])
    assert np.allclose(L.read(L.z, x, 0 * x), 0.1 * x, atol=0.1 * L.c)


@pytest.mark.parametrize("kw", [dict(count=150, threat=0.8), dict(count=150, threat=0.8, seed=5), dict(size="town", count=900, threat=0.5)])
def test_the_wall_misses_every_house_and_has_a_gate_on_every_way(kw):
    o = Y.layout(P.Settlement(**kw), FLAT)
    line = o.circuit.line
    ring = np.vstack([line, line[:1]])
    assert not [p.need.name for p in o.places if Y._touches(line, p.corners(0.0), 0.5)]
    for w in o.ways:
        for a, b in zip(ring[:-1], ring[1:], strict=True):
            for x, y in Y._cross(w.points[:, :2], a, b):
                reach = 0.0 if o.circuit.kind == "palisade" else 7.0
                assert any(np.hypot(g[0] - x, g[1] - y) <= 0.5 * g[4] + reach for g in o.circuit.gates), w.to


@pytest.mark.parametrize("kind,people,style", [("house", "dwarf", ""), ("manor", "dwarf", ""), ("temple", "human", "stone and slate")])
def test_no_arch_hangs_over_a_fallen_wall(kind, people, style):
    for seed in (1, 2, 3):
        d = D.design(kind, people, style, 0.5, seed)
        assert floating(build(d, "village", A.wear(d, 1.0, "time", seed))) == []


def test_wing_shed_loft_and_chimney_are_made_or_refused():
    got: dict = {}
    for kind in D.KINDS:
        if kind == "well":
            continue
        for what in ("wing", "shed", "loft", "chimney"):
            for people in ("human", "dwarf"):
                try:
                    d = D.design(kind, people, seed=2, **{what: True})
                except ValueError as e:
                    assert "can't have" in str(e)
                    continue
                made = {"wing": any(p.name == "wing" for p in d.parts), "shed": any(p.name == "shed" for p in d.parts), "loft": d.parts[0].attic, "chimney": bool(d.hearths)}
                assert D.unmet(d, {what: True}) == ([] if made[what] else [what])
                got.setdefault((kind, what), []).append(made[what])
                assert D.reachable(d) == set(range(len(d.rooms))), (kind, what, people)
    print({k for k, v in got.items() if not any(v)})
    assert all(any(got[("cottage", w)]) for w in ("wing", "shed", "loft", "chimney")) and any(got[("barn", "chimney")])


def test_a_deep_barn_has_two_doors_apart():
    for seed in range(12):
        for size in (dict(wide=7, deep=12), dict(deep=14)):
            front = sorted(((h.a, h.b) for h in D.design("barn", seed=seed, **size).parts[0].holes[(0, 0)] if h.kind == "door"))
            assert all(a[1] < b[0] for a, b in zip(front, front[1:], strict=False))


def test_library_models_stand_in_for_our_shapes(monkeypatch):
    """The Library's barrels take a cask's place with its hoops left out; without them nothing changes."""
    from orrunfx.village import furnish as F
    from orrunfx.village import kit as KT

    k = KT.Kit(1, 0.05, True)
    F.cask(F.Spot(k, (0, 0, 0), 0.0, 1.0), 3)
    F.table(F.Spot(k, (3, 0, 0), 0.0, 1.0))
    b = [(k.built(), np.eye(3), (0, 0, 0))]
    monkeypatch.setattr("orrunfx.library.props.nearest", lambda key, res="2k": None)
    plain = KT.assemble(b, 0.3)
    same = KT.assemble(b, 0.3, True)
    assert plain.count("point") == same.count("point")
    box = KT.shape("woodbox", 0.3)
    monkeypatch.setattr(KT, "stand_ins", lambda: {"cask": box, "caskhoop": None})
    got = KT.assemble(b, 0.3, True)
    assert got.count("point") == plain.count("point") - 12  # four hoops a cask
    assert len(got.attribs["point"]["tone"]) == len(got.attribs["point"]["c0"]) == got.count("point")


# -- what the first pictures showed -------------------------------------------------------------------------------------------------
def corners_of(b, name=None) -> np.ndarray:
    """The corners of every copied part's box, or of those of one kind."""
    named = np.asarray(b.names)[b.which]
    out = []
    for n in sorted(set(named)):
        if name is None or n.startswith(name):
            e, m = K.extent(n), named == n
            box = np.array(list(itertools.product(*zip(e[0], e[1], strict=True))))
            out.append((np.einsum("nij,kj->nki", b.A[m], box) + b.P[m][:, None]).reshape(-1, 3))
    return np.vstack(out)


@pytest.mark.parametrize("kind", ["house", "bakery", "smithy"])
def test_hearths_and_chimneys_show_their_outside(kind, monkeypatch):
    from orrunfx.village import build as B

    walls, make = [], B.W.make
    monkeypatch.setattr(B.W, "make", lambda k, w, *a, **kw: (walls.append(w), make(k, w, *a, **kw))[1])
    build(D.design(kind, "human", "", 0.6, 3), "hero")
    stacks = [w for w in walls if " stack " in w.name]
    assert len(stacks) >= 4
    for i in range(0, len(stacks), 4):
        four = stacks[i : i + 4]
        mid = np.mean([w.start for w in four], axis=0)
        for w in four:
            assert np.dot(w.out[:2], 0.5 * (np.asarray(w.start) + w.end) - mid) > 0.1


def test_nothing_of_the_walls_pokes_through_a_round_towers_roof():
    from orrunfx.village import roofs as R

    d = D.design("keep", "human", "", 0.5, 1)
    b = build(d, "village")
    p = next(q for q in d.parts if q.name == "tower 1")
    c = np.mean(p.corners(0), axis=0)
    roof = R.over(p.corners(0), p.eaves, "cone", p.pitch, p.cover)
    for g, _ in b.cloths():
        at = np.asarray(g.P)
        at = at[(np.hypot(*(at[:, :2] - c).T) < 3.2) & (at[:, 2] > p.eaves + 0.3)]
        if len(at):
            assert (at[:, 2] - roof.under(at[:, 0], at[:, 1])).max() < 0.13


def test_no_straw_stands_over_a_thatched_ridge():
    from orrunfx.village import roofs as R

    d = D.design("cottage", "human", "", 0.5, 2)
    p = d.parts[0]
    assert p.cover == "thatch"
    top = R.over(p.corners(0), p.eaves, p.roof, p.pitch, p.cover, along=p.along).top
    b = build(d, "village")
    assert corners_of(b, "thatch")[:, 2].max() < top + R.COAT / math.cos(math.radians(p.pitch)) + 0.35


def test_a_ruins_walls_break_off_in_steps_not_spikes():
    rng = np.random.default_rng(5)
    step = 0.1
    for _ in range(20):
        was = rng.uniform(0.0, 6.0, 90)
        now = A._settled(was, step, 0.0)
        assert (now <= was + 1e-9).all()
        assert np.abs(np.diff(now)).max() <= 2.0 * step + 0.14 + 1e-9


@pytest.mark.parametrize("style", sorted(ST.STYLES))
def test_the_well_of_every_style_is_whole(style):
    """A colony's well has a post straight up, which once had no direction for its height: one bad number emptied the whole village."""
    b = build(D.design("well", "human", style, 0.5, 1), "village")
    assert np.isfinite(b.A).all() and np.isfinite(b.P).all()


def test_buildings_share_one_program_of_the_renderer():
    """Compiling a film program takes minutes, so another building must not need another one."""
    matgraph = pytest.importorskip("orrunrender.matgraph")
    from orrunfx.render import orrun

    names = set()
    for kind in ("hut", "keep", "bakery", "well"):
        e = Engine()
        e.building_add(kind, seed=1)
        scene = orrun.build_scene(orrun.shot_from_engine(e), 64, 36)[0]
        name, code, which = matgraph.program(scene)
        used = {matgraph._key(g.code) for g in matgraph.graphs(scene) if g is not None}
        assert len({w for w in which if w >= 0}) == len(used)
        names.add(name)
    assert len(names) == 1


def test_other_peoples_buildings_share_one_program_too():
    matgraph = pytest.importorskip("orrunrender.matgraph")
    from orrunfx.render import orrun

    names = set()
    for kind in ("tree house", "bower", "hide tent", "trophies", "war fire", "mine", "delved house", "mountain hall"):
        e = Engine()
        e.building_add(kind, P.whose(kind), seed=1)
        names.add(matgraph.program(orrun.build_scene(orrun.shot_from_engine(e), 64, 36)[0])[0])
    assert len(names) == 1


def test_a_program_does_not_depend_on_the_order_of_the_looks():
    from types import SimpleNamespace as NS

    matgraph = pytest.importorskip("orrunrender.matgraph")
    MatGraph, program = matgraph.MatGraph, matgraph.program

    a, b, c = (NS(graph=MatGraph(f"code {k} mg_cover_@", n)) for k, n in (("a", 1), ("b", 2), ("c", 3)))
    one, two = program(NS(materials=[a, NS(graph=None), b])), program(NS(materials=[b, a]))
    assert one[:2] == two[:2] and one[2] == [two[2][1], -1, two[2][0]]
    a.graph.beside = [(b.graph.code, 2), (c.graph.code, 3)]
    alone, all_ = program(NS(materials=[a])), program(NS(materials=[c, a, b]))
    assert alone[:2] == all_[:2] and alone[2][0] == all_[2][1]


def test_no_sliver_of_a_broken_wall_is_left_standing():
    from orrunfx.village.age import _no_peaks

    us = np.arange(0, 6, 0.05)
    h = np.where(us < 2, 3.0, 1.0)
    h[(us > 3.0) & (us < 3.3)] = 4.0
    out = _no_peaks(h, 0.05, 0.7)
    assert out[us > 2.5].max() == 1.0
    assert out[us < 1.9].min() == 3.0


def test_rubble_makes_heaps_not_columns():
    from orrunfx.village import age as A
    from orrunfx.village import build as B

    for seed in (1, 2, 3):
        d = D.design("keep", seed=seed, wealth=0.8)
        w = A.wear(d, 0.95, "time", seed)
        b = B.build(d, "village", w)
        i = [n for n, m in enumerate(b.members) if m.name == "rubble"]
        top = b.boxes()[np.isin(b.member, i)][:, 1, 2]
        walls = max(float(now.max()) for _, _, now, _ in w.lost)
        assert len(top) > 100
        assert top.max() < walls + 0.6


def test_a_building_on_a_slope_stands_on_banked_earth():
    from orrunfx.village.terrace import terrace

    b = build(D.design("cottage", seed=1), "village")
    land = lambda x, y: 0.15 * np.asarray(x) + 5.0  # noqa: E731
    up, bank = terrace(b, land)
    box = b.boxes()
    low = box[box[:, 0, 2] < 0.3]
    assert up >= land(low[:, 1, 0].max(), 0) - 0.02  # no part of it is under the ground
    (g, _), *_ = bank.cloths()
    P = np.asarray(g.P, float)
    around = np.hypot(P[:, 0] - low[:, 0, 0].min(), P[:, 1] - low[:, :, 1].mean()) < 0.5
    assert abs(P[around, 2]).max() < 0.08  # level at the foot of its lowest wall
    rim = P[P[:, 0] == P[:, 0].min()]
    assert (rim[:, 2] + up < land(rim[:, 0], 0) + 0.02).all()  # and it runs out into the land
    assert terrace(b, lambda x, y: 0 * np.asarray(x) + 2.0) == (2.0, None)


def test_a_library_building_stands_on_the_terrain():
    e = Engine()
    e.create_node("terrain_macro", "land", {"size": 64, "cell": 2.0, "steps": 5, "uplift": 0.0, "base_relief": 1.5})
    e.create_node("terrain_noise", "bumps", {"amplitude": 3.0, "scale": 28.0})
    e.connect("land", "terrain", "bumps", "terrain")
    e.create_node("terrain_to_field", "field", {"size": 60.0, "cell": 1.0})
    e.connect("bumps", "terrain", "field", "terrain")
    e.set_node_flag("field", "display")
    e.library_place("house:hut", position=[10.0, 5.0, 40.0])
    links = e.scene.graph["links"]
    assert any(ln["from"] == "field" and ln["to"] == "hut" and ln["in"] == "terrain" for ln in links)
    assert list(e.scene.graph["nodes"]["hut"]["params"]["at"]) == [10.0, 5.0, 0.0]
    a = e.building_add("hut", at=[10.0, 5.0, 40.0])["nodes"]["building"]
    assert not any(ln["to"] == a for ln in e.scene.graph["links"])
    b = Engine()
    n = b.building_add("hut")["nodes"]["building"]
    assert not any(ln["to"] == n for ln in b.scene.graph["links"])


# -- other peoples, trades and towns that mix ----------------------------------------------------------------------------------------
def test_a_peoples_place_is_built_in_their_own_way():
    elf = kinds(people="elf", count=90, work=(("crafts", 1.0),), wealth=0.7)
    assert elf["tree house"] >= 5 and elf["great tree"] >= 5 and not {"house", "cottage", "well", "smithy"} & set(elf)
    orc = kinds(people="orc", count=120, work=(("war", 1.0),), threat=0.8, leader="lord")
    assert orc["hide tent"] >= 10 and orc["trophies"] >= 2 and {"great tent", "war fire", "lookout"} <= set(orc)
    assert not {"house", "longhouse", "watchtower", "barracks", "manor"} & set(orc)
    dwarf = kinds(people="dwarf", count=120, work=(("mining", 1.0),))
    assert dwarf["delved house"] >= 10 and dwarf["mountain hall"] == 1 and dwarf["mine"] >= 1


def test_a_people_told_to_build_otherwise_build_ordinary_houses():
    got = kinds(people="orc", count=120, style="log", threat=0.8)
    assert "hide tent" not in got and "trophies" not in got and "longhouse" in got


def test_a_mining_place_shows_what_it_lives_from():
    assert {"mine", "mine shaft", "spoil heap", "ore wash", "smelter"} <= set(kinds(count=110, work=(("mining", 1.0),)))
    assert "mine" not in kinds(count=110, work=(("farming", 1.0), ("mining", 0.2)))


@pytest.mark.parametrize("kind", sorted(D.FREE))
@pytest.mark.parametrize("level", ["far", "village"])
def test_what_has_no_walls_is_whole_and_stays_on_its_ground(kind, level):
    who = next((p for (p, _), swaps in P.OWN.items() if kind in {k for k, _ in swaps.values()}), "human")
    d = D.design(kind, who, "", 0.5, 7)
    b = build(d, level)
    pts = [b.boxes().reshape(-1, 3)] if len(b.which) else []
    pts += [np.asarray(s.geo.P, float) for s in b.sheets]
    q = np.vstack(pts)
    assert np.isfinite(q).all() and -1.2 < q[:, 2].min() < 0.1 and q[:, 2].max() > 1.0
    low = q[q[:, 2] < 1.8]  # what one could walk into; a crown of leaves may reach further
    x0, y0, x1, y1 = d.box()
    assert low[:, 0].min() > x0 - 0.6 and low[:, 0].max() < x1 + 0.6 and low[:, 1].min() > y0 - 0.6 and low[:, 1].max() < y1 + 0.6
    same = build(D.design(kind, who, "", 0.5, 7), level)
    assert np.array_equal(b.P, same.P) and len(b.sheets) == len(same.sheets)


def test_bridges_join_tree_houses_at_their_platforms():
    from orrunfx.village.folk import platform, tree_level

    o = Y.layout(P.Settlement("elf", count=90, work=(("crafts", 1.0),), wealth=0.7), FLAT)
    assert len(o.bridges) >= 2
    trees = [p for p in o.places if p.need.kind == "tree house"]
    for ends in o.bridges:
        for x, y, z in ends:
            assert any(abs(np.hypot(p.x - x, p.y - y) - platform(p.design) + 0.15) < 1e-6 and abs(p.z + tree_level(p.design) - z) < 1e-6 for p in trees)
    assert not Y.overlaps(o)


def test_a_town_mixes_ways_of_building_and_rich_people_build_dearer():
    s = P.Settlement(size="town", count=1200, work=(("trade", 1.0),), style="half timber", evenness=0.3)
    needs = [n for n in P.what_they_build(s) if n.people]
    share = {k: sum(n.style == k for n in needs) / len(needs) for k in {n.style for n in needs}}
    assert len(share) >= 5 and max(share.values()) < 0.6
    rich = lambda k: float(np.mean([n.wealth for n in needs if n.style == k]))  # noqa: E731
    assert rich("brick and tile") > rich("timber and stone") + 0.1
    alike = P.what_they_build(P.changed(s, variety=0.0))
    assert {n.style for n in alike} == {"half timber"}
    looks = {(p.design.style.wash, p.design.style.cover, p.design.style.name) for p in Y.layout(s, FLAT).places}
    assert len(looks) > 25
    assert ST.varied(ST.STYLES["elven"], 0.0, np.random.default_rng(1)) is ST.STYLES["elven"]


def test_a_style_changed_by_hand_is_kept_to():
    mine = ST.own("half timber", wash=(0.1, 0.2, 0.3))
    assert {n.style for n in P.what_they_build(P.Settlement(size="town", count=900, style=mine))} == {mine}


def test_wells_stand_apart():
    o = Y.layout(P.Settlement(size="town", count=1200, work=(("trade", 1.0),)), FLAT)
    w = np.array([(p.x, p.y) for p in o.places if p.need.kind == "well"])
    d = np.hypot(*(w[:, None] - w).transpose(2, 0, 1)) + 1e9 * np.eye(len(w))
    assert len(w) > 5 and np.median(d.min(1)) > 25.0


def test_a_kind_without_walls_knows_how_high_it_stands():
    """Village mode picks a building by the block it fills, so a tree house has to be as tall as it looks."""
    from orrunfx.village.folk import FREE, TALL

    assert set(TALL) == set(FREE)
    for kind in FREE:
        b = build(D.design(kind, P.whose(kind), "", 0.5, 1), "village")
        top = max([b.boxes()[..., 2].max() if len(b.which) else 0.0] + [np.asarray(s.geo.attribs["point"]["P"])[:, 2].max() for s in b.sheets])
        assert 0.8 * TALL[kind] < top < 1.2 * TALL[kind], (kind, top)


# -- faults a review found, 2026-12-24 ----------------------------------------------------------------------------------------------
def test_a_kind_made_of_skins_stands_on_the_land():
    from orrunfx.village.terrace import terrace

    for kind in ("great tree", "spring", "tree house", "hide tent", "mine"):
        b = build(D.design(kind, P.whose(kind)), "far")
        assert terrace(b, lambda x, y: 0 * x + 100.0, sheets=True)[0] == pytest.approx(100.0), kind
    up, bank = terrace(build(D.design("great tree", "elf"), "far"), lambda x, y: 0.2 * x, sheets=True)
    assert up > 0.2 and bank is not None


def test_a_style_of_your_own_is_kept_to():
    mine = ST.own("half timber", wash=(0.1, 0.2, 0.3), cover="tile", pitch=45, shutters="both")
    for k in range(12):
        v = ST.varied(mine, 0.8, np.random.default_rng(k))
        assert (v.wash, v.cover, v.pitch, v.shutters, v.roof, v.pattern) == (mine.wash, mine.cover, mine.pitch, mine.shutters, mine.roof, mine.pattern) and v.tint != mine.tint


def test_large_people_get_the_room_their_tents_take():
    from dataclasses import replace

    for kind, who in (("hide tent", "orc"), ("bower", "elf")):
        for height in (P.PEOPLES[who].height, 2.6, 4.0):
            d = D.design(kind, replace(P.PEOPLES[who], height=height), "", 1.0, 1)
            q = np.vstack([np.asarray(s.geo.P, float) for s in build(d, "far").sheets])
            q, box = q[q[:, 2] < 1.8], d.box()
            assert q[:, 0].min() > box[0] - 0.7 and q[:, 1].min() > box[1] - 0.7 and q[:, 0].max() < box[2] + 0.7 and q[:, 1].max() < box[3] + 0.7, (kind, height)


def test_no_fire_or_lamp_burns_in_a_ruin():
    for kind in ("war fire", "orc forge", "smelter", "mountain hall", "mine", "spring"):
        d = D.design(kind, P.whose(kind))
        for age, lit in ((0.0, True), (1.0, False)):
            b = build(d, "village", A.wear(d, age, "time", 1, ()))
            lamps = b.tone[[b.names[w] == "lamp" for w in b.which]]
            glows = any(s.look in ("embers", "flame") for s in b.sheets) or bool(len(lamps) and lamps[:, :3].max() > 0.1)
            assert glows == lit, (kind, age)


def test_a_rule_of_your_own_means_the_kind_it_names():
    needs = P.what_they_build(P.Settlement("elf", count=200), (*P.RULES, P.rule_from({"kind": "tavern", "least": 1})))
    assert "tavern" in {n.kind for n in needs}


def test_one_you_changed_keeps_its_style_when_the_town_shrinks():
    big = P.Settlement("human", count=3000, style="half timber", variety=0.8, size="town")
    small = P.changed(big, count=700)
    was = {n.name: n for n in P.what_they_build(big) if n.kind in ("tavern", "smithy", "bakery")}
    assert len({n.style for n in was.values()}) > 1
    for name, n in was.items():
        now = P.kept(small, n.kind, name)
        assert (now.style, now.variety, now.seed, now.wealth) == (n.style, n.variety, n.seed, n.wealth)


def test_no_bridge_runs_through_a_roof():
    o = Y.layout(P.Settlement("elf", count=200, work=(("crafts", 1.0),), wealth=0.7, evenness=0.9, seed=18), FLAT)
    assert o.bridges
    for a, b in o.bridges:
        t = np.linspace(0, 1, 60)[:, None]
        line = np.asarray(a) + (np.asarray(b) - np.asarray(a)) * t
        for p in o.places:
            if p.design.kind in ("pavilion", "elven hall", "bower"):
                near = np.hypot(*(line[:, :2] - p.corners().mean(0)).T).min()
                assert near > 3.0 or p.z + p.design.tall() < line[:, 2].min(), p.need.name


def test_great_trees_differ_and_grow_round_what_is_built_in_them():
    """The plant system grows them: each has its own lean, girth and limbs, and none stands in the hall, the stair or a bridge."""
    from orrunfx.village import trees

    room = trees.Room(8.0, 4.2, 2.5, 5.0, (-1.571, -1.211, 0.8))
    got = [trees.great(seed, 0.5, room) for seed in range(8)]
    for t in got:
        P = t.wood.P
        assert not room.holds(P[t.wood.parent >= 0]).any()
        crown = P[t.wood.tips() & (P[:, 2] > room.deck + 2.0)]
        assert len(crown) > 60  # and it keeps a crown
        stem = P[(t.wood.order == 0) & (P[:, 2] < room.deck - 2.4)]
        assert np.hypot(*stem[np.argmax(stem[:, 2])][:2]) < 1.5  # its trunk is under the platform, where its limbs begin to go round
    foot = np.array([t.wood.P[t.wood.parent < 0][0][:2] for t in got])
    assert np.ptp([t.girth for t in got]) > 0.15 and np.linalg.norm(foot - foot.mean(0), axis=1).mean() > 0.25
    again = trees.great.__wrapped__(3, 0.5, room)
    assert np.array_equal(again.wood.P, got[3].wood.P)
