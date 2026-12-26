# SPDX-License-Identifier: GPL-3.0-or-later
"""Soft weights (hands-on R2b): volume weights through the inside of the parts, the paint ops, the 4-influence
limit, transfer, linear blend and dual quaternion posing kept as a field, and the greyscale weight map.

Exit test: a soft tentacle creature (two tentacles a hair apart) and the robot with soft covers (knee boots, a
waist bellows) rigged by commands only; every bone posed alone moves exactly the soft parts that follow it, and
no weight bleeds across a gap."""

from __future__ import annotations

import numpy as np
import pytest
from orrunfx.fields.core import skin as SK

from orrunfx.core.commands import CommandError, Engine
from orrunfx.rig import bones as BN
from orrunfx.rig import examples as X
from orrunfx.rig import solve as K
from orrunfx.rig import spec as S
from orrunfx.rig import weights as W
from orrunfx.rig.deform import posed
from orrunfx.rig.nodes import pose_of


def _l(p) -> list[float]:
    return [float(x) for x in p]


def _creature() -> dict:
    e = Engine()
    n = X.creature(e)
    a = e.rig_add(n["model"])
    R, P = a["rig"], a["pose"]
    pt = X.creature_points()
    e.rig_bone(R, "body", _l(pt["body"][0]), _l(pt["body"][1]))
    for s in "LR":
        e.rig_chain(R, f"tent.{s}", points=[_l(p) for p in pt[s]], parent="body", mirror=False)
    e.rig_soft(R, n["soft"])
    return {"e": e, "R": R, "P": P, "soft": n["soft"]}


def _robot() -> dict:
    """The robot with soft covers, rigged like R2a's exit test (spine, chest, head, arms, legs, tail), the covers
    made soft and everything else bound hard."""
    e = Engine()
    n = X.robot(e, covers=True)
    a = e.rig_add(n["model"])
    R, P = a["rig"], a["pose"]
    pt = X.robot_points()
    e.rig_bone(R, "spine", [0, 0, 0.9], [0, 0, 1.12])
    e.rig_bone(R, "chest", [0, 0, 1.12], [0, 0, 1.5], parent="spine")
    e.rig_bone(R, "head", [0, 0, 1.5], [0, 0, 1.8], parent="chest")
    e.rig_chain(R, "arm", points=[_l(pt[k]) for k in ("shoulder", "elbow", "wrist")], parent="chest")
    e.rig_chain(R, "leg", points=[_l(pt[k]) for k in ("hip", "knee", "ankle")], parent="spine")
    e.rig_chain(R, "tail", points=[_l(p) for p in pt["tail"]], parent="spine")
    e.rig_soft(R, n["soft"])
    e.rig_bind_auto(R, parts=[p for p in n["parts"] if p not in n["soft"]])
    return {"e": e, "R": R, "P": P, "soft": n["soft"]}


@pytest.fixture(scope="module")
def crit():
    return _creature()


@pytest.fixture(scope="module")
def bot():
    return _robot()


def _state(c):
    e, R = c["e"], c["R"]
    rig = S.parse(e.scene.graph["nodes"][R]["params"]["rig"])
    f = e.field(R)
    return rig, f, W.weights(f, rig)


def _below(rig: dict, bone: str) -> set[str]:
    kids: dict[str, list[str]] = {}
    for j in rig["joints"]:
        if j["kind"] in S.TREE:
            kids.setdefault(j.get("parent", S.WORLD), []).append(j["child"])
    out, todo = set(), [bone]
    while todo:
        b = todo.pop()
        out.add(b)
        todo += kids.get(b, [])
    return out


def _surface(f, part: str, n: int = 10) -> np.ndarray:
    """Rest points on soft part ``part``'s own surface (that are on the model's surface too)."""
    from orrunfx.fields import features as F

    r = f.recipe()
    pts = BN.part_samples(f, part, n=n)
    _, off = F.placement(r, part)
    for _ in range(4):
        d, _ = r.evaluate(pts - off, part)
        g = (r.evaluate(pts - off + [1e-5, 0, 0], part)[0] - d, r.evaluate(pts - off + [0, 1e-5, 0], part)[0] - d,
             r.evaluate(pts - off + [0, 0, 1e-5], part)[0] - d)  # fmt: skip
        g = np.stack(g, 1) / 1e-5
        pts = pts - d[:, None] * g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    return pts[np.abs(f.distance(pts)) < 1e-4]


def _stores(fp) -> dict:
    return {n["child"]: SK.get(n["skin"]) for n in fp.recipe().nodes.values() if n["kind"] == "skin"}


# -- volume weights -------------------------------------------------------------------------------------------------
def test_volume_weights_sum_to_one_on_at_most_four_bones(crit):
    rig, f, wt = _state(crit)
    s = wt.W.sum(1)
    assert np.allclose(s[s > 0], 1.0) and wt.unweighted == 0, "every inside cell is weighted, summing to 1"
    assert ((wt.W > 0).sum(1) <= 4).all()
    assert (wt.grid.w.sum(3)[wt.grid.idx[..., 0] >= 0] == pytest.approx(1.0, abs=1e-5))
    probe = crit["e"].rig_weight_probe(crit["R"], [0.055, 0.0, -0.24])["weights"]
    assert next(iter(probe)) == "tent.L.5" and sum(probe.values()) == pytest.approx(1.0, abs=1e-3)


def test_no_weight_crosses_the_gap_between_the_tentacles(crit):
    """The tentacles are CRIT_GAP (6 mm, a quarter of a weight cell) apart all the way down. A nearest-bone guess
    would pull each with the other's bones; volume weights only reach across through the body."""
    rig, f, wt = _state(crit)
    L = [i for i, b in enumerate(wt.bones) if b.startswith("tent.L")]
    lab3 = wt.part_label("crit_tentacle_R3")  # through the body a little reaches the segment below it
    assert wt.W[wt._part_of == lab3][:, L].max() < 0.05
    for k in range(4, 7):  # further down, an R segment may follow no L bone at all
        lab = wt.part_label(f"crit_tentacle_R{k}")
        assert not wt.grid.part_bones[lab][L].any(), f"R{k} follows a bone of the other tentacle"
        pts = _surface(f, f"crit_tentacle_R{k}")
        side = pts[pts[:, 0] > -0.03]  # the side facing the other tentacle, a cell from its bones
        assert len(side) and wt.grid.dense(side, lab)[:, L].max() == 0.0
    # the nearest-bone guess (R2a's) would have: a point on R's inner face is nearer an L bone than... its own
    q = np.array([[-0.004, 0.0, -0.2]])
    lab = wt.part_label("crit_tentacle_R5")
    assert wt.grid.dense(q, lab)[0, L].sum() == 0.0


# -- the exit test --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("which", ["crit", "bot"])
def test_posing_every_bone_moves_only_the_soft_parts_that_follow_it(which, crit, bot):
    """Each bone turned alone (FK): a soft part that follows no bone at or below the turned one doesn't move at all
    (no bleed), and a moved one's posed surface is where the field says (the inverse map finds every rest point).
    Every soft part moves with some bone."""
    c = crit if which == "crit" else bot
    rig, f, wt = _state(c)
    sv = K.Solver(rig, K.rest_of(rig))
    surf = {p: _surface(f, p, n=8) for p in c["soft"]}
    surf = {p: q for p, q in surf.items() if len(q)}  # (a tentacle's top segment is all inside the body)
    follows = {p: {wt.bones[i] for i in np.nonzero(wt.grid.part_bones[wt.part_label(p)])[0]} for p in c["soft"]}
    for b in S.bones(rig):
        j = next(x for x in rig["joints"] if x["kind"] in S.TREE and x["child"] == b)
        v = [0.0, 0.0, 25.0] if j["kind"] == "ball" else 25.0
        pose = sv.pose({b: v})
        fp = posed(f, rig, pose, "posed")
        stores = _stores(fp)
        moved_bones = _below(rig, b)
        for part, q in surf.items():
            st = stores[part]
            p = st.deform(q - st.offset) + st.offset
            move = np.linalg.norm(p - q, axis=1).max()
            if follows[part] & moved_bones:
                # the inverse found every moved surface point: the posed field is 0 there, or below 0 where another
                # part covers it (a turned chest box inside the bellows); never above
                assert fp.distance(p).max() < 1e-5, f"{part} posed by {b}: the posed field lost its surface"
            else:
                assert move < 1e-12, f"{part} moved {move:.2g} m when {b} turned: weight bled across a gap"
        assert fp.lipschitz() >= 1.0
    assert all(follows.values())


def test_the_pose_node_flags_soft_parts_as_approximate(crit):
    e, P = crit["e"], crit["P"]
    e.rig_pose_set(P, "tent.L.2", [40.0, 0.0, 0.0])
    fp = e.field(P)
    soft = pose_of(fp)["soft"]
    assert set(soft["parts"]) == set(crit["soft"]) and soft["lipschitz"] > 1.0
    assert e.rig_report(P)["soft"]["parts"] == soft["parts"]
    assert fp.lipschitz() == pytest.approx(soft["lipschitz"], rel=1e-3), "the recipe reports the bound to tracers"
    e.rig_clear(P, "all")
    assert pose_of(e.field(P))["soft"] == {}, "at rest nothing is wrapped: the field is exact"


def test_forward_and_inverse_agree_and_normals_are_unit(crit):
    rig, f, wt = _state(crit)
    sv = K.Solver(rig, K.rest_of(rig))
    pose = sv.pose({"tent.L.3": [0.0, 30.0, 0.0], "tent.L.4": [20.0, 0.0, 0.0]})
    fp = posed(f, rig, pose, "posed")
    st = _stores(fp)["crit_tentacle_L4"]
    q = _surface(f, "crit_tentacle_L4") - st.offset
    p, n = st.deform(q, np.tile([0.0, 0.0, 1.0], (len(q), 1)))
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0)
    ii, qq = st.inverse(p)
    for i in range(len(q)):
        assert np.min(np.linalg.norm(qq[ii == i] - q[i], axis=1)) < 1e-6, "the inverse finds the rest point"


def test_dual_quaternion_keeps_a_twisted_tentacle_round(crit):
    """A 90 degree twist about the bone: linear blend pinches the joint (candy wrap), dual quaternion doesn't."""
    rig, f, wt = _state(crit)
    sv = K.Solver(rig, K.rest_of(rig))
    head = np.asarray(S.bones(rig)["tent.L.4"]["head"])
    pose = sv.pose({"tent.L.4": [0.0, 0.0, 90.0]})  # z: along the hanging tentacle
    ring = []
    for th in np.linspace(0.0, 2 * np.pi, 16, endpoint=False):  # the surface around the joint, out from the bone
        d = np.array([np.cos(th), np.sin(th), 0.0])
        lo_, hi_ = 0.0, 0.1
        for _ in range(40):
            m = 0.5 * (lo_ + hi_)
            lo_, hi_ = (m, hi_) if f.distance((head + m * d)[None])[0] < 0 else (lo_, m)
        ring.append(head + lo_ * d)
    ring = np.asarray(ring)
    radii = {}
    for mode in ("lbs", "dq"):
        rig2 = {**rig, "skin": {**rig["skin"], "deform": mode}}
        fp = posed(f, rig2, pose, "posed")
        st = _stores(fp)["crit_tentacle_L4"]
        p = st.deform(ring - st.offset) + st.offset
        radii[mode] = float(np.mean(np.linalg.norm((p - head)[:, :2], axis=1)))
    r0 = float(np.mean(np.linalg.norm((ring - head)[:, :2], axis=1)))
    assert radii["lbs"] < 0.9 * r0, "linear blend pinches at a twist"
    assert radii["dq"] == pytest.approx(r0, rel=0.03), "dual quaternion keeps the joint round"


# -- the paint ops ----------------------------------------------------------------------------------------------
def test_strokes_add_subtract_blur_lock_and_normalise():
    c = _creature()
    e, R = c["e"], c["R"]
    at = [0.055, 0.0, -0.06]  # between tent.L.3 and tent.L.4
    w0 = e.rig_weight_probe(R, at)["weights"]
    e.rig_weight_paint(R, [{"op": "add", "bone": "tent.L.3", "at": at, "radius": 0.05, "strength": 0.5}])
    w1 = e.rig_weight_probe(R, at)["weights"]
    assert w1["tent.L.3"] > w0.get("tent.L.3", 0) + 0.2 and sum(w1.values()) == pytest.approx(1.0, abs=1e-3)
    e.rig_weights(R, locks=["tent.L.4"])
    w_lock = e.rig_weight_probe(R, at)["weights"].get("tent.L.4", 0.0)
    e.rig_weight_paint(R, [{"op": "replace", "bone": "tent.L.3", "at": at, "radius": 0.05, "value": 1.0}])
    w2 = e.rig_weight_probe(R, at)["weights"]
    assert w2.get("tent.L.4", 0.0) == pytest.approx(w_lock, abs=0.02), "a locked bone keeps its weight"
    assert w2["tent.L.3"] == pytest.approx(1.0 - w_lock, abs=0.02), "the painted bone takes what the lock leaves"
    e.rig_weights(R, locks=[])
    e.rig_weight_paint(R, [{"op": "subtract", "bone": "tent.L.3", "at": at, "radius": 0.05, "strength": 1.0}])
    w3 = e.rig_weight_probe(R, at)["weights"]
    assert w3.get("tent.L.3", 0.0) < 0.05 and sum(w3.values()) == pytest.approx(1.0, abs=1e-3), "its share moves"
    rig, f, wt = _state(c)
    before = wt.W.copy()
    e.rig_weight_paint(R, [{"op": "smooth", "passes": 3}])
    rig, f, wt = _state(c)
    A, B = wt.edges
    assert np.abs(wt.W[A] - wt.W[B]).mean() < np.abs(before[A] - before[B]).mean(), "smooth evens neighbours"
    assert e.rig_weights(R, clear=True)["strokes"] == 0
    assert e.rig_weight_probe(R, at)["weights"] == w0, "clearing strokes gives the volume guess back"


def test_mirror_copies_one_side_to_the_other_with_bones_swapped():
    c = _creature()
    e, R = c["e"], c["R"]
    at = [0.06, 0.0, -0.2]
    e.rig_weight_paint(R, [{"op": "replace", "bone": "tent.L.4", "at": at, "radius": 0.06, "value": 1.0},
                           {"op": "mirror", "from": "+x"}])  # fmt: skip
    wl = e.rig_weight_probe(R, at)["weights"]
    wr = e.rig_weight_probe(R, BN.mirror_point(at))["weights"]
    assert {BN.mirror_name(b) or b: v for b, v in wl.items()} == pytest.approx(wr, abs=0.03)


def test_gradient_ramps_a_bone_along_a_line():
    c = _creature()
    e, R = c["e"], c["R"]
    a, b = [0.055, 0.0, 0.1], [0.055, 0.0, -0.3]
    e.rig_weight_paint(R, [{"op": "gradient", "bone": "tent.L.2", "from": a, "to": b, "radius": 0.08}])
    ws = [e.rig_weight_probe(R, [0.055, 0.0, z])["weights"].get("tent.L.2", 0.0) for z in (0.05, -0.1, -0.25)]
    assert ws[0] > ws[1] > ws[2], "the bone's weight falls off from 'from' to 'to'"


def test_transfer_from_a_base_mesh_starts_the_weights():
    c = _creature()
    e, R = c["e"], c["R"]
    pts = [[0.055, 0.0, z] for z in np.linspace(0.3, -0.42, 25)]
    # a base mesh weighted all to tent.L.1 down the left tentacle: the transfer starts there; the right
    # tentacle, 11 cm from the base mesh, keeps its volume weights
    e.rig_weight_transfer(R, points=pts, weights={"tent.L.1": [1.0] * 25})
    assert e.rig_weight_probe(R, [0.055, 0.0, -0.3])["weights"] == {"tent.L.1": 1.0}
    assert "tent.L.1" not in e.rig_weight_probe(R, [-0.055, 0.0, -0.3])["weights"], "far from the base: volume"


def test_bad_weight_settings_say_why():
    c = _creature()
    e, R = c["e"], c["R"]
    for strokes, words in (([{"op": "paint"}], "op must be one of"),
                           ([{"op": "add", "bone": "nope", "at": [0, 0, 0], "radius": 0.1}], "needs a bone"),
                           ([{"op": "add", "bone": "body", "at": [0, 0], "radius": 0.1}], "at"),
                           ([{"op": "add", "bone": "body", "at": [0, 0, 0], "radius": -1}], "radius"),
                           ([{"op": "add", "bone": "body", "at": [0, 0, 0], "radius": 1, "strength": 3}], "strength")):  # fmt: skip
        with pytest.raises(CommandError, match=words):
            e.rig_weight_paint(R, strokes)
    with pytest.raises(CommandError, match="deform"):
        e.rig_weights(R, deform="spline")
    with pytest.raises(CommandError, match="limit"):
        e.rig_weights(R, limit=6)
    e.rig_bone(R, "spare", [0.4, 0.0, 0.4], [0.5, 0.0, 0.4])
    with pytest.raises(CommandError, match="soft or bound"):
        e.rig_bind(R, "spare", ["crit_body"])


def test_a_soft_part_leaves_its_bone_and_can_be_hard_again(bot):
    e, R = bot["e"], bot["R"]
    e.rig_bind(R, "leg.L.1", ["bot_thigh_L"])
    e.rig_soft(R, ["bot_thigh_L"])
    rig = S.parse(e.scene.graph["nodes"][R]["params"]["rig"])
    assert "bot_thigh_L" not in S.owner_of(rig) and "bot_thigh_L" in W.soft_parts(rig)
    e.rig_soft(R, ["bot_thigh_L"], soft=False)
    e.rig_bind(R, "leg.L.1", ["bot_thigh_L"])
    rig = S.parse(e.scene.graph["nodes"][R]["params"]["rig"])
    assert S.owner_of(rig)["bot_thigh_L"] == "leg.L.1" and "bot_thigh_L" not in W.soft_parts(rig)


def test_removing_a_bone_drops_its_strokes_and_locks():
    c = _creature()
    e, R = c["e"], c["R"]
    e.rig_weight_paint(R, [{"op": "add", "bone": "tent.R.6", "at": [-0.055, 0, -0.4], "radius": 0.05}])
    e.rig_weights(R, locks=["tent.R.6"])
    e.rig_bone_remove(R, "tent.R.6")
    sk = S.parse(e.scene.graph["nodes"][R]["params"]["rig"])["skin"]
    assert sk["strokes"] == [] and sk["locks"] == []


# -- the weight map reads in greyscale ------------------------------------------------------------------------------
def test_the_weight_map_reads_in_greyscale():
    """R2b's exit check: the ramp is pure luminance, rising all the way, 0 and 1 at least 10:1 apart; each
    iso-contour stands 3:1 or more off the ramp behind it."""
    w = np.linspace(0.0, 1.0, 101)
    rgb = W.ramp(w)
    assert np.allclose(rgb[:, 0], rgb[:, 1]) and np.allclose(rgb[:, 1], rgb[:, 2]), "grey: no colour carries it"
    Y = W.luminance(rgb)
    assert (np.diff(Y) > 0).all()
    assert (Y[-1] + 0.05) / (Y[0] + 0.05) >= 10.0
    for lv in W.LEVELS:
        on = W.contour(np.array([lv]))[0]
        assert on >= 0
        y_line = W.luminance(W.contour_ink(np.array([lv])))[0]
        y_ramp = W.luminance(W.ramp(np.array([lv])))[0]
        hi_, lo_ = max(y_line, y_ramp), min(y_line, y_ramp)
        assert (hi_ + 0.05) / (lo_ + 0.05) >= 3.0, f"contour {lv}"
    assert (W.contour(np.array([0.1, 0.4, 0.6, 0.9])) == -1).all()


# -- review fixes ---------------------------------------------------------------------------------------------------
def test_subtracting_a_bone_hands_its_share_to_the_nearest_bones():
    """Where every other bone was painted out, a subtract gives the share back by the volume guess (the tip's
    neighbour), not evenly to every bone the volume reaches."""
    c = _creature()
    e, R = c["e"], c["R"]
    at = [0.053, 0.0, -0.39]  # on tent.L.6, near the tip
    e.rig_weight_paint(R, [{"op": "replace", "bone": "tent.L.6", "at": at, "radius": 0.03, "value": 1.0},
                           {"op": "subtract", "bone": "tent.L.6", "at": at, "radius": 0.03, "strength": 0.5}])  # fmt: skip
    w = e.rig_weight_probe(R, at)["weights"]
    assert w.get("body", 0.0) < 0.01 and w.get("tent.L.1", 0.0) < 0.01, w
    assert w.get("tent.L.5", 0.0) > 0.2, w


def test_auto_bind_leaves_soft_parts_soft(bot):
    e, R = bot["e"], bot["R"]
    e.rig_bind_auto(R)  # every free part, not the soft covers
    rig = S.parse(e.scene.graph["nodes"][R]["params"]["rig"])
    assert set(bot["soft"]) <= set(W.soft_parts(rig)) and not set(bot["soft"]) & set(S.owner_of(rig))


def test_a_soft_root_part_bends():
    """A model that is one soft capsule (the part is the field's root) still bends when posed."""
    e = Engine()
    e.create_node("field_capsule", "worm", X._capsule([0.0, 0.0, 0.3], [0.0, 0.0, -0.3], 0.05))
    e.set_node_flag("worm", "display")
    a = e.rig_add("worm")
    R = a["rig"]
    e.rig_chain(R, "worm", points=[[0.0, 0.0, 0.3], [0.0, 0.0, 0.0], [0.0, 0.0, -0.3]], mirror=False)
    e.rig_soft(R, ["worm"])
    rig, f, _ = _state({"e": e, "R": R})
    bones = list(S.bones(rig))
    pose = K.Solver(rig, K.rest_of(rig)).pose({bones[-1]: [60.0, 0.0, 0.0]})
    fp = posed(f, rig, pose, "posed")
    tip = np.array([[0.0, 0.0, -0.3]])
    assert fp.distance(tip)[0] > 0.02, "the tip has swung away from where it was"


def test_bad_transfer_and_smooth_passes_say_why():
    c = _creature()
    e, R = c["e"], c["R"]
    with pytest.raises(CommandError, match="passes"):
        e.rig_weight_paint(R, [{"op": "smooth", "passes": 10_000_000}])
    for pts, wts, words in (([[0, 0]], {"tent.L.1": [1.0]}, "three numbers"),
                            ([[0, 0, 0]], {"tent.L.1": ["x"]}, "numbers"),
                            ([[0, 0, 0]], {"nope": [1.0]}, "no bone")):  # fmt: skip
        with pytest.raises(CommandError, match=words):
            e.rig_weight_transfer(R, points=pts, weights=wts)
