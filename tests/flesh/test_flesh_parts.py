# SPDX-License-Identifier: GPL-3.0-or-later
"""Simulated flesh (orrunfx.flesh): settings of one part, breasts found from the skin, and tissue made on the atlas itself."""

import numpy as np
import pytest

from orrunfx.flesh import parts
from orrunfx.flesh.atlas import atlas
from orrunfx.flesh.breast import MUSCLE, Chest
from orrunfx.flesh.bust import GROIN, LARGEST, NAMES
from orrunfx.flesh.geom import volume
from orrunfx.flesh.groin import Groin
from orrunfx.flesh.model import TissueModel, TissueSettings
from orrunfx.flesh.skin import EVEN, OVER, SPREAD, Bind, Over, Relax


@pytest.fixture(scope="module")
def body():
    from orrunfx.character.core.bodyrig.template import template

    return atlas(), template()


def domed(a, forward=0.05):
    """The atlas skin with a rounded swelling on each side of the chest that falls back below."""
    q = a.skin.copy()
    for s in (1, -1):
        d = np.hypot((q[:, 0] - s * 0.085) / 0.075, (q[:, 2] - 1.27) / np.where(q[:, 2] > 1.27, 0.10, 0.062))
        q[:, 1] -= forward * np.clip(1 - d**2, 0, 1) ** 0.8 * (q[:, 1] < -0.05)
    return q


def test_part_settings_are_checked():
    ok = TissueSettings.of({"parts": {"Left breast": {"size": 1.2, "bounce": 1.0}}})
    assert ok.parts == {"Left breast": {"size": 1.2}}  # what equals the usual is not kept
    for bad in ({"Left ear": {"size": 1}}, {"Left breast": {"strength": 1}}, {"Left breast": {"size": 9}}, {"Left breast": {"size": True}}):
        with pytest.raises(ValueError):
            TissueSettings.of({"parts": bad})


def test_every_part_has_its_other_side():
    assert parts.other_side(GROIN) == GROIN and "size" not in parts.limits(GROIN)
    for n in [*parts.OWN, *NAMES]:
        assert parts.other_side(n) != n and parts.other_side(parts.other_side(n)) == n
        parts.limits(parts.other_side(n))


def test_breasts_come_from_the_shape_of_the_skin(body):
    a, t = body
    c = Chest(a.shapes, domed(a), t.faces)
    assert [b.side for b in c.breasts] == ["left", "right"]
    for b, s in zip(c.breasts, (1, -1), strict=True):
        assert abs(b.apex[0] - s * 0.085) < 0.03 and abs(b.apex[2] - 1.27) < 0.03
    flat = c.flatten()
    assert flat and all("pectoralis major" in k for k in flat)
    for k, p in flat.items():
        near = np.max([b.near(np.asarray(a.shapes[k][0])) for b in c.breasts], 0) > 0.99
        assert c.height(p[near]).max(initial=0) < MUSCLE + 0.001  # 1 % of the old thickness may be left
        assert 0 < volume(p, a.shapes[k][1]) <= volume(*a.shapes[k]) * 1.001


def test_a_flat_chest_has_none(body):
    a, t = body
    q = a.skin.copy()
    front = (np.abs(q[:, 0]) < 0.16) & (q[:, 2] > 1.05) & (q[:, 2] < 1.45) & (q[:, 1] < -0.1)
    q[front, 1] = -0.2  # a board
    c = Chest(a.shapes, q, t.faces)
    assert not c.breasts and c.flatten() == {}


@pytest.fixture(scope="module")
def chest(body):
    """The atlas' chest front as tissue, with breasts: (tissue arrays, shapes, joints, bind)."""
    from orrunfx.flesh import tissue

    a, t = body
    W = t.dense_weights()
    ji = np.argsort(-W, 1)[:, :8]
    jw = np.take_along_axis(W, ji, 1)
    skin = domed(a)
    c = Chest(a.shapes, skin, t.faces)
    shapes = {k: (c.flatten().get(k, v), f) for k, (v, f) in a.shapes.items()}
    d = tissue.build(shapes, skin, t.faces, list(t.names), a.bind, ji, jw, 0.016, "body")
    d |= c.tissue(d)
    d |= Groin(shapes, skin, t.faces).tissue(d)
    return d, shapes, list(t.names), a.bind


def model(chest, **settings):
    d, shapes, names, bind = chest
    return TissueModel(d, shapes, names, bind, np.zeros((len(d["rim"]), len(names))), TissueSettings.of({"cell": 0.016, **settings}))


@pytest.mark.slow
def test_size_changes_a_breast_and_stays_in_bounds(chest):
    usual, big, small = (model(chest, parts={n: {"size": s} for n in NAMES}) for s in (1.0, 1.3, 0.7))
    for i in range(2):
        assert 1e-4 < small.bust.volume[i] < usual.bust.volume[i] < big.bust.volume[i] <= max(LARGEST, usual.bust.volume[i])
    np.testing.assert_array_equal(usual.x, usual.born)
    assert (big.m.tet_p[:, 9] > 0).all()
    away = np.hypot(np.abs(usual.x[:, 0]) - 0.085, usual.x[:, 2] - 1.27) > 0.13
    np.testing.assert_array_equal(big.x[away], usual.x[away])
    assert np.abs(big.x - usual.x)[usual.hold > 0].max() == 0  # nothing on a bone moves


@pytest.mark.slow
def test_a_bigger_muscle_wants_room_across_its_fibres(chest):
    name = next(n for n in chest[0]["names"] if "gluteus maximus" in n)
    a, b = model(chest), model(chest, parts={name: {"size": 1.2, "strength": 0.0, "firmness": 2.0}})
    w = a.muscle == a.names.index(name)
    np.testing.assert_allclose(b.m.tet_p[w, 9] / a.m.tet_p[w, 9], 1.44, rtol=1e-3)  # two ways across, none along
    np.testing.assert_array_equal(b.m.tet_p[~w], a.m.tet_p[~w])
    assert (b.m.tet_p[w, 10] >= a.m.tet_p[w, 10]).all() and not b.m.tet_f[w, 3].any() and a.m.tet_f[w, 3].any()
    assert b.grown and not a.grown


@pytest.mark.slow
def test_support_holds_harder_and_no_breast_means_no_ligaments(chest):
    bare, held = model(chest), model(chest, parts={n: {"support": 1.0} for n in NAMES})
    assert (held.bust.k > bare.bust.k).all() and (held.bust.travel < bare.bust.travel).all()
    d = {k: v for k, v in chest[0].items() if k not in ("breast", "breast_at", "breast_deep")}
    assert model((d, *chest[1:])).bust is None


@pytest.mark.slow
def test_gravity_is_only_what_changed_since_the_body_was_made(chest):
    m = model(chest)
    m.pose(np.asarray(chest[3], float))
    assert np.abs(m.lean(np.eye(3))).max() < 1e-9 * m.m.mass.max() + 1e-12  # standing as it was made
    back = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])  # the whole body lies on its back
    f, w = m.lean(back), m.m.mass > 0
    want = back.T @ [0, 0, -9.81] - [0, 0, -9.81]
    np.testing.assert_allclose(f[w] / m.m.mass[w][:, None], np.tile(want, (w.sum(), 1)), atol=1e-2)
    assert not f[~w].any()
    np.testing.assert_allclose(m.lean(np.eye(3), (0, 0, 0))[w][:, 2] / m.m.mass[w], 9.81, atol=1e-2)  # no gravity: it lifts


def test_the_way_to_a_far_pose_goes_round_the_joints():
    from orrunfx.flesh.solver import bend

    arm = np.tile(np.eye(4), (3, 1, 1))  # shoulder, elbow, wrist: hanging down
    arm[1, 2, 3], arm[2, 2, 3] = -0.3, -0.6
    T = np.diag([-1.0, 1.0, -1.0, 1.0])  # half a turn: straight up
    way = bend(arm, T @ arm, 0.5, [-1, 0, 1])
    np.testing.assert_allclose(np.linalg.norm(way[:, :3, 3], axis=1), [0, 0.3, 0.6], atol=1e-9)
    np.testing.assert_allclose(bend(arm, T @ arm, 1.0, [-1, 0, 1]), T @ arm, atol=1e-9)


def test_genitals_only_where_the_mesh_has_them(body):
    a, t = body
    e = np.concatenate([t.faces[:, [0, 1]], t.faces[:, [1, 2]]])
    assert not Groin(a.shapes, a.skin, t.faces).near(a.skin, e).any()
    q = a.skin.copy()
    d = np.hypot(q[:, 0] / 0.035, (q[:, 2] - 0.82) / 0.045)
    q[:, 1] -= 0.08 * np.clip(1 - d**2, 0, 1) ** 0.5 * (q[:, 1] < -0.05)  # a plain rounded swelling stands in for them
    g = Groin(a.shapes, q, t.faces)
    w = g.near(q, e)
    assert g.sure == 1 and w[q[:, 1].argmin() if q[:, 1].min() < -0.25 else (d < 0.4) & (q[:, 1] < -0.15)].min() > 0.5
    assert not w[np.abs(q[:, 0]) > 0.06].any() and not w[q[:, 2] > 0.9].any()


def _block(x0, x1, h=0.01):
    """A box of tissue pieces, ``h`` a cell, from ``x0`` to ``x1`` cells across."""
    n = (x1 - x0 + 1, 13, 5)
    g = np.stack(np.meshgrid(*(np.arange(k) for k in n), indexing="ij"), -1).reshape(-1, 3)
    at = lambda c: c[..., 0] * n[1] * n[2] + c[..., 1] * n[2] + c[..., 2]  # noqa: E731
    c = g[(g < np.array(n) - 1).all(1)]
    tet = []
    for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        steps = np.cumsum(np.concatenate([[[0, 0, 0]], np.eye(3, dtype=int)[list(order)]]), 0)
        tet.append(at(c[:, None] + steps[None]))
    return (g + [x0, 0, 0]) * h, np.concatenate(tet)


def _plate(x0, x1, step, z):
    u, v = np.arange(x0, x1, step), np.arange(0.04, 0.08, step)
    p = np.stack([*np.meshgrid(u, v, indexing="ij"), np.full((len(u), len(v)), z)], -1)
    i = np.arange(len(u) * len(v)).reshape(len(u), len(v))
    return p.reshape(-1, 3), np.concatenate([np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:]], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)])


def test_a_very_fine_skin_moves_as_smoothly_as_the_flesh_under_it():
    """Skin points a quarter of a millimetre apart, lying a little outside pieces of 10 mm that moved unevenly."""
    from orrunfx.flesh.check import shown

    x, tet = _block(0, 12)
    p, f = _plate(0.04, 0.08, 0.00025, 0.045)
    b = Bind(p, x, tet, np.tile([0.0, 0, -1], (len(p), 1)))
    assert b.covered.all() and np.allclose(b(x), p, atol=1e-12)
    T = np.array([[0.9, -0.3, 0.1], [0.3, 0.9, 0.0], [0.0, 0.2, 1.1]])
    assert np.allclose(b(x @ T.T + 0.1), p @ T.T + 0.1, atol=1e-9)  # one turn or stretch of everything comes out exactly
    moved = x + np.random.default_rng(3).normal(0, 0.002, x.shape)
    r = shown(p, f, b(moved))
    assert r == {"shown_torn": 0, "shown_torn_mm": 0.0}
    push = np.random.default_rng(4).normal(size=p.shape)
    assert np.allclose((b.back @ push).sum(0), push.sum(0))  # no push gets lost on its way to the flesh


def test_skin_follows_its_own_side_where_two_bodies_touch():
    (a, ta), (c, tc) = _block(0, 6), _block(6, 12)  # they touch at x = 60 mm
    x, tet = np.concatenate([a, c]), np.concatenate([ta, tc + len(a)])
    p = np.array([[0.0599, 0.05, 0.02], [0.0601, 0.05, 0.02], [0.0602, 0.06, 0.02], [0.0598, 0.06, 0.02]])
    inward = np.array([[-1.0, 0, 0], [1, 0, 0], [-1, 0, 0], [1, 0, 0]])  # the last two are pressed a little into the other side
    moved = x + np.where(np.arange(len(x)) < len(a), 0.0, 0.03)[:, None] * [0, 0, 1]
    assert np.allclose(Bind(p, x, tet, inward)(moved)[:, 2] - p[:, 2], [0, 0.03, 0, 0.03], atol=1e-9)


def test_lying_on_one_side_goes_by_how_the_body_was_made():
    """A body made with its arms nearly level and its legs close together: the arm still comes off the floor, the shins stay apart."""
    from types import SimpleNamespace

    from orrunfx.flesh.check import _degrees

    def made(arm, ankles):
        joints = {"l_uparm": (0.18, 0, 1.4), "l_wrist": (0.18 + 0.5 * np.sin(arm), 0, 1.4 - 0.5 * np.cos(arm)),
                  "l_upleg": (0.08, 0, 0.9), "l_foot": (ankles / 2, 0, 0.1), "r_foot": (-ankles / 2, 0, 0.1)}  # fmt: skip
        bind = np.tile(np.eye(4), (len(joints), 1, 1))
        bind[:, :3, 3] = list(joints.values())
        return SimpleNamespace(joints=list(joints), bind=bind)

    for arm in (0.3, 0.75, 1.4):
        assert _degrees(made(arm, 0.3), "l_uparm", "in") == pytest.approx(np.degrees(arm) + 8)
    turn = [_degrees(made(1.0, a), "l_upleg", "beside") for a in (0.18, 0.21, 0.28, 0.40)]
    assert turn[:2] == pytest.approx([0, 0], abs=1e-6) and 0 < turn[2] < 10 and turn[3] == 10
    a, leg = 0.28 / 2 - 0.08, np.hypot(0.28 / 2 - 0.08, 0.8)
    assert 0.08 + leg * np.sin(np.arctan2(a, 0.8) - np.radians(turn[2])) + 0.14 == pytest.approx(0.21)


def test_a_texture_seam_stays_shut():
    """Two sheets that meet at an angle along x = 60 mm, each with its own copy of the points there."""
    x, tet = _block(0, 12)
    (a, fa), (c, fc) = _plate(0.04, 0.0601, 0.001, 0.042), _plate(0.06, 0.08, 0.001, 0.042)
    c[:, 2] -= 0.8 * (c[:, 0] - 0.06)
    p, f = np.concatenate([a, c]), np.concatenate([fa, fc + len(a)])
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    n = np.stack([np.bincount(f.ravel(), np.repeat(fn[:, k], 3), len(p)) for k in range(3)], 1)
    q = Bind(p, x, tet, -Relax(p, f).together(n))(x + np.random.default_rng(5).normal(0, 0.002, x.shape))
    i = np.nonzero(np.abs(a[:, 0] - 0.06) < 1e-9)[0]
    j = len(a) + np.nonzero(np.abs(c[:, 0] - 0.06) < 1e-9)[0]
    assert len(i) == len(j) > 30 and np.allclose(p[i], p[j]) and np.abs(q[i] - q[j]).max() < 1e-9


def test_smoothing_a_sharp_fold_does_not_tear_it():
    """A skin with fine detail, folded flat on itself round 1 mm: its detail, laid back on the smoothed fold, pulled edges apart."""
    from orrunfx.flesh.check import shown

    p, f = _plate(0, 0.12, 0.001, 0.0)
    p[:, 2] += 0.0008 * np.sin(p[:, 0] * 2500) * np.sin(p[:, 1] * 2100)
    u, r, most = p[:, 0] - 0.06, 0.001, np.radians(178)
    a = np.clip(u / r, 0, most)
    along, up = np.stack([np.cos(a), 0 * a, np.sin(a)], 1), np.stack([-np.sin(a), 0 * a, np.cos(a)], 1)
    q = np.stack([np.where(u < 0, u, r * np.sin(a)), p[:, 1], r * (1 - np.cos(a))], 1) + np.maximum(u - r * most, 0)[:, None] * along + p[:, 2:] * up
    relax = Relax(p, f, reach=0.015)
    out = relax(q)
    assert shown(p, f, q)["shown_torn"] == shown(p, f, out)["shown_torn"] == 0
    assert np.allclose(out[:10], q[:10], atol=1e-12)  # far from the fold nothing moves
    relax._hold = lambda x: 0 * x
    assert shown(p, f, relax(q))["shown_torn"] > 20  # what it did before


def test_a_crumple_goes_and_the_bulge_stays():
    """The pieces buckle in a sharp crease. Their crumple must go from the skin, the flesh's broad bulge and the ground far away not."""
    p, f = _plate(0, 0.3, 0.004, 0.0)
    mid = p.mean(0)
    far = np.linalg.norm((p - mid)[:, :2], axis=1)
    bulge = 0.01 * np.exp(-((far / 0.09) ** 2))
    crumple = 0.007 * np.sin(p[:, 0] * 520) * np.sin(p[:, 1] * 520) * np.clip((0.05 - far) / 0.02, 0, 1)
    moved = p + np.stack([0 * bulge, 0 * bulge, bulge + crumple], 1)
    relax = Relax(p, f, reach=0.015)
    out = relax.settle(moved, p)
    off = np.abs(out[:, 2] - p[:, 2] - bulge)
    assert np.abs(crumple).max() > 0.006 and off.max() < 0.002
    away = (far > 0.1) & (far < 0.14)
    assert np.abs(out - moved)[away].max() < 1e-4
    assert np.array_equal(relax.settle(moved, p, 0.0), moved)


def test_a_bent_shin_rolls_on_the_thigh_bone(body):
    from orrunfx.flesh.pose import _end, _roller, rot
    from orrunfx.flesh.tissue import inside, sample

    shape = body[0].shapes
    for side in ("Left", "Right"):
        thigh, shin = shape[f"{side} femur"], sample(shape[f"{side} tibia"], 20000)[::5]
        v = np.asarray(thigh[0], float)
        shin = shin[shin[:, 2] > shin[:, 2].max() - 0.06]
        low = _end(v, v[v[:, 2].argmax()], 0.04)
        axis = _roller(v, low, np.array([0.0, 0, -1]), np.array([0.0, 1, 0]))
        sunk = lambda at, deg: inside(thigh, (shin - at) @ rot((1.0, 0, 0), np.radians(deg)).T + at).mean()  # noqa: B023, E731
        assert sunk(low, 110) > 0.08  # about the middle of the whole end, as it was
        assert max(sunk(axis, deg) for deg in (30, 70, 110, 130)) < 0.01


def _deepest(a, b) -> float:
    """How deep the bone a goes into b [m]."""
    from scipy.spatial import KDTree

    from orrunfx.flesh.geom import inside, sample

    p = sample(a, 20000)
    p = p[inside(b, p)]
    return float(KDTree(sample(b, 60000)).query(p)[0].max()) if len(p) else 0.0


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_bent_forearm_turns_on_the_upper_arm(body, side):
    from orrunfx.flesh.elbow import _about, hinge, middle

    shape, h = body[0].shapes, hinge(side)
    arm, *lower = (shape[f"{side.title()} {b}"] for b in ("humerus", "ulna", "radius"))
    for deg in (0, 45, 90, 135):
        for v, f in lower:
            assert _deepest((_about(v, h.at, -np.radians(deg) * h.axis), f), arm) < 3e-4
    assert np.allclose(middle(side, 0.9 * arm[0] + 0.1), 0.9 * h.at + 0.1)  # found again on a fitted bone


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("bent, size", [(0, 0.92), (30, 0.92), (60, 1.05), (-5, 1.0)])
def test_fitted_arm_bones_stay_out_of_each_other(body, side, bent, size):
    """The forearm asked to a place a body's skin may put it: bent about a line a little off, and in another size."""
    from scipy.spatial.transform import Rotation

    from orrunfx.flesh.elbow import fit_arm, hinge
    from orrunfx.flesh.fit import whole

    shape, h = body[0].shapes, hinge(side)
    names = [f"{side.title()} {b}" for b in ("humerus", "ulna", "radius")]
    off = Rotation.from_rotvec([-np.radians(bent), 0, 0]).as_matrix()
    goal = {n: shape[n][0] for n in names}
    goal |= {n: size * (goal[n] - h.at) @ off.T + h.at + [0.0, 0.005, 0.003] for n in names[1:]}
    got = fit_arm(side, goal)
    for n in names:
        again, s = whole(shape[n][0], got[n][0])
        assert np.abs(again - got[n][0]).max() < 1e-6 and s == pytest.approx(got[n][1])  # its real shape
        assert np.sqrt(((got[n][0] - goal[n]) ** 2).sum(1).mean()) < 0.015
    arm, ulna, radius = ((got[n][0], shape[n][1]) for n in names)
    deep = [_deepest(b, arm) for b in (ulna, radius)]
    assert max(deep) < 0.001, deep
    if bent == 30:  # each bone alone, as it was, misses that mark
        assert _deepest((whole(shape[names[1]][0], goal[names[1]])[0], ulna[1]), arm) > 0.001



@pytest.fixture(scope="module")
def woman():
    from pathlib import Path

    from orrunfx.character.core.bodyrig import rig_mesh

    d = np.load(Path(__file__).resolve().parents[1] / "data" / "bodies" / "makehuman.npz")
    return rig_mesh(d["woman_points"].astype(float), d["faces"]), d["woman_points"].astype(float), d["faces"]


def test_an_imported_arm_bends_as_it_is_posed(woman):
    """Its joints sit where its bones turn, so the bones follow the rig: no forearm in the hand, no elbow bent on its own."""
    from types import SimpleNamespace

    from orrunfx.character.import_body import on_the_bones
    from orrunfx.flesh.check import pose
    from orrunfx.flesh.fit import ARM_BONES, Warp, arm_joints, fit_arm, follows, whole
    from orrunfx.flesh.pose import BonePose
    from orrunfx.flesh.shapes import BONES

    r = woman[0]
    a, w = atlas(), Warp(atlas(), r.skin, r.bind, r.sizes)
    shapes = {n: (whole(a.shapes[n][0], w(a.shapes[n][0], follows(n)))[0], a.shapes[n][1]) for n in BONES if any(k in n for k in ("clavicle", "scapula", "femur", "patella", "hip"))}
    for side in ("left", "right"):
        shapes |= {n: (p, a.shapes[n][1]) for n, (p, _s) in fit_arm(side, {n: w(a.shapes[n][0], follows(n)) for n in ARM_BONES if n.startswith(side.title())}).items()}
    real, _lies = arm_joints(r)
    balls = {f"{s} {k}": np.r_[c, 0.02] for s in ("left", "right") for k, c in (("humerus", real[f"{s[0]}_uparm"]), ("thigh", r.bind[r.joints.index(f"{s[0]}_upleg"), :3, 3]))}
    moved = on_the_bones(r)
    assert np.allclose(np.linalg.det(moved.bind[:, :3, :3]), 1) and np.array_equal(moved.joint_weights, r.joint_weights)
    still = [j for j, n in enumerate(r.joints) if not any(k in n for k in ("clavicle", "uparm", "lowarm", "wrist_twist", "upleg", "lowleg"))]
    assert np.array_equal(moved.bind[still], r.bind[still])  # hands, feet and trunk stay
    for rig, most in ((moved, 0.001), (r, None)):
        sk = SimpleNamespace(joints=rig.joints, bind=rig.bind, parents=rig.parents)
        B, far = BonePose(shapes, rig.joints, rig.bind, balls), 0.0
        for move in ("side", "front", "down", "elbow", "lying"):
            P = B(pose(sk, move, 1.0))
            for s, k in B.side.items():
                at = lambda part, p: P[f"{s} {part}"][0] @ p + P[f"{s} {part}"][1]  # noqa: B023, E731
                far = max(far, np.linalg.norm(at("forearm", k["wrist"]) - at("hand", k["wrist"])))
                assert np.linalg.norm(at("scapula", k["ball"]) - at("humerus", k["ball"])) < 1e-9
                assert np.linalg.norm(at("scapula", k["outer"]) - at("clavicle", k["outer"])) < 0.001
        assert far < most if most else far > 0.01  # the measured rig, as it was


def test_the_check_sees_an_arm_that_bends_on_its_own(woman):
    from types import SimpleNamespace

    from orrunfx.flesh.check import arm_bend, turned

    r, p, _f = woman
    W = np.zeros((len(p), len(r.joints)))
    for c in range(r.joint_indices.shape[1]):
        np.add.at(W, (np.arange(len(p)), r.joint_indices[:, c]), r.joint_weights[:, c])
    from orrunfx.flesh.model import skinned

    sk = SimpleNamespace(joints=r.joints, bind=r.bind)
    turn = lambda joint, deg: turned(r.bind, r.parents, r.joints.index(joint), axis, np.radians(deg))  # noqa: E731
    put = lambda world: skinned(p, W, world @ np.linalg.inv(r.bind))  # noqa: E731
    up, low, end = (r.bind[r.joints.index(f"r_{k}"), :3, 3] for k in ("uparm", "lowarm", "wrist"))
    axis = np.cross(low - up, end - low)
    for joint, deg in (("r_lowarm", 0), ("r_lowarm", 90), ("r_uparm", -90)):  # a posed arm, raised or bent, reads as posed
        told = turn(joint, deg)
        bend, beside = arm_bend(sk, W, p, put(told), told)
        assert abs(bend) < 1.5 and beside < 3
    assert arm_bend(sk, W, p, put(turn("r_lowarm", 30)), turn("r_lowarm", 10))[0] == pytest.approx(20, abs=1)


def test_skin_stays_over_a_bone_that_comes_up_under_it():
    n = 41
    g = np.linspace(-0.08, 0.08, n)
    x = np.stack([*np.meshgrid(g, g, indexing="ij"), np.zeros((n, n))], -1).reshape(-1, 3)
    i = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    f = np.concatenate([np.stack([i, i + n, i + 1], 1), np.stack([i + 1, i + n, i + n + 1], 1)])  # facing up
    ball = np.random.default_rng(0).normal(size=(3000, 3))
    ball = 0.02 * ball / np.linalg.norm(ball, axis=1)[:, None] - [0, 0, 0.03]  # its top 10 mm deep
    over = Over(x, f, np.arange(len(x)), [("cap", ball)])
    assert np.array_equal(over(x, {"cap": (np.eye(3), np.zeros(3))}), x)  # at rest: the imported skin to the bit
    out = over(x, {"cap": (np.eye(3), np.array([0, 0, 0.02]))})  # its top 10 mm out
    top = out[np.linalg.norm(x, axis=1) < 0.004, 2]
    assert top.min() > 0.010 + OVER - 0.001 and out[:, 2].max() < 0.010 + OVER + 0.003
    far = np.linalg.norm(x[:, :2], axis=1) > 0.02 + SPREAD + EVEN
    assert np.array_equal(out[far], x[far])


def test_a_body_that_lies_down_gets_more_substeps(chest):
    """At the usual number its thighs and belly swung without end."""
    from types import SimpleNamespace

    from orrunfx.flesh.solver import PARTS, TissueSolver

    m = model(chest, substeps=24)
    steps = lambda deg: PARTS * TissueSolver._steps(SimpleNamespace(model=m), m.lean(turn(deg)))  # noqa: E731
    turn = lambda deg: np.array([[1, 0, 0], [0, np.cos(np.radians(deg)), -np.sin(np.radians(deg))], [0, np.sin(np.radians(deg)), np.cos(np.radians(deg))]])  # noqa: E731
    m.pose(np.asarray(chest[3], float))
    assert steps(0) == steps(15) == 24 and 24 < steps(35) < 48 and steps(90) == 48


def test_bone_with_hardly_a_point_of_skin_near_it():
    """A made body's skin has large triangles at the knee: two points near the tip of the thigh bone stopped the whole simulation."""
    from orrunfx.flesh.skin import Over

    x, f = np.array([[0.0, 0, 0], [0.01, 0, 0], [0.2, 0.2, 0], [0, 0.2, 0]]), np.array([[0, 1, 2], [0, 2, 3]])
    over = Over(x, f, np.arange(4), [("thigh", np.array([[0.005, 0, -0.005]]))])
    assert np.array_equal(over(x, {"thigh": (np.eye(3), np.array([0, 0, 0.02]))}), x)


def test_smoothing_leaves_a_bent_elbow_its_point(woman):
    """The coarse skin of an arm was smoothed twice as wide as meant, as the head's fine skin set the number of steps: 5 to 12 mm
    of bone came through the point of a bent elbow."""
    from orrunfx.flesh.check import turned
    from orrunfx.flesh.solver import skinned

    r, p, f = woman
    W = np.zeros((len(p), len(r.joints)))
    for c in range(r.joint_indices.shape[1]):
        np.add.at(W, (np.arange(len(p)), r.joint_indices[:, c]), r.joint_weights[:, c])
    up, low, end = (r.bind[r.joints.index(f"r_{k}"), :3, 3] for k in ("uparm", "lowarm", "wrist"))
    q = skinned(p, W, turned(r.bind, r.parents, r.joints.index("r_lowarm"), np.cross(low - up, end - low), np.radians(100)) @ np.linalg.inv(r.bind))
    arm = np.unique(f[(np.linalg.norm(p[f] - low, axis=2) < 0.2).all(1)])
    ids = np.full(len(p), -1)
    ids[arm] = np.arange(len(arm))
    g = ids[f[(ids[f] >= 0).all(1)]]
    whole, alone = Relax(p, f, reach=0.015)(q)[arm], Relax(p[arm], g, reach=0.015)(q[arm])
    near = np.linalg.norm(p[arm] - low, axis=1) < 0.06
    assert np.linalg.norm(whole - alone, axis=1)[near].max() < 0.004  # the arm by itself, where its own skin sets the steps
    assert np.linalg.norm(whole - q[arm], axis=1)[near].max() < 0.008  # 11 mm when the head set the steps


def test_a_bent_elbow_whose_bone_stays_in_is_left_alone(woman, monkeypatch):
    """The skin of the crook, pressed together and facing any way, was taken for the skin over the bone and pushed out 40 mm."""
    from orrunfx.flesh import skin
    from orrunfx.flesh.check import turned
    from orrunfx.flesh.solver import skinned

    r, p, f = woman
    W = np.zeros((len(p), len(r.joints)))
    for c in range(r.joint_indices.shape[1]):
        np.add.at(W, (np.arange(len(p)), r.joint_indices[:, c]), r.joint_weights[:, c])
    up, low, end = (r.bind[r.joints.index(f"r_{k}"), :3, 3] for k in ("uparm", "lowarm", "wrist"))
    q = skinned(p, W, turned(r.bind, r.parents, r.joints.index("r_lowarm"), np.cross(low - up, end - low), np.radians(130)) @ np.linalg.inv(r.bind))
    ball = np.random.default_rng(0).normal(size=(2000, 3))
    ball /= np.linalg.norm(ball, axis=1)[:, None]
    out = (low - up) / np.linalg.norm(low - up) - (end - low) / np.linalg.norm(end - low)
    to, side = out / np.linalg.norm(out), np.cross(low - up, end - low)
    ball = low - 0.006 * to - 0.02 * side / np.linalg.norm(side) + 0.012 * ball  # it stays under the skin
    over, stays = Over(p, f, Relax(p, f).weld, [("humerus", ball)]), {"humerus": (np.eye(3), np.zeros(3))}
    moved = np.linalg.norm(over(q, stays) - q, axis=1).max()
    monkeypatch.setattr(skin, "outsides", lambda mesh, pts: np.full(len(pts), 0.05))
    fooled = np.linalg.norm(over(q, stays) - q, axis=1).max()
    assert moved == 0 and fooled > 0.01  # so this bend does have such a crook


def test_new_folds_are_measured_by_length():
    """A sheet folded over counts the fold's length, however fine the sheet; one that was folded at rest does not count."""
    from orrunfx.flesh.check import folds

    for n in (4, 16):
        u = np.linspace(0, 0.1, n + 1)
        flat = np.array([[x, y, 0.0] for x in u for y in u])
        a = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
        f = np.concatenate([np.c_[a, a + n + 1, a + 1], np.c_[a + 1, a + n + 1, a + n + 2]])
        over = flat.copy()
        far = np.maximum(flat[:, 0] - 0.05, 0)
        over[:, 0], over[:, 2] = np.minimum(flat[:, 0], 0.05) - far * np.cos(np.radians(60)), far * np.sin(np.radians(60))
        assert folds(flat, f, over) == 100 and folds(over, f, over) == 0 and folds(flat, f, flat) == 0
        big = np.concatenate([flat, 3 * flat + [1, 0, 0]])  # a larger piece beside it is the body: the small one no longer counts
        assert folds(big, np.concatenate([f, f + len(flat)]), np.concatenate([over, 3 * flat + [1, 0, 0]])) == 0


def test_an_imported_leg_bends_where_its_bones_do(woman):
    """In a deep squat the shin's bones stay with the skin over them, and with the foot."""
    from types import SimpleNamespace

    from orrunfx.character.import_body import on_the_bones
    from orrunfx.flesh.check import pose
    from orrunfx.flesh.fit import Warp, follows, whole
    from orrunfx.flesh.pose import knee_of
    from orrunfx.flesh.tissue import ball_of

    r = woman[0]
    a, w = atlas(), Warp(atlas(), r.skin, r.bind, r.sizes)
    thigh = whole(a.shapes["Left femur"][0], w(a.shapes["Left femur"][0], follows("Left femur")))[0]
    for rig, low, high in ((on_the_bones(r), 0.0, 0.004), (r, 0.03, 0.1)):  # and the measured rig, as it was
        i, up = rig.joints.index("l_lowleg"), rig.joints.index("l_upleg")
        hip = ball_of((thigh, a.shapes["Left femur"][1]), rig.bind[up, None, :3, 3])[0]
        knee, sk = knee_of(thigh, hip), SimpleNamespace(joints=rig.joints, bind=rig.bind, parents=rig.parents)
        D = pose(sk, "squat", 1.0) @ np.linalg.inv(rig.bind)
        apart = np.linalg.norm((D[i] - D[up])[:3, :3] @ knee + (D[i] - D[up])[:3, 3])  # what the thigh and the shin make of the knee
        assert low <= apart < high


def test_a_bad_bone_fit_leaves_the_measured_joints(woman, monkeypatch):
    from orrunfx.character import import_body
    from orrunfx.flesh import fit

    r = woman[0]
    good, lies = fit.arm_joints(r)
    monkeypatch.setattr(fit, "arm_joints", lambda _r: ({**good, "l_lowarm": good["l_lowarm"] + [0, 0.1, 0]}, lies))
    said = []
    out = import_body.on_the_bones(r, said.append)
    left = [n.startswith(("l_uparm", "l_lowarm")) for n in r.joints]
    assert np.allclose(out.bind[left], r.bind[left]) and out.report["arms_kept"] == ["l"] and said
    j = r.joints.index("r_uparm")
    assert 0.015 < np.linalg.norm(out.bind[j, :3, 3] - r.bind[j, :3, 3]) < 0.045


def test_forearms_of_a_body_made_with_straight_arms(woman):
    """A straight arm says little about how it is turned: its bones once came out the wrong way round, 19 mm out of the skin."""
    from orrunfx.character.core.bodyrig import rig_mesh

    from orrunfx.flesh.check import turned
    from orrunfx.flesh.fit import arm_joints
    from orrunfx.flesh.solver import skinned

    r, points, faces = woman
    names, W = list(r.joints), r.bind.copy()
    for s in ("l_", "r_"):
        a, b, c = (W[names.index(s + n), :3, 3] for n in ("uparm", "lowarm", "wrist"))
        axis = np.cross(c - b, b - a)
        W = turned(W, r.parents, names.index(s + "lowarm"), axis, np.arctan2(np.linalg.norm(axis), (b - a) @ (c - b)))
    w = np.zeros((len(points), len(names)))
    for k in range(r.joint_indices.shape[1]):
        np.add.at(w, (np.arange(len(points)), r.joint_indices[:, k]), r.joint_weights[:, k])
    for p in (points, skinned(points, w, W @ np.linalg.inv(r.bind))):
        for out, turn in arm_joints(rig_mesh(p, faces))[1].values():
            assert out < 4 and turn < 20


def test_foot_bones_bend_at_the_ankle_and_a_kneecap_sinks_in(woman):
    """The rig's ankle turns below the joint named after the foot; the kneecap goes into the groove of a bent knee."""
    from types import SimpleNamespace

    from orrunfx.character.import_body import on_the_bones
    from orrunfx.flesh.check import pose, turned
    from orrunfx.flesh.fit import Warp, follows, whole
    from orrunfx.flesh.pose import SINK, BonePose
    from orrunfx.flesh.shapes import BONES
    from orrunfx.flesh.tissue import ball_of

    rig, a = on_the_bones(woman[0]), atlas()
    w = Warp(a, rig.skin, rig.bind, rig.sizes)
    shapes = {n: (whole(a.shapes[n][0], w(a.shapes[n][0], follows(n)))[0], a.shapes[n][1]) for n in BONES}
    balls = {f"{s} {p}": np.r_[ball_of(shapes[f"{s.title()} {n}"], shapes[f"{s.title()} {o}"][0])]
             for s in ("left", "right") for p, n, o in (("humerus", "humerus", "scapula"), ("thigh", "femur", "hip bone"))}  # fmt: skip
    bones = BonePose(shapes, rig.joints, rig.bind, balls)
    sk = SimpleNamespace(joints=rig.joints, bind=rig.bind, parents=rig.parents)
    ankle = rig.joints.index("l_talocrural")
    R, _t = bones(turned(rig.bind, rig.parents, ankle, (1.0, 0.0, 0.0), 0.5))["left foot"]
    assert np.degrees(np.arccos((np.trace(R) - 1) / 2)) == pytest.approx(np.degrees(0.5), abs=0.1)
    k, way = bones.side["left"], []
    for much in (0.0, 1.0):
        B = bones(pose(sk, "squat", much))
        (Rs, ts), (Rk, tk) = B["left shank"], B["left kneecap"]
        assert np.allclose(Rs, Rk)
        way.append(float(np.linalg.norm(tk - ts)))
    reach = np.linalg.norm((k["knee"] - k["cap"])[1:])
    assert way[0] < 1e-6 and way[1] == pytest.approx(SINK * reach, rel=0.02) and 0.005 < way[1] < 0.015
