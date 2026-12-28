# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomical rig A2b part 1: ligaments, two-joint muscles and the joint limits they set."""

from __future__ import annotations

import time
import warnings
from dataclasses import replace

import numpy as np
import pytest

from orrunfx.character.core.anatomy import Ligament
from orrunfx.character.core.rig import TEMPLATES, build_plan
from orrunfx.character.core.rig.limits import BONE_TOL, JointLimits

_PLANS: dict = {}


def _plan(name):
    if name not in _PLANS:
        _PLANS[name] = build_plan(name, skin=False)
    return _PLANS[name]


def _limits(name, **kw):
    return JointLimits(_plan(name).character, **kw)


@pytest.mark.parametrize("name", list(TEMPLATES))
def test_ligaments_alone_set_every_range(name):
    """Every degree of freedom stops where its template says, within half a degree, and a
    ligament (not the coarse range box) stops it."""
    ch = _plan(name).character
    assert ch.ligaments, "build_plan grows ligaments"
    lim = JointLimits(ch, muscles=False, bones=False)
    for spec in ch.joint_specs:
        for d in spec.dofs:
            s = lim.sweep(spec.joint, d.name)
            assert abs(s["min"] - d.min_deg) <= 0.5, (spec.joint, d.name, s)
            assert abs(s["max"] - d.max_deg) <= 0.5, (spec.joint, d.name, s)
            assert s["min_cause"].startswith("ligament:") and s["max_cause"].startswith("ligament:"), s


@pytest.mark.parametrize("name", list(TEMPLATES))
def test_every_limit_names_its_cause(name):
    """With every structure on, each range end is set by anatomy: never the safety-net box."""
    ch = _plan(name).character
    lim = JointLimits(ch)
    for spec in ch.joint_specs:
        for d in spec.dofs:
            s = lim.sweep(spec.joint, d.name)
            assert s["min"] is not None, (spec.joint, d.name, s)
            for end in ("min_cause", "max_cause"):
                assert s[end] and not s[end].startswith("range:"), (spec.joint, d.name, s)


def test_two_joint_muscles_couple_hip_and_ankle_to_the_knee():
    lim = _limits("biped")
    straight = lim.sweep("thigh.L", "flex")
    bent = lim.sweep("thigh.L", "flex", {"shin.L": {"flex": 90.0}})
    assert bent["max"] - straight["max"] >= 20.0, (straight, bent)
    assert straight["max_cause"].startswith("muscle:") and "two_joint" in straight["max_cause"]
    straight = lim.sweep("foot.L", "flex")
    bent = lim.sweep("foot.L", "flex", {"shin.L": {"flex": 90.0}})
    assert bent["max"] - straight["max"] >= 10.0, (straight, bent)
    assert "two_joint" in straight["max_cause"]
    # the mirror side matches
    right = lim.sweep("thigh.R", "flex")
    assert abs(right["max"] - lim.sweep("thigh.L", "flex")["max"]) <= 0.5


def test_the_compiled_limits_are_the_lengths_and_depths_they_stand_for():
    lim = JointLimits(_plan("centaur").character)
    Q = np.random.default_rng(1).uniform(lim.range_lo * 1.2, lim.range_hi * 1.2, (300, lim.D))
    W = lim._world(Q)
    want = np.concatenate([
        lim._lengths(lim.lig, Q, W) / lim.lig.limit_len,
        (lim._lengths(lim.mus, Q, W) - lim.mus.tendon) / lim.mus.belly0 / lim.fibre_max,
        1.0 + (lim._bone_pen(Q, W) - BONE_TOL) / 0.01,
        np.abs(2 * Q - lim.box_hi - lim.box_lo) / (lim.box_hi - lim.box_lo)], 1)  # fmt: skip
    assert np.abs(lim.values(Q) - want).max() < 1e-9
    cols = np.array([0, 5, len(lim.names) - 1])
    assert np.abs(lim.values(Q, cols) - want[:, cols]).max() < 1e-9
    assert lim.values(Q[:0]).shape == (0, len(lim.names))


@pytest.mark.parametrize("body", ["centaur", "heavy biped"])
def test_kept_poses_give_the_same_values_and_margins(body):
    """One pose's values are kept and a nearby pose recomputes only the columns of the joints that turned
    (a drag step): the result matches a fresh full evaluation (soft tissue included), and ``margin``
    (vectorised) matches the plain per-column loop it replaced."""
    import copy
    import pickle

    if body == "centaur":
        ch = _plan("centaur").character
    else:
        from orrunfx.character.core.rig.body_build import apply_build

        ch = apply_build(_plan("biped").character, 1.0, 0.0)
    lim = JointLimits(ch, soft_tissue=body != "centaur")
    ref = JointLimits(ch, soft_tissue=body != "centaur")
    assert (lim.soft is not None) == (body != "centaur")

    def fresh(q):  # every column, never from kept poses
        base = np.array(ref._hard(q[None])[0])
        return base if ref.soft is None else np.r_[base, ref.soft.values(q[None])[0]]

    rng = np.random.default_rng(3)
    q = np.zeros(lim.D)
    first = lim.values(q)
    first[:] = 7.0  # callers get copies: changing one never changes what is kept
    assert np.abs(lim.values(q) - fresh(q)).max() < 1e-12
    names, spans = lim.names, lim.spans()
    for step in range(12):
        k = rng.choice(lim.D, size=1 + step % 3, replace=False)
        q = q.copy()
        q[k] = rng.uniform(lim.range_lo[k], lim.range_hi[k])
        full = fresh(q)
        assert np.abs(lim.values(q) - full).max() < 1e-9
        m = lim.margin(q)
        per: dict = {}
        for c, (val, sp) in enumerate(zip(full, spans, strict=True)):
            for j in sp:
                name = ch.skeleton.joints[j]
                if name not in per or 1 - val < per[name][0]:
                    per[name] = (float(1 - val), names[c])
        assert list(m["joints"]) == list(per)
        for j, (marg, cause) in per.items():
            assert abs(m["joints"][j][0] - marg) < 1e-9
            assert m["joints"][j][1] == cause or abs(marg - (1 - full[names.index(m["joints"][j][1])])) < 1e-9
    assert bool(lim.allowed(q)) == bool((fresh(q) <= 1 + 1e-6).all())
    plain = JointLimits(ch, soft_tissue=body != "centaur")
    plain.values(q)
    for twin in (copy.deepcopy(plain), pickle.loads(pickle.dumps(plain))):  # kept values and the lock stay home
        assert np.abs(twin.values(q) - fresh(q)).max() < 1e-9


def test_project_always_lands_inside_and_keeps_allowed_poses():
    lim = _limits("centaur")
    rng = np.random.default_rng(2)
    Q = rng.uniform(lim.range_lo * 1.3, lim.range_hi * 1.3, (2000, lim.D))
    lim.project(Q[:2])  # compile
    t0 = time.perf_counter()
    P = lim.project(Q)
    batch_s = time.perf_counter() - t0
    assert lim.allowed(P).all()
    ok = lim.allowed(Q)
    assert np.array_equal(P[ok], Q[ok])
    # only ever toward rest, never past it
    assert (np.abs(P) <= np.abs(Q) + 1e-9).all()
    # a dict pose comes back as a dict
    out = lim.project({"hip.L": {"flex": 400.0}})
    assert isinstance(out, dict) and lim.allowed(out)
    t0 = time.perf_counter()
    for q in Q[:20]:
        lim.project(q)
    one_ms = (time.perf_counter() - t0) / 20 * 1e3
    if one_ms > 20.0 or batch_s > 3.0:
        warnings.warn(f"A2b project: one pose {one_ms:.1f} ms (limit 20), 2000 poses {batch_s:.2f} s", stacklevel=1)


def test_values_speed_for_ten_thousand_poses():
    lim = _limits("centaur")
    Q = np.random.default_rng(3).uniform(lim.range_lo, lim.range_hi, (10000, lim.D))
    lim.values(Q[:10])
    t0 = time.perf_counter()
    lim.values(Q)
    ms = (time.perf_counter() - t0) * 1e3
    if ms > 200.0:
        warnings.warn(f"A2b values: 10,000 poses of a 50-joint creature {ms:.0f} ms (limit 200)", stacklevel=1)


def test_ligaments_pull_back_near_a_limit():
    lim = _limits("biped")
    k = lim.dofs.index(("thigh.L", "flex"))
    rest = lim.passive_torque({})
    # at rest only joints resting at a range end (a straight knee, a closed jaw) are held by
    # their bands; elsewhere what is left is a neighbour's band brushing past, under 0.01 N m
    free = (lim.range_lo < -5.0) & (lim.range_hi > 5.0)
    assert np.abs(rest[free]).max() < 0.01, rest[free]
    for spec in _plan("biped").character.joint_specs:
        for d in spec.dofs:
            j = lim.dofs.index((spec.joint, d.name))
            for end, sign in ((d.max_deg, 1.0), (d.min_deg, -1.0)):
                if end == 0.0:
                    continue
                q = np.zeros(lim.D)
                # taut before the end (a soft end feel, measured 2-3 degrees and up on all six
                # templates): 2 degrees out, or 15% of a short range
                q[j] = end - sign * min(2.0, 0.15 * abs(end))
                tau = lim.passive_torque(q)
                assert sign * tau[j] < 0.0, (spec.joint, d.name, end, tau[j])
    q = np.zeros(lim.D)
    q[k] = 108.5
    assert lim.passive_torque(q)[k] < 0.0


def test_ligaments_and_pennate_fibres_survive_the_package(tmp_path):
    from orrunfx.character.core.package import publish, read_character
    from orrunfx.character.core.stub import stub_arm

    ch = stub_arm()
    sk = ch.skeleton
    j = next(n for i, n in enumerate(sk.joints) if sk.parents[i] >= 0)
    parent = sk.joints[sk.parents[sk.index(j)]]
    ch.ligaments = [
        Ligament(
            name="test_band.L",
            joint_a=parent,
            joint_b=j,
            offset_a=(0.01, 0.0, 0.0),
            offset_b=(0.0, 0.02, 0.0),
            slack=0.05,
            give=0.07,
            stiffness=1.5e4,
            kind="capsule",
            via=[(j, (0.0, 0.01, 0.0))],
        )
    ]
    ch.muscles = [replace(ch.muscles[0], tendon_fraction=0.5, fibre_fraction=0.1), *ch.muscles[1:]]
    pub = publish(ch, tmp_path, note="ligaments", date="2026-12-12T00:00:00Z")
    back = read_character(pub.path)
    assert len(back.ligaments) == 1
    a, b = ch.ligaments[0], back.ligaments[0]
    assert (b.name, b.joint_a, b.joint_b, b.kind) == (a.name, a.joint_a, a.joint_b, a.kind)
    assert np.allclose(b.offset_a, a.offset_a) and np.allclose(b.offset_b, a.offset_b)
    assert b.slack == pytest.approx(a.slack) and b.give == pytest.approx(a.give)
    assert b.stiffness == pytest.approx(a.stiffness)
    assert [v[0] for v in b.via] == [v[0] for v in a.via] and np.allclose(b.via[0][1], a.via[0][1])
    m = next(x for x in back.muscles if x.name == ch.muscles[0].name)
    assert m.fibre_fraction == pytest.approx(0.1)
    assert all(x.fibre_fraction is None for x in back.muscles if x.name != m.name)
    with pytest.raises(ValueError):
        replace(ch.muscles[0], tendon_fraction=0.5, fibre_fraction=0.6)


def test_the_compiled_fold_is_the_field_body():
    """``field_eval.RowField``: the same distance as the body's own field, and the way it grows."""
    from orrunfx.character.core.body import BodyField
    from orrunfx.character.core.rig.field_eval import RowField

    posed = BodyField(_plan("centaur").character).at_pose()
    lo, hi = posed.bounds()
    p = np.random.default_rng(4).uniform(lo, hi, (4000, 3))
    d, g = RowField.outer(posed).eval(p)
    assert np.abs(d - posed.sdf(p)).max() < 2e-6
    away = np.einsum("ij,ij->i", g, posed.gradient(p))
    assert np.median(away) > 0.9999
