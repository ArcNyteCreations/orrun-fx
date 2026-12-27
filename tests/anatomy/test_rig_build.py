# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomical rig A2b part 2: body build, the soft-tissue stop and the reach cone."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.character.core.rig import build_plan
from orrunfx.character.core.rig.autoligament import grow_ligaments_for
from orrunfx.character.core.rig.body_build import _sided, apply_build, build_of, neutral
from orrunfx.character.core.rig.limits import JointLimits

_CH: dict = {}
_LIM: dict = {}
BUILDS = {"thin": (-1.0, 0.0), "average": (0.0, 0.0), "heavy": (1.0, 0.0), "muscular": (0.0, 1.0)}


def _biped():
    if "biped" not in _CH:
        _CH["biped"] = build_plan("biped", skin=False).character
    return _CH["biped"]


def _lim(build):
    if build not in _LIM:
        _LIM[build] = JointLimits(apply_build(_biped(), *BUILDS[build]), soft_tissue=True)
    return _LIM[build]


def _hip(build):
    return _lim(build).sweep("thigh.L", "flex", {"shin.L": {"flex": 90.0}})


def test_build_round_trip_is_exact():
    ch = _biped()
    for w, f in [(1.0, 0.0), (0.0, 1.0), (-1.0, -1.0), (0.4, -0.7)]:
        b = apply_build(ch, w, f)
        assert build_of(b) == (w, f)
        n = neutral(b)
        assert build_of(n) == (0.0, 0.0)
        for m0, m1 in zip(ch.muscles, n.muscles, strict=True):
            np.testing.assert_allclose(m1.radii, m0.radii, atol=1e-12)
        for m in ch.muscles:
            assert abs(n.fat_layer.thickness(m.name) - ch.fat_layer.thickness(m.name)) < 1e-12
        # a second build starts from the average body, not on top of the first
        b2 = apply_build(b, 1.0, 0.0)
        for m0, m1 in zip(apply_build(ch, 1.0, 0.0).muscles, b2.muscles, strict=True):
            np.testing.assert_allclose(m1.radii, m0.radii, atol=1e-12)
    with pytest.raises(ValueError):
        apply_build(ch, 1.5, 0.0)


def test_build_changes_fat_and_muscle():
    ch = _biped()
    m = ch.muscles[0].name
    heavy, thin, fit = apply_build(ch, 1, 0), apply_build(ch, -1, 0), apply_build(ch, 0, 1)
    assert heavy.fat_layer.thickness(m) > ch.fat_layer.thickness(m) > thin.fat_layer.thickness(m) > 0
    assert np.all(np.asarray(fit.muscles[0].radii) > np.asarray(ch.muscles[0].radii))
    assert fit.fat_layer.thickness(m) < ch.fat_layer.thickness(m)


def test_soft_tissue_is_on_for_a_build_only():
    ch = _biped()
    assert JointLimits(ch).soft is None
    assert JointLimits(apply_build(ch, 0.5, 0.0)).soft is not None


def test_side_names_of_both_skeletons():
    assert _sided("thigh.L") and _sided("l_upleg") and _sided("r_uparm")
    assert not _sided("c_spine1") and not _sided("chest")


@pytest.mark.parametrize("build", list(BUILDS))
def test_every_build_stands_at_rest(build):
    lim = _lim(build)
    assert lim.soft is not None and lim.soft.C > 0
    assert (lim.values(np.zeros((1, lim.D))) <= 1.0 + 1e-6).all()


def test_average_and_thin_bodies_reach_the_template():
    """Flesh never stops an average or thin body inside its template ranges: a ligament does."""
    for build in ("thin", "average"):
        lim = _lim(build)
        for joint, dof in [("thigh.L", "flex"), ("shin.L", "flex"), ("lowerarm.L", "flex")]:
            s = lim.sweep(joint, dof)
            assert not str(s["max_cause"]).startswith("soft_tissue"), (build, joint, s)
        h = _hip(build)
        assert h["max"] >= 109.5 and h["max_cause"].startswith("ligament"), (build, h)


def test_heavy_and_muscular_bodies_stop_sooner_on_flesh():
    """A2b stop 4: the thigh meets the belly sooner on a heavy or very muscular body. (The
    biped's thin arms never fold far enough to meet; the full human's elbow is measured in the
    design doc.)"""
    thin = _hip("thin")["max"]
    for build in ("heavy", "muscular"):
        h = _hip(build)
        assert h["max_cause"] == "soft_tissue:thigh.L", (build, h)
        assert h["max"] <= thin - 8.0, (build, h, thin)


def test_soft_tissue_is_cheap_per_pose():
    lim = _lim("heavy")
    Q = np.random.default_rng(0).uniform(lim.range_lo, lim.range_hi, (64, lim.D)) * 0.5
    v = lim.values(Q)
    assert v.shape == (64, len(lim.names))
    cols = [i for i, n in enumerate(lim.names) if n.startswith("soft_tissue:")]
    assert len(cols) == lim.soft.C and np.isfinite(v[:, cols]).all()


@pytest.mark.parametrize("joint", ["upperarm.L", "thigh.L"])
def test_reach_cone_holds_no_bad_pose(joint):
    lim = _lim("average")
    cone = lim.reach_cone(joint, rays=36, step=2.0)
    assert len(cone["radius"]) == 36 and cone["radius"].min() > 5.0
    assert all(c is not None for c in cone["cause"])
    ka, kb = (lim._index[(joint, d)] for d in cone["dofs"])
    rng = np.random.default_rng(3)
    a = cone["centre"][0] + rng.uniform(-180, 180, 3000)
    b = cone["centre"][1] + rng.uniform(-180, 180, 3000)
    inside = lim.cone_holds(cone, a, b)
    assert inside.sum() > 50
    Q = np.zeros((int(inside.sum()), lim.D))
    Q[:, ka], Q[:, kb] = a[inside], b[inside]
    assert (lim.values(Q) <= 1.0 + 1e-6).all()


def test_ligaments_grown_from_a_character_match_the_plan():
    """grow_ligaments_for (any character, e.g. the full MHR body) gives the plan's ligaments."""
    ch = _biped()
    again = grow_ligaments_for(ch)
    assert [g.name for g in again] == [g.name for g in ch.ligaments]
    for g0, g1 in zip(ch.ligaments, again, strict=True):
        assert (g1.joint_a, g1.joint_b) == (g0.joint_a, g0.joint_b)
        np.testing.assert_allclose(g1.offset_a, g0.offset_a, atol=1e-9)
        np.testing.assert_allclose(g1.offset_b, g0.offset_b, atol=1e-9)
        assert abs(g1.slack - g0.slack) < 1e-9


# ---- the full human (Z-Anatomy on MHR): ligaments grown, two-joint muscles fitted, every stop
# published adult ranges, degrees from the anatomical position (main motions)
PUBLISHED = {
    ("l_lowarm", "flexion"): 145.0,
    ("l_lowleg", "flexion"): 135.0,
    ("l_uparm", "flexion"): 165.0,
    ("l_wrist", "flexion"): 75.0,
    ("l_talocrural", "dorsiflexion"): 18.0,  # knee bent: with it straight the calf stops it sooner
}
BENT = {("l_talocrural", "dorsiflexion"): {"l_lowleg": {"flexion": 90.0}}}


@pytest.fixture(scope="module")
def human():
    from orrunfx.character.core.full_body import zanatomy_body
    from orrunfx.character.core.rig.biarticular import fit_two_joint_for, free_fists

    ch = zanatomy_body()
    assert ch.ligaments, "the full body grows its ligaments"
    fitted = [m.name for m in ch.muscles if m.fibre_fraction is not None]
    before = [m.fibre_fraction for m in ch.muscles]
    fit_two_joint_for(ch)
    free_fists(ch)
    assert [m.fibre_fraction for m in ch.muscles] == pytest.approx(before)  # already fitted: again changes nothing
    return ch, fitted, JointLimits(ch)


def test_human_main_ranges_match_published(human):
    ch, fitted, lim = human
    assert "semitendinosus.L" in fitted and "rectus_femoris.L" in fitted
    for (joint, dof), want in PUBLISHED.items():
        s = lim.sweep(joint, dof, BENT.get((joint, dof)))
        rest = next(d.rest_deg for d in ch.joint_spec(joint).dofs if d.name == dof)
        got = s["max"] + rest
        assert abs(got - want) <= 0.15 * want, (joint, dof, got, want, s)
        assert not s["max_cause"].startswith("range:"), (joint, dof, s)
    hip_bent = lim.sweep("l_upleg", "flexion", {"l_lowleg": {"flexion": 90.0}})
    assert abs(hip_bent["max"] - 120.0) <= 18.0, hip_bent


def test_human_hamstrings_couple_hip_and_knee(human):
    _ch, _fitted, lim = human
    straight = lim.sweep("l_upleg", "flexion")
    bent = lim.sweep("l_upleg", "flexion", {"l_lowleg": {"flexion": 90.0}})
    assert bent["max"] >= straight["max"] + 20.0, (straight, bent)
    assert straight["max_cause"].startswith("muscle:"), straight
    # the calf (over knee and ankle) couples them; the soleus (over the ankle's two joints) does not
    ankle = lim.sweep("l_talocrural", "dorsiflexion")
    assert ankle["max_cause"].startswith("muscle:") and "soleus" not in ankle["max_cause"], ankle
    assert "soleus__s1.L" not in _fitted


def test_human_joint_surfaces_and_spine_do_not_grind(human):
    """Bone at a joint (a humeral head in its socket) and the lumped vertebrae never stop a
    motion inside its template range."""
    ch, _fitted, lim = human
    for joint in ("l_uparm", "l_lowarm", "c_spine1", "c_spine3", "c_neck"):
        for d in ch.joint_spec(joint).dofs:
            s = lim.sweep(joint, d.name)
            for end, cause in ((s["min"], s["min_cause"]), (s["max"], s["max_cause"])):
                assert end is not None and not str(cause).startswith("bone:"), (joint, d.name, s)
    assert set(lim.unfit_muscles) >= {"teres_major__s1.L", "quadratus_femoris__s2.L"}
