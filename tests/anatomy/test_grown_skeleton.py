# SPDX-License-Identifier: GPL-3.0-or-later
"""P2 gates: the whole skeleton grown from traits (docs/plans/grown-skeleton-p2.md, "Acceptance")."""

from __future__ import annotations

import time

import numpy as np
import pytest
from orrunfx_testing import assert_fast

from orrunfx.character.core.grown import skeleton as G

RNG = np.random.default_rng(7)


def _population(sex: float, n: int = 8000) -> np.ndarray:
    names = G.measure_names()
    u = RNG.standard_normal((n, len(names)))
    mean, sd = G.mean_sd(sex)
    out = []
    for row in u:
        traits = {G.TRAIT_PREFIX + k: float(v) for k, v in zip(names, row, strict=True)}
        stature = mean[0] + sd[0] * row[0]
        m = G.measures_from(sex, stature, traits)
        out.append([m[k] for k in names])
    return np.array(out)


@pytest.mark.parametrize("sex", ["female", "male"])
def test_population_matches_ansur(sex):
    s = 0.0 if sex == "female" else 1.0
    x = _population(s)
    d = G.stats()[sex]
    mean, sd = np.array(d["mean"]), np.array(d["sd"])
    assert np.all(np.abs(x.mean(0) - mean) < 0.1 * sd)
    assert np.all(np.abs(x.std(0) / sd - 1.0) < 0.10)
    corr = np.corrcoef(x, rowvar=False)
    assert np.abs(corr - np.array(G.stats()["correlation"])).max() < 0.05


@pytest.mark.parametrize("sex", [0.0, 1.0])
def test_average_member_has_survey_proportions(sex):
    gs = G.grow_skeleton(sex)
    mean, _sd = G.mean_sd(sex)
    assert abs(gs.stature / mean[0] - 1.0) < 0.01
    ref = G.grow_skeleton(0.5, G.reference_measures()["stature"])
    seg, rseg = G.segment_lengths(gs), G.segment_lengths(ref)
    want = {
        "thigh": "thigh",
        "shank": "shank",
        "upper_arm": "acromionradialelength",
        "forearm": "radialestylionlength",
    }
    refm = G.reference_measures()
    for k, m in want.items():
        expect = rseg[k] * gs.measures[m] / refm[m]
        assert abs(seg[k] / expect - 1.0) < 0.01, (k, seg[k], expect)


def test_reference_traits_give_the_reference_skeleton():
    ref = G.reference_measures()
    gs = G.grow_skeleton(0.5, ref["stature"])
    assert np.abs(gs.skeleton.bind - gs.reference.bind).max() < 1e-5
    assert abs(gs.stature - ref["stature"]) < 1e-5


@pytest.mark.parametrize("stature", [1.50, 1.65, 1.80, 1.95])
@pytest.mark.parametrize("sex", [0.0, 1.0])
def test_stature_lands(sex, stature):
    assert abs(G.grow_skeleton(sex, stature).stature / stature - 1.0) < 0.01


def test_own_parts_round_trip():
    gs = G.grow_skeleton(1.0, 1.83, {"bone_thigh": 1.2, "bone_headbreadth": -0.7})
    back = G.own_parts(1.0, gs.measures)
    assert abs(back["bone_thigh"] - 1.2) < 1e-6 and abs(back["bone_headbreadth"] + 0.7) < 1e-6


def test_families_inherit_with_twin_study_heritability():
    """Mid-parent regression slope of every measure = its published heritability (within 0.05), through the family
    inheritance rule, at the resemblance where the rule's gain equals each own part's heritability."""
    from orrunfx.character.core.family.inherit import inherit_value

    names = G.measure_names()
    own = np.array(G.stats()["own_heritability"])
    target = np.array([G.stats()["heritability"][k]["h2"] for k in names])
    L = G.chol()
    n = 1500
    pa, pb = RNG.standard_normal((n, len(names))), RNG.standard_normal((n, len(names)))
    kids = np.zeros_like(pa)
    for i in range(n):
        for k in range(len(names)):
            r = own[k] / (1.0 + own[k])  # gain(r, h) = r (1 + h) for r <= 0.5
            v, _ = inherit_value(
                [pa[i, k], pb[i, k]], [1.0, 1.0], 0.0, own[k], r, 1.0, 0.0, RNG, lambda g: g.standard_normal()
            )
            kids[i, k] = float(v)
    za, zb, zc = pa @ L.T, pb @ L.T, kids @ L.T
    mid = 0.5 * (za + zb)
    slope = np.array([np.polyfit(mid[:, k], zc[:, k], 1)[0] for k in range(len(names))])
    assert np.abs(slope - target).max() < 0.05 + 2.0 / np.sqrt(n), dict(zip(names, slope.round(3), strict=True))


def test_skeleton_traits_are_in_the_species():
    from orrunfx.character.core.family.species import human_species

    t = human_species().traits
    for k in G.measure_names()[1:]:
        assert G.TRAIT_PREFIX + k in t


def test_proxy_is_fast():
    G.grow_skeleton(1.0, 1.8)
    t = time.perf_counter()
    for i in range(20):
        G.grow_skeleton(i % 2, 1.6 + 0.01 * i, {"bone_thigh": 0.5})
    assert_fast((time.perf_counter() - t) / 20, 0.1, "growing a skeleton")


def test_eyes_keep_their_size_and_hands_follow_hand_traits():
    gs = G.grow_skeleton(1.0, 1.95)
    eye = gs.skeleton.index("l_eye")
    assert np.allclose(gs.scales[eye], np.eye(3))
    w = gs.skeleton.index("l_wrist")
    s = np.linalg.eigvalsh(0.5 * (gs.scales[w] + gs.scales[w].T))
    assert s.max() > 1.0  # a 1.95 m man has a longer hand than the reference


# -- the grown skeleton is the rig skeleton ---------------------------------------------------------------------
PUBLISHED = {  # degrees, same table as test_rig_build (Soucie et al. 2011 and AAOS)
    ("l_lowarm", "flexion"): 145.0,
    ("l_lowleg", "flexion"): 135.0,
    ("l_uparm", "flexion"): 165.0,
    ("l_wrist", "flexion"): 75.0,
    ("l_talocrural", "dorsiflexion"): 18.0,
}
BENT = {("l_talocrural", "dorsiflexion"): {"l_lowleg": {"flexion": 90.0}}}
EXTREMES = {
    "short_woman": (0.0, 1.50, {"bone_thigh": -2.0, "bone_biacromialbreadth": -2.0, "bone_headbreadth": 2.0}),
    "tall_man": (1.0, 1.95, {"bone_thigh": 2.0, "bone_chestdepth": 2.0, "bone_footlength": -2.0}),
}


@pytest.fixture(scope="module", params=list(EXTREMES))
def grown_body(request):
    from orrunfx.character.core.full_body import zanatomy_body

    sex, stature, traits = EXTREMES[request.param]
    t = time.perf_counter()
    ch = zanatomy_body(grown=G.grow_skeleton(sex, stature, traits))
    return ch, time.perf_counter() - t


def test_grown_rig_reaches_published_ranges(grown_body):
    from orrunfx.character.core.rig.limits import JointLimits

    ch, _ = grown_body
    lim = JointLimits(ch)
    for (joint, dof), want in PUBLISHED.items():
        s = lim.sweep(joint, dof, BENT.get((joint, dof)))
        rest = next(d.rest_deg for d in ch.joint_spec(joint).dofs if d.name == dof)
        assert abs(s["max"] + rest - want) <= 0.15 * want, (joint, dof, s)
        assert not s["max_cause"].startswith("range:"), (joint, dof, s)


def _attachment_depths(ch) -> np.ndarray:
    """Distance (m) from every muscle's origin and insertion to the nearest bone surface (capsules)."""
    from orrunfx.character.core.muscles import bone_segments, path_points

    bones = bone_segments(ch)
    A, B = np.array([b[2] for b in bones]), np.array([b[3] for b in bones])
    RA, RB = np.array([b[4] for b in bones]), np.array([b[5] for b in bones])
    P = np.array([path_points(ch.skeleton, m, ch.skeleton.bind)[[0, -1]] for m in ch.muscles]).reshape(-1, 3)
    ba = B - A
    t = np.clip(np.einsum("pbk,bk->pb", P[:, None] - A[None], ba) / np.maximum((ba * ba).sum(1), 1e-12), 0.0, 1.0)
    q = A[None] + t[..., None] * ba[None]
    return (np.linalg.norm(P[:, None] - q, axis=2) - (RA[None] + (RB - RA)[None] * t)).min(1)


def test_muscles_stay_on_their_bones(grown_body):
    """Attachments on bone in the reference (within 15 mm of a bone surface) stay on bone (within 20 mm), and move
    as the body's size says (95% within 2 mm; a breadth trait at +-2 SD legitimately moves a few by more)."""
    from orrunfx.character.core.full_body import zanatomy_body

    ch, _ = grown_body
    ref = zanatomy_body(ligaments=False)
    d, d0 = _attachment_depths(ch), _attachment_depths(ref)
    s = ch.measurements["height_cm"] / ref.measurements["height_cm"]
    on_bone = np.abs(d0) < 0.015
    assert on_bone.mean() > 0.8
    assert np.abs(d[on_bone]).max() < 0.02
    assert np.percentile(np.abs(d - d0 * s)[on_bone], 95) < 0.002


@pytest.fixture(scope="module")
def reference_issues():
    from collections import Counter

    from orrunfx.character.core.anatomy_rules import check_character
    from orrunfx.character.core.full_body import zanatomy_body

    return Counter(i.code for i in check_character(zanatomy_body()) if i.severity == "error")


def test_grown_body_breaks_no_new_anatomy_rule(grown_body, reference_issues):
    """The validator on a grown extreme: the reference body's own muscle errors (P3 grows the tissue) stay, but
    growing adds no new kind of error and no kind gets more than 15% (+3) worse. muscle_outside_skin is left out of
    the bound: the skin is the reference skin carried by the bones until P3 grows it (short woman: 50 vs 40)."""
    from collections import Counter

    from orrunfx.character.core.anatomy_rules import check_character

    got = Counter(i.code for i in check_character(grown_body[0]) if i.severity == "error")
    assert set(got) <= set(reference_issues), set(got) - set(reference_issues)
    assert all(n <= 1.15 * reference_issues[k] + 3 for k, n in got.items() if k != "muscle_outside_skin"), (
        got,
        reference_issues,
    )


def test_grown_rig_builds_fast(grown_body):
    _ch, seconds = grown_body
    assert_fast(seconds, 5.0, "building a grown body's rig")


@pytest.mark.parametrize("sex,stature,traits", [(0.0, 1.55, {"hand_length": -1.5}), (1.0, 1.90, {"hand_breadth": 2.0})])
def test_rig_hand_is_the_grown_hand(sex, stature, traits):
    """The rig's hand bones take the P1 grown hand's length and breadth (``hand_params``), and the P1 hand is placed
    on the rig's wrist joint (``hand_frame``), so the two agree: wrist-to-knuckle length and knuckle breadth."""
    from orrunfx.character.core.grown.hand import hand_params

    gs = G.grow_skeleton(sex, stature, traits)
    ref = G.grow_skeleton(0.5, G.reference_measures()["stature"])
    p, p0 = hand_params(sex, gs.measures["stature"], traits), hand_params(0.5, G.reference_measures()["stature"], {})
    q, q0 = gs.joint_positions(), ref.joint_positions()

    def ratio(a, b):
        return np.linalg.norm(q[a] - q[b]) / np.linalg.norm(q0[a] - q0[b])

    assert abs(ratio("l_wrist", "l_middle1") / (p.hand_length / p0.hand_length) - 1.0) < 0.005
    assert abs(ratio("l_index1", "l_pinky1") / (p.hand_breadth / p0.hand_breadth) - 1.0) < 0.05


# -- the creator on grown skeletons ------------------------------------------------------------------------------
from orrunfx.character.core.grown import creator as C  # noqa: E402

OTHER = [s[0] for s in C.SLIDERS if s[0] not in ("height", *C.LENGTHS)]


@pytest.mark.parametrize("sid", [s[0] for s in C.SLIDERS])
@pytest.mark.parametrize("value", [-3.0, -1.0, 2.0, 3.0])
def test_one_slider_lands_and_holds_the_rest(sid, value):
    for sex in (0.0, 1.0):
        g = C.Genome(sex)
        r = C.solve(g, {sid: value})
        assert abs(r["values"][sid] - value) < 0.05
        if sid in OTHER:
            assert all(abs(r["values"][k]) < 0.05 for k in r["values"] if k != sid)
        elif sid in C.LENGTHS:
            assert all(abs(r["values"][k]) < 0.05 for k in r["values"] if k not in (sid, "height"))
        m = G.measures_from(sex, r["genome"].stature, r["genome"].traits)
        ref = G.reference_measures()
        assert all(m[k] > 0.5 * ref[k] for k in m), {k: m[k] / ref[k] for k in m}


@pytest.mark.parametrize("sex", [0.0, 1.0])
def test_height_moves_the_rest_by_their_correlation(sex):
    """The height slider alone: every other measure moves by its survey correlation with stature (own parts held)."""
    r = C.solve(C.Genome(sex), {"height": 2.0})
    mean, sd = G.mean_sd(sex)
    m = G.measures_from(sex, r["genome"].stature, r["genome"].traits)
    z = (np.array([m[n] for n in G.measure_names()]) - mean) / sd
    corr = G.chol()[:, 0]  # first Cholesky column = correlation with stature
    assert abs(z[0] - 2.0) < 0.05
    assert np.allclose(z, 2.0 * corr, atol=0.05), dict(zip(G.measure_names(), np.round(z - 2.0 * corr, 3), strict=True))


def test_presets_land():
    for sex in (0.0, 1.0):
        for p in C.presets():
            assert C.apply_preset(C.Genome(sex), p["id"])["error"] < 0.05, p["id"]


def test_genome_round_trips_through_measurements():
    g = C.solve(C.random_genome(3), {"leg_length": 1.2, "head_width": -0.5})["genome"]
    back = C.genome_from(C.genome_measurements(g))
    assert back is not None and abs(back.stature - g.stature) < 1e-9 and back.sex == g.sex
    assert all(abs(back.traits[k] - v) < 1e-12 for k, v in g.traits.items())
    assert C.genome_from({"height_cm": 170.0}) is None
