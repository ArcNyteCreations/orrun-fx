"""P3 gates: grown muscle, fat and body skin against published numbers (docs/plans/grown-tissue-p3.md).

All CPU, no judges. Girths and weight against ANSUR II (US Army 2012, public domain); fat pattern against Störchle
2018 (men's segment SAT, CC BY 4.0) and Sengeis 2019 (female/male ratio at standard sites); muscles against the
anatomy validator, held to the reference body it starts from.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from functools import cache
from importlib import resources

import numpy as np
import pytest

from splatchar.anatomy_rules import check_character
from splatchar.grown import skeleton as G
from splatchar.grown import tissue as T
from splatchar.grown.creator import Genome, random_genome

try:
    from orrunfx_testing import assert_fast
except ImportError:  # the package's own CI runs without the app's test helpers

    def assert_fast(seconds: float, limit: float, what: str = "it") -> None:
        import warnings

        if seconds >= limit:
            warnings.warn(f"speed limit missed: {what} took {seconds:.2f} s (limit {limit:g} s)", stacklevel=2)


SEXES = (0.0, 1.0)
POPULATION = 100  # members per sex for the population gates


def _ansur() -> dict:
    return json.loads((resources.files("splatchar") / "data/grown_body_ansur.json").read_text())


def _girth_z(sex: float, measured: dict[str, float]) -> np.ndarray:
    mean, sd = G.mean_sd(sex)
    names = G.measure_names()
    idx = [names.index(k) for k in T.GIRTHS]
    return (T._vec(measured) - mean[idx]) / sd[idx]


@cache
def _body(sex: float):
    g = Genome(sex)
    t = time.perf_counter()
    b = g.body()
    return b, time.perf_counter() - t


@cache
def _population(sex: float):
    girths, mass = [], []
    for i in range(POPULATION):
        g = random_genome(1000 + i, sex)
        r = T.grow_skin(g.sex, g.stature, g.traits, iterations=3)
        m = G.measures_from(g.sex, g.stature, g.traits)
        fat = T.fat_thickness(g.sex, T.fat_level(g.sex, m))
        girths.append(T._vec(r.measured))
        mass.append(T.body_mass(r.skin, r.regions, fat, m["stature"], g.sex)["mass_kg"])
    return np.array(girths), np.array(mass)


# -- the average member ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sex", SEXES)
def test_average_member_has_the_survey_girths(sex):
    """The released body of the average member (all traits 0) measures within 0.25 SD of ANSUR's mean girths."""
    b, _ = _body(sex)
    z = _girth_z(sex, b.skin.measured)
    assert np.abs(z).max() < 0.25, dict(zip(T.GIRTHS, z.round(3), strict=True))


@pytest.mark.parametrize("sex", SEXES)
def test_average_member_weighs_the_survey_weight(sex):
    b, _ = _body(sex)
    want = _ansur()["male" if sex else "female"]["weight_kg"][0]
    assert abs(b.mass["mass_kg"] / want - 1.0) < 0.07, (b.mass, want)


# -- the population ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sex", SEXES)
def test_population_girths_match_the_survey(sex):
    """Random members (traits drawn from the survey) grow skins whose measured girths have ANSUR's means (0.3 SD),
    spreads (within 25%) and correlations (within 0.15)."""
    M, _ = _population(sex)
    mean, sd = G.mean_sd(sex)
    names = G.measure_names()
    idx = [names.index(k) for k in T.GIRTHS]
    dz = (M.mean(0) - mean[idx]) / sd[idx]
    ratio = M.std(0) / sd[idx]
    C = np.array(G.stats()["correlation"])[np.ix_(idx, idx)]
    dc = np.abs(np.corrcoef(M, rowvar=False) - C).max()
    assert np.abs(dz).max() < 0.3, dict(zip(T.GIRTHS, dz.round(3), strict=True))
    assert np.abs(ratio - 1.0).max() < 0.25, dict(zip(T.GIRTHS, ratio.round(3), strict=True))
    assert dc < 0.15, dc


@pytest.mark.parametrize("sex", SEXES)
def test_population_weight_matches_the_survey(sex):
    """Body mass from the grown skin's volume and its fat (Siri densities, minus lung air) has ANSUR's mean weight
    (within 7%) and spread (within 25%)."""
    _, W = _population(sex)
    mean, sd = _ansur()["male" if sex else "female"]["weight_kg"]
    assert abs(W.mean() / mean - 1.0) < 0.07, (W.mean(), mean)
    assert abs(W.std() / sd - 1.0) < 0.25, (W.std(), sd)


# -- fat ---------------------------------------------------------------------------------------------------------
def test_mens_fat_lies_in_stoerchles_range():
    """At the average fat level, a man's subcutaneous fat per region is inside the range Störchle 2018 measured for
    its body segment (ultrasound, ten men)."""
    seg = T.data()["sat_segments_male_mm"]["segments"]
    fat = T.fat_thickness(1.0, 0.0)
    for region, (segs, _sites) in T.FAT_SEGMENT.items():
        lo, hi = min(seg[x]["min"] for x in segs), max(seg[x]["max"] for x in segs)
        assert lo <= 1000 * fat[region] <= hi, (region, segs, 1000 * fat[region], lo, hi)


def test_womens_fat_follows_sengeis_ratio():
    """A woman has more subcutaneous fat than a man in every region, by Sengeis 2019's female/male ratio at the
    matching sites (within a factor of 2 of it, the spread between sites)."""
    w, m = T.fat_thickness(0.0, 0.0), T.fat_thickness(1.0, 0.0)
    every = T.data()["sat_female_male_ratio"]["sites"]
    for region, (_segs, sites) in T.FAT_SEGMENT.items():
        r = w[region] / m[region]
        want = np.mean([every[s]["ratio"] for s in sites or every])
        assert r > 1.0, (region, r)
        assert 0.5 < r / want < 2.0, (region, r, want)


def test_fat_level_thickens_fat():
    lo, hi = T.fat_thickness(0.0, -2.0), T.fat_thickness(0.0, 2.0)
    assert all(hi[k] > lo[k] for k in lo)


# -- muscles -----------------------------------------------------------------------------------------------------
@cache
def _reference_issues():
    from splatchar.full_body import zanatomy_body

    return check_character(zanatomy_body())


def _errors(issues) -> Counter:
    return Counter(i.code for i in issues if i.severity == "error")


def _outside(issues) -> set[str]:
    return {i.path for i in issues if i.code == "muscle_outside_skin"}


@pytest.mark.parametrize("sex", SEXES)
def test_grown_body_breaks_no_new_anatomy_rule(sex):
    """The anatomy validator finds no kind of error the reference body it grows from does not already have, and
    at most 8 muscle strips through the skin (the reference has 40; P3 measures 6: cones cutting the armpit's
    corner and hand lumbricals, see docs/plans/grown-tissue-p3.md "As built")."""
    b, _ = _body(sex)
    got, ref = check_character(b.character), _reference_issues()
    assert set(_errors(got)) <= set(_errors(ref)), (_errors(got), _errors(ref))
    assert _errors(got)["muscle_outside_skin"] <= min(8, _errors(ref)["muscle_outside_skin"]), _outside(got)


@pytest.mark.parametrize("sex", SEXES)
def test_skin_keeps_its_cover(sex):
    """After the push, every skin point sits at least MIN_COVER outside the muscle and bone field."""
    b, _ = _body(sex)
    assert b.cover.min() >= T.MIN_COVER - 1e-4


def test_inside_grid_matches_the_winding_number():
    from splatchar.anatomy_rules import triangles, winding_number
    from splatchar.full_body import zanatomy_body

    body = zanatomy_body().body
    p = np.asarray(body.points)
    rng = np.random.default_rng(3)
    q = p[rng.integers(0, len(p), 3000)] + rng.normal(0.0, 0.03, (3000, 3))
    tris = triangles(body)
    assert np.array_equal(T.InsideGrid(p, tris)(q), winding_number(q, p, tris) > 0.5)


# -- sculpt, proxy, speed ----------------------------------------------------------------------------------------
def test_sculpt_is_clamped():
    r = T.grow_skin(0.0, None, {}, iterations=1, measured=False)
    d = T.sculpt_move(r.skin, {5: 0.05, 9: -0.05, 11: 0.003})
    assert d[5] == T.SCULPT_LIMIT and d[9] == -T.SCULPT_LIMIT and abs(d[11] - 0.003) < 1e-12


@pytest.mark.parametrize("sex", SEXES)
def test_live_proxy_matches_the_release(sex):
    """The creator's live proxy (one solve, no body build) puts the skin within 3 mm (95th percentile) of the
    released body's skin, and runs under 100 ms."""
    g = Genome(sex)
    T.grow_skin(g.sex, g.stature, g.traits, iterations=1, measured=False)  # warm the caches
    t = time.perf_counter()
    r = T.grow_skin(g.sex, g.stature, g.traits, iterations=1, measured=False)
    dt = time.perf_counter() - t
    b, _ = _body(sex)
    gap = np.linalg.norm(r.skin.points - np.asarray(b.character.body.points), axis=1)
    assert np.percentile(gap, 95) < 0.003, np.percentile(gap, [50, 95, 100])
    assert_fast(dt, 0.1, "the live body proxy")


def test_release_is_quick():
    """The release (whole body: skeleton, muscles, fat, skin, muscle tuck) after the first, under 5 s."""
    _body(0.0)
    t = time.perf_counter()
    Genome(0.0, traits={G.trait_name("waistcircumference"): 1.0}).body()
    assert_fast(time.perf_counter() - t, 5.0, "the body release")


def test_fat_hides_the_belly_relief_by_its_thickness():
    """The release skin's trunk relief is blurred by the member's abdominal fat: the average woman's (11 mm)
    flattens the scan base's abdominal blocks more than the average man's (5 mm) does, and the belly as a whole
    moves under 2 mm (the blur takes relief, not size)."""
    moved = {}
    for sex in SEXES:
        p = T.base_points(sex, 1)
        fat = T.fat_thickness(sex, T.fat_level(sex, G.measures_from(sex)))
        q = T.fat_relief(p, sex, fat)
        z = p[:, 2] / p[:, 2].max()
        belly = (z > 0.55) & (z < 0.62) & (np.abs(p[:, 0]) < 0.08) & (p[:, 1] < np.median(p[:, 1]))
        d = np.linalg.norm(q - p, axis=1)[belly]
        assert np.mean(q[belly] - p[belly], 0)[1] < 0.002
        moved[sex] = float(np.percentile(d, 90))
    assert moved[0.0] > 1.5 * moved[1.0], moved


def test_default_woman_has_the_reference_build_within_the_survey():
    """Owner 2026-12-20: a new woman has the reference sculpt's slim build, kept inside the survey (|z| <= the sliders' range), with
    bones and stature at the survey mean; her body reaches those girths and a healthy weight. A man stays average."""
    from splatchar.grown import skeleton as G
    from splatchar.grown.creator import LIMIT, REFERENCE_SCALE, REFERENCE_WOMAN_Z, Genome, default_genome

    assert default_genome(1.0) == Genome(1.0)
    g = default_genome(0.0)
    names = G.measure_names()
    mean, sd = G.mean_sd(0.0)
    avg = Genome(0.0).skeleton().measures
    gs = g.skeleton()
    for k in names:
        if k not in REFERENCE_WOMAN_Z:
            assert gs.measures[k] == pytest.approx(avg[k], abs=1e-6), k
    assert max(abs(z) * REFERENCE_SCALE for z in REFERENCE_WOMAN_Z.values()) <= LIMIT + 1e-9
    b = g.body()
    for k in ("chestcircumference", "waistcircumference", "buttockcircumference", "thighcircumference"):
        i = names.index(k)
        got = (b.skin.measured[k] - mean[i]) / sd[i]
        assert got == pytest.approx(REFERENCE_WOMAN_Z[k] * REFERENCE_SCALE, abs=0.35), k
    bmi = b.mass["mass_kg"] / float(gs.stature) ** 2
    assert 18.5 <= bmi <= 25.0
