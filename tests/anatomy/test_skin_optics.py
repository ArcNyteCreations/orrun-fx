# SPDX-License-Identifier: GPL-3.0-or-later
"""C1: skin is stored as melanin (and the renderer's other skin values); Lab is derived."""

from __future__ import annotations

import json
import shutil
from importlib import resources
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from orrunfx.character import skin_optics as so

from orrunfx.character.core.family import Family
from orrunfx.character.core.family.tree import FORMAT

DATA = Path(__file__).parents[1] / "data"
RENDER_DATA = Path(__file__).parents[2] / "experimental" / "orrun-render" / "src" / "orrunrender" / "data"


def _slab_monte_carlo(p: so.Skin, nm: float, n: int = 40000, seed: int = 1) -> float:
    """Independent numpy Monte Carlo of the layered skin: light straight in, an epidermis slab that absorbs and
    scatters isotropically (reduced scattering ``EPIDERMIS_MUSP`` over ``EPIDERMIS_SCATTER_M`` of it, spread over its
    thickness) over a half-space dermis, all index-matched;
    photons stop at the layer boundary and go on in the other layer's medium."""
    i = int(np.argmin(np.abs(so.wavelengths() - nm)))
    base, eu, pheo, oxy, deoxy, musp = (c[i] for c in so._absorbers())
    mua_e = p.melanin * (p.eumelanin * eu + (1 - p.eumelanin) * pheo) + (1 - p.melanin) * base
    mua_d = p.blood * (p.oxygenation * oxy + (1 - p.oxygenation) * deoxy) + (1 - p.blood) * base
    d = p.epidermis_mm * 1e-3
    sp_e, sp_d = so.EPIDERMIS_MUSP * min(d, so.EPIDERMIS_SCATTER_M) / d, p.scatter * musp
    rng = np.random.default_rng(seed)
    z, dz, w, out = np.zeros(n), -np.ones(n), np.ones(n), np.zeros(n)
    alive = np.arange(n)
    for _ in range(20000):
        if not len(alive):
            break
        zz, dd = z[alive], dz[alive]
        epi = zz > -d
        st = np.where(epi, mua_e + sp_e, mua_d + sp_d)
        alb = np.where(epi, sp_e / (mua_e + sp_e), sp_d / (mua_d + sp_d))
        zn = zz + rng.exponential(1.0, len(alive)) / st * dd
        cross = np.where(epi, zn < -d, zn > -d)  # reached the other layer: stop there, no collision
        out_top = epi & (zn > 0)
        zn = np.where(cross & ~out_top, -d + np.where(epi, -1e-12, 1e-12), zn)
        out[alive[out_top]] = w[alive[out_top]]
        coll = ~cross & ~out_top
        w[alive[coll]] *= alb[coll]
        dz[alive[coll]] = rng.random(int(coll.sum())) * 2 - 1
        z[alive] = zn
        alive = alive[~out_top]
        low = w[alive] < 1e-3  # Russian roulette
        kill = low & (rng.random(len(alive)) > 0.1)
        w[alive[low & ~kill]] *= 10
        alive = alive[~kill]
    return float(out.mean())


@pytest.mark.skipif(not RENDER_DATA.is_dir(), reason="renderer data not in this checkout")
def test_tables_are_the_renderers():
    raw = resources.files("orrunfx.character").joinpath("data/skin_optics.npz").read_bytes()
    with (
        np.load(BytesIO(raw)) as ours,
        np.load(RENDER_DATA / "cie.npz") as cie,
        np.load(RENDER_DATA / "haemoglobin.npz") as hb,
    ):
        assert np.array_equal(ours["xyz"], cie["xyz"]) and np.array_equal(ours["d65"], cie["d65"])
        assert np.array_equal(ours["eps_hbo2"], hb["eps_hbo2"]) and np.array_equal(ours["eps_hb"], hb["eps_hb"])


@pytest.mark.parametrize(
    "skin",
    [
        so.Skin(),
        so.Skin(melanin=0.25, eumelanin=0.9, blood=0.006),
        so.Skin(melanin=0.012, eumelanin=0.8, blood=0.01, epidermis_mm=0.45, scatter=1.15),
    ],  # fair, dark, palm
)
def test_tables_match_the_layered_walk(skin):
    spec = so.reflectance(skin)[0]
    for nm in (420.0, 450.0, 540.0, 620.0):
        ref = _slab_monte_carlo(skin, nm)
        got = spec[int(np.argmin(np.abs(so.wavelengths() - nm)))]
        assert got == pytest.approx(ref, rel=0.03, abs=0.003), (nm, got, ref)


def test_epidermis_tables_are_the_renderers():
    raw = resources.files("orrunfx.character").joinpath("data/skin_epidermis.npz").read_bytes()
    if not (RENDER_DATA / "skin_epidermis.npz").is_file():
        pytest.skip("renderer data not in this checkout")
    with np.load(BytesIO(raw)) as ours, np.load(RENDER_DATA / "skin_epidermis.npz") as theirs:
        assert sorted(ours.files) == sorted(theirs.files)
        for k in ours.files:
            assert np.array_equal(ours[k], theirs[k]), k


def test_fair_skin_is_the_nist_fair_band():
    # the NIST forearms with L* 68-71 (34 people): median Lab 69.3, 8.6, 14.5 with the 3.5% surface reflection the
    # fit added; the old absorbing-only epidermis gave b* near 21 for fair skin (too yellow)
    lab = so.xyz_to_lab(so.xyz(so.reflectance(so.Skin()) + 0.035))[0]
    assert so.delta_e(lab, (69.3, 8.6, 14.5)) < 1.0


def test_colour_moves_the_right_way():
    base = so.Skin()
    darker = so.lab(base.with_(melanin=0.2))
    assert darker[0] < so.lab(base)[0] - 15
    assert so.lab(base.with_(blood=3 * base.blood))[1] > so.lab(base)[1] + 2  # more blood: redder
    blue = so.lab(base.with_(oxygenation=0.3, blood=0.02))
    red = so.lab(base.with_(oxygenation=0.98, blood=0.02))
    assert blue[2] < red[2]  # deoxygenated blood: bluer
    assert so.lab(base.with_(eumelanin=0.0, melanin=0.1))[2] > so.lab(base.with_(eumelanin=1.0, melanin=0.1))[2]


def test_delta_e_reference_pair():
    # Sharma, Wu and Dalal (2005) CIEDE2000 test data, pair 1
    assert so.delta_e([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485]) == pytest.approx(2.0425, abs=1e-4)


@pytest.mark.parametrize("mel,eu", [(0.02, 0.5), (0.09, 0.8), (0.3, 0.95)])
def test_eyedropper_round_trip(mel, eu):
    want = so.Skin(melanin=mel, eumelanin=eu)
    got, de = so.melanin_from_lab(so.lab(want))
    assert de < 0.05
    assert got.melanin == pytest.approx(mel, rel=0.03)


def test_v1_family_migrates(tmp_path):
    src = tmp_path / "fam"
    shutil.copytree(DATA / "family_v1", src)
    assert json.loads((src / "family.json").read_text())["format"] == "splatchar-family/1"
    f = Family.load(src)
    assert "skin_tone" not in f.signature and f.signature["melanin"] == f.signature["eumelanin"] == "dad"
    assert not any(k.endswith("/skin_tone") for k in f.values)
    assert f.members["kid"].controls["melanin"] == {"mode": "pin", "parent": "mum"}
    # each stored colour became the melanin pair that looks closest to it
    lab = {"mum": (72, 12, 17), "dad": (42, 15, 26), "kid2": (55, 13, 21)}
    mel = {m: float(f.values[f"{m}/melanin"][0]) for m in lab}
    assert mel["mum"] < mel["kid2"] < mel["dad"]
    for m, want in lab.items():
        assert so.delta_e(f.skin_lab(m), want) < 10  # the old Lab picks were art-directed, not all skin
        assert f.skin_lab(m)[0] == pytest.approx(want[0], abs=2.5)  # lightness is kept
    f.save(src)
    assert json.loads((src / "family.json").read_text())["format"] == FORMAT
    g = Family.load(src)
    assert {k: v.tolist() for k, v in g.values.items()} == {k: v.tolist() for k, v in f.values.items()}
    for m in f.members:
        assert np.allclose(g.skin_lab(m), f.skin_lab(m))


def test_eyedropper_on_a_family(tmp_path):
    from orrunfx.character.core.family import human_species

    f = Family(human_species())
    f.add_founder("a", skin_tone=(50, 12, 30), undertone=0.5)
    assert "a/skin_tone" not in f.values
    assert so.delta_e(f.skin_lab("a"), (50, 12, 30)) < 3
    f.set_control("a", "skin_tone", "override", value=(65, 8, 22))
    assert f.skin_lab("a")[0] == pytest.approx(65, abs=1.0)


def test_palms_are_not_whiter_than_the_forearm():
    # palm skin (skin_maps: a third of the melanin, a 0.45 mm epidermis, more blood): measured palms are darker and
    # redder than the inner forearm; a horny layer scattering through its whole thickness made them near white
    arm = so.lab(so.Skin())
    palm = so.lab(so.Skin(melanin=0.053 * 0.33 * 0.06 / 0.45, blood=0.035 * 2.56, epidermis_mm=0.45, scatter=1.15))
    assert palm[0] < arm[0] + 3 and palm[2] < arm[2]
