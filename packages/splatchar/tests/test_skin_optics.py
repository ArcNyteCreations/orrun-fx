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

from splatchar.family import Family
from splatchar.family import skin_optics as so
from splatchar.family.tree import FORMAT

DATA = Path(__file__).parent / "data"
RENDER_DATA = Path(__file__).parents[3] / "experimental" / "orrun-render" / "src" / "orrunrender" / "data"


def _slab_monte_carlo(p: so.Skin, nm: float, n: int = 20000, seed: int = 1) -> float:
    """Independent numpy Monte Carlo of the renderer's skin walk (as in orrun-render's tests/test_skin.py):
    light straight in, epidermis absorption in and out, isotropic scattering in an index-matched dermis."""
    i = int(np.argmin(np.abs(so.wavelengths() - nm)))
    base, eu, pheo, oxy, deoxy, musp = (c[i] for c in so._absorbers())
    mua_epi = p.melanin * (p.eumelanin * eu + (1 - p.eumelanin) * pheo) + (1 - p.melanin) * base
    mua = p.blood * (p.oxygenation * oxy + (1 - p.oxygenation) * deoxy) + (1 - p.blood) * base
    sp = p.scatter * musp
    st, a, e = mua + sp, sp / (mua + sp), mua_epi * p.epidermis_mm * 1e-3
    rng = np.random.default_rng(seed)
    z, dz, w, out = np.zeros(n), -np.ones(n), np.full(n, np.exp(-e)), np.zeros(n)
    alive = np.arange(n)
    for _ in range(3000):
        if not len(alive):
            break
        zn = z[alive] + rng.exponential(1 / st, len(alive)) * dz[alive]
        ex = zn > 0
        i_ = alive[ex]
        out[i_] = w[i_] * np.exp(-e / np.maximum(np.abs(dz[i_]), 0.2))
        alive = alive[~ex]
        z[alive] = zn[~ex]
        w[alive] *= a
        dz[alive] = rng.random(len(alive)) * 2 - 1
    return float(out.mean())


@pytest.mark.skipif(not RENDER_DATA.is_dir(), reason="renderer data not in this checkout")
def test_tables_are_the_renderers():
    raw = resources.files("splatchar").joinpath("data/skin_optics.npz").read_bytes()
    with np.load(BytesIO(raw)) as ours, np.load(RENDER_DATA / "cie.npz") as cie, \
            np.load(RENDER_DATA / "haemoglobin.npz") as hb:
        assert np.array_equal(ours["xyz"], cie["xyz"]) and np.array_equal(ours["d65"], cie["d65"])
        assert np.array_equal(ours["eps_hbo2"], hb["eps_hbo2"]) and np.array_equal(ours["eps_hb"], hb["eps_hb"])


@pytest.mark.parametrize("skin", [so.Skin(melanin=0.04, eumelanin=0.6),
                                  so.Skin(melanin=0.25, eumelanin=0.9, blood=0.006)])
def test_closed_form_matches_the_walk(skin):
    spec = so.reflectance(skin)[0]
    for nm in (450.0, 540.0, 620.0):
        ref = _slab_monte_carlo(skin, nm)
        got = spec[int(np.argmin(np.abs(so.wavelengths() - nm)))]
        assert got == pytest.approx(ref, rel=0.05, abs=0.003), (nm, got, ref)


def test_colour_moves_the_right_way():
    base = so.Skin()
    darker = so.lab(base.with_(melanin=0.2))
    assert darker[0] < so.lab(base)[0] - 15
    assert so.lab(base.with_(blood=0.02))[1] > so.lab(base)[1] + 2  # more blood: redder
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
    from splatchar.family import human_species

    f = Family(human_species())
    f.add_founder("a", skin_tone=(50, 12, 30), undertone=0.5)
    assert "a/skin_tone" not in f.values
    assert so.delta_e(f.skin_lab("a"), (50, 12, 30)) < 3
    f.set_control("a", "skin_tone", "override", value=(65, 8, 22))
    assert f.skin_lab("a")[0] == pytest.approx(65, abs=1.0)
