"""The compact splat store file (orrunfx.splats/1): decoded here exactly as Orrun FX decodes it.

data/splats_v1.npz holds 16-bit positions, a surface and a hair block, shells and materials; next to it is
what ``orrunfx.core.splatstore`` unpacks it to (data/make_splats_v1.py wrote both)."""

from pathlib import Path

import numpy as np
import pytest

from orrunrender.splatfile import decode_block, decode_rotations, load_splats

DATA = Path(__file__).parent / "data"


def test_decode_matches_orrunfx():
    exp = np.load(DATA / "splats_v1_expected.npz")
    with np.load(DATA / "splats_v1.npz") as z:
        chunk = int(z["chunk"][0])
        for name in ("surface", "hair"):
            b = decode_block(z, name, chunk)
            np.testing.assert_allclose(b["positions"], exp[f"{name}.center"], rtol=0, atol=1e-6)
            np.testing.assert_allclose(b["scales"], exp[f"{name}.scale"], rtol=1e-6)
            np.testing.assert_allclose(b["rotations"], exp[f"{name}.rot"], atol=1e-6)
            np.testing.assert_allclose(b["albedos"], exp[f"{name}.color"], rtol=0, atol=0)
            np.testing.assert_allclose(b["opacities"], exp[f"{name}.opacity"], atol=1e-7)
            for k in ("material", "shell", "kind"):
                assert np.array_equal(b[k], exp[f"{name}.{k}"])
    assert np.isnan(b["hair"]).sum() == 0 and (b["kind"] == 3).all()


def test_load_splats_gives_gaussians():
    g = load_splats(DATA / "splats_v1.npz", "hero")
    exp = np.load(DATA / "splats_v1_expected.npz")
    n_hair = len(exp["hair.kind"])
    assert len(g) == len(exp["surface.kind"]) + n_hair and g.object_names == ["hero"]
    assert g.is_hair.sum() == n_hair and g.is_surfel.sum() == len(g) - n_hair
    assert (g.material == -1).all()
    assert np.array_equal(g.shell, np.concatenate([exp["surface.shell"], exp["hair.shell"]]))
    lo, hi = g.bounds()
    assert np.isfinite(lo).all() and (hi > lo).all()


def test_rotation_decode_round_trip():
    q = np.random.default_rng(1).normal(size=(500, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q *= np.where(q[np.arange(500), np.abs(q).argmax(1)] < 0, -1, 1)[:, None]
    big = np.abs(q).argmax(1)
    others = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])[big]
    c = np.take_along_axis(q, others, 1)
    v = np.clip(np.rint((c * np.sqrt(2) + 1) * 511.5), 0, 1023).astype(np.uint32)
    bits = (big.astype(np.uint32) << 30) | (v[:, 0] << 20) | (v[:, 1] << 10) | v[:, 2]
    d = decode_rotations(bits)
    ang = np.degrees(2 * np.arccos(np.clip(np.abs((d * q).sum(1)), 0, 1)))
    assert ang.max() < 0.3


def test_wrong_format_is_refused(tmp_path):
    np.savez(tmp_path / "x.npz", format=np.array("something/1"))
    with pytest.raises(ValueError):
        load_splats(tmp_path / "x.npz")
