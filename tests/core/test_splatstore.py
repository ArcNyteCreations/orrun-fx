# SPDX-License-Identifier: GPL-3.0-or-later
"""Compact splats (core/splatstore.py): the pack kernels, the round-trip error gate,
memory per splat, hair kept apart, the character core converter, LOD and a small render against the originals."""


import numpy as np
import pytest

from orrunfx.core import native
from orrunfx.core.lod import HAIR_KIND, SplatLOD, quantize
from orrunfx.core.splatstore import SplatStore, roundtrip_error


# the gate (docs/NATIVE_CORE.md "Compact splats")
GATE = {"rotation_deg": 0.3, "scale_rel": 0.004, "color_rel": 2.0 ** -11, "opacity": 0.5 / 255 + 1e-7}


def _splats(n, seed=0, spread=2.0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(-spread, spread, (n, 3)).astype(np.float32)
    s = np.exp(rng.uniform(np.log(1e-6), np.log(0.05), (n, 3))).astype(np.float32)
    s[::3, 2] = 0.0  # surfels
    s[1:6:2, 0] = [1.2e-7, 2900.0, 1e-3]  # the ends of the documented range
    r = rng.normal(size=(n, 4)).astype(np.float32)
    c = rng.uniform(0.0, 1.0, (n, 3)).astype(np.float32)
    c[::11] = rng.uniform(-0.02, 3.0, (len(c[::11]), 3))  # ACEScg can leave 0..1
    o = rng.uniform(0.0, 1.0, n).astype(np.float32)
    return p, s, r, c, o


# -- kernels ----------------------------------------------------------------------------------------------
def test_float16_rounding_matches_numpy_at_the_edges():
    """Every float16 rounding case: halfway values (ties to even), subnormals, overflow, signed zero."""
    h = np.arange(65536, dtype=np.uint16).view(np.float16)
    h = h[np.isfinite(h)].astype(np.float64)
    with np.errstate(over="ignore"):
        nxt = np.nextafter(h.astype(np.float16), np.float16(np.inf)).astype(np.float64)
    mids = (h + nxt) / 2  # exact halfway points
    vals = np.concatenate([h, mids, np.nextafter(mids, np.inf), np.nextafter(mids, -np.inf),
                           [6.0e-8, 2.0 ** -25, 2.0 ** -26, 65519.0, 65520.0, 1e6, -0.0]])
    vals = vals[np.isfinite(vals) & (np.abs(vals) < 3e38)].astype(np.float32)  # albedo is float32 in
    n = len(vals)
    one = np.ones((n, 3), np.float32)
    rot = np.tile(np.float32([1, 0, 0, 0]), (n, 1))
    alb = np.repeat(vals[:, None], 3, axis=1)
    a = native.pack_splats(one, rot, alb, np.ones(n, np.float32))
    with np.errstate(over="ignore"):
        assert np.array_equal(a["albedo"][:, 0].view(np.uint16), vals.astype(np.float16).view(np.uint16))


def test_bad_input_raises():
    _, s, r, c, o = _splats(10)
    for bad in ("neg", "nan", "zero_rot"):
        s2, r2 = s.copy(), r.copy()
        if bad == "neg":
            s2[4, 1] = -1
        elif bad == "nan":
            s2[2, 0] = np.nan
        else:
            r2[7] = 0
        with pytest.raises(ValueError, match="splat"):
            native.pack_splats(s2, r2, c, o)
    for m in (np.full(10, 70000), np.full(10, 7.9)):
        with pytest.raises(ValueError, match="material"):
            native.pack_splats(s, r, c, o, material=m)
    with pytest.raises(ValueError, match="uint16"):
        native.dequantize_chunks(np.zeros((3, 3), np.int32), np.zeros((1, 3)), np.ones((1, 3)), 8)
    with pytest.raises(ValueError, match="finite"):
        native.quantize_chunks(np.full((3, 3), np.nan, np.float32), np.zeros((1, 3)), np.ones((1, 3)), 8)


# -- round trip -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["f32", "q16"])
def test_roundtrip_error_gate(mode):
    p, s, r, c, o = _splats(200_000, seed=1)
    store = SplatStore.pack(p, s, r, c, o, positions=mode, chunk=8192)
    err = roundtrip_error(store, p, s, r, c, o)
    for k, limit in GATE.items():
        assert err[k] <= limit, (k, err[k], limit)
    if mode == "f32":
        assert err["position"] == 0.0
    else:  # half a step of the chunk box, plus float32 rounding
        b = store.surface
        step = ((b.hi - b.lo).astype(np.float64) / 65535).max()
        assert err["position"] <= 0.5 * step + 4 * np.spacing(np.float32(2.0)), (err["position"], step)
    u = store.unpack()
    assert np.array_equal(u["scale"][::3, 2], np.zeros(len(u["scale"][::3]), np.float32))  # surfels stay flat


def test_memory_per_splat():
    n = 300_000
    p, s, r, c, o = _splats(n, seed=2)
    f32 = SplatStore.pack(p, s, r, c, o)
    q16 = SplatStore.pack(p, s, r, c, o, positions="q16")
    assert f32.bytes_per_splat == 32.0
    assert q16.bytes_per_splat <= 26.0 + 24 * 8 / n


def test_material_shell_kind_and_hair_kept_apart():
    n = 5000
    p, s, r, c, o = _splats(n, seed=5)
    rng = np.random.default_rng(6)
    kind = rng.integers(0, 5, n)
    shell = rng.integers(0, 2, n)
    mat = rng.integers(0, 40000, n)
    hair = rng.uniform(0, 1, (n, 5)).astype(np.float32)
    hair[kind != HAIR_KIND] = np.nan
    store = SplatStore.pack(p, s, r, c, o, mat, shell, kind, hair=hair, positions="q16", chunk=512)
    assert len(store.hair) == (kind == HAIR_KIND).sum() and len(store.surface) == n - len(store.hair)
    assert store.surface.hair is None and store.hair.hair.dtype == np.float16
    u = store.unpack()
    assert np.array_equal(u["kind"], kind) and np.array_equal(u["shell"], shell)
    assert np.array_equal(u["material"], mat)
    h = kind == HAIR_KIND
    assert np.allclose(u["hair"][h], hair[h], rtol=2 ** -11, atol=1e-4)
    assert np.isnan(u["hair"][~h]).all()
    assert store.hair.nbytes / len(store.hair) <= 26 + 10 + 1  # q16 + records + float16 hair params


def test_empty_store_and_blocks_without_order():
    z = np.zeros((0, 3), np.float32)
    empty = SplatStore.pack(z, z, np.zeros((0, 4)), z, np.zeros(0))
    assert len(empty) == 0 and empty.unpack()["center"].shape == (0, 3)
    p, s, r, c, o = _splats(300, seed=13)
    store = SplatStore.pack(p, s, r, c, o, kind=np.r_[np.zeros(200, int), np.full(100, HAIR_KIND)])
    stored = np.concatenate([store.surface.order, store.hair.order])
    whole = store.unpack()
    for blk in store.blocks():
        blk.order = None  # e.g. read back from disk: rows come back block by block in stored order
    u = store.unpack()
    for k in ("center", "rot", "kind"):
        assert np.array_equal(u[k], whole[k][stored]), k
    with pytest.raises(ValueError, match="hair parameters"):
        SplatStore.pack(p, s, r, c, o, hair=np.zeros((300, 5)))


def test_store_chunks_match_lod_quantize():
    """The store's chunks are SplatLOD's level-0 chunks, and its 16-bit positions are lod.quantize's."""
    p, s, r, c, o = _splats(50_000, seed=7)
    store = SplatStore.pack(p, s, r, c, o, positions="q16", chunk=4096)
    lod = SplatLOD(p, s, r, c, o, chunk=4096).surface.lod
    sel = lod.select(eye=(0, 0, 100), fov_y=0.5, height_px=10_000_000, max_error_px=1e-9)
    assert (sel.level == 0).all()
    packed = quantize(sel)
    assert np.array_equal(packed["q"], store.surface.q)
    assert np.array_equal(packed["lo"], store.surface.lo) and np.array_equal(packed["hi"], store.surface.hi)


# -- LOD and render tolerance -----------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["f32", "q16"])
def test_lod_from_store_matches_lod_from_originals(mode):
    p, s, r, c, o = _splats(40_000, seed=9, spread=0.5)
    rng = np.random.default_rng(10)
    mat, shell = rng.integers(0, 4, len(o)), rng.integers(0, 2, len(o))
    ref = SplatLOD(p, s, r, c, o, mat, shell, chunk=2048).surface
    got = SplatStore.pack(p, s, r, c, o, mat, shell, positions=mode, chunk=2048).lod(chunk=2048).surface
    if mode == "f32":  # same points: the very same tree
        assert len(ref.lod.levels) == len(got.lod.levels)
        assert all(np.array_equal(a.count, b.count) for a, b in zip(ref.lod.levels, got.lod.levels, strict=True))
    eye = {"eye": (0, 0, 3), "fov_y": 0.8, "height_px": 1080}
    for err_px in (4.0, 64.0):  # a mid and a coarse level
        a, b = ref.gather(ref.lod.select(max_error_px=err_px, **eye)), got.gather(got.lod.select(max_error_px=err_px, **eye))
        if mode == "f32":
            assert len(a["center"]) == len(b["center"])
            assert np.abs(a["center"] - b["center"]).max() < 1e-5
            assert np.abs(a["color"] - b["color"]).max() < 1e-3
            assert np.abs(a["opacity"] - b["opacity"]).max() < 4e-3
            assert np.abs(b["scale"] / np.maximum(a["scale"], 1e-9) - 1)[a["scale"] > 1e-4].max() < 0.01
            assert (a["material"] == b["material"]).mean() > 0.99
        # either way, what is drawn covers the same: total weight and mean colour
        wa, wb = (x["opacity"] * x["scale"][:, :2].prod(1) for x in (a, b))
        assert abs(wb.sum() / wa.sum() - 1) < 0.02
        ca, cb = ((x["color"] * w[:, None]).sum(0) / w.sum() for x, w in ((a, wa), (b, wb)))
        assert np.abs(ca - cb).max() < 2e-3


def _render(u, px=96, half=0.6):
    """A plain orthographic splat image (top view, additive, opacity x Gaussian x colour): a stand-in for the
    renderer to show packing changes nothing a viewer would see."""
    g = (np.arange(px) + 0.5) / px * 2 * half - half
    X, Y = np.meshgrid(g, g)
    img = np.zeros((px, px, 3))
    q = u["rot"].astype(np.float64)
    w, x, y, z = q.T
    R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                  np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1)], 1)
    S = u["scale"].astype(np.float64)
    cov = np.einsum("nij,nj,nkj->nik", R, S * S, R) + np.eye(2) * (0.5 * 2 * half / px) ** 2
    inv = np.linalg.inv(cov)
    for i in range(len(S)):
        dx, dy = X - u["center"][i, 0], Y - u["center"][i, 1]
        e = inv[i, 0, 0] * dx * dx + 2 * inv[i, 0, 1] * dx * dy + inv[i, 1, 1] * dy * dy
        img += u["opacity"][i] * np.exp(-0.5 * e)[..., None] * u["color"][i]
    return img


@pytest.mark.parametrize("mode", ["f32", "q16"])
def test_render_within_tolerance(mode):
    rng = np.random.default_rng(11)
    n = 1500
    p = rng.uniform(-0.5, 0.5, (n, 3)).astype(np.float32)
    s = np.exp(rng.uniform(np.log(0.005), np.log(0.04), (n, 3))).astype(np.float32)
    s[::2, 2] = 0
    r = rng.normal(size=(n, 4)).astype(np.float32)
    c = rng.uniform(0, 1, (n, 3)).astype(np.float32)
    o = rng.uniform(0.1, 1, n).astype(np.float32)
    ref = _render({"center": p.astype(np.float64), "rot": r / np.linalg.norm(r, axis=1, keepdims=True),
                   "scale": s, "opacity": o, "color": c})
    got = _render(SplatStore.pack(p, s, r, c, o, positions=mode, chunk=256).unpack())
    assert np.abs(got - ref).max() / ref.max() < 0.005
