# SPDX-License-Identifier: GPL-3.0-or-later
"""Compact splats (core/splatstore.py): the pack kernels against their twins, the round-trip error gate,
memory per splat, hair kept apart, the splatchar converter, LOD and a small render against the originals."""

import time

import numpy as np
import pytest
from orrunfx_testing import check_speed

from orrunfx.core import native
from orrunfx.core.lod import HAIR_KIND, SplatLOD, quantize
from orrunfx.core.splatstore import SplatStore, from_splatset, roundtrip_error

needs_native = pytest.mark.skipif(not native.available(), reason="orrunfx_core (compiled core) not installed")
USES = [False, True] if native.available() else [False]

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


# -- twins ------------------------------------------------------------------------------------------------
@needs_native
def test_pack_kernels_match_twins_bit_for_bit():
    p, s, r, c, o = _splats(100_000, seed=3)
    rng = np.random.default_rng(4)
    m, f = rng.integers(0, 65536, len(o)), rng.integers(0, 256, len(o))
    o = o * 1.4 - 0.2  # clamped on both paths
    a, b = (native.pack_splats(s, r, c, o, m, f, use_native=u) for u in (True, False))
    assert np.array_equal(a.view(np.uint8), b.view(np.uint8))
    ua, ub = (native.unpack_splats(a, use_native=u) for u in (True, False))
    for k in ua:
        assert np.array_equal(ua[k], ub[k]), k
    lo, hi = native.chunk_bounds(p, 4096)
    qa, qb = (native.quantize_chunks(p, lo, hi, 4096, use_native=u) for u in (True, False))
    assert np.array_equal(qa, qb)
    da, db = (native.dequantize_chunks(qa, lo, hi, 4096, use_native=u) for u in (True, False))
    assert np.array_equal(da, db)


@needs_native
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
    a, b = (native.pack_splats(one, rot, alb, np.ones(n, np.float32), use_native=u) for u in (True, False))
    assert np.array_equal(a.view(np.uint8), b.view(np.uint8))
    with np.errstate(over="ignore"):
        assert np.array_equal(a["albedo"][:, 0].view(np.uint16), vals.astype(np.float16).view(np.uint16))


@pytest.mark.parametrize("use", USES)
def test_bad_input_raises_on_both_paths(use):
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
            native.pack_splats(s2, r2, c, o, use_native=use)
    for m in (np.full(10, 70000), np.full(10, 7.9)):
        with pytest.raises(ValueError, match="material"):
            native.pack_splats(s, r, c, o, material=m, use_native=use)
    with pytest.raises(ValueError, match="uint16"):
        native.dequantize_chunks(np.zeros((3, 3), np.int32), np.zeros((1, 3)), np.ones((1, 3)), 8, use_native=use)
    with pytest.raises(ValueError, match="finite"):
        native.quantize_chunks(np.full((3, 3), np.nan, np.float32), np.zeros((1, 3)), np.ones((1, 3)), 8,
                               use_native=use)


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


def test_memory_per_splat_against_splatset():
    n = 300_000
    p, s, r, c, o = _splats(n, seed=2)
    f32 = SplatStore.pack(p, s, r, c, o)
    q16 = SplatStore.pack(p, s, r, c, o, positions="q16")
    assert f32.bytes_per_splat == 32.0
    assert q16.bytes_per_splat <= 26.0 + 24 * 8 / n
    from splatchar.splats import SplatSet

    ss = SplatSet(np.zeros((n, 3), np.int64), np.zeros((n, 3)), np.zeros(n), np.zeros((n, 4)), np.zeros((n, 3)),
                  np.zeros(n), np.zeros((n, 3)), np.zeros(n), np.zeros(n), np.zeros((n, 3)))
    full = sum(v.nbytes for v in vars(ss).values() if isinstance(v, np.ndarray)) / n
    assert full == 184.0  # the number the plan was made from
    assert full / f32.bytes_per_splat >= 5.75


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


# -- converter --------------------------------------------------------------------------------------------
def _body():
    """A bumpy 12 x 12 sheet as a stand-in body, and splats bound to it with splatchar's own bind()."""
    from splatchar.splats import bind

    g = np.linspace(0, 1, 12)
    x, y = np.meshgrid(g, g)
    pts = np.stack([x.ravel(), y.ravel(), 0.05 * np.sin(5 * x.ravel()) * np.cos(3 * y.ravel())], 1)
    quads = [(i * 12 + j, i * 12 + j + 1, (i + 1) * 12 + j) for i in range(11) for j in range(11)]
    tris = np.array(quads)
    rng = np.random.default_rng(8)
    n = 2000
    t = rng.integers(0, len(tris), n)
    bary = rng.dirichlet([1, 1, 1], n)
    pos = np.einsum("nk,nki->ni", bary, pts[tris[t]]) + rng.normal(0, 1e-3, (n, 1)) * [0, 0, 1]
    q = rng.normal(size=(n, 4))
    sc = np.exp(rng.uniform(np.log(2e-4), np.log(5e-3), (n, 3)))
    sc[:, 2] = 0
    ss = bind(pts, tris[t], pos, q, sc, rng.uniform(0.2, 1, n), rng.uniform(0, 1, (n, 3)))
    return pts, ss


@pytest.mark.parametrize("posed", [False, True])
def test_from_splatset_leaves_binding_alone_and_matches_pose(posed):
    from splatchar.splats import pose

    pts, ss = _body()
    before = {k: v.copy() for k, v in vars(ss).items() if isinstance(v, np.ndarray)}
    moved = pts * [1.1, 0.95, 1.0] + [0.2, 0, 0.1] if posed else None
    store = from_splatset(ss, pts, moved, material=np.full(len(ss), 7), shell=np.ones(len(ss), int))
    for k, v in before.items():
        assert np.array_equal(getattr(ss, k), v), k  # the binding is untouched
    pos, rot, sc, _, _ = pose(pts, pts if moved is None else moved, ss)
    err = roundtrip_error(store, pos.astype(np.float32), sc, rot, ss.albedo, ss.opacity)
    for k, limit in GATE.items():
        assert err[k] <= limit, (k, err[k])
    u = store.unpack()
    assert (u["material"] == 7).all() and (u["shell"] == 1).all() and (u["scale"][:, 2] == 0).all()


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


# -- speed ------------------------------------------------------------------------------------------------
def _best(fn, k=5):
    ts = []
    for _ in range(k):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return min(ts)


@needs_native
@pytest.mark.serial
def test_pack_kernels_beat_numpy():
    """docs/NATIVE_CORE.md: a kernel earns its place at 1.5x its twin on 1M elements."""
    p, s, r, c, o = _splats(1_000_000, seed=12)
    rec = native.pack_splats(s, r, c, o)
    lo, hi = native.chunk_bounds(p, 65536)
    q = native.quantize_chunks(p, lo, hi, 65536)
    cases = {
        "pack": lambda u: native.pack_splats(s, r, c, o, use_native=u),
        "unpack": lambda u: native.unpack_splats(rec, use_native=u),
        "quantize": lambda u: native.quantize_chunks(p, lo, hi, 65536, use_native=u),
        "dequantize": lambda u: native.dequantize_chunks(q, lo, hi, 65536, use_native=u),
    }
    for name, fn in cases.items():
        fast, slow = _best(lambda f=fn: f(True)), _best(lambda f=fn: f(False))
        check_speed(slow / fast >= 1.5, f"{name}: compiled {fast * 1e3:.1f} ms vs numpy {slow * 1e3:.1f} ms "
                                        f"({slow / fast:.2f}x, gate 1.5x)")


# -- plain arrays and the store file (frame cache, Orrun Render) ------------------------------------------
@pytest.mark.parametrize("mode", ["f32", "q16"])
def test_save_load_and_arrays_keep_every_byte(tmp_path, mode):
    from orrunfx.core.splatstore import FORMAT, from_arrays, load, save, to_arrays

    n = 3000
    p, s, r, c, o = _splats(n, seed=9)
    kind = np.where(np.arange(n) % 7 == 0, HAIR_KIND, 0)
    hair = np.where((kind == HAIR_KIND)[:, None], np.float32(0.4), np.float32(np.nan)) * np.ones((n, 5), np.float32)
    store = SplatStore.pack(p, s, r, c, o, kind=kind, hair=hair, positions=mode, chunk=256)
    save(store, tmp_path / "s.npz")
    with np.load(tmp_path / "s.npz") as z:
        assert str(z["format"]) == FORMAT
    for back in (load(tmp_path / "s.npz"), from_arrays(to_arrays(store))):
        for a, b in zip(store.blocks(), back.blocks(), strict=True):
            assert a.records.tobytes() == b.records.tobytes() and b.chunk == 256
            assert np.array_equal(a.points(), b.points())
            assert (a.hair is None) == (b.hair is None)
        assert back.nbytes == store.nbytes  # nothing but the order map is dropped
    with pytest.raises(ValueError):
        from_arrays({"surface.records": np.zeros((2, 20), np.uint8)})  # no positions
