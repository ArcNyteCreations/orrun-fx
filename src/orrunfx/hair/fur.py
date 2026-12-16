# SPDX-License-Identifier: GPL-3.0-or-later
"""Fur at film density (phase H8, docs/HAIR.md): render fibres made each frame from the guides, never stored.

Only guides (thousands) are groomed, stored and simulated. A creature's coat has millions of fibres; they are
made fresh every frame from three things:

* a **binding**, made once on the rest skin: each render fibre's follicle (skin triangle + barycentric
  position, like guides and skin splats), up to ``K`` nearby guides with smooth weights, and a few numbers
  hashed from its id (length jitter, frizz phase, level-of-detail rank). About 76 bytes per fibre;
* the **posed skin** (its points; the triangles never change);
* the **guides now** (the Fibre Solver's or the groom's points).

Each render fibre blends its guides' shapes, each turned by the smallest rotation that takes the guide's skin
normal to the fibre's own (so the blend holds on curved skin and under any pose: it moves exactly with a rigid
motion), gathers toward its nearest guide (clumps), adds frizz, and keeps off the skin's tangent plane.
Neighbour guides that point the other way (across a parting) are not blended.

Level of detail by screen size (stochastic pruning): with a camera, each fibre keeps with probability
``f = min(1, (projected root spacing / target pixels)^2)`` decided by its fixed hashed rank, so a fibre kept far
away is also kept closer, and kept fibres widen by ``1/f`` so the coat covers the same area. A fibre budget
scales ``f`` down evenly. Off-screen follicles are dropped.

Two engines with the same maths: numpy (in chunks, for CPUs) and Slang kernels on the sims' Vulkan device
(shaders/fur.slang). ``ORRUNFX_HAIR_GPU`` picks as for growth (grow_gpu).
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field

import numpy as np

from ..core.limits import index32
from .field import _unit, vertex_normals
from .grow import SKIN_GAP, hash01, scatter_roots
from .kinds import KINDS
from .strands import Strands

K = 4  # guides blended per render fibre
PARTING_COS = 0.5  # a neighbour guide pointing more than 60 degrees away from the nearest one is not blended
MAX_WIDEN = 64.0  # a level-of-detail fibre never gets wider than this many times its real radius
CHUNK = 65_536  # render fibres per numpy chunk
GPU_BATCH = 1 << 21  # threads per GPU dispatch (at most 65535 groups of 64)


@dataclass
class FurParams:
    clump: float = 0.3  # 0..1 how far render fibres gather toward their nearest guide at the tip
    clump_profile: float = 1.5  # gathering rises from root to tip as u**profile
    frizz: float = 0.0  # m, wiggle at the tip
    frizz_waves: float = 1.5  # turns of the frizz wiggle along a fibre
    gap: float = SKIN_GAP  # m kept off the skin's tangent plane (plus the fibre's radius)


@dataclass
class Camera:
    """What level of detail needs: where the eye is and how big a metre looks. ``view_proj`` (4x4, column
    vectors: clip = M @ [x, 1]) drops follicles off screen; ``margin`` widens the screen in NDC for fibres
    that lean into view."""

    eye: tuple = (0.0, 0.0, 0.0)
    focal_px: float = 1500.0  # focal length in pixels (image height / (2 tan(fov/2)))
    target_px: float = 0.7  # keep about one fibre per this many pixels of skin
    budget: int = 0  # most render fibres to make; 0 = no limit
    view_proj: np.ndarray | None = None
    margin: float = 0.15


@dataclass
class FurBinding:
    tri: np.ndarray  # (R, 3) int32 skin points of the follicle's triangle
    uvw: np.ndarray  # (R, 3) float32 barycentric
    guides: np.ndarray  # (R, K) int32 guide numbers, nearest first (unused slots repeat the nearest, weight 0)
    weights: np.ndarray  # (R, K) float32, sum 1
    length: np.ndarray  # (R,) float32 length scale
    rank: np.ndarray  # (R,) float32 in [0, 1): level-of-detail order (low ranks are kept longest)
    frizz: np.ndarray  # (R,) float32 phase of the frizz wiggle
    ids: np.ndarray  # (R,) int64 stable render-fibre ids
    guide_tri: np.ndarray  # (G, 3) int32 the guides' follicles
    guide_uvw: np.ndarray  # (G, 3) float32
    kind: str = "fur"
    spacing: float = 0.0  # m, mean distance between neighbouring follicles (level of detail)
    guide_extra: dict = field(default_factory=dict)  # per-guide prim values passed to the fibres (melanin, ...)

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in (self.tri, self.uvw, self.guides, self.weights, self.length, self.rank,
                                           self.frizz, self.ids)))


@dataclass
class FurFrame:
    points: np.ndarray  # (F, n, 3) float32
    width: np.ndarray  # (F, n) float32 radius, widened by level of detail
    fibre: np.ndarray  # (F,) int64 which binding row each made fibre is
    nearest: np.ndarray  # (F,) int32 nearest guide (colour, pigment)
    kind: str
    ids: np.ndarray  # (F,) int64

    def __len__(self) -> int:
        return len(self.fibre)

    def to_strands(self, binding: FurBinding | None = None, guides: Strands | None = None) -> Strands:
        """The made fibres as Strands (for the splat writer, USD or the viewport). Per-fibre values of the
        guides (melanin, redness, ...) and per-point colour come from each fibre's nearest guide."""
        F = len(self)
        n = self.points.shape[1] if F else 2
        st = Strands(
            points=self.points.reshape(-1, 3), counts=np.full(F, n, np.int32), width=self.width.reshape(-1),
            normal=np.zeros((F * n, 3), np.float32), kind=np.full(F, self.kind, dtype=object),
            root_tri=binding.tri[self.fibre].astype(np.int64) if binding is not None else np.full((F, 3), -1, np.int64),
            root_uvw=binding.uvw[self.fibre] if binding is not None else np.zeros((F, 3), np.float32),
            ids=self.ids.copy())
        if guides is not None:
            for k, v in guides.prim_extra.items():
                if v.dtype != object and len(v) == len(guides):
                    st.prim_extra[k] = v[self.nearest]
            gn = guides.uniform()
            cd = guides.point_extra.get("Cd")
            if cd is not None and gn == n and np.shape(cd)[1:] == (3,):
                st.point_extra["Cd"] = np.asarray(cd).reshape(len(guides), n, 3)[self.nearest].reshape(-1, 3)
        return st


# -- binding (once, on the rest skin) ---------------------------------------------------------------------------
def _bary(points: np.ndarray, tri: np.ndarray, uvw: np.ndarray) -> np.ndarray:
    return np.einsum("nk,nkd->nd", uvw.astype(np.float64), np.asarray(points, np.float64)[tri])


def bind_fur(skin_points, skin_tris, guides: Strands, count: int = 0, seed: int = 0, density=None, length=None,
             length_jitter: float = 0.1, kind: str | None = None, roots=None) -> FurBinding:
    """Spread ``count`` render follicles over the rest skin (or take ``roots``, a grow.Roots) and tie each to
    its nearest guides. ``guides`` are the rest guides, bound to the same skin (root_tri/root_uvw)."""
    from scipy.spatial import cKDTree

    P = np.asarray(skin_points, np.float64)
    tris = np.asarray(skin_tris, np.int64)
    if roots is None:
        roots = scatter_roots(P, tris, int(count), seed=seed, density=density, length=length)
    R, G = len(roots), len(guides)
    if G == 0:
        raise ValueError("fur needs at least one guide")
    if np.any(guides.root_tri < 0):
        raise ValueError("every guide needs its follicle (root_tri) on the skin the fur grows from")
    n = guides.uniform()
    if n is None:
        raise ValueError("every guide needs the same number of points")
    groot = _bary(P, guides.root_tri, guides.root_uvw)
    k = min(K + 1, G)
    dist, nb = cKDTree(groot).query(roots.positions, k, workers=-1 if R > 20_000 else 1)
    dist, nb = dist.reshape(R, k), nb.reshape(R, k)
    reach = dist[:, -1:] if k > K else np.maximum(dist[:, -1:] * 1.5, 1e-9)  # the (K+1)-th neighbour: weights fall to 0 there
    kk = min(K, k)
    d, idx = dist[:, :kk], nb[:, :kk]
    w = np.clip(1.0 - (d / np.maximum(reach, 1e-12)) ** 2, 0.0, None) ** 2
    w[:, 0] = np.maximum(w[:, 0], 1e-6)  # the nearest guide always counts
    w /= w.sum(1, keepdims=True)  # (the parting test runs every frame, on the guides as they are then)
    if kk < K:  # fewer guides than K: pad with the nearest at weight 0
        idx = np.concatenate([idx, np.repeat(idx[:, :1], K - kk, 1)], 1)
        w = np.concatenate([w, np.zeros((R, K - kk))], 1)
    ids = np.asarray(roots.ids, np.int64)
    jit = 1.0 + float(length_jitter) * (2.0 * hash01(ids, 11 + seed) - 1.0)
    frz = 2 * np.pi * hash01(ids, 19 + seed)
    area = 0.5 * np.linalg.norm(np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]]), axis=1).sum()
    extra = {k_: v for k_, v in guides.prim_extra.items() if v.dtype != object and len(v) == G}
    kind = kind or str(guides.kind[0])
    return FurBinding(
        tri=index32(roots.tri, "fur root triangles"), uvw=np.asarray(roots.uvw, np.float32),
        guides=index32(idx, "fur guide indices"),
        weights=w.astype(np.float32), length=(jit * np.asarray(roots.scale, np.float64)).astype(np.float32),
        rank=hash01(ids, 23 + seed).astype(np.float32), frizz=frz.astype(np.float32), ids=ids,
        guide_tri=index32(guides.root_tri, "guide root triangles"), guide_uvw=np.asarray(guides.root_uvw, np.float32),
        kind=kind, spacing=float(np.sqrt(area / max(R, 1))), guide_extra=extra)


# -- level of detail ----------------------------------------------------------------------------------------------
def _keep_fraction(roots: np.ndarray, spacing: float, cam: Camera | None) -> np.ndarray:
    R = len(roots)
    if cam is None:
        return np.ones(R)
    d = np.maximum(np.linalg.norm(roots - np.asarray(cam.eye, np.float64), axis=1), 1e-6)
    f = np.minimum(1.0, (spacing * cam.focal_px / (d * cam.target_px)) ** 2)
    if cam.view_proj is not None:
        M = np.asarray(cam.view_proj, np.float64)
        c = roots @ M[:3, :3].T + M[:3, 3]
        w = roots @ M[3, :3] + M[3, 3]
        lim = (1.0 + cam.margin) * np.maximum(w, 1e-9)
        on = (w > 0) & (np.abs(c[:, 0]) <= lim) & (np.abs(c[:, 1]) <= lim)
        f = np.where(on, f, 0.0)
    return f


def _budget_scale(f: np.ndarray, cam: Camera | None) -> float:
    if cam is None or not cam.budget:
        return 1.0
    s = float(f.sum())
    return min(1.0, cam.budget / s) if s > 0 else 1.0


# -- making (numpy) -------------------------------------------------------------------------------------------------
def _rotate(a: np.ndarray, b: np.ndarray, v: np.ndarray) -> np.ndarray:
    """v turned by the smallest rotation taking unit a to unit b (a, b, v broadcast over leading axes)."""
    c = np.sum(a * b, -1, keepdims=True)
    kx = _cross(a, b)
    return v * c + _cross(kx, v) + kx * (np.sum(kx * v, -1, keepdims=True) / np.maximum(1.0 + c, 1e-6))


def _rot_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(R, 3, 3) smallest rotations taking unit rows of a to b (the same map as _rotate)."""
    c = np.sum(a * b, -1)
    kx = _cross(a, b)
    s = 1.0 / np.maximum(1.0 + c, 1e-6)
    M = kx[:, :, None] * kx[:, None, :] * s[:, None, None]
    M[:, 0, 0] += c
    M[:, 1, 1] += c
    M[:, 2, 2] += c
    M[:, 0, 1] -= kx[:, 2]
    M[:, 0, 2] += kx[:, 1]
    M[:, 1, 0] += kx[:, 2]
    M[:, 1, 2] -= kx[:, 0]
    M[:, 2, 0] -= kx[:, 1]
    M[:, 2, 1] += kx[:, 0]
    return M


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:  # np.cross is several times slower on small last axes
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], -1)


def _taper(kind: str, n: int) -> np.ndarray:
    k = KINDS.get(kind)
    u = np.linspace(0.0, 1.0, n)
    return (k.radius_at(u) if k is not None else 20e-6 + 0 * u).astype(np.float64)


def _make_numpy(b: FurBinding, P: np.ndarray, vn: np.ndarray, gpts: np.ndarray, gn: np.ndarray, rows: np.ndarray,
                widen: np.ndarray, prm: FurParams) -> tuple[np.ndarray, np.ndarray]:
    n = gpts.shape[1]
    u = np.linspace(0.0, 1.0, n)
    loc = gpts - gpts[:, :1]  # (G, n, 3) guide shape from its root
    gdir = _unit(loc[:, -1])
    taper = _taper(b.kind, n)
    out = np.empty((len(rows), n, 3), np.float32)
    wid = np.empty((len(rows), n), np.float32)
    for s in range(0, len(rows), CHUNK):
        r = rows[s:s + CHUNK]
        tri, uvw = b.tri[r], b.uvw[r].astype(np.float64)
        root = np.einsum("nk,nkd->nd", uvw, P[tri])
        nr = _unit(np.einsum("nk,nkd->nd", uvw, vn[tri]))
        gi, w = b.guides[r], b.weights[r].astype(np.float64)
        same = np.einsum("rkd,rd->rk", gdir[gi], gdir[gi[:, 0]]) >= PARTING_COS  # not across a parting
        same[:, 0] = True
        w = np.where(same, w, 0.0)
        w /= w.sum(1, keepdims=True)
        q = np.zeros((len(r), n, 3))
        for k in range(K):  # weighted turned shapes: (R, n, 3) @ (R, 3, 3), with the weight folded into the matrix
            q += np.matmul(loc[gi[:, k]], _rot_matrix(gn[gi[:, k]], nr).transpose(0, 2, 1) * w[:, k, None, None])
        q *= b.length[r, None, None]
        p = root[:, None] + q
        c = gi[:, 0]  # clump toward the nearest guide's own strand
        a = (prm.clump * u ** prm.clump_profile)[None, :, None]
        p = p + a * (gpts[c] - p)
        if prm.frizz:
            # the wiggle's plane comes from the skin (a triangle edge), so it turns with the body
            dirn = _unit(q[:, -1] + 1e-12 * nr)
            e = P[tri[:, 1]] - P[tri[:, 0]]
            e1 = _unit(e - np.sum(e * dirn, 1, keepdims=True) * dirn + 1e-9 * nr)
            e2 = np.cross(dirn, e1)
            ph = b.frizz[r, None].astype(np.float64) + 2 * np.pi * prm.frizz_waves * u[None]
            amp = prm.frizz * u[None] ** 1.5
            p = p + (amp * np.cos(ph))[..., None] * e1[:, None] + (amp * np.sin(ph))[..., None] * e2[:, None]
        rad = taper[None] * widen[s:s + CHUNK, None]
        h = np.sum((p - root[:, None]) * nr[:, None], -1)
        lo = prm.gap + rad
        lo[:, 0] = 0.0
        p = p + np.maximum(lo - h, 0.0)[..., None] * nr[:, None]
        out[s:s + CHUNK] = p
        wid[s:s + CHUNK] = rad
    return out, wid


# -- making (GPU: shaders/fur.slang on the sims' Vulkan device) ----------------------------------------------------
def _device(prefer: str | None) -> str | None:
    """"gpu" or None (numpy). ``prefer``: "numpy", "gpu" or None (decide as grow_gpu does: a hardware Vulkan
    adapter, ``ORRUNFX_HAIR_GPU=1`` any usable one, lavapipe included, ``=0`` never)."""
    if prefer is not None:
        return None if prefer == "numpy" else "gpu"
    flag = os.environ.get("ORRUNFX_HAIR_GPU", "")
    if flag == "0":
        return None
    try:
        from ..core import vulkan_backend

        kind = vulkan_backend.pick().kind
    except Exception:  # noqa: BLE001  (no slangpy or Vulkan loader)
        return None
    if flag == "1":
        return "gpu" if kind != "none" else None
    return "gpu" if kind == "vulkan" else None


_PTRS = ("x", "vn", "tris", "vt_start", "vt_tri", "tri", "uvw", "gi", "gw", "len", "frz", "rank", "gp", "gn",
         "gtri", "guvw", "taper", "flag", "slot", "frac", "out", "wid", "rows", "near", "count", "count")


class _Gpu:
    """The binding on the device, the Fur parameter block and three reusable recordings (normals + keep + scan +
    count; keep again for a budget; make)."""

    def __init__(self, maker: FurMaker, V: int, G: int, n: int):
        from ..simkit import device
        from ..simkit.prims import Scan, buffer
        from ..simkit.vkreplay import Replay
        from .grow_gpu import SHADERS

        b = maker.b
        self.dev = dev = device.sim_device()
        self.rp = rp = Replay(dev)
        self.shape = (V, G, n)
        R = len(b)
        tris = np.asarray(maker.tris, np.int64)
        order = np.argsort(tris.ravel(), kind="stable")
        start = np.searchsorted(tris.ravel()[order], np.arange(V + 1)).astype(np.int32)

        def up(a, dt):
            return buffer(dev, 0, np.ascontiguousarray(a, dt))

        self.buf = {
            "tris": up(tris, np.int32), "vt_start": up(start, np.int32), "vt_tri": up(order // 3, np.int32),
            "tri": up(b.tri, np.int32), "uvw": up(b.uvw, np.float32), "gi": up(b.guides, np.int32),
            "gw": up(b.weights, np.float32), "len": up(b.length, np.float32), "frz": up(b.frizz, np.float32),
            "rank": up(b.rank, np.float32), "gtri": up(b.guide_tri, np.int32), "guvw": up(b.guide_uvw, np.float32),
            "taper": up(_taper(b.kind, n), np.float32),
            "x": buffer(dev, 12 * V), "vn": buffer(dev, 12 * V), "gp": buffer(dev, 12 * G * n), "gn": buffer(dev, 12 * G),
            "flag": buffer(dev, 4 * R), "slot": buffer(dev, 4 * R), "frac": buffer(dev, 4 * R), "count": buffer(dev, 16),
        }
        self.cap = 0
        self._outputs(1, n)
        self.params = buffer(dev, 16 * 4 + 8 * len(_PTRS) + 16 * 9)
        mod = dev.load_module(str(SHADERS / "fur.slang"))
        self.k = {e: rp.kernel(mod, e) for e in ("fur_vnormals", "fur_gnormals", "fur_keep", "fur_count", "fur_make")}
        self.scan = Scan(rp, max(R, 1))
        self.r_keep = self._record(lambda rec: (self.dispatch(rec, "fur_vnormals", V),
                                                self.dispatch(rec, "fur_gnormals", G), self._keep(rec, R)))
        self.r_rekeep = self._record(lambda rec: self._keep(rec, R))
        self.r_make = None

    def dispatch(self, rec, entry: str, n: int) -> None:
        """``n`` threads of ``entry``, in batches of at most 65535 groups of 64."""
        for base in range(0, n, GPU_BATCH):
            rec.dispatch(self.k[entry], min(GPU_BATCH, n - base), struct.pack("<Q2i", self.params.device_address, base, 0))

    def _keep(self, rec, R):
        self.dispatch(rec, "fur_keep", R)
        if R:
            self.scan.record(rec, self.buf["flag"], self.buf["slot"], R)
        self.dispatch(rec, "fur_count", 1)

    def _record(self, body):
        rec = self.rp.record()
        body(rec)
        rec.end()
        return rec

    def _drop(self, rec):
        rec._free()
        self.rp._recordings.remove(rec)

    def _outputs(self, F: int, n: int):
        from ..simkit.prims import buffer

        if self.cap >= F:
            return False
        self.cap = cap = max(F, int(self.cap * 1.25))
        self.buf.update(out=buffer(self.dev, 12 * cap * n), wid=buffer(self.dev, 4 * cap * n),
                        rows=buffer(self.dev, 4 * cap), near=buffer(self.dev, 4 * cap))
        return True

    def write_params(self, vp, eye_scale, lod, look, use, sizes):
        head = struct.pack(f"<{len(_PTRS)}Q", *[self.buf[k].device_address for k in _PTRS])
        tail = np.concatenate([np.asarray(vp, np.float32).reshape(16), np.asarray([*eye_scale, *lod, *look], np.float32)])
        raw = head + tail.tobytes() + struct.pack("<8i", *use, *sizes)
        self.params.copy_from_numpy(np.frombuffer(raw, np.uint8).copy())

    def count(self) -> int:
        return int(self.buf["count"].to_numpy().view(np.uint32)[0])

    @property
    def nbytes(self) -> int:
        return int(sum(x.size for x in self.buf.values()) + self.params.size)

    def close(self):
        rp = self.__dict__.pop("rp", None)
        if rp is not None:
            rp.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001  (interpreter shutdown)
            pass


class FurMaker:
    """Makes the fur of one binding, frame after frame. On the GPU the binding is uploaded once and every
    frame's arrays are reused while the made count fits, so a frame allocates nothing new."""

    def __init__(self, binding: FurBinding, skin_tris, params: FurParams | None = None, device: str | None = None):
        self.b = binding
        self.tris = index32(skin_tris, "fur skin triangles")
        self.params = params or FurParams()
        self.device = _device(device)
        self._dev = None
        self.last_stats: dict = {}

    # -- numpy -----------------------------------------------------------------------------------------------
    def _numpy(self, skin_points, guide_points, cam, shown):
        b, prm = self.b, self.params
        P = np.asarray(skin_points, np.float64)
        vn = vertex_normals(P, self.tris)
        gpts = np.asarray(guide_points, np.float64)
        gn = _unit(np.einsum("gk,gkd->gd", b.guide_uvw.astype(np.float64), vn[b.guide_tri]))
        if cam is not None:
            f = _keep_fraction(_bary(P, b.tri, b.uvw), b.spacing, cam)
            f = f * _budget_scale(f, cam)
        else:  # no camera: all of them, or an even pick of ``shown``
            f = np.full(len(b), min(1.0, shown / max(len(b), 1)) if shown is not None else 1.0)
        rows = np.flatnonzero(b.rank < f)
        widen = np.clip(1.0 / np.maximum(f[rows], 1e-12), 1.0, MAX_WIDEN)
        pts, wid = _make_numpy(b, P, vn, gpts, gn, rows, widen, prm)
        return pts, wid, rows.astype(np.int64), b.guides[rows, 0].astype(np.int32), float(f.sum())

    # -- gpu -----------------------------------------------------------------------------------------------------
    def make_device(self, skin_points, guide_points, cam: Camera | None = None, shown: int | None = None):
        """Make the fur on the GPU and leave it there: (points (cap, n, 3) float32 buffer, width, rows, nearest,
        count made). Only the count comes back to the host (and the kept fractions' sum, with a fibre budget)."""
        b, prm = self.b, self.params
        V = len(skin_points)
        G, n = np.shape(guide_points)[:2]
        if self._dev is None or self._dev.shape != (V, G, n):
            if self._dev is not None:
                self._dev.close()
            self._dev = _Gpu(self, V, G, n)
        gd, R = self._dev, len(b)
        gd.buf["x"].copy_from_numpy(np.ascontiguousarray(skin_points, np.float32).ravel())
        gd.buf["gp"].copy_from_numpy(np.ascontiguousarray(guide_points, np.float32).ravel())
        use_cam = cam is not None
        vp = cam.view_proj if use_cam and cam.view_proj is not None else None
        eye_scale = (*(cam.eye if use_cam else (0.0, 0.0, 0.0)),
                     (b.spacing * cam.focal_px / cam.target_px) if use_cam else 1.0)
        pick = min(1.0, shown / max(R, 1)) if cam is None and shown is not None else 1.0
        look = (prm.frizz, prm.frizz_waves, prm.gap, MAX_WIDEN)
        use = (int(use_cam), int(vp is not None), R, n)

        def params(scale):
            gd.write_params(np.eye(4) if vp is None else vp, eye_scale,
                            (cam.margin if use_cam else 0.0, scale, prm.clump, prm.clump_profile), look, use, (V, G, 0, 0))

        scale = pick
        params(scale)
        gd.r_keep.submit()
        if use_cam and cam.budget:
            total = float(gd.buf["frac"].to_numpy().view(np.float32)[:R].sum(dtype=np.float64))
            if total > cam.budget:
                scale = cam.budget / total
                params(scale)
                gd.r_rekeep.submit()
        F = gd.count()
        if gd._outputs(max(F, 1), n) or gd.r_make is None:
            if gd.r_make is not None:
                gd._drop(gd.r_make)
            params(scale)  # the outputs' new addresses
            gd.r_make = gd._record(lambda rec: gd.dispatch(rec, "fur_make", R))
        gd.r_make.submit()
        return gd.buf["out"], gd.buf["wid"], gd.buf["rows"], gd.buf["near"], F

    @property
    def device_bytes(self) -> int:
        """Bytes this maker keeps on its device (binding, frame inputs, outputs)."""
        return 0 if self._dev is None else self._dev.nbytes

    # -- either ------------------------------------------------------------------------------------------------
    def make(self, skin_points, guide_points, cam: Camera | None = None, shown: int | None = None) -> FurFrame:
        """The render fibres for this frame. ``skin_points`` (V, 3) is the posed skin, ``guide_points``
        (G, n, 3) the guides now (same order as the binding's guides). Without a camera, ``shown`` makes an
        even pick of about that many (widened to cover the same skin; 0 makes none)."""
        if shown is not None and shown <= 0:
            n = np.shape(guide_points)[1]
            e = np.zeros(0, np.int64)
            self.last_stats = {"made": 0, "of": len(self.b)}
            return FurFrame(np.zeros((0, n, 3), np.float32), np.zeros((0, n), np.float32), e,
                            np.zeros(0, np.int32), self.b.kind, e)
        if self.device is None:
            pts, wid, rows, near, _ = self._numpy(skin_points, guide_points, cam, shown)
        else:
            out, w, r, nr, F = self.make_device(skin_points, guide_points, cam, shown)
            n = np.shape(guide_points)[1]
            pts = out.to_numpy().view(np.float32)[:F * n * 3].reshape(F, n, 3).copy()
            wid = w.to_numpy().view(np.float32)[:F * n].reshape(F, n).copy()
            rows = r.to_numpy().view(np.int32)[:F].astype(np.int64)
            near = nr.to_numpy().view(np.int32)[:F].copy()
        self.last_stats = {"made": len(rows), "of": len(self.b)}
        return FurFrame(pts, wid, rows, near, self.b.kind, self.b.ids[rows])


def make_fur(binding: FurBinding, skin_points, skin_tris, guide_points, params: FurParams | None = None,
             cam: Camera | None = None, device: str | None = None) -> FurFrame:
    """One frame of fur (a FurMaker for many frames keeps its GPU arrays)."""
    return FurMaker(binding, skin_tris, params, device).make(skin_points, guide_points, cam)
