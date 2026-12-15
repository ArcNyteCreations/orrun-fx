"""Scenes and ray sets for the Slang / Vulkan RT / OptiX measurement (numpy only, no GPU).

Every backend traces the very same rays (``Rays``), so per-ray results compare directly and rays/s measure
traversal + intersection only. Primary rays come from a pinhole camera; bounce rays are made from the Warp
reference's primary hits (``bounce_rays``), so they are incoherent like a path tracer's second bounce.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from orrunrender.bench.field import VIEWS, u0_bricks
from orrunrender.scene import FieldInstance


@dataclass
class Rays:
    org: np.ndarray  # (n, 4) float32: xyz, tmin
    dir: np.ndarray  # (n, 4) float32: xyz, tmax
    width: int = 0  # image size for primary rays (0 = not an image)
    height: int = 0

    @property
    def n(self) -> int:
        return len(self.org)


@dataclass
class Scene:
    name: str
    kind: str  # "field", "hair" or "tri"
    rays: Rays
    fields: list = field(default_factory=list)  # FieldInstance list (kind field)
    cap0: np.ndarray | None = None  # (m, 4) pa, ra  (kind hair: FR8 round-cone pieces)
    cap1: np.ndarray | None = None  # (m, 4) pb, rb
    vtx: np.ndarray | None = None  # (v, 3) (kind tri)
    idx: np.ndarray | None = None  # (t, 3) uint32
    note: str = ""


def camera_rays(eye, target, fov_deg: float, width: int, height: int, up=(0.0, 0.0, 1.0)) -> Rays:
    eye = np.asarray(eye, np.float64)
    fwd = np.asarray(target, np.float64) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    upv = np.cross(right, fwd)
    th = math.tan(math.radians(fov_deg) / 2)
    aspect = height / width
    sx = ((np.arange(width) + 0.5) / width * 2 - 1) * th
    sy = (1 - (np.arange(height) + 0.5) / height * 2) * th * aspect
    gx, gy = np.meshgrid(sx, sy)
    d = fwd + gx[..., None] * right + gy[..., None] * upv
    d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)
    n = len(d)
    org = np.zeros((n, 4), np.float32)
    org[:, :3] = eye
    org[:, 3] = 0.0
    dr = np.zeros((n, 4), np.float32)
    dr[:, :3] = d
    dr[:, 3] = 1.0e30
    return Rays(org, dr, width, height)


def bounce_rays(prim: Rays, t: np.ndarray, normal: np.ndarray, eps: float, seed: int = 7,
                sphere: bool = False) -> Rays:
    """One incoherent bounce from each primary hit: cosine-weighted about the normal facing the incoming ray
    (``sphere``: uniform over all directions, as hair scatters)."""
    hit = t > 0
    o = prim.org[hit, :3].astype(np.float64) + prim.dir[hit, :3] * t[hit, None]
    n = normal[hit].astype(np.float64)
    din = prim.dir[hit, :3].astype(np.float64)
    flip = np.sum(n * din, axis=1) > 0
    n[flip] *= -1
    rng = np.random.default_rng(seed)
    m = len(o)
    if sphere:
        v = rng.normal(size=(m, 3))
        d = v / np.linalg.norm(v, axis=1, keepdims=True)
        o = o + d * eps
    else:
        u1, u2 = rng.random(m), rng.random(m)
        r = np.sqrt(u1)
        phi = 2 * np.pi * u2
        a = np.where(np.abs(n[:, 0:1]) > 0.9, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]])
        tx = np.cross(n, a)
        tx /= np.linalg.norm(tx, axis=1, keepdims=True)
        ty = np.cross(n, tx)
        d = tx * (r * np.cos(phi))[:, None] + ty * (r * np.sin(phi))[:, None] + n * np.sqrt(1 - u1)[:, None]
        o = o + n * eps
    org = np.zeros((m, 4), np.float32)
    org[:, :3] = o
    org[:, 3] = 0.0
    dr = np.zeros((m, 4), np.float32)
    dr[:, :3] = d
    dr[:, 3] = 1.0e30
    return Rays(org, dr)


# -- the scenes ----------------------------------------------------------------------------------------------
def fr1(name: str, width: int, height: int) -> Scene:
    """FR1 bench object (U0 'hard' or 'smooth' bricks) from the FR1 bench camera."""
    bs = u0_bricks(name)
    eye, target = VIEWS[name]
    return Scene(f"fr1_{name}", "field", camera_rays(eye, target, 34.0, width, height),
                 fields=[FieldInstance(name, bs, np.eye(3, 4))],
                 note=f"U0 '{name}' store, {len(bs.levels[0])} level-0 bricks, one instance")


def instanced(n_side: int, width: int, height: int, seed: int = 1) -> Scene:
    """n_side^2 instances of the two U0 stores (alternating) on a jittered grid, random turn and scale, seen
    from above at a grazing angle so rays cross many instance boxes."""
    hard, smooth = u0_bricks("hard"), u0_bricks("smooth")
    rng = np.random.default_rng(seed)
    sp = 1.6
    insts = []
    for j in range(n_side):
        for i in range(n_side):
            a = rng.uniform(0, 2 * np.pi)
            s = rng.uniform(0.6, 1.4)
            c, sn = math.cos(a), math.sin(a)
            m = np.zeros((3, 4))
            m[:3, :3] = s * np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
            m[:, 3] = [i * sp + rng.uniform(-0.3, 0.3), j * sp + rng.uniform(-0.3, 0.3), 0.0]
            insts.append(FieldInstance(f"i{len(insts)}", hard if (i + j) % 2 == 0 else smooth, m))
    ext = n_side * sp
    eye = (-0.08 * ext, -0.08 * ext, 0.12 * ext + 2.0)
    target = (0.6 * ext, 0.6 * ext, 0.0)
    return Scene(f"instanced_{n_side * n_side}", "field", camera_rays(eye, target, 55.0, width, height),
                 fields=insts, note=f"{n_side * n_side} instances of 2 stores ({len(hard.levels[0])} + "
                 f"{len(smooth.levels[0])} bricks)")


def hair(n_strands: int, segs: int, width: int, height: int, radius: float = 35e-6, seed: int = 2) -> Scene:
    """Hair as FR8 round-cone pieces (PR 406's strand primitive): strands rooted on the upper half of a 10 cm
    head sphere, 20 cm long, falling under a little gravity with per-strand wiggle. Fibre radius 35 um at the
    root tapering to 60% at the tip."""
    rng = np.random.default_rng(seed)
    R = 0.1
    z = rng.uniform(-0.2, 1.0, n_strands)
    ph = rng.uniform(0, 2 * np.pi, n_strands)
    rr = np.sqrt(1 - z * z)
    root = np.stack([rr * np.cos(ph), rr * np.sin(ph), z], 1) * R
    nrm = root / R
    L = 0.2
    step = L / segs
    pts = np.zeros((n_strands, segs + 1, 3))
    pts[:, 0] = root
    d = nrm.copy()
    wig = rng.normal(size=(n_strands, 3)) * 0.15
    for k in range(segs):
        d = d + np.array([0, 0, -0.18]) + wig * math.sin(k * 0.7) * 0.3
        # keep strands outside the head
        p_next = pts[:, k] + d / np.linalg.norm(d, axis=1, keepdims=True) * step
        rn = np.linalg.norm(p_next, axis=1, keepdims=True)
        p_next = np.where(rn < R * 1.02, p_next / rn * R * 1.02, p_next)
        d = p_next - pts[:, k]
        pts[:, k + 1] = p_next
    a = pts[:, :-1].reshape(-1, 3)
    b = pts[:, 1:].reshape(-1, 3)
    taper = radius * (1.0 - 0.4 * np.arange(segs + 1) / segs)
    ra = np.tile(taper[:-1], n_strands)
    rb = np.tile(taper[1:], n_strands)
    cap0 = np.concatenate([a, ra[:, None]], 1).astype(np.float32)
    cap1 = np.concatenate([b, rb[:, None]], 1).astype(np.float32)
    rays = camera_rays((0.32, -0.34, 0.06), (0.0, 0.0, -0.02), 40.0, width, height)
    return Scene(f"hair_{len(cap0) // 1000}k", "hair", rays, cap0=cap0, cap1=cap1,
                 note=f"{n_strands} strands x {segs} round-cone pieces (FR8) = {len(cap0)} pieces, radius {radius * 1e6:.0f}-{radius * 0.6e6:.0f} um")


def triangles(n_u: int, width: int, height: int) -> Scene:
    """A bumpy sphere of 2 n_u^2 triangles (reference for hardware triangle traversal)."""
    th = np.linspace(0, np.pi, n_u + 1)
    ph = np.linspace(0, 2 * np.pi, n_u + 1)
    T, P = np.meshgrid(th, ph, indexing="ij")
    r = 1.0 + 0.03 * np.sin(17 * T) * np.cos(23 * P)
    v = np.stack([r * np.sin(T) * np.cos(P), r * np.sin(T) * np.sin(P), r * np.cos(T)], -1).reshape(-1, 3)
    i0 = (np.arange(n_u)[:, None] * (n_u + 1) + np.arange(n_u)[None, :]).ravel()
    a, b, c, d = i0, i0 + 1, i0 + n_u + 1, i0 + n_u + 2
    idx = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)]).astype(np.uint32)
    rays = camera_rays((2.2, -2.0, 1.2), (0, 0, 0), 40.0, width, height)
    return Scene(f"tri_{len(idx) // 1000}k", "tri", rays, vtx=v.astype(np.float32), idx=idx,
                 note=f"{len(idx)} triangles, one mesh")


# -- field arrays (the same layout as orrunrender.field_gpu.FieldUpload) --------------------------------------
def cone_bounds(cap0: np.ndarray, cap1: np.ndarray):
    """AABB of each round cone: the boxes of its two end spheres."""
    lo = np.minimum(cap0[:, :3] - cap0[:, 3:4], cap1[:, :3] - cap1[:, 3:4])
    hi = np.maximum(cap0[:, :3] + cap0[:, 3:4], cap1[:, :3] + cap1[:, 3:4])
    return lo.astype(np.float32), hi.astype(np.float32)


def field_arrays(instances):
    """Per-store brick arrays (apron f16 x fastest in cells, lower corners, face neighbours) and per-instance
    store index + 3x4 local-to-world, exactly as FieldUpload builds them."""
    from orrunrender import field as F

    stores: dict[int, int] = {}
    st_cell, st_base, st_n, st_lo, st_hi = [], [], [], [], []
    lo_all, apr_all, nb_all = [], [], []
    rows = 0
    for inst in instances:
        bs = inst.bricks
        if id(bs) in stores:
            continue
        stores[id(bs)] = len(st_cell)
        c = bs.cell_at(0)
        lv = bs.levels[0]
        blo = bs.origin + lv.coord * (F.BRICK * c)
        a = bs.apron(0)
        flat = np.ascontiguousarray(a.transpose(0, 3, 2, 1)).reshape(len(lv), -1) / c
        nbr = np.full((len(lv), 6), -1, np.int64)
        for k in range(3):
            e = np.zeros(3, np.int64)
            e[k] = 1
            nbr[:, 2 * k] = lv.find(lv.coord + e)
            nbr[:, 2 * k + 1] = lv.find(lv.coord - e)
        nb_all.append(np.where(nbr >= 0, nbr + rows, -1).astype(np.int32))
        apr_all.append(flat.astype(np.float16))
        lo_all.append(blo.astype(np.float32))
        st_cell.append(c)
        st_base.append(rows)
        st_n.append(len(lv))
        st_lo.append(blo.astype(np.float32))
        st_hi.append((blo + F.BRICK * c).astype(np.float32))
        rows += len(lv)
    inst_store = np.array([stores[id(i.bricks)] for i in instances], np.int32)
    inst_mat = np.array([np.asarray(i.matrix, np.float64) for i in instances], np.float32)  # (n, 3, 4)
    return {
        "apron": np.concatenate(apr_all).ravel(),
        "b_lo": np.concatenate(lo_all),
        "b_nb": np.concatenate(nb_all).ravel(),
        "st_cell": np.array(st_cell, np.float32),
        "st_base": np.array(st_base, np.int32),
        "st_n": np.array(st_n, np.int32),
        "st_lo": st_lo,
        "st_hi": st_hi,
        "inst_store": inst_store,
        "inst_mat": inst_mat,
    }
