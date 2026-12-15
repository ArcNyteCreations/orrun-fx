"""FR8: hair as strands, a curve primitive that rays hit directly.

A strand is a round fibre along a cubic curve with a width per control point: the hair tool's own curves
(``orrunfx.hair.usd``: USD ``BasisCurves``, cubic Catmull-Rom, pinned, ``widths`` = diameters, melanin and
redness per curve), read by :func:`read_hair_usda` without importing ``orrunfx``. Strands replace the old hair
splats (capsule Gaussians): there is no splat path for hair any more (owner, 2026-12-14).

Geometry. At load each curve span is cut into straight pieces, each a *round cone* (the swept sphere between two
spheres of different radii, as OptiX's linear swept spheres): its two ends sit on the curve and their radii are the
curve's width there, so a fibre tapers continuously from root to tip and neighbouring pieces share their end
spheres (no gaps, no creases in the silhouette). The number of pieces per span comes from the exact bound on how
far a cubic strays from its chord (a quarter of the largest second derivative over 2 k^2): it is chosen so the
pieces stay within ``tol`` (default 5%) of the fibre's radius from the true curve, so the surface a ray hits is the
curve's to within a twentieth of its own thickness, at any zoom (a tenth of a pixel on a vellus hair two pixels
wide). Shading uses the curve's own tangent at the hit
(the cubic's derivative, interpolated across the piece), so lighting is smooth along a bent fibre.

Intersection is closed-form (the ray against the round cone's side, a quadratic, then its two end spheres), run
from a point moved next to the piece first: a 10 micron vellus hair seen from 5 cm would otherwise lose the
quadratic to float32 cancellation. Only *entering* hits count: the hair BSDF (``orrunrender.hair``, Huang 2022)
already carries light through the whole fibre, so a ray that leaves a strand ignores hits that lie inside the piece
it left (its neighbour's end sphere overlaps it), and strands take no ``RAY_EPS`` offset: their rays start exactly
on the fibre, which is what lets 10 micron hairs render next to skin at finger macro.

Pigment per curve: (melanin, redness, roughness, radial roughness, cuticle tilt in degrees), as ``hair.HAIR_COLUMNS``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import warp as wp

from .hair import HAIR_COLUMNS, pigments, sigma_rgb

TOL = 0.05  # pieces stay within this fraction of the fibre radius from the true curve
MAX_PIECES = 64  # per span
INSIDE_SLACK = 1.0e-3  # relative: a point this close to a piece's surface counts as inside it
DEFAULT_HAIR = (0.5, 0.2, 0.3, 0.3, 2.0)  # the hair tool's defaults (melanin 0.5, redness 0.2), roughness, tilt


@dataclass
class Strands:
    """Round fibres as curves. ``points`` (P, 3) control points, ``counts`` (S,) points per curve (>= 2), ``widths``
    (P,) diameters at the points, ``hair`` (S, 5) or (5,) pigment per curve (``HAIR_COLUMNS``). ``basis``
    "catmull_rom" (pinned: the curve runs through every point, ends included; the hair tool's export) or
    "linear" (straight between points)."""

    points: np.ndarray
    counts: np.ndarray
    widths: np.ndarray
    hair: np.ndarray = field(default_factory=lambda: np.array(DEFAULT_HAIR))
    basis: str = "catmull_rom"
    name: str = "hair"

    def __post_init__(self):
        self.points = np.asarray(self.points, np.float64).reshape(-1, 3)
        self.counts = np.asarray(self.counts, np.int64).ravel()
        w = np.asarray(self.widths, np.float64).ravel()
        if w.size == 1:
            w = np.full(len(self.points), float(w[0]))
        self.widths = w
        self.hair = np.broadcast_to(np.asarray(self.hair, np.float64), (len(self.counts), len(HAIR_COLUMNS))).copy()
        if self.basis not in ("catmull_rom", "linear"):
            raise ValueError(f"strands {self.name}: basis is 'catmull_rom' or 'linear', got {self.basis!r}")
        if np.any(self.counts < 2):
            raise ValueError(f"strands {self.name}: every curve needs at least 2 points")
        if int(self.counts.sum()) != len(self.points):
            raise ValueError(f"strands {self.name}: counts add up to {int(self.counts.sum())}, "
                             f"but there are {len(self.points)} points")
        if len(self.widths) != len(self.points):
            raise ValueError(f"strands {self.name}: one width per point ({len(self.points)}), got {len(self.widths)}")
        if not (np.all(np.isfinite(self.points)) and np.all(np.isfinite(self.widths)) and np.all(self.widths > 0)):
            raise ValueError(f"strands {self.name}: points must be finite and widths positive")
        k = self.hair
        if not np.all(np.isfinite(k)):
            raise ValueError(f"strands {self.name}: pigment must be finite")
        if np.any((k[:, 0] < 0) | (k[:, 0] > 1) | (k[:, 1] < 0) | (k[:, 1] > 1) | (k[:, 2] <= 0)):
            raise ValueError(f"strands {self.name}: melanin and redness must be in [0, 1], roughness positive")

    def __len__(self) -> int:
        return len(self.counts)

    @property
    def offsets(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(self.counts)])

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        r = 0.5 * self.widths[:, None]
        return (self.points - r).min(0), (self.points + r).max(0)

    @staticmethod
    def concat(parts: list[Strands]) -> Strands:
        if not parts:
            raise ValueError("no strands to join")
        basis = {p.basis for p in parts}
        if len(basis) > 1:
            raise ValueError("strands to join must share one basis")
        return Strands(np.concatenate([p.points for p in parts]), np.concatenate([p.counts for p in parts]),
                       np.concatenate([p.widths for p in parts]), np.concatenate([p.hair for p in parts]),
                       parts[0].basis, parts[0].name)


# ------------------------------------------------------------------ tessellation (numpy)


@dataclass
class Pieces:
    """Round-cone pieces of a strand set: ends ``pa``, ``pb`` (n, 3), radii ``ra``, ``rb`` (n,), the curve's unit
    tangents there ``ta``, ``tb`` (n, 3), and the ``curve`` each belongs to (n,)."""

    pa: np.ndarray
    pb: np.ndarray
    ra: np.ndarray
    rb: np.ndarray
    ta: np.ndarray
    tb: np.ndarray
    curve: np.ndarray

    def __len__(self) -> int:
        return len(self.pa)

    def boxes(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.minimum(self.pa - self.ra[:, None], self.pb - self.rb[:, None])
        hi = np.maximum(self.pa + self.ra[:, None], self.pb + self.rb[:, None])
        return lo, hi


def _spans(st: Strands) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per span: Hermite end points and end derivatives (n, 4, 3) as [p0, p1, m0, m1], the same for the radius
    (n, 4), and the span's curve. Catmull-Rom (uniform, pinned: the end points are repeated, so the curve reaches
    them) has m_i = (p_{i+1} - p_{i-1}) / 2; linear has m = p1 - p0 (a straight line, evenly paced)."""
    off = st.offsets
    rad = 0.5 * st.widths
    geo, wid, cur = [], [], []
    for s in range(len(st)):
        p = st.points[off[s]:off[s + 1]]
        r = rad[off[s]:off[s + 1]]
        if st.basis == "linear":
            dp = p[1:] - p[:-1]
            dr = r[1:] - r[:-1]
            geo.append(np.stack([p[:-1], p[1:], dp, dp], 1))
            wid.append(np.stack([r[:-1], r[1:], dr, dr], 1))
        else:
            pp = np.concatenate([p[:1], p, p[-1:]])
            rr = np.concatenate([r[:1], r, r[-1:]])
            m = 0.5 * (pp[2:] - pp[:-2])
            mr = 0.5 * (rr[2:] - rr[:-2])
            geo.append(np.stack([p[:-1], p[1:], m[:-1], m[1:]], 1))
            wid.append(np.stack([r[:-1], r[1:], mr[:-1], mr[1:]], 1))
        cur.append(np.full(len(p) - 1, s))
    return np.concatenate(geo), np.concatenate(wid), np.concatenate(cur), None


def _hermite(c: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Hermite curve (n, 4, ...) at parameters t (n, m) -> (n, m, ...)."""
    t2, t3 = t * t, t * t * t
    h = np.stack([2 * t3 - 3 * t2 + 1, -2 * t3 + 3 * t2, t3 - 2 * t2 + t, t3 - t2], -1)  # (n, m, 4)
    return np.einsum("nmk,nk...->nm...", h, c)


def _hermite_d(c: np.ndarray, t: np.ndarray) -> np.ndarray:
    t2 = t * t
    h = np.stack([6 * t2 - 6 * t, -6 * t2 + 6 * t, 3 * t2 - 4 * t + 1, 3 * t2 - 2 * t], -1)
    return np.einsum("nmk,nk...->nm...", h, c)


def _hermite_dd_max(c: np.ndarray) -> np.ndarray:
    """Largest |c''| over t in [0, 1] (c'' is linear in t, so at an end)."""
    d0 = -6 * c[:, 0] + 6 * c[:, 1] - 4 * c[:, 2] - 2 * c[:, 3]
    d1 = 6 * c[:, 0] - 6 * c[:, 1] + 2 * c[:, 2] + 4 * c[:, 3]
    return np.maximum(np.linalg.norm(d0, axis=-1), np.linalg.norm(d1, axis=-1))


def tessellate(st: Strands, tol: float = TOL) -> Pieces:
    """Round-cone pieces within ``tol`` x radius of the true curve. A chord of a curve over a parameter step h
    strays from it by at most max|c''| h^2 / 8, so a span cut into k equal steps needs
    k >= sqrt(max|c''| / (8 tol r_min))."""
    geo, wid, cur, _ = _spans(st)
    rmin = np.maximum(np.minimum(wid[:, 0], wid[:, 1]), 1.0e-12)
    rmin = np.minimum(rmin, np.min(_hermite(wid, np.linspace(0, 1, 9)[None].repeat(len(wid), 0)), axis=1))
    rmin = np.maximum(rmin, 1.0e-3 * np.maximum(wid[:, 0], wid[:, 1]))
    k = np.ceil(np.sqrt(_hermite_dd_max(geo) / (8.0 * tol * rmin))).astype(np.int64)
    k = np.clip(k, 1, MAX_PIECES)
    out = {n: [] for n in ("pa", "pb", "ra", "rb", "ta", "tb", "curve", "key")}
    for kk in np.unique(k):
        sel = np.flatnonzero(k == kk)
        t = np.linspace(0.0, 1.0, kk + 1)[None].repeat(len(sel), 0)
        p = _hermite(geo[sel], t)  # (n, kk + 1, 3)
        r = np.maximum(_hermite(wid[sel], t), 1.0e-3 * np.maximum(wid[sel, :1], wid[sel, 1:2]))
        d = _hermite_d(geo[sel], t)
        dn = np.linalg.norm(d, axis=-1, keepdims=True)
        chord = np.concatenate([p[:, 1:] - p[:, :-1], p[:, -1:] - p[:, -2:-1]], 1)  # fallback where c' = 0
        cn = np.linalg.norm(chord, axis=-1, keepdims=True)
        tan = np.where(dn > 1e-12 * np.maximum(cn, 1e-30), d / np.maximum(dn, 1e-300), chord / np.maximum(cn, 1e-300))
        out["pa"].append(p[:, :-1].reshape(-1, 3))
        out["pb"].append(p[:, 1:].reshape(-1, 3))
        out["ra"].append(r[:, :-1].ravel())
        out["rb"].append(r[:, 1:].ravel())
        out["ta"].append(tan[:, :-1].reshape(-1, 3))
        out["tb"].append(tan[:, 1:].reshape(-1, 3))
        out["curve"].append(np.repeat(cur[sel], kk))
        out["key"].append((sel[:, None] * MAX_PIECES + np.arange(kk)[None]).ravel())  # span, then piece
    cat = {n: np.concatenate(v) for n, v in out.items()}
    order = np.argsort(cat.pop("key"), kind="stable")  # spans are in curve order: pieces run root to tip
    return Pieces(**{n: v[order] for n, v in cat.items()})


def curve_error(st: Strands, pc: Pieces, samples: int = 64) -> float:
    """Largest distance from the true curve to the pieces' axes, as a fraction of the local radius (a check of
    ``tessellate``'s bound, by dense sampling of the cubic)."""
    geo, wid, cur, _ = _spans(st)
    t = np.linspace(0.0, 1.0, samples)[None].repeat(len(geo), 0)
    p = _hermite(geo, t)
    r = _hermite(wid, t)
    worst = 0.0
    off = np.concatenate([[0], np.cumsum(np.bincount(pc.curve, minlength=len(st)))])
    for i in range(len(geo)):
        s = cur[i]
        a, b = pc.pa[off[s]:off[s + 1]], pc.pb[off[s]:off[s + 1]]
        ab = b - a
        q = p[i][:, None, :] - a[None]
        u = np.clip((q * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-300)[None], 0.0, 1.0)
        dist = np.linalg.norm(q - u[..., None] * ab[None], axis=-1).min(1)
        worst = max(worst, float((dist / np.maximum(r[i], 1e-300)).max()))
    return worst


# ------------------------------------------------------------------ the hair tool's curves


def read_hair_usda(path: str | Path, default_hair=DEFAULT_HAIR) -> Strands:
    """Round fibres from the hair tool's USD export (``orrunfx.hair.usd.write_hair_usda``, .usda text): its
    ``BasisCurves`` prim (cubic Catmull-Rom, pinned; ``widths`` = diameters per point; ``primvars:melanin`` and
    ``primvars:melanin_redness`` per curve). A simulated export renders its first time sample. Feathers and scales
    (the ``ribbons`` mesh) are not strands and are not read here."""
    text = Path(path).read_text(encoding="utf-8")
    m = re.search(r'def BasisCurves "[^"]*"[^{]*\{(.*?)\n    \}', text, re.S)
    if m is None:
        raise ValueError(f"{path}: no BasisCurves prim (not a hair export?)")
    body = m.group(1)

    def arr(name: str, required: bool = True):
        mm = re.search(rf"\b{re.escape(name)}\s*=\s*\[(.*?)\]", body, re.S)
        if mm is None:
            if name == "points":  # time samples: the first frame
                mt = re.search(r"points\.timeSamples\s*=\s*\{\s*[-\d.e+]+\s*:\s*\[(.*?)\]", body, re.S)
                if mt is not None:
                    return mt.group(1)
            if required:
                raise ValueError(f"{path}: BasisCurves has no {name}")
            return None
        return mm.group(1)

    def token(key: str):
        mm = re.search(rf'token {key} = "(\w+)"', body)
        return None if mm is None else mm.group(1)

    kind, basis, wrap = token("type"), token("basis"), token("wrap") or "nonperiodic"
    linear = kind == "linear"
    if not linear and (kind != "cubic" or basis != "catmullRom" or wrap != "pinned"):
        raise ValueError(f"{path}: BasisCurves type {kind!r} basis {basis!r} wrap {wrap!r}; Orrun Render reads the "
                         "hair tool's curves (cubic, catmullRom, pinned) or linear ones")
    if linear and wrap == "periodic":
        raise ValueError(f"{path}: closed (periodic) curves are not hair")
    counts = np.array([int(x) for x in arr("curveVertexCounts").replace(",", " ").split()], np.int64)
    pts = np.array([float(x) for x in re.sub(r"[(),]", " ", arr("points")).split()], np.float64).reshape(-1, 3)
    widths = np.array([float(x) for x in arr("widths").replace(",", " ").split()], np.float64)
    hair = np.tile(np.asarray(default_hair, np.float64), (len(counts), 1))
    mel = arr("primvars:melanin", False)
    red = arr("primvars:melanin_redness", False)
    if mel is not None:
        hair[:, 0] = [float(x) for x in mel.replace(",", " ").split()]
    if red is not None:
        hair[:, 1] = [float(x) for x in red.replace(",", " ").split()]
    return Strands(pts, counts, widths, hair, "linear" if linear else "catmull_rom", Path(path).stem)


# ------------------------------------------------------------------ Warp


@wp.struct
class StrandTree:
    """The scene's strand pieces in one BVH, carried by the splat tree to every trace and shadow ray."""
    bvh: wp.uint64
    n: int  # pieces (0 = no strands)
    pa: wp.array(dtype=wp.vec3)
    pb: wp.array(dtype=wp.vec3)
    rr: wp.array(dtype=wp.vec2)  # radius at pa, pb
    ta: wp.array(dtype=wp.vec3)  # the curve's unit tangent at pa, pb
    tb: wp.array(dtype=wp.vec3)
    curve: wp.array(dtype=int)
    cobj: wp.array(dtype=int)  # per curve: its strand set (the scene's ``strands`` index, for object ids)
    hair: wp.array(dtype=wp.vec4)  # per curve: absorption per unit radius (RGB), roughness
    hair2: wp.array(dtype=wp.vec3)  # per curve: eumelanin, pheomelanin, cuticle tilt (degrees)


@wp.struct
class StrandHit:
    t: float
    seg: int  # piece, -1 = none
    normal: wp.vec3  # outward surface normal
    tangent: wp.vec3  # the curve's tangent (root to tip)
    radius: float  # the fibre's radius at the hit


@wp.func
def round_cone_sdf(x: wp.vec3, pa: wp.vec3, pb: wp.vec3, ra: float, rb: float) -> float:
    """Signed distance to the round cone (Quilez's exact form)."""
    ba = pb - pa
    l2 = wp.dot(ba, ba)
    rr = ra - rb
    a2 = l2 - rr * rr
    if l2 <= 0.0 or a2 <= 0.0:
        return wp.min(wp.length(x - pa) - ra, wp.length(x - pb) - rb)
    il2 = 1.0 / l2
    pa_ = x - pa
    y = wp.dot(pa_, ba)
    z = y - l2
    xv = pa_ * l2 - ba * y
    x2 = wp.dot(xv, xv)
    y2 = y * y * l2
    z2 = z * z * l2
    k = wp.sign(rr) * rr * rr * x2
    if wp.sign(z) * a2 * z2 > k:
        return wp.sqrt(x2 + z2) * il2 - rb
    if wp.sign(y) * a2 * y2 < k:
        return wp.sqrt(x2 + y2) * il2 - ra
    return (wp.sqrt(x2 * a2 * il2) + y * rr) * il2 - ra


@wp.func
def round_cone_hit(o: wp.vec3, d: wp.vec3, pa: wp.vec3, pb: wp.vec3, ra: float, rb: float) -> wp.vec4:
    """Entering hit of a unit-direction ray with the round cone (spheres ra at pa, rb at pb and the cone tangent
    to both): (t, outward normal); t < 0 for a miss or when the ray starts inside. The ray is first moved to
    the point nearest the piece's middle, so the quadratic keeps its precision for fibres far thinner than
    their distance to the ray's origin."""
    mid = 0.5 * (pa + pb)
    reach = 0.5 * wp.length(pb - pa) + wp.max(ra, rb)
    if wp.length_sq(o - mid) <= reach * reach:  # near enough for the distance to be exact in float32
        if round_cone_sdf(o, pa, pb, ra, rb) <= 0.0:
            return wp.vec4(-1.0, 0.0, 0.0, 0.0)  # starts inside: a convex piece can't be entered
    t0 = wp.dot(mid - o, d)
    oo = o + t0 * d
    ba = pb - pa
    oa = oo - pa
    ob = oo - pb
    rr = ra - rb
    m0 = wp.dot(ba, ba)
    m1 = wp.dot(ba, oa)
    m2 = wp.dot(ba, d)
    m3 = wp.dot(d, oa)
    m5 = wp.dot(oa, oa)
    m6 = wp.dot(ob, d)
    m7 = wp.dot(ob, ob)
    d2 = m0 - rr * rr
    nrm = wp.vec3(0.0)
    if d2 > 1.0e-12 * m0 and m0 > 0.0:
        k2 = d2 - m2 * m2
        k1 = d2 * m3 - m1 * m2 + m2 * rr * ra
        k0 = d2 * m5 - m1 * m1 + m1 * rr * ra * 2.0 - m0 * ra * ra
        if wp.abs(k2) > 1.0e-12 * d2:  # k2 < 0: the ray is steeper than the cone (iq: same roots)
            h = k1 * k1 - k0 * k2
            if h < 0.0:
                return wp.vec4(-1.0, 0.0, 0.0, 0.0)
            t = (-wp.sqrt(h) - k1) / k2
            y = m1 - ra * rr + t * m2
            if y > 0.0 and y < d2:
                n = d2 * (oa + t * d) - ba * y
                ln = wp.length(n)
                if ln > 0.0:
                    nrm = n / ln
                else:
                    nrm = -d
                if t + t0 > 0.0:
                    return wp.vec4(t + t0, nrm[0], nrm[1], nrm[2])
                # the side is entered behind the origin: it starts inside (or past) the piece, which is convex
                return wp.vec4(-1.0, 0.0, 0.0, 0.0)
    # the end spheres
    h1 = m3 * m3 - m5 + ra * ra
    h2 = m6 * m6 - m7 + rb * rb
    tb = float(1.0e30)
    if h1 > 0.0:
        t = -m3 - wp.sqrt(h1)
        if t + t0 > 0.0:
            tb = t
            nrm = (oa + t * d) / ra
    if h2 > 0.0:
        t = -m6 - wp.sqrt(h2)
        if t + t0 > 0.0 and t < tb:
            tb = t
            nrm = (ob + t * d) / rb
    if tb < 1.0e29:
        # a sphere hit inside the cone's side is not on the surface (the side's own root was rejected above)
        return wp.vec4(tb + t0, nrm[0], nrm[1], nrm[2])
    return wp.vec4(-1.0, 0.0, 0.0, 0.0)


@wp.func
def piece_inside(st: StrandTree, seg: int, x: wp.vec3) -> int:
    """Is x inside (or on) piece ``seg``? Rays that leave a strand skip hits there (see the module doc)."""
    rr = st.rr[seg]
    if round_cone_sdf(x, st.pa[seg], st.pb[seg], rr[0], rr[1]) < INSIDE_SLACK * wp.max(rr[0], rr[1]):
        return 1
    return 0


@wp.func
def piece_frame(st: StrandTree, seg: int, x: wp.vec3) -> wp.vec4:
    """The curve's tangent at x (interpolated across the piece) and the radius there."""
    pa = st.pa[seg]
    ba = st.pb[seg] - pa
    s = wp.clamp(wp.dot(x - pa, ba) / wp.max(wp.dot(ba, ba), 1.0e-30), 0.0, 1.0)
    t = (1.0 - s) * st.ta[seg] + s * st.tb[seg]
    if wp.length_sq(t) < 1.0e-20:
        t = ba
    t = wp.normalize(t)
    rr = st.rr[seg]
    return wp.vec4(t[0], t[1], t[2], (1.0 - s) * rr[0] + s * rr[1])


@wp.func
def strand_trace(st: StrandTree, o: wp.vec3, d: wp.vec3, tmax: float, skip_seg: int) -> StrandHit:
    """Nearest entering strand hit before ``tmax``. ``skip_seg`` is the piece the ray leaves (-1: none): hits
    inside it are skipped, so a fibre never catches its own transmitted light at a joint."""
    sh = StrandHit()
    sh.t = tmax
    sh.seg = -1
    if st.n == 0:
        return sh
    q = wp.bvh_query_ray(st.bvh, o, d)
    i = int(0)
    while wp.bvh_query_next(q, i, sh.t):
        rr = st.rr[i]
        r = round_cone_hit(o, d, st.pa[i], st.pb[i], rr[0], rr[1])
        if r[0] > 0.0 and (r[0] < sh.t or (r[0] == sh.t and i < sh.seg)):
            if skip_seg >= 0:
                if piece_inside(st, skip_seg, o + r[0] * d) == 1:
                    continue
            sh.t = r[0]
            sh.seg = i
            sh.normal = wp.vec3(r[1], r[2], r[3])
    if sh.seg >= 0:
        fr = piece_frame(st, sh.seg, o + sh.t * d)
        sh.tangent = wp.vec3(fr[0], fr[1], fr[2])
        sh.radius = fr[3]
    return sh


@wp.func
def strand_blocks(st: StrandTree, o: wp.vec3, d: wp.vec3, dist: float, skip_seg: int) -> int:
    """Any strand hit before ``dist`` (shadow rays: a fibre is opaque to them, as in Cycles; its transmission is
    the BSDF's TT lobe, found by path tracing)."""
    if st.n == 0:
        return 0
    q = wp.bvh_query_ray(st.bvh, o, d)
    i = int(0)
    while wp.bvh_query_next(q, i, dist):
        rr = st.rr[i]
        r = round_cone_hit(o, d, st.pa[i], st.pb[i], rr[0], rr[1])
        if r[0] > 0.0 and r[0] < dist:
            if skip_seg >= 0:
                if piece_inside(st, skip_seg, o + r[0] * d) == 1:
                    continue
            return 1
    return 0


class StrandUpload:
    """The scene's strands on the device: pieces, their BVH and per-curve pigment (``StrandTree``)."""

    def __init__(self, strands: list[Strands], device, tol: float = TOL):
        dev = device
        self.n_curves = sum(len(s) for s in strands)
        parts = [tessellate(s, tol) for s in strands]
        if parts:
            base = np.cumsum([0] + [len(s) for s in strands[:-1]])
            pc = Pieces(*(np.concatenate([getattr(p, n) for p in parts]) for n in
                          ("pa", "pb", "ra", "rb", "ta", "tb")),
                        np.concatenate([p.curve + b for p, b in zip(parts, base, strict=True)]))
            hair = np.concatenate([s.hair for s in strands])
            cobj = np.concatenate([np.full(len(s), i) for i, s in enumerate(strands)])
        else:
            z = np.zeros((1, 3))
            pc = Pieces(z + 1e30, z + 1e30, np.ones(1), np.ones(1), z, z, np.zeros(1, np.int64))
            hair = np.tile(np.asarray(DEFAULT_HAIR), (1, 1))
            cobj = np.zeros(1)
        self.pieces = pc
        self.n = len(pc) if parts else 0
        f32 = np.float32
        self._pa = wp.array(pc.pa.astype(f32), dtype=wp.vec3, device=dev)
        self._pb = wp.array(pc.pb.astype(f32), dtype=wp.vec3, device=dev)
        lo, hi = pc.boxes()
        self._lo = wp.array(lo.astype(f32), dtype=wp.vec3, device=dev)
        self._hi = wp.array(hi.astype(f32), dtype=wp.vec3, device=dev)
        self._bvh = wp.Bvh(self._lo, self._hi)
        sig = sigma_rgb(hair)
        pig = pigments(hair)
        t = StrandTree()
        t.bvh = self._bvh.id
        t.n = self.n
        t.pa = self._pa
        t.pb = self._pb
        t.rr = wp.array(np.column_stack([pc.ra, pc.rb]).astype(f32), dtype=wp.vec2, device=dev)
        t.ta = wp.array(pc.ta.astype(f32), dtype=wp.vec3, device=dev)
        t.tb = wp.array(pc.tb.astype(f32), dtype=wp.vec3, device=dev)
        t.curve = wp.array(pc.curve.astype(np.int32), dtype=int, device=dev)
        t.cobj = wp.array(cobj.astype(np.int32), dtype=int, device=dev)
        t.hair = wp.array(np.column_stack([sig, hair[:, 2]]).astype(f32), dtype=wp.vec4, device=dev)
        t.hair2 = wp.array(np.column_stack([pig, hair[:, 4]]).astype(f32), dtype=wp.vec3, device=dev)
        self.tree = t

    @property
    def nbytes(self) -> int:
        return self.n * (4 * 3 * 4 + 2 * 4 + 4 + 2 * 3 * 4)


# ------------------------------------------------------------------ vellus hair


def vellus(bricks, count: int, seed: int = 0, matrix=None, length=(0.6e-3, 1.8e-3), radius_root: float = 9.0e-6,
           radius_tip: float = 3.0e-6, lift_deg: float = 22.0, flow=(1.0, 0.0, 0.0), melanin: float = 0.12,
           redness: float = 0.35, roughness: float = 0.25, points: int = 6, region=None) -> Strands:
    """Fine body hair (vellus) grown on a field surface (``field.BrickSet``, placed by ``matrix``): ``count`` hairs
    10 to 20 microns thick (``radius_root`` tapering to ``radius_tip``) and ``length`` long, leaving the skin at
    ``lift_deg`` and lying down along ``flow`` (projected onto the skin) with a slight random curl, lightly
    pigmented. Roots are spread evenly over the surface (one per random surface cell, then projected onto the
    zero of the field). ``region(p) -> bool`` (world points) limits where roots may sit."""
    import warnings

    rng = np.random.default_rng(seed)
    A = np.eye(4) if matrix is None else np.asarray(matrix, np.float64)
    if A.shape == (3, 4):
        A = np.vstack([A, [0, 0, 0, 1]])
    lin = A[:3, :3]
    lv = bricks.levels[0]
    cell = bricks.cell_at(0)
    # surface cells: a sign change among a cell's eight corners (the apron gives every brick its 8^3 cells)
    ap = bricks.apron(0)  # [brick, x, y, z], 9^3
    lo_c = np.full((len(lv), 8, 8, 8), np.inf)
    hi_c = np.full((len(lv), 8, 8, 8), -np.inf)
    for k in range(8):
        dx, dy, dz = k & 1, (k >> 1) & 1, (k >> 2) & 1
        v = ap[:, dx:dx + 8, dy:dy + 8, dz:dz + 8]
        lo_c = np.minimum(lo_c, v)
        hi_c = np.maximum(hi_c, v)
    bi, xi, yi, zi = np.nonzero((lo_c < 0) & (hi_c > 0))
    base = bricks.origin + (lv.coord[bi].astype(np.float64) * 8 + np.column_stack([xi, yi, zi])) * cell
    if len(base) == 0:
        raise ValueError("vellus: the field has no surface to grow on")
    roots_l = []
    need = count
    tries = 0
    while need > 0 and tries < 20:
        pick = rng.integers(0, len(base), size=int(need * 1.5) + 16)
        p = base[pick] + rng.random((len(pick), 3)) * cell
        for _ in range(4):  # project onto the zero of the field
            dv = bricks.sample(p, 0)
            g = bricks.gradient(p, 0)
            g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            p = p - dv[:, None] * g
        ok = np.abs(bricks.sample(p, 0)) < 0.02 * cell
        p = p[ok]
        if region is not None and len(p):
            pw = p @ lin.T + A[:3, 3]
            p = p[np.asarray(region(pw), bool)]
        roots_l.append(p[:need])
        need -= len(roots_l[-1])
        tries += 1
    roots_l = np.concatenate(roots_l) if roots_l else np.zeros((0, 3))
    if len(roots_l) == 0:
        raise ValueError("vellus: found no surface to grow on (is the region empty?)")
    if len(roots_l) < count:
        warnings.warn(f"vellus: room for {len(roots_l)} of {count} hairs in the region", stacklevel=2)
    nrm_l = bricks.gradient(roots_l, 0)
    nrm = nrm_l @ np.linalg.inv(lin)  # normals go by the inverse transpose
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    roots = roots_l @ lin.T + A[:3, 3]
    n_h = len(roots)
    f = np.asarray(flow, np.float64)
    fl = f[None] - (nrm @ f)[:, None] * nrm
    bad = np.linalg.norm(fl, axis=1) < 1e-6
    fl[bad] = np.cross(nrm[bad], [0.0, 0.0, 1.0])
    fl /= np.maximum(np.linalg.norm(fl, axis=1, keepdims=True), 1e-12)
    side = np.cross(nrm, fl)
    yaw = rng.normal(0.0, math.radians(18.0), n_h)  # hairs fan around the flow
    fl, side = (np.cos(yaw)[:, None] * fl + np.sin(yaw)[:, None] * side,
                -np.sin(yaw)[:, None] * fl + np.cos(yaw)[:, None] * side)
    L = rng.uniform(length[0], length[1], n_h)
    lift0 = np.radians(lift_deg) * rng.uniform(0.7, 1.3, n_h)
    curl = rng.normal(0.0, 0.6, n_h)  # radians of sideways bend over the length
    u = np.linspace(0.0, 1.0, points)
    pts = np.zeros((n_h, points, 3))
    pts[:, 0] = roots
    pos = roots.copy()
    step = L / (points - 1)
    for j in range(1, points):
        a = lift0 * (1.0 - 0.85 * u[j - 1])  # lies down towards the tip
        c = curl * u[j - 1]
        dirv = (np.cos(a) * np.cos(c))[:, None] * fl + (np.cos(a) * np.sin(c))[:, None] * side + np.sin(a)[:, None] * nrm
        pos = pos + step[:, None] * dirv
        pts[:, j] = pos
    # keep every point above the skin by more than its radius (the field may curve away under a long hair)
    rad = radius_root + (radius_tip - radius_root) * u
    inv = np.linalg.inv(A)
    for j in range(1, points):
        pl = pts[:, j] @ inv[:3, :3].T + inv[:3, 3]
        dv = bricks.sample(pl, 0) * np.linalg.norm(lin[:, 0])
        low = dv < 1.5 * rad[j]
        if np.any(low):
            g = bricks.gradient(pl[low], 0) @ np.linalg.inv(lin)
            g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            pts[low, j] += (1.5 * rad[j] - dv[low])[:, None] * g
    # the root sits just inside the skin, so the hair grows out of it with no gap
    pts[:, 0] -= 0.5 * radius_root * nrm
    widths = np.tile(2.0 * rad, n_h)
    hair = np.tile([melanin, redness, roughness, roughness, 2.0], (n_h, 1))
    return Strands(pts.reshape(-1, 3), np.full(n_h, points), widths, hair, "catmull_rom", "vellus")
