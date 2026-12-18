# SPDX-License-Identifier: GPL-3.0-or-later
"""C2: a character's detail recipe, generated from its traits and anatomy (docs/characters/C2.md).

Skin relief finer than a store's cell is not stored as shape. Each skin store carries five recipe tile channels
and two lists in its meta, which Orrun Render turns into a displacement where a ray meets the skin
(``orrunrender.recipe``, the CPU reference; the format is docs/UNIFIED_FIELD.md "Skin and detail-recipe tile
channels"). Everything is a function of the rest position, so detail never swims when the body is posed.

=================  =====================================================================================
recipe              made from
=================  =====================================================================================
``ridge_phase``     friction ridges on palms, finger and thumb segments, fingertip pads and soles. Each ridge
                    *patch* is the distance to a few skeleton curves on the skin, divided by the ridge
                    breadth: the fingertip pad's pattern (arch, ulnar or radial loop, whorl) is picked per
                    finger from heritable tendencies, with its delta(s) where the curve systems meet; the
                    finger segments run across the finger; the palm follows its flexion creases. A
                    low-frequency warp keeps ridges from looking ruled. Patches meet only under creases.
``ridge_depth``     the friction-skin mask, shallower with age, zero under creases and at the nail margin
``pores``           sweat pores along ridge crests on friction skin; follicle openings elsewhere, density and
                    size by region (Otberg et al. 2004 for follicle densities), larger with age
``tension_dir``     Langer's lines: around each limb and finger segment, level on the head and trunk,
                    vertical on the lips; anisotropy by region and age
``relief``          the cross-hatched microrelief: depth and cell size by region and age, none on friction
                    skin (ridges replace it)
singular points     minutiae (ridge endings, forks) on the fingertip pads: Larkin and Fletcher's spiral phase
                    terms (s = +-1), placed by a seeded Poisson-disc draw
crease curves       flexion creases (finger joints, palm, wrist), the dorsal knuckle wrinkles over the finger
                    joints and the proximal nail fold: rest-space polylines with a depth and width profile
=================  =====================================================================================

``recipe_source`` builds the per-character parts once (pads, creases, minutiae, world space); ``generate`` gives
the channels' physical values at skin points; ``bake_recipe_tiles`` fits them into a store's tiles and writes the
singular points and creases that fall inside it into ``store.recipe`` (store-local).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..unified import bricks as B
from .regions import SIDES, Nail, nails, regions, smoothstep
from .skin_surface import FINGERS, CharacterSource, Probe, _unit

# the store format (docs/UNIFIED_FIELD.md; orrunrender.field_tiles.RECIPE): channel -> codec, scale, offset
RECIPE = {
    "ridge_phase": ("r32f", (1.0,), (0.0,)),
    "ridge_depth": ("bc4", (0.12 / 255,), (0.0,)),
    "pores": ("bc5", (600 / 255, 0.2 / 255), (0.0, 0.05)),
    "tension_dir": ("bc5", (2 / 255, 2 / 255), (-1.0, -1.0)),
    "relief": ("bc5", (0.1 / 255, 0.8 / 255), (0.0, 0.2)),
}
AXES = ((1, 2), (0, 2), (0, 1))  # in-tile axes of each facing axis (the U1 layout)
# texels across a brick face per channel, hero stores (0.25 mm cell, 2 mm brick) and the body (1 mm cell): the
# ridge phase needs the 0.25 mm texel; the slow channels are smooth over a millimetre
TILE_R = {
    "hero": {"ridge_phase": 8, "ridge_depth": 8, "pores": 4, "tension_dir": 4, "relief": 4},
    "body": {"ridge_phase": 8, "ridge_depth": 8, "pores": 4, "tension_dir": 4, "relief": 4},
}

RIDGE_DEPTH_MM = 0.07  # friction ridge height in a young adult (0.05-0.1 mm)
RIDGE_BREADTH_MM = 0.47  # crest to crest, adult (Ohler and Cummins; women ~0.43, men ~0.48)
MINUTIAE_PER_MM2 = 0.09  # about 25 on a fingertip pad
MINUTIA_SPACING_MM = 0.9
# finger pattern frequencies (Cummins and Midlo): whorl, ulnar loop, radial loop, arch
PATTERN_P = {
    "thumb": (0.45, 0.48, 0.02, 0.05),
    "index": (0.32, 0.33, 0.20, 0.15),
    "middle": (0.20, 0.71, 0.02, 0.07),
    "ring": (0.45, 0.50, 0.01, 0.04),
    "pinky": (0.15, 0.82, 0.00, 0.03),
}
PATTERNS = ("whorl", "ulnar_loop", "radial_loop", "arch")
# follicle openings per cm^2 and their size in mm, by region (Otberg et al. 2004; sizes clamped to the format's
# 0.05 mm floor); friction skin has sweat pores on the crests instead
FOLLICLES = {
    "default": (20.0, 0.055),
    "nose": (340.0, 0.17),
    "tzone": (290.0, 0.10),
    # the cheek's *visible* pores (Flament 2015, 5 groups x 4-6 ages, cheeks: 60-90 /cm^2 (Chinese 20-25), 0.16-0.22 mm^2
    # each in Caucasian, Indian and Japanese women, ~65 /cm^2 over the three; the format's size tops out at 0.25 mm,
    # so an 0.5 mm pore is held at it); Otberg's 200 /cm^2 follicle openings (0.11 mm) were sub-pixel in a close-up
    "cheek": (65.0, 0.22),
    "face": (180.0, 0.08),
    "hand": (25.0, 0.055),
    "upper_trunk": (30.0, 0.06),
}
# a crease's soft shoulders: the skin either side rolls down into the cleft over a band a few times its width
# (a cleft alone, 0.4 mm wide and steep-walled, read as a pencil line in film shots). Baked as a second, wide and
# shallow curve along each crease; the relief takes the deeper of the two, so the cleft itself is unchanged.
CREASE_SHOULDER = (0.3, 3.5)  # (depth, half width) as fractions of the crease's own
SWEAT = {"fingertip": (500.0, 0.09), "palm": (420.0, 0.085), "sole": (330.0, 0.09)}
# finger creases, (depth, half width) in mm: volar flexion creases and the dorsal knuckle wrinkles (the depth of the
# middle line of each bundle; the outer lines are shallower), and the proximal nail fold
CREASES = {
    "flex_distal": (0.30, 0.30),
    "flex_pip": (0.32, 0.28),
    "flex_base": (0.30, 0.30),
    "flex_mcp": (0.30, 0.30),
    "knuckle_pip": (0.13, 0.22),
    "knuckle_dip": (0.08, 0.22),
    "nail_fold": (0.12, 0.14),
}
# the friction ridges' unevenness (generate): depth x (patch_base + patch_amp x noise over patch_m metres), and short
# breaks where a ridge stops (depth x (1 - break_amp) over break_m, where the noise passes break_lo..break_hi)
RIDGE_LOOK = {"patch_base": 0.75, "patch_amp": 0.25, "patch_m": 0.003, "break_amp": 0.7, "break_m": 0.0005,
              "break_lo": 0.45, "break_hi": 0.75}
# microrelief (the furrow network between friction ridges; generate): furrow depth (mm) by region and age, the
# Worley cell size (mm), and how uneven both are over the skin (noise amplitudes over the sizes, in metres)
RELIEF_LOOK = {
    "depth": 0.022,
    "depth.old": 0.035,  # added at 80 (from 30)
    "depth.knuckle": 0.02,
    "depth.elbow_knee": 0.015,
    "depth.hand": 0.012,
    "depth.face": 0.012,
    "depth.face_old": 0.03,
    "depth.lips": 0.03,
    "depth.friction": 0.006,  # under the ridges
    "depth.nail_fold_cut": 0.75,  # share removed on the cuticle fold
    "cell": 0.7,
    "cell.hand": 0.55,
    "cell.face": 0.35,
    "cell.lips": 0.5,
    "cell.old": 0.3,  # x (1 + this) at 80
    "uneven.fine": 0.45,
    "uneven.fine_m": 0.0015,
    "uneven.coarse": 0.2,
    "uneven.coarse_m": 0.004,
    "uneven.min": 0.3,
    "uneven.max": 1.8,
    "cell_vary": 0.3,
    "cell_vary_m": 0.003,
    # Langer's-line anisotropy of the cells (0 round .. 1 drawn out to twice as long; tension())
    "aniso": 0.3,
    "aniso.knuckle": 0.4,
    "aniso.lips": 0.6,
    "aniso.old": 0.3,  # with age on the face and hands
    "aniso.hand": 0.2,
    "pore_size.old": 0.4,  # follicle openings x (1 + this) at 80
}


# -- small helpers ---------------------------------------------------------------------------------------------------
def _hash(c: np.ndarray, seed: int) -> np.ndarray:
    """(m, 3) integer lattice points -> (m,) floats in [0, 1)."""
    c = np.asarray(c, np.int64).astype(np.uint64) & np.uint64(0xFFFFFFFF)
    h = (
        c[:, 0] * np.uint64(73856093)
        ^ c[:, 1] * np.uint64(19349663)
        ^ c[:, 2] * np.uint64(83492791)
        ^ np.uint64(seed & 0xFFFFFFFF)
    ) & np.uint64(0xFFFFFFFF)
    for m in (0x85EBCA6B, 0xC2B2AE35):
        h ^= h >> np.uint64(16)
        h = (h * np.uint64(m)) & np.uint64(0xFFFFFFFF)
    h ^= h >> np.uint64(16)
    return (h >> np.uint64(8)).astype(np.float64) / 16777216.0


def value_noise(p: np.ndarray, scale: float, seed: int) -> np.ndarray:
    """Smooth value noise in [-1, 1] at points ``p`` (same units as ``scale``, the feature size)."""
    q = np.asarray(p, np.float64) / scale
    c = np.floor(q).astype(np.int64)
    t = q - c
    t = t * t * (3 - 2 * t)
    out = np.zeros(len(q))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (
                    (t[:, 0] if dx else 1 - t[:, 0])
                    * (t[:, 1] if dy else 1 - t[:, 1])
                    * (t[:, 2] if dz else 1 - t[:, 2])
                )
                out += w * _hash(c + np.array([dx, dy, dz]), seed)
    return out * 2 - 1


def warp(p: np.ndarray, amp: float, scale: float, seed: int) -> np.ndarray:
    return p + amp * np.stack([value_noise(p, scale, seed + k) for k in range(3)], 1)


def _trait(src: CharacterSource, name: str, default: float) -> float:
    v = src.traits.get(name)
    return default if v is None else float(np.asarray(v).reshape(-1)[0])


def ray_skin(src: CharacterSource, origins: np.ndarray, dirs: np.ndarray, tmax: float = 0.1):
    """First skin hits of rays (float64 BVH: face and barycentrics): (points, face, barycentrics, hit mask)."""
    md = src.distance
    o = np.asarray(origins, np.float64).reshape(-1, 3)
    d = np.asarray(dirs, np.float64).reshape(-1, 3)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    t, face, bary = md.ray(o, d, float(tmax))
    ok = t >= 0
    face = np.where(ok, face, 0)
    pts = np.einsum("mk,mkc->mc", bary, md.points[md.faces[face]])
    return pts, face, bary, ok


def on_skin(src: CharacterSource, probe_pts: np.ndarray, toward: np.ndarray | None = None) -> np.ndarray:
    """Skin points under probe points placed just outside the skin: the first hit of a ray from each probe toward
    ``toward`` (a point or one per probe), else the closest skin point. (The closest point of a faceted surface
    from outside snaps to its edges and corners, so curves are cast, not snapped.)"""
    p = np.asarray(probe_pts, np.float64).reshape(-1, 3)
    cp, _f, _b = src.distance.closest(p)
    if toward is None:
        toward = cp
    d = np.broadcast_to(np.asarray(toward, np.float64), p.shape) - p
    hit, _f, _b, ok = ray_skin(src, p, d)
    return np.where(ok[:, None], hit, cp)


def resample(line: np.ndarray, step: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(np.ceil(s[-1] / step)) + 1, 2)
    q = np.linspace(0, s[-1], n)
    return np.stack([np.interp(q, s, line[:, k]) for k in range(3)], 1)


class Skeleton:
    """Distance (metres) to a set of polylines sampled densely (the nearest sample: within step / 2)."""

    def __init__(self, lines: list[np.ndarray], step: float = 2e-5, unroll=None):
        from scipy.spatial import KDTree

        pts = np.concatenate([resample(np.asarray(ln, np.float64), step) for ln in lines if len(ln)])
        self.unroll = unroll  # points -> a flattened copy of the skin, where straight distances run along it
        self.tree = KDTree(pts if unroll is None else unroll(pts))

    def __call__(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, np.float64)
        return self.tree.query(p if self.unroll is None else self.unroll(p), k=1)[0]


def _tip_unroll(src, f: Finger):
    """A fingertip rolled out flat: the distance to the pad's skeleton curves is taken straight through space,
    and around the tip that is through the finger (the nail margin on the back is the same distance from the
    whole end of the finger, so ridges there would come out many times too broad). The end of the finger, from
    the centre of its rounded tip on, is unrolled about the axis across the finger: the pad stays as it is, the
    tip and the back follow on in the pad's plane at their distance along the skin."""
    a, b = f.joints[-2], f.joints[-1]
    u = _unit(b - a)
    w = _unit(f.back - u * (f.back @ u))
    v = np.cross(w, u)
    hit, _f, _b, ok = ray_skin(src, a[None], u[None], 0.06)
    tip = hit[0] if ok[0] else b
    c = tip - u * 0.006
    hit, _f, _b, ok = ray_skin(src, np.stack([c, c]), np.stack([-w, w]), 0.03)
    if not ok.all():
        return None
    rad = 0.5 * float(np.linalg.norm(hit[1] - hit[0]))
    c = 0.5 * (hit[0] + hit[1])
    c = c + u * ((tip - c) @ u - rad)

    def unroll(p):
        q = np.asarray(p, np.float64) - c
        x, y, z = q @ u, q @ v, q @ w
        ang = np.arctan2(np.maximum(x, 0.0), -z)  # 0 on the pad, a quarter turn at the tip, half on the back
        rho = np.hypot(np.maximum(x, 0.0), z)
        back = (x <= 0) & (z > 0)
        x2 = np.where(x > 0, rad * ang, np.where(back, np.pi * rad - x, x))
        z2 = np.where((x > 0) | back, -rho, z)
        return c + x2[:, None] * u + y[:, None] * v + z2[:, None] * w

    return unroll


# -- per-character parts ---------------------------------------------------------------------------------------------
@dataclass
class Crease:
    """A crease or fold as a rest-space polyline with its depth and half width (mm) at each point."""

    name: str
    points: np.ndarray
    depth_mm: np.ndarray
    width_mm: np.ndarray


@dataclass
class Finger:
    side: str
    name: str
    joints: list[np.ndarray]  # proximal joint of each segment, then the tip: [j1, j2, j3, tip] (thumb: [j2, j3, tip])
    radius: list[float]  # skin radius at each segment's middle
    back: np.ndarray  # out of the nail (the finger's dorsal direction)
    nail: Nail | None
    pattern: str = "ulnar_loop"
    core_t: float = 0.5


@dataclass
class Patch:
    """One friction-ridge patch: the skeleton whose distance, over the ridge breadth, is the phase."""

    name: str
    skeleton: Skeleton
    offset: float = 0.0  # cycles added (patches never share an edge outside a crease, so any offset is fine)


@dataclass
class RecipeSource:
    fingers: dict[tuple[str, str], Finger]
    creases: list[Crease]
    patches: dict[str, Patch]
    minutiae: np.ndarray  # (m, 7) world rows: position, normal, sign
    breadth_mm: float
    ridge_mm: float
    seed: int
    hands: dict = field(default_factory=dict)  # side -> (wrist, hand axes, palm normal, palm length, palm width)
    _crease_skel: tuple | None = None

    def crease_distance(self, p: np.ndarray) -> np.ndarray:
        """Distance (mm) to the nearest crease, minus its half width (<= 0 inside a crease)."""
        if not self.creases:
            return np.full(len(p), np.inf)
        if self._crease_skel is None:
            from scipy.spatial import KDTree

            pts = np.concatenate([resample(c.points, 5e-5) for c in self.creases])
            w = np.concatenate(
                [
                    np.interp(
                        np.linspace(0, 1, len(resample(c.points, 5e-5))), np.linspace(0, 1, len(c.width_mm)), c.width_mm
                    )
                    for c in self.creases
                ]
            )
            self._crease_skel = (KDTree(pts), w)
        tree, w = self._crease_skel
        d, i = tree.query(np.asarray(p, np.float64), k=1)
        return d * 1e3 - w[i]


def _fingers(src: CharacterSource, nail_list: list[Nail]) -> dict:
    out = {}
    by = {(nl.side, nl.finger): nl for nl in nail_list}
    for side in SIDES:
        if not src.has(f"{side}_wrist"):
            continue
        for fg in FINGERS:
            names = [f"{side}_{fg}{k}" for k in ((2, 3) if fg == "thumb" else (1, 2, 3))] + [f"{side}_{fg}_null"]
            if not all(src.has(n) for n in names):
                continue
            js = [src.joint(n) for n in names]
            rad = []
            for a, b in zip(js[:-1], js[1:], strict=True):  # the skin's furthest reach from the axis, mid-segment
                u = _unit(b - a)
                e = _unit(np.cross(u, [0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.cross(u, [1.0, 0.0, 0.0]))
                ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                dirs = np.cos(ang)[:, None] * e + np.sin(ang)[:, None] * np.cross(u, e)
                hit, _f, _b, ok = ray_skin(src, np.tile(0.5 * (a + b), (24, 1)), dirs, 0.03)
                reach = np.linalg.norm(hit - 0.5 * (a + b), axis=1)[ok]
                rad.append(float(reach.max()) if len(reach) else 0.008)
            nl = by.get((side, fg))
            back = nl.axes[2] if nl is not None else -src.palm_normal(side)
            out[(side, fg)] = Finger(side, fg, js, rad, back, nl)
    return out


def _ring(
    src,
    f: Finger,
    seg: int,
    t: float,
    a0: float,
    a1: float,
    bow: float = 0.0,
    step_deg: float = 4.0,
    shift: float = 0.0,
) -> np.ndarray:
    """Skin points around finger segment ``seg`` at fraction ``t`` (plus ``shift`` metres) along it, over angles
    a0..a1 (degrees, 0 = the volar centre line, positive toward the finger's +v side), bowed distally by ``bow``
    metres times cos^2 of the angle."""
    a, b = f.joints[seg], f.joints[seg + 1]
    u = _unit(b - a)
    w = _unit(f.back - u * (f.back @ u))
    v = np.cross(w, u)
    ang = np.radians(np.arange(a0, a1 + 1e-9, step_deg))
    c = a + (b - a) * t + u * shift
    out = c + u * (bow * np.cos(ang) ** 2)[:, None]
    r = f.radius[seg] + 0.003
    probe = out + (np.cos(ang)[:, None] * -w + np.sin(ang)[:, None] * v) * r
    return on_skin(src, probe, out)


def _taper(n: int, depth: float, ends: float = 0.25) -> np.ndarray:
    """A depth profile that fades to zero over the first and last ``ends`` of a curve."""
    s = np.linspace(0, 1, n)
    return depth * smoothstep(0.0, ends, s) * smoothstep(0.0, ends, 1 - s)


def _facing_run(src, pts: np.ndarray, facing: np.ndarray, min_dot: float) -> np.ndarray:
    """The longest stretch of a skin curve whose skin faces ``facing`` (normal . facing >= ``min_dot``): a ring
    cast round a finger's base or a palm line drawn on the hand's plane can reach round to the other side of the
    hand (the web, the thenar's edge), where a palm crease must not be drawn."""
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    md = src.distance
    _cp, face, _b = md.closest(pts)
    tri = md.points[md.faces[face]]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    ok = n @ np.asarray(facing, np.float64) >= min_dot
    best, run, start = (0, 0), 0, 0
    for k, v in enumerate(ok):
        run = run + 1 if v else 0
        if run == 1:
            start = k
        if run > best[1] - best[0]:
            best = (start, k + 1)
    return pts[best[0] : best[1]]


def _crease(name, pts, depth, width, src=None, facing=None, min_dot: float = 0.2) -> Crease | None:
    """A crease along a skin curve; with ``facing``, only its longest stretch on skin facing that way (None if
    under 2 mm is left)."""
    pts = np.asarray(pts, np.float64)
    if facing is not None:
        pts = _facing_run(src, pts, facing, min_dot)
        if len(pts) < 2 or np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() < 0.002:
            return None
    pts = resample(pts, 2e-4)
    if src is not None:
        pts = _snap(src, pts)
        # a point the snap could not bring onto the skin (a curve cast across a gap in the cage) would draw a
        # straight segment through the finger, a dark tick wherever it crosses the skin: keep the longest run on it
        on = np.abs(src.distance(pts)) < 0.25 * width * 1e-3
        pts = _longest_run(pts, on)
        if len(pts) < 2:
            return None
    return Crease(name, pts, _taper(len(pts), depth), np.full(len(pts), width))


def _snap(src, pts: np.ndarray, iters: int = 4) -> np.ndarray:
    """Points moved onto the skin's zero set (Newton steps along the distance's gradient). Curves are cast onto
    the cage mesh, and a smooth skin (a grown hand's field) can lie millimetres off it over the palm: a crease
    a few tenths of a millimetre wide then shows only where the two touch, as broken, stepped pieces."""
    p = np.asarray(pts, np.float64).copy()
    e = 5e-5
    for _ in range(iters):
        d = src.distance(p)
        g = np.stack([(src.distance(p + e * a) - src.distance(p - e * a)) / (2 * e) for a in np.eye(3)], 1)
        g2 = np.maximum((g * g).sum(1, keepdims=True), 1e-12)
        step = d[:, None] * g / g2
        # where the gradient nearly vanishes (between two sheets) a full Newton step throws the point centimetres
        step *= np.minimum(1.0, 1e-3 / np.maximum(np.linalg.norm(step, axis=1), 1e-12))[:, None]
        p -= step
    return p


def _longest_run(pts: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """The longest run of consecutive points of a polyline where ``ok`` holds."""
    best, start = (0, 0), None
    for k, o in enumerate(list(ok) + [False]):
        if o and start is None:
            start = k
        elif not o and start is not None:
            if k - start > best[1] - best[0]:
                best = (start, k)
            start = None
    return pts[best[0] : best[1]]


def _finger_creases(src, f: Finger) -> list[Crease]:
    """Flexion creases on the volar side (DIP 1 line, PIP 2, the finger's base 2; thumb IP 1, MCP 2), dorsal
    knuckle wrinkles over the PIP (4) and DIP (3), and the proximal nail fold."""
    out = []
    nm = f"{f.side}_{f.name}"
    span = (-80.0, 80.0)
    volar, dorsal = -f.back, f.back
    segs = len(f.joints) - 1
    dist = segs - 1  # the distal segment's index
    out.append(_crease(f"{nm}_flex_distal", _ring(src, f, dist, 0.0, *span), *CREASES["flex_distal"], src, volar))
    if segs == 3:
        for s in (-0.0007, 0.0007):
            out.append(_crease(f"{nm}_flex_pip", _ring(src, f, 1, 0.0, *span, shift=s), *CREASES["flex_pip"], src,
                               volar))
        for s in (-0.0008, 0.0008):
            out.append(_crease(f"{nm}_flex_base", _ring(src, f, 0, 0.38, -70, 70, shift=s), *CREASES["flex_base"],
                               src, volar))
    else:  # the thumb's MCP crease pair at its proximal joint
        for s in (0.0005, 0.0017):
            out.append(_crease(f"{nm}_flex_mcp", _ring(src, f, 0, 0.0, *span, shift=s), *CREASES["flex_mcp"], src,
                               volar))
    # dorsal knuckle wrinkles: slack skin over the extended joints, bowed toward the joint
    knuckles = ([(1, 4, 0.0009, *CREASES["knuckle_pip"])] if segs == 3 else []) + [
        (dist, 3, 0.0007, *CREASES["knuckle_dip"])]
    for seg, count, gap, depth, width in knuckles:
        for k in range(count):
            sh = (k - (count - 1) / 2) * gap
            line = _ring(src, f, seg, 0.0, 120.0, 240.0, bow=-0.0006 * (1 if k % 2 else 0.6), shift=sh)
            out.append(
                _crease(
                    f"{nm}_knuckle_{seg}_{k}", line, depth * (1 - 0.25 * abs(sh) / (gap * count)), width, src, dorsal
                )
            )
    out = [c for c in out if c is not None]
    if f.nail is not None:  # the proximal nail fold: the eponychium's edge around the plate's root and sides
        nl = f.nail
        th = np.radians(np.arange(100.0, 260.1, 4.0))
        hl, hw = nl.half
        c, s = np.cos(th), np.sin(th)
        sq = 1.0 / (np.abs(c) ** 4 + np.abs(s) ** 4) ** 0.25
        uu, vv = (hl + 0.0003) * c * sq, (hw + 0.0003) * s * sq
        pts = nl.centre + uu[:, None] * nl.axes[0] + vv[:, None] * nl.axes[1] + nl.axes[2][None] * 0.003
        fold = _crease(f"{nm}_nail_fold", on_skin(src, pts, pts - nl.axes[2][None] * 0.01), *CREASES["nail_fold"], src)
        if fold is not None:
            out.append(fold)
    return out


def _hand_info(src, side):
    o, ax = src.hand_frame(side)
    palm = src.palm_normal(side)
    lp = float(np.linalg.norm(src.joint(f"{side}_middle1") - o))
    wd = float(np.linalg.norm(src.joint(f"{side}_index1") - src.joint(f"{side}_pinky1")))
    return o, ax, palm, lp, wd


def _palm_point(src, side, X, Y):
    """The palm skin at (X, Y): the first hit of a ray from well above the palm straight down it (a probe 3 cm up
    could start inside the thick thenar and find the back of the hand)."""
    o, ax, palm, lp, wd = _hand_info(src, side)
    p = o + ax[0] * (X * lp) + ax[1] * (Y * wd)
    return on_skin(src, (p + palm * 0.1)[None], p[None])[0]


def _palm_line(src, side, ctrl):
    """A palm line through its (X, Y) control points: a smooth curve on the palm's plane (Catmull-Rom; straight runs
    between the points read as ruled cuts), dropped onto the skin from well above like ``_palm_point`` (a probe a
    centimetre off the plane misses the cupped palm and snaps to the cage's corners: steps in the line)."""
    o, ax, palm, lp, wd = _hand_info(src, side)
    c = np.asarray(ctrl, np.float64)
    c = np.vstack([2 * c[0] - c[1], c, 2 * c[-1] - c[-2]])
    xy = []
    for i in range(1, len(c) - 2):
        p0, p1, p2, p3 = c[i - 1], c[i], c[i + 1], c[i + 2]
        n = max(2, int(np.ceil(np.hypot(*((p2 - p1) * (lp, wd))) / 0.0005)))
        t = np.linspace(0.0, 1.0, n, endpoint=i == len(c) - 3)[:, None]
        xy.append(
            0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2 + (3 * p1 - p0 - 3 * p2 + p3) * t**3)
        )
    xy = np.vstack(xy)
    plane = o + ax[0] * (xy[:, :1] * lp) + ax[1] * (xy[:, 1:] * wd)
    return on_skin(src, plane + palm * 0.1, plane)


PALM_CREASES = {  # (X along the palm from the wrist / palm length, Y across / palm width, thumb side +)
    "distal_transverse": [(0.70, -0.60), (0.76, -0.25), (0.82, 0.05), (0.90, 0.22)],
    "proximal_transverse": [(0.66, 0.58), (0.62, 0.25), (0.56, -0.05), (0.52, -0.38)],
    "thenar": [(0.64, 0.56), (0.46, 0.30), (0.25, 0.20), (0.08, 0.08)],
    "wrist_1": [(-0.005, -0.50), (-0.005, 0.0), (-0.005, 0.50)],
    "wrist_2": [(-0.03, -0.45), (-0.03, 0.0), (-0.03, 0.45)],
}


def _palm_creases(src, side) -> list[Crease]:
    out = []
    for name, ctrl in PALM_CREASES.items():
        depth, width = (0.25, 0.30) if name.startswith("wrist") else (0.45, 0.40)
        c = _crease(f"{side}_palm_{name}", _palm_line(src, side, ctrl), depth, width, src, _hand_info(src, side)[2])
        if c is not None:
            out.append(c)
    return out


def _pick_patterns(src, fingers: dict, seed: int) -> None:
    """Each finger's pad pattern from the population frequencies, tilted by the heritable ``whorls`` and ``arches``
    tendencies; a member's own seed picks among them (identical twins differ in detail, not in tendency)."""
    wt = _trait(src, "whorls", 0.3) / 0.3
    at = _trait(src, "arches", 0.05) / 0.05
    rng = np.random.default_rng([seed & 0xFFFFFFFF, 0xF1A6])
    for (_side, fg), f in sorted(fingers.items()):
        p = np.array(PATTERN_P[fg], np.float64) * np.array([wt, 1.0, 1.0, at])
        p /= p.sum()
        f.pattern = PATTERNS[int(rng.choice(4, p=p))]
        f.core_t = float(rng.uniform(0.42, 0.58))


def _pad_skeleton(src, f: Finger, rng) -> list[np.ndarray]:
    """The distal pad's pattern as skeleton curves (the phase is the distance to their union): the distal
    flexion crease (the basal system), the nail margin (the marginal system that wraps the tip) and the core: a
    point or short bar (whorl), a bar from the core off one side of the pad (loop, opening to that side). An arch
    is the basal system alone, bowed."""
    dist = len(f.joints) - 2
    if f.pattern == "arch":
        return [_ring(src, f, dist, 0.0, -110, 110, bow=float(rng.uniform(0.0025, 0.004)), step_deg=2.0)]
    lines = [_ring(src, f, dist, 0.0, -110, 110, step_deg=2.0)]
    if f.nail is not None:  # the margin: around the plate's sides and free edge, on the skin
        nl = f.nail
        th = np.radians(np.arange(-80.0, 80.1, 3.0))
        hl, hw = nl.half
        c, s = np.cos(th), np.sin(th)
        sq = 1.0 / (np.abs(c) ** 4 + np.abs(s) ** 4) ** 0.25
        uu = (hl + nl.overhang * 0.5) * c * sq
        vv = (hw + 0.0004) * s * sq
        pts = nl.centre + uu[:, None] * nl.axes[0] + vv[:, None] * nl.axes[1] + nl.axes[2][None] * 0.003
        lines.append(on_skin(src, pts, pts - nl.axes[2][None] * 0.01))
    a, b = f.joints[dist], f.joints[dist + 1]
    if f.pattern == "whorl":  # a point, or a short bar along the finger (an elongated whorl)
        bar = float(rng.uniform(0.0, 0.0012))
        lines.append(
            np.concatenate(
                [
                    _ring(src, f, dist, f.core_t, 0.0, 0.0, shift=-bar / 2),
                    _ring(src, f, dist, f.core_t, 0.0, 0.0, shift=bar / 2),
                ]
            )
        )
    else:
        _o, ax, _palm, _lp, _wd = _hand_info(src, f.side)
        u = _unit(b - a)
        w = _unit(f.back - u * (f.back @ u))
        v = np.cross(w, u)
        thumb_side = np.sign(v @ ax[1]) or 1.0
        sign = -thumb_side if f.pattern == "ulnar_loop" else thumb_side
        if f.name == "thumb":  # the thumb's loops open the other way round the hand (its ulnar side faces the palm)
            sign = -sign
        n = 30
        angs = np.linspace(0.0, 115.0, n) * sign
        ts = f.core_t - np.linspace(0.0, 0.22, n) ** 1.3
        lines.append(
            np.concatenate(
                [_ring(src, f, dist, float(t), float(a_), float(a_)) for t, a_ in zip(ts, angs, strict=True)]
            )
        )
    return lines


def _minutiae(src, f: Finger, rng, exclude) -> np.ndarray:
    """Seeded minutiae on a fingertip pad (rows x, y, z, nx, ny, nz, s): a Poisson-disc draw over the pad's
    friction skin, away from the creases and the nail margin; signs alternate so far-off ridges stay put."""
    s = src.surface
    dist = len(f.joints) - 2
    a, b = f.joints[dist], f.joints[dist + 1]
    u = _unit(b - a)
    L = float(np.linalg.norm(b - a))
    tri = s.points[s.faces]
    cen = tri.mean(1)
    q = cen - a
    t = q @ u / L
    rad = np.linalg.norm(q - np.outer(q @ u, u), axis=1)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    nrm /= np.maximum(2 * area, 1e-20)[:, None]
    sel = (t > 0.1) & (t < 1.05) & (rad < f.radius[dist] * 1.2) & (nrm @ f.back < -0.15)
    if not sel.any():
        return np.zeros((0, 7))
    idx = np.nonzero(sel)[0]
    total_mm2 = float(area[idx].sum()) * 1e6
    want = int(round(total_mm2 * MINUTIAE_PER_MM2))
    k = max(want * 6, 50)
    pick = rng.choice(idx, size=k, p=area[idx] / area[idx].sum())
    r1, r2 = rng.random(k), rng.random(k)
    sq = np.sqrt(r1)
    bary = np.stack([1 - sq, sq * (1 - r2), sq * r2], 1)
    cand = np.einsum("mk,mkc->mc", bary, tri[pick])
    cand, _f, _b = src.distance.closest(cand)
    cand = _snap(src, cand)  # the closest point is on the cage mesh, which a grown hand's skin field can lie off
    ok = exclude(cand) > 0.8
    cand = cand[ok]
    chosen = []
    for p in cand:
        if len(chosen) >= want:
            break
        if all(np.linalg.norm(p - c) > MINUTIA_SPACING_MM * 1e-3 for c in chosen):
            chosen.append(p)
    if not chosen:
        return np.zeros((0, 7))
    pts = np.array(chosen)
    n = src.surface_normals(pts)
    sgn = np.where(np.arange(len(pts)) % 2 == 0, 1.0, -1.0)
    rng.shuffle(sgn)
    return np.concatenate([pts, n, sgn[:, None]], 1)


def recipe_source(src: CharacterSource, nail_list: list[Nail] | None = None) -> RecipeSource:
    """Everything a character's recipe is made from, in rest world space: fingers and their pad patterns, crease
    curves, ridge patches and minutiae. Depends on the member's traits, sliders and seed only."""
    nail_list = nails(src) if nail_list is None else nail_list
    seed = int(src.seed)
    age = float(src.modifiers.get("age", 30.0))
    sex = float(src.modifiers.get("sex", 0.0))
    growth = float(np.clip(0.55 + 0.45 * age / 16.0, 0.55, 1.0))  # ridges are laid down before birth and grow
    breadth = _trait(src, "ridge_breadth", RIDGE_BREADTH_MM) * (1.0 + 0.025 * sex) * growth
    ridge = RIDGE_DEPTH_MM * (1.0 - 0.35 * float(np.clip((age - 30.0) / 50.0, 0.0, 1.0)))
    fingers = _fingers(src, nail_list)
    _pick_patterns(src, fingers, seed)
    creases: list[Crease] = []
    hands = {}
    for side in SIDES:
        if src.has(f"{side}_wrist") and src.has(f"{side}_middle1"):
            creases += _palm_creases(src, side)
            hands[side] = _hand_info(src, side)
    for f in fingers.values():
        creases += _finger_creases(src, f)
    rs = RecipeSource(fingers, creases, {}, np.zeros((0, 7)), breadth, ridge, seed, hands)
    rng = np.random.default_rng([seed & 0xFFFFFFFF, 0xC2])
    for (side, fg), f in sorted(fingers.items()):
        nm = f"{side}_{fg}"
        rs.patches[f"{nm}_pad"] = Patch(f"{nm}_pad", Skeleton(_pad_skeleton(src, f, rng), unroll=_tip_unroll(src, f)))
        dist = len(f.joints) - 2
        for seg in range(dist):  # the proximal and middle segments: ridges across the finger, from the crease
            line = _ring(
                src,
                f,
                seg,
                0.38 if (seg == 0 and dist == 2) else 0.0,
                -110,
                110,
                bow=float(rng.uniform(0.0004, 0.0012)),
                step_deg=2.0,
            )
            rs.patches[f"{nm}_seg{seg}"] = Patch(f"{nm}_seg{seg}", Skeleton([line]))
    for side in hands:
        lines = [c.points for c in creases if c.name.startswith(f"{side}_palm_") and "wrist" not in c.name]
        lines.append(_palm_line(src, side, [(0.98, -0.55), (1.0, 0.0), (0.98, 0.5)]))  # the finger-base line
        rs.patches[f"{side}_palm"] = Patch(f"{side}_palm", Skeleton(lines))
    for side in SIDES:  # soles: ridges across the foot, arcs around the heel
        if src.has(f"{side}_foot") and src.has(f"{side}_ball"):
            heel, ball = src.joint(f"{side}_foot"), src.joint(f"{side}_ball")
            fwd = _unit((ball - heel) * np.array([1, 1, 0]))
            across = np.cross(fwd, [0, 0, 1.0])
            c = heel - fwd * 0.05
            ang = np.radians(np.arange(-60, 61, 3))
            arc = c + 0.06 * (np.cos(ang)[:, None] * fwd + np.sin(ang)[:, None] * across)
            arc[:, 2] = heel[2] - 0.2
            rs.patches[f"{side}_sole"] = Patch(f"{side}_sole", Skeleton([arc], step=2e-4))
    mins = []
    for (side, fg), f in sorted(fingers.items()):

        def exclude(p, f=f):
            return _ridge_mask(src, rs, p, src.surface_normals(p), only=f)

        mins.append(_minutiae(src, f, rng, exclude))
    rs.minutiae = np.concatenate(mins) if mins else np.zeros((0, 7))
    return rs


# -- ridge patches at skin points -----------------------------------------------------------------------------------
def _segment_of(rs: RecipeSource, p: np.ndarray, edge: bool = False):
    """For each point: the finger and segment it is on (finger key index, segment) or (-1, -1), and how far along
    the segment (t). A segment runs from the plane of its proximal crease ring (through its joint, square to it)
    to the next segment's, so neighbours share one boundary plane at each joint; points further than 1.2 times the
    skin's reach from the axis are on no segment."""
    keys = sorted(rs.fingers)
    best = np.full(len(p), np.inf)
    fi = np.full(len(p), -1)
    si = np.full(len(p), -1)
    tt = np.zeros(len(p))
    ed = np.zeros(len(p))
    for k, key in enumerate(keys):
        f = rs.fingers[key]
        last = len(f.joints) - 2
        us = [_unit(f.joints[s + 1] - f.joints[s]) for s in range(last + 1)]
        for s in range(last + 1):
            a, b = f.joints[s], f.joints[s + 1]
            L = float(np.linalg.norm(b - a))
            u = us[s]
            q = p - a
            t = q @ u / L
            r = np.linalg.norm(q - np.outer(q @ u, u), axis=1)
            lo = 0.38 if (s == 0 and last == 2) else 0.0
            ok = (t >= lo) & (r < 1.2 * f.radius[s]) & (r < best)
            far = (1.3 - t) * L if s == last else -((p - b) @ us[s + 1])
            ok &= far > 0
            best[ok] = r[ok]
            fi[ok], si[ok], tt[ok] = k, s, t[ok]
            ed[ok] = np.minimum((t[ok] - lo) * L, far[ok])
    return (keys, fi, si, tt, ed) if edge else (keys, fi, si, tt)


def _ridge_mask(src, rs: RecipeSource, p, n, w: dict | None = None, only: Finger | None = None) -> np.ndarray:
    """Friction skin (0..1): palms, the volar side of fingers and thumbs, the fingertip pad up to the nail margin,
    soles; zero within a crease and fading next to it, and fading out 0.1-0.6 mm before a finger segment's end
    planes (the ridge phase jumps there)."""
    p = np.asarray(p, np.float64)
    n = np.asarray(n, np.float64)
    keys, fi, si, _tt, edge = _segment_of(rs, p, edge=True)
    m = np.zeros(len(p))
    for k, key in enumerate(keys):
        f = rs.fingers[key]
        if only is not None and f is not only:
            continue
        on = fi == k
        if not on.any():
            continue
        # the ridges give way to the back's skin over a few millimetres, not along a line: a wide fade whose
        # edge wanders (value noise at 2 mm), so ridges peter out unevenly round the finger's sides
        from .skin_maps import value_noise

        wander = 0.12 * value_noise(p[on], 0.002, rs.seed, 31)
        volar = smoothstep(0.15, -0.45, n[on] @ f.back + wander)
        if f.nail is not None:
            # the ridges wrap over the fingertip up to the skin under the nail's free edge: the tip's own face
            # (looking along the finger, below the plate) is friction skin too
            q = f.nail.local(p[on])
            cap = smoothstep(0.3, 0.6, n[on] @ f.nail.axes[0]) * smoothstep(-0.001, -0.002, q[:, 2])
            volar = np.maximum(volar, cap * (q[:, 0] > 0))
            margin = f.nail.outline(p[on])  # metres outside the plate's outline (in its plane)
            near = np.abs(q[:, 1])
            # the margin is the plate's outline seen from above, so it only counts just under the plate: the pad
            # further down lies inside that outline too and keeps its ridges
            by_plate = (n[on] @ f.back > -0.6) & (near < f.nail.half[1] * 1.4)
            fade = 1.0 - (1.0 - smoothstep(0.0004, 0.0012, margin)) * smoothstep(-0.003, -0.0015, q[:, 2])
            volar = volar * np.where(by_plate, fade, 1.0)
        # each segment keeps its own phase, so its ridges end before the plane where the next one takes over
        m[on] = volar * smoothstep(0.0001, 0.0006, edge[on])
    if only is None:
        if w is None:
            w = regions(src, p, n)
        hand_palm = w["palm"] * (fi < 0)
        m = np.maximum(m, hand_palm)
        m = np.maximum(m, w["sole"])
    cd = rs.crease_distance(p)
    return m * smoothstep(0.05, 0.5, cd)


def ridge_phase(rs: RecipeSource, p: np.ndarray, w: dict) -> np.ndarray:
    """The ridge phase in cycles at skin points (store-independent; the singular points are added by the
    renderer): the distance to the point's patch skeleton over the ridge breadth, through a small warp."""
    keys, fi, si, _tt = _segment_of(rs, p)
    pw = warp(p, 0.00012, 0.0025, rs.seed + 11)
    out = np.zeros(len(p))
    done = np.zeros(len(p), bool)
    for k, key in enumerate(keys):
        f = rs.fingers[key]
        nm = f"{f.side}_{f.name}"
        for s in range(len(f.joints) - 1):
            on = (fi == k) & (si == s)
            if not on.any():
                continue
            pn = f"{nm}_pad" if s == len(f.joints) - 2 else f"{nm}_seg{s}"
            out[on] = rs.patches[pn].skeleton(pw[on]) * 1e3 / rs.breadth_mm
            done |= on
    for side in SIDES:
        for kind in ("palm", "sole"):
            pt = rs.patches.get(f"{side}_{kind}")
            if pt is None:
                continue
            o = rs.hands[side][0] if kind == "palm" else None
            if kind == "palm":
                on = ~done & (w["palm"] > 0) & (np.linalg.norm(p - o, axis=1) < 0.15)
            else:
                on = ~done & (w["sole"] > 0) & (np.sign(p[:, 0]) == np.sign(pt.skeleton.tree.data[0, 0]))
            if on.any():
                out[on] = pt.skeleton(pw[on]) * 1e3 / rs.breadth_mm
                done |= on
    return out


# -- the five channels -----------------------------------------------------------------------------------------------
BONES = (
    ("upleg", "lowleg"),
    ("lowleg", "foot"),
    ("foot", "ball"),
    ("uparm", "lowarm"),
    ("lowarm", "wrist"),
    ("wrist", "middle1"),
)


def _limb_axes(src: CharacterSource, p: np.ndarray):
    """The axis of the nearest limb or finger bone (unit) and whether a limb is near (else the body's vertical)."""
    segs = []
    for side in SIDES:
        for a, b in BONES:
            if src.has(f"{side}_{a}") and src.has(f"{side}_{b}"):
                segs.append((src.joint(f"{side}_{a}"), src.joint(f"{side}_{b}")))
        for fg in FINGERS:
            names = [f"{side}_{fg}{k}" for k in (1, 2, 3)] + [f"{side}_{fg}_null"]
            names = [n for n in names if src.has(n)]
            for a, b in zip(names[:-1], names[1:], strict=True):
                segs.append((src.joint(a), src.joint(b)))
    best = np.full(len(p), np.inf)
    axis = np.tile([0.0, 0.0, 1.0], (len(p), 1))
    for a, b in segs:
        u = b - a
        L2 = float(u @ u)
        t = np.clip((p - a) @ u / L2, 0, 1)
        d = np.linalg.norm(p - a - t[:, None] * u, axis=1)
        ok = d < best
        best[ok] = d[ok]
        axis[ok] = u / np.sqrt(L2)
    trunk = np.full(len(p), np.inf)
    for a, b in (("c_spine0", "c_neck"), ("c_neck", "c_head")):
        if src.has(a) and src.has(b):
            A, Bj = src.joint(a), src.joint(b)
            u = Bj - A
            t = np.clip((p - A) @ u / float(u @ u), 0, 1)
            trunk = np.minimum(trunk, np.linalg.norm(p - A - t[:, None] * u, axis=1))
    limb = best < np.minimum(trunk, 0.25)
    axis[~limb] = [0.0, 0.0, 1.0]
    return axis, limb


def tension(src: CharacterSource, p, n, w) -> tuple[np.ndarray, np.ndarray]:
    """Langer's lines as a unit tangent direction (m, 3) and anisotropy (m,): around limbs and fingers (the lines
    run across them), level on the head, neck and trunk, vertical on the lips."""
    axis, _limb = _limb_axes(src, p)
    t = np.cross(axis, n)
    lips = w["lips"] > 0.3
    t[lips] = np.cross(np.cross(n[lips], [0.0, 0.0, 1.0]), n[lips])
    bad = np.linalg.norm(t, axis=1) < 1e-6
    t[bad] = np.cross(n[bad], [1.0, 0.0, 0.0])
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    old = float(np.clip((float(src.modifiers.get("age", 30.0)) - 30.0) / 50.0, 0.0, 1.0))
    return t, anisotropy(w, old)


def anisotropy(w: dict, old: float) -> np.ndarray:
    """How far the microrelief cells are drawn out along Langer's lines (0..1), by region and age."""
    r = RELIEF_LOOK
    a = r["aniso"] + r["aniso.knuckle"] * w["knuckle"] + r["aniso.lips"] * w["lips"] + r["aniso.old"] * old * \
        np.maximum(w["face"], w["hand"])
    a = a + r["aniso.hand"] * w["hand"]  # the back of the fingers: rhombic cells drawn out across the finger
    return np.clip(a, 0.0, 1.0)


def _facing_vector(t: np.ndarray, a: np.ndarray, facing: np.ndarray) -> np.ndarray:
    """A tangent direction as the doubled-angle pair (cos 2A, sin 2A) x a in the facing's in-tile axes."""
    ax = np.array(AXES)[np.asarray(facing) // 2]
    rr = np.arange(len(t))
    x, y = t[rr, ax[:, 0]], t[rr, ax[:, 1]]
    ang = np.arctan2(y, x)
    return np.stack([np.cos(2 * ang), np.sin(2 * ang)], 1) * a[:, None]


def generate(src: CharacterSource, rs: RecipeSource, p, n: np.ndarray, facing: np.ndarray) -> dict:
    """Physical recipe values at skin points ``p`` (points or a ``Probe``) with outward normals ``n``; the tension
    direction is written in each point's tile ``facing``."""
    pr = p if isinstance(p, Probe) else src.probe(p)
    pts = pr.p
    n = np.asarray(n, np.float64)
    w = regions(src, pr, n, [f.nail for f in rs.fingers.values() if f.nail is not None])
    age = float(src.modifiers.get("age", 30.0))
    old = float(np.clip((age - 30.0) / 50.0, 0.0, 1.0))
    fr = _ridge_mask(src, rs, pts, n, w)
    phase = ridge_phase(rs, pts, w)
    depth = ridge_depth(pts, fr, rs.ridge_mm, rs.seed)
    dens, size = pore_values(w, fr, old)
    # Langer's lines
    t, a = tension(src, pts, n, w)
    tdir = _facing_vector(t, a, facing)
    rdep, rcell = relief_values(pts, w, fr, old, rs.seed)
    return {
        "ridge_phase": phase[:, None],
        "ridge_depth": depth[:, None],
        "pores": np.stack([dens, size], 1),
        "tension_dir": tdir,
        "relief": np.stack([np.clip(rdep, 0.0, 0.1), np.clip(rcell, 0.2, 1.0)], 1),
    }


# -- the recipe values from region weights (generate; also the relief fits, which pass made-up weights) ------------
def ridge_depth(pts: np.ndarray, fr: np.ndarray, ridge_mm: float, seed: int) -> np.ndarray:
    """Friction ridge depth (mm) at points ``pts`` (m) under the ridge mask ``fr``."""
    # real ridges are not one even depth: shallower and deeper patches (about 3 mm), and short breaks and dots
    # where a ridge stops and another starts (about 0.5 mm)
    from .skin_maps import value_noise

    g = RIDGE_LOOK
    patch = g["patch_base"] + g["patch_amp"] * value_noise(pts, g["patch_m"], seed, 32)
    breaks = 1.0 - g["break_amp"] * smoothstep(g["break_lo"], g["break_hi"], value_noise(pts, g["break_m"], seed, 33))
    return ridge_mm * fr * patch * breaks


def pore_values(w: dict, fr: np.ndarray, old: float) -> tuple[np.ndarray, np.ndarray]:
    """Pore density (per cm^2) and size (mm): sweat pores on friction skin, follicles elsewhere."""
    m0 = len(fr)
    dens = np.full(m0, FOLLICLES["default"][0])
    size = np.full(m0, FOLLICLES["default"][1])
    for reg in ("hand", "upper_trunk", "face", "cheek", "tzone", "nose"):
        m = w[reg] > 0.4
        dens[m], size[m] = FOLLICLES[reg]
    nofollicle = np.max(np.stack([w["lips"], w["scalp"], w["eyelid"], w["nail_bed"]]), 0) > 0.4
    dens[nofollicle] = 0.0
    size = size * (1.0 + RELIEF_LOOK["pore_size.old"] * old)
    tip = (w["fingertip"] > 0.3) & (fr > 0.2)
    sole = w["sole"] > 0.3
    for reg, m in (("palm", (fr > 0.2) & ~sole), ("sole", sole), ("fingertip", tip)):
        dens[m & (fr > 0.2)], size[m & (fr > 0.2)] = SWEAT[reg]
    return dens, size


def relief_values(pts: np.ndarray, w: dict, fr: np.ndarray, old: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Microrelief furrow depth (mm) and cell size (mm), unclipped: by region and age; friction skin has ridges
    instead."""
    from .skin_maps import value_noise

    r = RELIEF_LOOK
    rdep = r["depth"] + r["depth.old"] * old + r["depth.knuckle"] * w["knuckle"] + r["depth.elbow_knee"] * np.maximum(
        w["elbow"], w["knee"])
    rdep = np.where(w["hand"] > 0.4, rdep + r["depth.hand"], rdep)
    rdep = np.where(w["face"] > 0.4, r["depth.face"] + r["depth.face_old"] * old, rdep)
    rdep = np.where(w["lips"] > 0.4, r["depth.lips"], rdep)
    rdep = rdep * (1.0 - fr) + r["depth.friction"] * fr
    rdep = rdep * (1.0 - w["nail_bed"])  # the bed is smooth: under a clear plate its skin pebbling reads as raw flesh
    # the cuticle fold (eponychium) is thin, taut and shiny: pebbling on its 0.3 mm lip read as a stitched seam (round 15)
    rdep = rdep * (1.0 - r["depth.nail_fold_cut"] * w.get("nail_fold", 0.0))
    rcell = np.where(w["face"] > 0.4, r["cell.face"], np.where(w["hand"] > 0.4, r["cell.hand"], r["cell"])) * (
        1.0 + r["cell.old"] * old)
    rcell = np.where(w["lips"] > 0.4, r["cell.lips"], rcell)
    # real microrelief is uneven: deeper primary furrows in patches, cells growing and shrinking over millimetres.
    # One depth and size everywhere read as a stamped "cracked mud" pattern (round 11 judges)
    rdep = rdep * np.clip(
        1.0 + r["uneven.fine"] * value_noise(pts, r["uneven.fine_m"], seed, 40)
        + r["uneven.coarse"] * value_noise(pts, r["uneven.coarse_m"], seed, 41), r["uneven.min"],
        r["uneven.max"])
    rcell = rcell * (1.0 + r["cell_vary"] * value_noise(pts, r["cell_vary_m"], seed, 42))
    return rdep, rcell


# -- baking into a store ------------------------------------------------------------------------------------------
def channel(name: str, r: int) -> B.TileChannel:
    codec, scale, offset = RECIPE[name]
    default = (0.0,) * 3 if name != "tension_dir" else (127.5, 127.5, 0.0)
    if name == "relief":
        default = (0.0, 127.5, 0.0)
    return B.TileChannel(name, codec, r, "recipe", default, scale, offset)


def store_extras(rs: RecipeSource, xf: np.ndarray, box, keep=None) -> dict:
    """The minutiae and creases whose points fall in a store's local box (plus 2 mm), in store-local units;
    ``keep`` (world points -> bool) drops the rest (the body store leaves hero regions to the hero stores)."""
    from .stores import _inverse

    lo, hi = np.asarray(box[0]) - 0.002, np.asarray(box[1]) + 0.002
    out = {}
    m = rs.minutiae
    if len(m):
        loc = _inverse(xf, m[:, :3])
        nl = _inverse(xf, m[:, :3] + m[:, 3:6] * 1e-3) - loc
        nl /= np.linalg.norm(nl, axis=1, keepdims=True)
        sel = ((loc > lo) & (loc < hi)).all(1)
        if keep is not None:
            sel &= keep(m[:, :3])
        if sel.any():
            out["singular"] = np.concatenate([loc[sel], nl[sel], m[sel, 6:7]], 1)
    pts, dep, wid, start = [], [], [], []
    k = 0
    for c in rs.creases:
        loc = _inverse(xf, c.points)
        if not ((loc > lo) & (loc < hi)).all(1).any():
            continue
        if keep is not None and not keep(c.points).any():
            continue
        for fd, fw in ((1.0, 1.0), CREASE_SHOULDER):
            start.append(k)
            pts.append(loc)
            dep.append(c.depth_mm * fd)
            wid.append(c.width_mm * fw)
            k += len(loc)
    if pts:
        out["creases"] = {
            "points": np.concatenate(pts),
            "depth_mm": np.concatenate(dep),
            "width_mm": np.concatenate(wid),
            "start": np.asarray(start, np.int64),
        }
    return out


def bake_recipe_tiles(
    src: CharacterSource,
    rs: RecipeSource,
    store: B.BrickStore,
    xf,
    box,
    kind: str = "hero",
    keys: np.ndarray | None = None,
    keep=None,
    chunk: int = 4000,
) -> dict:
    """Generate a skin store's five recipe channels texel by texel, and put its minutiae and creases in
    ``store.recipe``. Each texel holds the recipe at its own surface point (``_tile_lines``), over the tile layout
    the store already has (its skin bake's: a facing the recipe alone added would read as the skin channels'
    default), so the renderer's bilinear read follows the generator to its interpolation error. A least-squares fit
    to surface samples (the skin channels' ``bake_tiles``) bends ridges whose phase turns half a cycle a texel, and
    its clamped-tile model differs from the renderer's read across brick borders. ``keys`` limits the re-bake to
    those level-0 bricks (the rest keep their tiles)."""
    from .stores import skin_samples

    rr = TILE_R[kind]
    bi, f = store.tile_layout()
    if not len(bi):  # no skin bake yet: lay tiles where the skin is, as the skin bake would
        smp = skin_samples(src, store, xf, box, B.BRICK * store.cell / max(rr.values()), keys)
        if len(smp.rel):
            ch = channel("ridge_depth", rr["ridge_depth"])
            store.bake_tiles(
                ch, smp.rel.astype(np.float64) + store.origin, smp.facing, np.zeros((len(smp.rel), 1), np.float32)
            )
        bi, f = store.tile_layout()
    if keys is not None:
        pick = np.isin(store.levels[0].key[bi], keys)
        bi, f = bi[pick], f[pick]
    out = {name: np.zeros((len(bi), rr[name] ** 2, len(RECIPE[name][1])), np.float32) for name in RECIPE}
    for r in sorted(set(rr.values())):
        names = [n for n in RECIPE if rr[n] == r]
        for c0 in range(0, len(bi), chunk):
            sl = slice(c0, c0 + chunk)
            pl = _tile_lines(store, bi[sl], f[sl], r).reshape(-1, 3)
            nl = store.normal(pl)
            w = _apply_xf(xf, pl)
            wn = nl @ np.asarray(xf, np.float64)[:, :3].T
            wn /= np.maximum(np.linalg.norm(wn, axis=1, keepdims=True), 1e-20)
            v = generate(src, rs, w, wn, np.repeat(f[sl], r * r))
            for name in names:
                out[name][sl] = channel(name, r).stored(v[name]).reshape(-1, r * r, out[name].shape[-1])
    for name in RECIPE:
        if len(bi):
            store.put_texels(channel(name, rr[name]), bi, f, out[name])
    store.recipe = store_extras(rs, xf, box, keep)
    return {
        "tiles": int(len(bi)),
        "singular": int(len(store.recipe.get("singular", ()))),
        "creases": int(len(store.recipe.get("creases", {}).get("start", ()))),
    }


def _apply_xf(xf: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.asarray(q, np.float64) @ np.asarray(xf, np.float64)[:, :3].T + np.asarray(xf, np.float64)[:, 3]


TILE_AXES = ((1, 2), (0, 2), (0, 1))  # a tile's in-plane (u, v) axes for each facing axis (docs/UNIFIED_FIELD.md)


def _tile_lines(store: B.BrickStore, bi: np.ndarray, f: np.ndarray, r: int, steps: int = 25) -> np.ndarray:
    """Where each texel centre's line along its tile's facing axis meets the surface (store-local, (t, r*r, 3)):
    the crossing facing the tile's way (inside to outside along +axis for a + facing) nearest the brick's middle,
    searched from half a brick before the brick to half a brick after it; the line's least |distance| point where
    it has no such crossing."""
    side = B.BRICK * store.cell
    lo = store.origin + store.levels[0].coord[bi].astype(np.float64) * side  # (t, 3)
    a = np.asarray(f, np.int64) // 2
    sgn = np.where(np.asarray(f) % 2 == 0, 1.0, -1.0)
    rows = np.arange(len(bi))
    ua = np.array([u for u, _ in TILE_AXES])[a]
    va = np.array([v for _, v in TILE_AXES])[a]
    k = (np.arange(r) + 0.5) / r * side
    ty, tx = np.meshgrid(k, k, indexing="ij")  # texel j * r + i: tx along u, ty along v
    base = np.repeat(lo[:, None, :], r * r, 1)
    base[rows, :, ua] += tx.ravel()[None]
    base[rows, :, va] += ty.ravel()[None]
    s = np.linspace(-0.5, 1.5, steps) * side
    line = np.repeat(base[:, :, None, :], steps, 2)  # (t, r*r, steps, 3)
    line[rows, :, :, a] += s[None, None, :]
    d = store.distance(line.reshape(-1, 3)).reshape(len(bi), r * r, steps)
    d = d * sgn[:, None, None]  # along the facing's own direction: inside (<0) then outside (>0)
    cross = (d[..., :-1] < 0) & (d[..., 1:] >= 0)
    mid = np.abs(np.arange(steps - 1) + 0.5 - (steps - 1) / 2)  # steps from the brick's middle
    score = np.where(cross, mid[None, None], np.inf)
    j = score.argmin(-1)
    has = np.isfinite(score.min(-1))
    d0 = np.take_along_axis(d, j[..., None], -1)[..., 0]
    d1 = np.take_along_axis(d, j[..., None] + 1, -1)[..., 0]
    t = np.clip(d0 / np.where(d0 - d1 == 0, -1.0, d0 - d1), 0.0, 1.0)
    at = np.where(has, s[j] + t * (s[1] - s[0]), s[np.abs(d).argmin(-1)])
    out = base.copy()
    out[rows, :, a] += at  # along each tile's own axis
    return out
