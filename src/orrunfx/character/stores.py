# SPDX-License-Identifier: GPL-3.0-or-later
"""C1: a character as brick stores (docs/characters/C1.md; plan "Photoreal humans on bricks").

A character is an assembly of rest-pose stores, each one cell size (U1), placed as instances of one assembly
store:

========================  ======  ====================================================================
part                       cell    holds
========================  ======  ====================================================================
``body``                   1 mm    the whole outer skin, skin tiles
``hand_l``, ``hand_r``     0.25    fingers, palm and nail beds to 2 cm past the wrist (hero, priority 1)
``face``                   0.25    face, ears, front of the neck, lips, eyelids (hero, priority 1)
``nails_l``, ``nails_r``   0.125   the ten nail plates (own material: ``nail``)
``eye_l/r_sclera/cornea``  0.1     eyeballs with the iris on the limbus plane, cornea caps
``teeth``, ``tongue``      0.25    from the anatomy body (own materials: ``enamel``, ``tongue``)
``deep``                   4 mm    muscle, bone and organs under the fat, with a ``tissue`` channel
``hand_deep_l/r``          1 mm    hand bones, superficial veins and nail beds as real geometry
========================  ======  ====================================================================

The skin parts bake from the exact distance to the member's smooth skin (``skin_surface``) and carry three
surface tile channels written by the skin generator (``skin_maps``): ``skin_epi`` and ``skin_derm`` (the
renderer's six biophysical values in physical units: ``f16`` on hero stores, ``bc6h`` on the body; BC6H misses the
dE 0.5 bar against f16 at nail folds and mark edges, so hero skin stays exact) and ``skin_surface`` (sebum, sweat, dryness; BC7). Seeded marks are a sparse paint layer ("marks") on
``skin_epi``. Hero parts are instances with priority 1 and a cover box, blended over the body across a 1 cm band
(``bricks`` format version 2), so camera rays meet one continuous skin. Deep tissue is only for subsurface walks.

``CharacterStores.update`` rebakes only the bricks a change touches: after a shape edit, the bricks within reach
of skin that moved; after a skin-trait edit, the skin tiles (no shape).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..unified import bricks as B
from ..unified.colour import Part as MeshPart
from ..unified.colour_quality import Tiles, raster
from .regions import SIDES, Nail, nails, smoothstep, veins
from .skin_maps import CHANNELS, SURFACE, generate, member_base
from .skin_surface import HAND_JOINTS, CharacterSource, _unit

CELLS = {"body": 0.001, "hero": 0.00025, "nails": 0.000125, "eye": 0.0001, "teeth": 0.00025, "tongue": 0.0005,
         "deep": 0.004, "hand_deep": 0.001}
TILE_R = {"body": 8, "hero": 8}  # texels across a brick face: 1 mm on the body, 0.25 mm (the cell) on hero stores
SKIN_CODEC = {"body": "bc6h", "hero": "f16"}
OVERLAP = 0.02  # a hero store reaches this far past its region (the plan's 2 cm band into the body store)
BLEND = 0.01  # across which the hero blends over the body
NAIL_THICK = 0.0005  # nail plate thickness (about 0.5 mm in adults)
NAIL_LIFT = 0.00015  # how far the plate's top stands above the surrounding skin
NAIL_SEAT = 0.00005  # how far inside the bed's outline the plate's edge stays
NAIL_GAP = 0.00005  # a hairline between plate and bed, so a ray leaving one never starts inside the other
NAIL_BAND = 2.0  # cells of stored distance each side of a nail plate (see nails_store)
NAIL_SIDE = 0.0004  # how far in from its outline the plate reaches full thickness
EYE_R = 0.012  # eyeball radius
CORNEA_R = 0.0078  # anterior corneal radius of curvature
CORNEA_RISE = 0.0025  # how far the corneal apex stands in front of the eyeball sphere
LIMBUS = 0.0059  # iris radius at the limbus
PUPIL = 0.0018
MATERIALS = {"skin": "skin", "nails": "nail", "sclera": "sclera", "cornea": "cornea", "teeth": "enamel",
             "tongue": "tongue", "deep": "tissue", "hand_deep": "tissue"}
TISSUE = {"fat": 0, "muscle": 1, "bone": 2, "organ": 3, "vein": 4, "nail_bed": 5}


@dataclass
class Part:
    """One store of a character: its ``kind`` and material, placement (``xf`` local-to-world 3x4) and, for hero
    stores, priority, cover box (local) and blend band."""

    name: str
    kind: str
    store: B.BrickStore
    xf: np.ndarray
    material: str
    priority: int = 0
    cover: np.ndarray | None = None
    band: float = 0.0
    bake_seconds: float = 0.0

    def manifest(self) -> dict:
        out = {"name": self.name, "kind": self.kind, "material": self.material, "cell": self.store.cell,
               "xf": np.asarray(self.xf, np.float64).round(9).tolist(), "priority": self.priority,
               "bricks": int(len(self.store.levels[0])) if self.store.levels else 0,
               "bake_seconds": round(self.bake_seconds, 2)}
        if self.cover is not None:
            out["cover"] = np.asarray(self.cover, np.float64).round(6).tolist()
            out["band"] = self.band
        return out


def frame_xf(origin, axes) -> np.ndarray:
    """Local-to-world 3x4 of a frame whose rows ``axes`` are its local x, y, z in world space."""
    xf = np.zeros((3, 4))
    xf[:, :3] = np.asarray(axes, np.float64).T
    xf[:, 3] = origin
    return xf


def _apply(xf: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.asarray(q, np.float64) @ xf[:, :3].T + xf[:, 3]


def _inverse(xf: np.ndarray, p: np.ndarray) -> np.ndarray:
    return (np.asarray(p, np.float64) - xf[:, 3]) @ xf[:, :3]  # rotations only: the inverse is the transpose


# -- hero regions ---------------------------------------------------------------------------------------------------
def hero_regions(src: CharacterSource) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each hero region's local frame (3x4 local-to-world) and cover box (2, 3) in that frame."""
    s = src.surface
    out = {}
    pr = src.probe(s.points, *_vertex_probe(src))
    for side in SIDES:
        if not src.has(f"{side}_wrist"):
            continue
        o, ax = src.hand_frame(side)
        xf = frame_xf(o, ax)
        w = src.group_weight(pr, HAND_JOINTS, side)
        q = _inverse(xf, s.points[w > 0.5])
        q = q[q[:, 0] > -0.005]  # from the wrist crease on
        lo, hi = q.min(0) - 0.004, q.max(0) + 0.004
        lo[0] = -OVERLAP - BLEND  # 2 cm past the wrist, plus the blend band
        out[f"hand_{side}"] = (xf, np.stack([lo, hi]))
    if src.has("c_head") and src.has("l_eye"):
        head = src.group_weight(pr, ("c_head", "c_jaw", "c_teeth", "c_tongue", "l_eye", "r_eye"))
        hp = s.points[head > 0.5]
        eye = src.joint("l_eye")
        neck = src.group_weight(pr, ("c_neck",))
        front_neck = s.points[(neck > 0.5) & (s.points[:, 1] < src.joint("c_neck")[1])]
        pts = np.concatenate([hp[hp[:, 2] < eye[2] + 0.05], front_neck])
        lo, hi = pts.min(0) - 0.004, pts.max(0) + 0.004
        hi[2] = eye[2] + 0.05 + BLEND  # the brow and forehead; the scalp stays on the body store
        hi[1] = min(hi[1], src.joint("c_head")[1] + 0.06)
        lo[2] = max(lo[2], src.joint("c_neck")[2] - 0.04)
        out["face"] = (frame_xf(np.zeros(3), np.eye(3)), np.stack([lo, hi]))
    return out


def _vertex_probe(src: CharacterSource):
    """Face and barycentrics that put a probe exactly on each surface point (its first face)."""
    s = src.surface
    face = np.zeros(len(s.points), np.int64)
    bary = np.zeros((len(s.points), 3))
    for k in (2, 1, 0):
        face[s.faces[:, k]] = np.arange(len(s.faces))
    corner = np.argmax(s.faces[face] == np.arange(len(s.points))[:, None], axis=1)
    bary[np.arange(len(face)), corner] = 1.0
    return face, bary


# -- skin stores ----------------------------------------------------------------------------------------------------
@dataclass
class SkinSamples:
    """Surface samples of one skin store: local points relative to the store origin, facing, world points,
    world normals and the probe (face, barycentrics on the smooth skin)."""

    rel: np.ndarray
    facing: np.ndarray
    world: np.ndarray
    normal: np.ndarray
    face: np.ndarray
    bary: np.ndarray


def skin_samples(src: CharacterSource, store: B.BrickStore, xf: np.ndarray, box, spacing: float,
                 keys: np.ndarray | None = None) -> SkinSamples:
    """An even grid of skin samples (``colour_quality.raster``) over the store's level-0 bricks (or only bricks
    with Morton ``keys``)."""
    s = src.surface
    lo, hi = (np.asarray(x, np.float64) for x in box)
    loc = _inverse(xf, s.points)
    pad = B.BRICK * store.cell
    cen = loc[s.faces].mean(1)
    tri = np.nonzero(((cen > lo - pad) & (cen < hi + pad)).all(1))[0]
    used, inv = np.unique(s.faces[tri], return_inverse=True)
    part = MeshPart(loc[used], inv.reshape(-1, 3), np.zeros((len(used), 2)), np.zeros((1, 1, 3), np.uint8))
    P, D, _C, T, W = raster([part], spacing, store.origin, where=True)
    if getattr(src.distance, "field", None) is not None:
        # a smooth skin field (the grown hand) lies up to millimetres off its posing cage: samples on the cage's
        # triangles fill the wrong bricks or none, and the unfilled texels draw the cage's edges as dark hairlines
        from .recipe_maps import _snap

        wp = _snap(src, _apply(xf, P.astype(np.float64) + store.origin), iters=3)
        P = (_inverse(xf, wp) - store.origin).astype(P.dtype)
    b = np.floor(P.astype(np.float64) / (B.BRICK * store.cell)).astype(np.int64)
    L0 = store.levels[0]
    bi = L0.find(b)
    keep = bi >= 0
    if keys is not None:
        keep &= np.isin(L0.key[np.maximum(bi, 0)], keys)
    P, D, T, W = P[keep], D[keep], T[keep], W[keep]
    face = tri[T]
    vn = src.vertex_normals[s.faces[face]]
    n = np.einsum("mk,mkc->mc", W, vn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    world = _apply(xf, P.astype(np.float64) + store.origin)
    return SkinSamples(P, (D % B.DIRS).astype(np.int64), world, n, face, W.astype(np.float64))


def skin_channels(base_skin, codec: str = "f16", r: int = 4) -> dict[str, B.TileChannel]:
    """The three skin tile channels with defaults from the member's body-average skin."""
    sk = base_skin
    return {
        "skin_epi": B.TileChannel("skin_epi", codec, r, "skin", (sk.melanin, sk.eumelanin, sk.epidermis_mm)),
        "skin_derm": B.TileChannel("skin_derm", codec, r, "skin", (sk.blood, sk.oxygenation, sk.scatter)),
        "skin_surface": B.TileChannel("skin_surface", "bc7", r, "linear", (38.0, 20.0, 38.0)),
    }


def _three(vals: np.ndarray) -> np.ndarray:
    """Tile fits work on three values a sample; one- and two-value channels are padded with zeros."""
    v = np.asarray(vals, np.float32).reshape(len(vals), -1)
    return np.concatenate([v, np.zeros((len(v), 3 - v.shape[1]), np.float32)], 1) if v.shape[1] < 3 else v


def _tile_values(ch: str, vals: np.ndarray) -> np.ndarray:
    return vals * 255.0 if ch == "skin_surface" else vals  # BC7 works in 0..255; skin values stay physical


def bake_skin_tiles(src: CharacterSource, store: B.BrickStore, xf, box, r: int, sun=None, nail_list=None,
                    vein_list=None, chunk: int = 400_000, codec: str = "f16") -> dict:
    """Generate and bake the skin tiles of a skin store, and its "marks" paint layer."""
    texel = B.BRICK * store.cell / r
    smp = skin_samples(src, store, xf, box, texel / 2 if r <= 4 else texel)
    base = np.zeros((len(smp.rel), len(SURFACE) + 6), np.float32)
    marked = np.zeros_like(base)
    marks = np.zeros(len(smp.rel), np.float32)
    for s0 in range(0, len(smp.rel), chunk):
        sl = slice(s0, s0 + chunk)
        v = generate(src, src.probe(smp.world[sl], smp.face[sl], smp.bary[sl]), smp.normal[sl], sun,
                     nail_list, vein_list)
        base[sl], marked[sl], marks[sl] = v.base, v.marked, v.marks
    chans = skin_channels(member_base(src), codec, r)
    from .skin_maps import NAMES

    pts = smp.rel.astype(np.float64) + store.origin
    for name, cols in CHANNELS.items():
        ch = chans[name]
        vals = _tile_values(name, base[:, [NAMES.index(c) for c in cols]])
        store.bake_tiles(ch, pts, smp.facing, vals)
    # marks: every sample of the bricks a mark touches, so the layer's tiles are whole
    out = {"samples": int(len(pts)), "marked_bricks": 0}
    hit = marks > 0.02
    store.layers = [ly for ly in store.layers if ly.name != "marks"]
    if hit.any():
        kb = np.floor(smp.rel.astype(np.float64) / (B.BRICK * store.cell)).astype(np.int64)
        keys = np.unique(B.morton(kb[hit]))
        sel = np.isin(B.morton(kb), keys)
        cols = [NAMES.index(c) for c in CHANNELS["skin_epi"]]
        store.paint("skin_epi", pts[sel], smp.facing[sel], marked[sel][:, cols], layer="marks")
        out["marked_bricks"] = int(len(keys))
    return out


NAIL_FOLD_R = 0.0003  # the fold lip: a rounded rim this thick along the plate root and sides (0.22 mm read thin)
NAIL_FOLD_IN = 0.0001  # how far inside the bed's outline the lip's centre lies (it laps over the plate's rim)


def smooth_min(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth minimum of two distances, blending over ``k``."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def nail_fold(nl: Nail, fit, p: np.ndarray, outline: np.ndarray) -> np.ndarray:
    """Distance to the nail fold's lip: a tube of radius ``NAIL_FOLD_R`` along the bed's outline (``NAIL_FOLD_IN``
    inside it), its centre at the plate's rim height over the fitted floor, so the skin rolls over the plate's root
    and sides as a fold with its own shadow, not a cream outline round a pit (round 13 judges). It fades out toward
    the bed's end, where the plate leaves the skin."""
    hgt = nail_bed_distance(nl, fit, p)  # height over the fitted floor
    c = NAIL_GAP + 0.5 * NAIL_THICK - 0.04e-3  # the rim's top (the plate thins to half there)
    u = nl.local(p)[:, 0] / nl.half[0]
    r = NAIL_FOLD_R * (1.0 - smoothstep(0.5, 0.9, u))
    return np.hypot(outline + NAIL_FOLD_IN, hgt - c) - r


def skin_distance(src: CharacterSource, name: str, xf: np.ndarray, nail_list=None):
    """The signed distance a skin store bakes (store-local points): the smooth skin, with the nail beds carved
    into a hand store's (the plate seated a plate's thickness minus its lift below the surrounding skin; baked in,
    not an offset layer, which would cost a second SDF per brick for a shape the nails define)."""
    side = name[-1] if name.startswith("hand_") else None
    mine = [nl for nl in (nail_list or []) if nl.side == side]
    fits: dict[int, object] = {}

    def dist(q):
        w = _apply(xf, np.asarray(q, np.float64))
        d = src.distance(w)
        if mine:
            depth = NAIL_THICK - NAIL_LIFT
            gs = [nail_groove(nl, w) for nl in mine]
            k = np.argmax(gs, axis=0)
            g = np.take_along_axis(np.stack(gs), k[None], 0)[0]
            d = d + g
            # under the plate the bed is the plate's own fitted floor (``nail_bed_fit``), not the skin carved by a
            # constant depth: the skin's lumps stand up to 1 mm above the smooth floor (the distal corners most) and
            # poked through the clear plate as skin-coloured specks (round 10)
            for i, nl in enumerate(mine):
                on = (k == i) & (g > 0.0)
                if not on.any():
                    continue
                if id(nl) not in fits:
                    fits[id(nl)] = nail_bed_fit(src, nl)
                t = g[on] / depth
                d[on] = (1.0 - t) * d[on] + t * nail_bed_distance(nl, fits[id(nl)], w[on])
            for nl in mine:  # the proximal and side folds: a rounded lip of skin lapping over the plate's rim
                o = nl.outline(w)
                q = nl.local(w)
                near = (np.abs(o) < NAIL_FOLD_R * 3) & (q[:, 2] > -nl.radius) & (q[:, 0] < 0.9 * nl.half[0])
                if not near.any():
                    continue
                if id(nl) not in fits:
                    fits[id(nl)] = nail_bed_fit(src, nl)
                d[near] = smooth_min(d[near], nail_fold(nl, fits[id(nl)], w[near], o[near]), NAIL_FOLD_R * 0.5)
        return d

    return dist


def skin_store(src: CharacterSource, name: str, cell: float, r: int, xf: np.ndarray, box, sun=None,
               nail_list=None, vein_list=None, codec: str = "f16", rs=None, keep=None) -> B.BrickStore:
    """A skin store baked from the smooth skin inside the local box ``box`` of frame ``xf``, with the C2 detail
    recipe when ``rs`` is given (``keep``: which world points' minutiae and creases this store carries)."""
    st = B.BrickStore.from_distance(skin_distance(src, name, xf, nail_list), box, cell, edges=None, name=name)
    bake_skin_tiles(src, st, xf, box, r, sun, nail_list, vein_list, codec=codec)
    if rs is not None:
        from .recipe_maps import bake_recipe_tiles

        bake_recipe_tiles(src, rs, st, xf, box, "hero" if name != "body" else "body", keep=keep)
    return st


# -- nails ----------------------------------------------------------------------------------------------------------
NAIL_RIDGE = 12e-6  # longitudinal ridge height: Ra about 7 um, in the upper half of 2-10 um measured (Oresajo 2016);
# at 6 um (Ra 4) the judges could not see them (round 14)


def nail_ridges(nl: Nail, q: np.ndarray) -> np.ndarray:
    """Height (metres) of the plate's faint longitudinal ridges at nail-local points ``q``: two ridge trains 0.37 and
    0.53 mm apart across the nail, wandering a little along it, ``NAIL_RIDGE`` high at most. They break the plate's
    highlight up the way real nails do (round 13 judges: a smooth plate's highlight read as a decal)."""
    u, v = q[:, 0] * 1e3, q[:, 1] * 1e3  # mm
    a = 2 * np.pi * v / 0.37 + 0.6 * np.sin(u / 2.3 + 0.7 * nl.half[1] * 1e3)
    b = 2 * np.pi * v / 0.53 + 1.3 + 0.4 * np.sin(u / 3.1)
    return NAIL_RIDGE * 0.5 * (1.0 + 0.6 * np.sin(a) + 0.4 * np.sin(b))


def nail_sdf(nl: Nail, p: np.ndarray, skin: np.ndarray | None = None, layer: str | None = None) -> np.ndarray:
    """The nail plate: a shell curved across the finger (about the finger's radius) and gently along it, its top
    ``NAIL_LIFT`` above the skin at the centre, ``NAIL_THICK`` thick, cut to the plate's outline; its root runs a
    third of the plate under the proximal fold, its free edge past the fingertip."""
    q = nl.local(p)
    rc = nl.radius * 1.15  # transverse arch a little flatter than the finger
    rl = 0.03  # longitudinal curvature
    z = q[:, 2] + q[:, 0] ** 2 / (2 * rl)
    rho = np.hypot(q[:, 1], z + rc)
    mid = rc + NAIL_LIFT - NAIL_THICK / 2
    shell = np.abs(rho - mid) - NAIL_THICK / 2
    hl, hw = nl.half
    u0 = -0.35 * hl  # the root under the fold
    ul = hl * 1.35 + nl.overhang
    uc = (q[:, 0] - (u0 + (ul - hl * 1.0) * 0.0)) / ul
    v = q[:, 1] / hw
    r = (np.abs(uc) ** 4 + np.abs(v) ** 4) ** 0.25
    outline = (r - 1.0) * min(ul, hw)
    upper = -(z + rc)  # the arch's upper half only: the shell's far side would be a second plate under the pad
    if skin is not None:
        # ``skin``: the bed's signed distance at ``p`` (the skin with the nail's groove carved, ``nail_skin``). The
        # plate is a layer NAIL_THICK thick lying NAIL_GAP over the bed, so it follows the finger's own curve and
        # fills the groove to its rim (an arch that curves differently sinks into the bed or leaves it bare), and
        # runs out past the bed's end by the free edge.
        # past the bed's end the free edge thins to half (its top stays flush with the plate's)
        past = q[:, 0] - hl  # > 0 past the bed's end
        # the free edge keeps the plate's thickness: halved, its white layer was a cell or two thin, and a sheet
        # that thin can't be sampled (both faces in one cell: a sawtooth rim)
        t = np.full(len(q), NAIL_THICK)
        uf = np.where(q[:, 0] > 0, np.maximum(q[:, 0] - (nl.overhang + NAIL_SEAT), 0.0), q[:, 0]) / hl
        # the free edge narrows as it runs out, as the fingertip under it does (full width it would stand off the
        # tip's falling sides as a flap)
        vf = v * (1.0 + 0.6 * np.clip(past / (nl.overhang + NAIL_SEAT), 0.0, 1.0))
        outline = ((np.abs(uf) ** 4 + np.abs(vf) ** 4) ** 0.25 - 1.0) * min(hl, hw) + NAIL_SEAT
        # the plate thins to half at its sides and root as it slides under the folds (a full-thickness side wall
        # is a dark slit along the fold in film shots; thinner than half, the rim is under two cells and breaks up
        # into dashes)
        side = 0.5 + 0.5 * smoothstep(0.0, NAIL_SIDE, -outline)
        lo = NAIL_GAP + NAIL_THICK - t  # the plate's underside
        hi = lo + t * side + nail_ridges(nl, q) * smoothstep(0.0, NAIL_SIDE, -outline)
        if layer == "bottom":
            # past the bed's end, the white edge: a layer as thick as the plate right under it, so it shows through
            # the clear plate and never stands out past it. (Split out of the plate's own thickness, the layers were
            # a cell or two thin and their rims sawed: a sheet that thin can't be sampled.)
            lo, hi = lo - NAIL_THICK, lo - NAIL_GAP
        sk = np.asarray(skin, np.float64)
        shell = np.abs(sk - (lo + hi) / 2) - (hi - lo) / 2
        if layer == "bottom":
            shell = np.maximum(shell, -past)
        # only the back's skin: past the tip, the read-back skin also has the pad's surface under the outline
        upper = np.maximum(upper, -(q[:, 2] + 0.5 * nl.radius))
    return np.maximum(np.maximum(shell, outline), upper)


def nail_skin(src: CharacterSource, nl: Nail, p: np.ndarray) -> np.ndarray:
    """The bed a plate lies on, for ``nail_sdf``: the skin's distance with this nail's groove carved, read straight
    back along the finger past the bed's end, so the free edge runs on forward instead of wrapping round the tip."""
    ahead = np.maximum(nl.local(p)[:, 0] - 0.9 * nl.half[0], 0.0)
    q = p - ahead[:, None] * nl.axes[0]
    return src.distance(q) + nail_groove(nl, q)


def nail_bed_fit(src: CharacterSource, nl: Nail, step: float = 0.00025, smooth: float = 1e-5):
    """The bed a plate lies on (``nail_skin``) as a smooth height over the nail's (along, across) plane: a bicubic
    smoothing spline (scipy ``RectBivariateSpline``, residual RMS about ``smooth`` metres) of the uncarved skin's
    height along the nail's out axis, on a ``step`` grid over the plate and its free edge, less the groove's depth.
    A layer offset from the skin field itself inherits its trilinear facets (1 mm), which a glossy plate shows as
    blocky highlights. (A single quadratic over the bed was 0.3 to 0.7 mm off it in places, deeper than the plate's
    gap: the plate sank into the bed in grey blobs.) Past the bed's end the skin is read straight back along the
    finger, as ``nail_skin`` does, so the free edge runs on forward."""
    from scipy.interpolate import RectBivariateSpline

    hl, hw = nl.half
    us = np.arange(-0.6 * hl, 1.5 * hl + nl.overhang + step, step)
    vs = np.linspace(-1.1 * hw, 1.1 * hw, int(np.ceil(2.2 * hw / step)) + 1)
    uu, vv = (x.ravel() for x in np.meshgrid(us, vs, indexing="ij"))
    a = nl.axes
    ahead = np.maximum(uu - 0.9 * hl, 0.0)[:, None] * a[0]
    z = np.zeros(len(uu))
    for _ in range(10):  # walk each probe along the out axis onto the skin (its normal is close to that axis there)
        p = nl.centre + uu[:, None] * a[0] + vv[:, None] * a[1] + z[:, None] * a[2]
        z -= np.clip(src.distance(p - ahead), -0.003, 0.003)
    h = z.reshape(len(us), len(vs)) - (NAIL_THICK - NAIL_LIFT)  # the groove's floor (``nail_groove``)
    return RectBivariateSpline(us, vs, h, s=h.size * smooth**2)


def nail_bed_distance(nl: Nail, fit, p: np.ndarray) -> np.ndarray:
    """Signed distance (first order) to the fitted bed of ``nail_bed_fit``, for ``nail_sdf``'s ``skin``. Off the
    fitted grid the bed is held at its edge's height (the plate's outline cuts well inside it)."""
    q = nl.local(p)
    (u0, u1), (v0, v1) = (fit.get_knots()[0][[0, -1]], fit.get_knots()[1][[0, -1]])
    u, v = np.clip(q[:, 0], u0, u1), np.clip(q[:, 1], v0, v1)
    h = fit.ev(u, v)
    gu, gv = fit.ev(u, v, dx=1), fit.ev(u, v, dy=1)
    return (q[:, 2] - h) / np.sqrt(1.0 + gu * gu + gv * gv)


def nail_groove(nl: Nail, p: np.ndarray) -> np.ndarray:
    """Displacement (metres, positive carves) that seats the plate in the skin: the nail bed lies a plate's
    thickness minus its lift below the surrounding skin, with a soft edge (the fold's fine shape is a C2 recipe
    curve)."""
    return (NAIL_THICK - NAIL_LIFT) * (1 - smoothstep(-0.00025, 0.0, nl.outline(p))) * \
        (nl.local(p)[:, 2] > -nl.radius)


def nails_store(src: CharacterSource, side: str, nail_list: list[Nail], xf: np.ndarray,
                cell: float = CELLS["nails"], part: str | None = None) -> B.BrickStore | None:
    """The side's nail plates. ``part``: "plate" keeps the clear keratin over the bed and over the free edge, "edge"
    the white, air-filled keratin under it past the bed's end (it takes its own material and shows through the
    plate, so it never stands out past it); None both."""
    mine = [nl for nl in nail_list if nl.side == side]
    if not mine:
        return None

    fits = {id(nl): nail_bed_fit(src, nl) for nl in mine}

    def one(nl, w):
        return nail_sdf(nl, w, nail_bed_distance(nl, fits[id(nl)], w), layer={"edge": "bottom"}.get(part))

    def dist(q):
        w = _apply(xf, q)
        return np.min([one(nl, w) for nl in mine], axis=0)

    loc = _inverse(xf, np.array([nl.centre for nl in mine]))
    ext = max(max(nl.half) * 1.6 + nl.overhang for nl in mine)
    # a narrow band: the distance is stored in 8 bits over +-band cells, and at the default 4 cells its 4 um steps
    # tilt a glossy plate's normals 0.5 degrees (1.1 at p95, measured against nail_sdf); 2 cells halve that
    return B.BrickStore.from_distance(dist, (loc.min(0) - ext, loc.max(0) + ext), cell, edges=None, band=NAIL_BAND,
                                      name=f"nail_edges_{side}" if part == "edge" else f"nails_{side}")


# -- eyes -----------------------------------------------------------------------------------------------------------
def eye_frame(src: CharacterSource, side: str) -> np.ndarray:
    """Eye frame: local z out of the pupil (eye joint to its end site), x across."""
    c = src.joint(f"{side}_eye")
    z = _unit(src.joint(f"{side}_eye_null") - c) if src.has(f"{side}_eye_null") else np.array([0.0, -1.0, 0.0])
    x = _unit(np.cross([0.0, 0.0, 1.0], z))
    return frame_xf(c, np.stack([x, np.cross(z, x), z]))


def _limbus_z() -> float:
    return float(np.sqrt(EYE_R**2 - LIMBUS**2))


def sclera_sdf(q: np.ndarray) -> np.ndarray:
    """The eyeball behind the limbus plane; its flat front disc is the iris (local frame, z forward)."""
    return np.maximum(np.linalg.norm(q, axis=1) - EYE_R, q[:, 2] - _limbus_z())


def cornea_sdf(q: np.ndarray) -> np.ndarray:
    """The cornea and the clear chamber behind it: a sphere cap in front of the limbus plane."""
    c = np.array([0.0, 0.0, EYE_R + CORNEA_RISE - CORNEA_R])
    return np.maximum(np.linalg.norm(q - c, axis=1) - CORNEA_R, _limbus_z() - q[:, 2])


def iris_colour(src: CharacterSource, q: np.ndarray) -> np.ndarray:
    """sRGB 0..255 of the sclera store's surface: iris (the ``eye_colour`` trait with radial fibres and a darker
    collarette and limbal ring), black pupil, near-white sclera."""
    from orrunfx.character.skin_optics import lab_to_srgb

    from .skin_maps import value_noise

    lab = np.asarray(src.traits.get("eye_colour", (40.0, 4.0, 18.0)), np.float64).reshape(3)
    rad = np.hypot(q[:, 0], q[:, 1])
    ang = np.arctan2(q[:, 1], q[:, 0])
    on_iris = q[:, 2] > _limbus_z() - 1e-4
    fib = value_noise(np.stack([np.cos(ang) * 0.02, np.sin(ang) * 0.02, rad], 1), 0.0004, int(src.seed), 7)
    L = lab[0] * (1 + 0.18 * fib) - 10 * smoothstep(0.75, 1.0, rad / LIMBUS) - 6 * (1 - smoothstep(0.0, 0.0008,
                                                                                                   np.abs(rad - 0.0033)))
    iris = np.stack([L, lab[1] * np.ones_like(L), lab[2] * np.ones_like(L)], 1)
    col = np.where(on_iris[:, None], lab_to_srgb(iris), lab_to_srgb(np.array([88.0, 1.5, 7.0])))
    col = np.where((on_iris & (rad < PUPIL))[:, None], 0.02, col)
    return np.clip(col * 255, 0, 255)


FISSURE = (0.0145, 0.0052)  # half width and half height of the eye opening between the lids


def fissure_sdf(q: np.ndarray) -> np.ndarray:
    """The opening between the eyelids, eye frame: an almond (a little higher on the inner side) extruded forward
    from just behind the limbus plane. Subtracted from the face skin with a smooth blend, its rim becomes the
    lid margins; the lids' fine shape (lashes line, caruncle) is C2 recipe work."""
    hw, hh = FISSURE
    x = q[:, 0] / hw
    top = hh * (1 - x**2) * (1 + 0.15 * x)
    v = np.abs(q[:, 1] - 0.0008 * x) - np.maximum(top, 0.0)
    across = np.maximum(np.abs(q[:, 0]) - hw, v)
    return np.maximum(across, (_limbus_z() - 0.003) - q[:, 2])


def eye_parts(src: CharacterSource, cell: float = CELLS["eye"]) -> list[Part]:
    out = []
    for side in SIDES:
        if not src.has(f"{side}_eye"):
            continue
        xf = eye_frame(src, side)
        box = (np.full(3, -EYE_R - 0.0005), np.full(3, EYE_R + CORNEA_RISE + 0.0005))
        t = time.perf_counter()
        sc = B.BrickStore.from_distance(sclera_sdf, box, cell, edges=None, name=f"eye_{side}_sclera")
        from ..unified import views

        m = views.quads(sc)
        tri = m.triangles()
        part = MeshPart(m.V, tri, np.zeros((len(m.V), 2)), np.zeros((1, 1, 3), np.uint8))
        P, D, _C = raster([part], B.BRICK * sc.cell / 8, sc.origin)
        pts = P.astype(np.float64) + sc.origin
        sc.bake_tiles(B.TileChannel("colour", "bc7", 4, "srgb"), pts, D % B.DIRS, iris_colour(src, pts))
        out.append(Part(f"eye_{side}_sclera", "sclera", sc, xf, "sclera", bake_seconds=time.perf_counter() - t))
        t = time.perf_counter()
        co = B.BrickStore.from_distance(cornea_sdf, box, cell, edges=None, name=f"eye_{side}_cornea")
        out.append(Part(f"eye_{side}_cornea", "cornea", co, xf, "cornea", bake_seconds=time.perf_counter() - t))
    return out


# -- the anatomy body under the skin ----------------------------------------------------------------------------------
class Anatomy:
    """The neutral anatomy body (Z-Anatomy bones, muscles and organs on MHR, ``splatchar.full_body``) carried onto
    the member: a point of the member's body reads the neutral field at itself minus the displacement of the
    nearest skin from the species' neutral mesh (so a taller or heavier member's bones and muscles follow its
    skin)."""

    def __init__(self, src: CharacterSource, neutral_points: np.ndarray):
        from splatchar.body import BodyField
        from splatchar.full_body import zanatomy_body

        self.src = src
        self.disp = src.mesh_points - np.asarray(neutral_points, np.float64)
        self.body = BodyField(zanatomy_body(ligaments=False)).at_pose()
        f = self.body.inner
        own = list(f.owner)
        self.kind = np.array([2 if o.startswith("bone:") else 3 if o.startswith("organ:") else 1 for o in own])
        self.joint = np.array([o.split(":", 1)[1] if ":" in o else "" for o in own])

    def neutral(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, np.float64)
        if not np.abs(self.disp).max() > 0:
            return p
        return p - self.src.at_surface(p, self.disp)

    def rows(self, kinds=(1, 2, 3), joints: tuple[str, ...] | None = None) -> np.ndarray:
        sel = np.isin(self.kind, kinds)
        if joints is not None:
            sel &= np.array([any(j.startswith(x) for x in joints) for j in self.joint])
        return np.nonzero(sel)[0]

    def sdf(self, p: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        from splatchar.body import _fold

        f = self.body.inner
        return _fold(self.neutral(p), f.a, f.b, f.ra, f.rb, f.k, rows)

    def tissue(self, p: np.ndarray) -> np.ndarray:
        """``TISSUE`` code at points: bone, organ, muscle, else fat."""
        q = self.neutral(p)
        from splatchar.body import _fold

        f = self.body.inner
        out = np.full(len(q), TISSUE["fat"], np.float64)
        for kind, code in ((1, TISSUE["muscle"]), (3, TISSUE["organ"]), (2, TISSUE["bone"])):
            r = self.rows((kind,))
            if len(r):
                d = _fold(q, f.a, f.b, f.ra, f.rb, f.k, r)
                out[d <= 0] = code
        return out


def deep_store(an: Anatomy, name: str, cell: float, rows=None, box=None, extra=None) -> B.BrickStore:
    """Deep tissue under the fat (only subsurface walks read it), with a per-2-cell ``tissue`` channel."""
    def dist(q):
        d = an.sdf(q, rows)
        return d if extra is None else np.minimum(d, extra(q)[0])

    if box is None:
        f = an.body.inner
        r = np.maximum(f.ra, f.rb)[:, None]
        box = (np.minimum(f.a - r, f.b - r).min(0), np.maximum(f.a + r, f.b + r).max(0))
    st = B.BrickStore.from_distance(dist, box, cell, edges=None, lipschitz=1.0, name=name)

    def tissue(q):
        t = an.tissue(q)
        if extra is not None:
            d, code = extra(q)
            t = np.where(d <= 0, code, t)
        return t

    st.add_channel(B.VoxelChannel("tissue", "u8", 1, 2, 0.0, 255.0, 0.0), tissue)
    return st


def hand_extra(src: CharacterSource, side: str, nail_list: list[Nail], vein_list) -> callable:
    """Veins (round tubes on their centre lines) and nail beds (a 0.8 mm layer of dermis under each plate) of one
    hand, as (distance, tissue code)."""
    from splatchar.muscles import round_cone_sdf

    vs = [v for v in vein_list if v.name.startswith(f"{side}_")]
    ns = [nl for nl in nail_list if nl.side == side]

    def extra(q):
        q = np.asarray(q, np.float64)
        dv = np.full(len(q), np.inf)
        for v in vs:
            for k in range(len(v.points) - 1):
                dv = np.minimum(dv, round_cone_sdf(q, v.points[k], v.points[k + 1], v.radius[k], v.radius[k + 1]))
        dn = np.full(len(q), np.inf)
        if ns:
            ds = src.distance(q)
            for nl in ns:
                slab = np.abs(ds + (NAIL_THICK - NAIL_LIFT) + 0.0004) - 0.0004
                dn = np.minimum(dn, np.maximum(slab, nl.outline(q)))
        d = np.minimum(dv, dn)
        return d, np.where(dv <= dn, TISSUE["vein"], TISSUE["nail_bed"])

    return extra


# -- the whole character -----------------------------------------------------------------------------------------------
@dataclass
class CharacterStores:
    """A character's stores and its assembly. Build with :func:`build`."""

    src: CharacterSource
    parts: list[Part] = field(default_factory=list)
    nail_list: list[Nail] = field(default_factory=list)
    vein_list: list = field(default_factory=list)
    sun: float | None = None
    assembly: B.BrickStore | None = None
    recipe: object | None = None  # the C2 RecipeSource (None: stores without the detail recipe)

    def part(self, name: str) -> Part:
        return next(p for p in self.parts if p.name == name)

    def assemble(self) -> B.BrickStore:
        cell = min(p.store.cell for p in self.parts)
        asm = B.BrickStore(np.zeros(3), cell, name=self.src.name)
        for p in self.parts:
            asm.instance(p.store, p.xf[None], p.priority, p.cover, p.band)
        self.assembly = asm
        return asm

    def bytes(self) -> dict:
        """Bytes per part (memory) and per brick, the U1 budget measure."""
        out = {}
        for p in self.parts:
            nb = p.store.nbytes()
            total = int(sum(nb.values()))
            n = len(p.store.levels[0]) if p.store.levels else 0
            out[p.name] = {"bricks": n, "levels": len(p.store.levels), "bytes": total,
                           "bytes_per_brick": round(total / max(n, 1), 1),
                           "by_array": {k: int(v) for k, v in nb.items()}}
        return out

    def save(self, folder) -> Path:
        """Each part as a brick store folder, the assembly (``assembly/``) and ``character.json``: parts,
        materials, frames, cells, hero covers and the skin channel layout."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        asm = self.assembly if self.assembly is not None else self.assemble()
        B.save(asm, folder / "assembly")  # each part once, as the assembly's refs/NN
        sk = member_base(self.src)
        ref_of = {id(r): i for i, r in enumerate(asm.refs)}
        doc = {"format": "orrunfx-character-bricks/1", "name": self.src.name,
               "skin": {"channels": {k: list(v) for k, v in CHANNELS.items()}, "base": sk.as_array().tolist(),
                        "paint_layers": ["marks"]},
               "parts": [{**p.manifest(), "store": f"assembly/refs/{ref_of[id(p.store)]:02d}"} for p in self.parts]}
        (folder / "character.json").write_text(json.dumps(doc, indent=1))
        return folder

    # -- rebake -------------------------------------------------------------------------------------------------
    def update(self, new_src: CharacterSource) -> dict:
        """Take a changed member (same topology). Shape: rebake only the skin bricks within reach of skin that
        moved, in every skin store, with their tiles. Skin traits only: re-generate the skin tiles, no shape.
        Returns what was redone per part."""
        moved = np.linalg.norm(new_src.mesh_points - self.src.mesh_points, axis=1) > 1e-7
        old_surface = self.src.surface
        new_src._surface = _moved_surface(old_surface, new_src.mesh_points)
        shape = bool(moved.any())
        self.src = new_src
        report = {}
        extra = np.zeros((0, 3))
        rebuilt = set()
        moved_sides: set = set()
        if shape:  # nails and veins sit on the skin: where they moved, their skin and tiles are redone too
            extra, moved_sides = self._move_marks(new_src)
        if self.recipe is not None:  # creases, patterns and minutiae follow the new skin (and new traits)
            from .recipe_maps import recipe_source

            self.recipe = recipe_source(new_src, self.nail_list)
        if shape:
            rebuilt = self._reframe_heroes(new_src, report)
            for side in moved_sides | {n[-1] for n in rebuilt if n.startswith("hand_")}:
                name = f"nails_{side}"
                old = next((p for p in self.parts if p.name == name), None)
                if old is not None:
                    t = time.perf_counter()
                    old.xf = self.part(f"hand_{side}").xf
                    old.store = nails_store(new_src, side, self.nail_list, old.xf, old.store.cell) or old.store
                    report[name] = {"rebuilt": True, "seconds": round(time.perf_counter() - t, 2)}
        heroes = {p.name for p in self.parts if p.priority}
        keep_body = outside_heroes({k: v for k, v in hero_regions(new_src).items() if k in heroes})
        for p in self.parts:
            if p.kind != "skin" or p.name in rebuilt:
                continue
            t = time.perf_counter()
            if shape:
                spts = np.concatenate([old_surface.points, new_src.surface.points])
                touched = old_surface.stencil[:, np.nonzero(moved)[0]].getnnz(1) > 0
                pts = np.concatenate([spts[np.concatenate([touched, touched])], extra])
                keys, kept = rebake_shape(p.store, skin_distance(new_src, p.name, p.xf, self.nail_list),
                                          _inverse(p.xf, pts))
            else:
                keys, kept = np.asarray(p.store.levels[0].key), None
            box = p.cover if p.cover is not None else _store_box(p.store)
            n = retile(new_src, p.store, p.xf, box, TILE_R["hero" if p.priority else "body"], keys, self.sun,
                       self.nail_list, self.vein_list, kept, self.recipe, "hero" if p.priority else "body")
            if self.recipe is not None:
                from .recipe_maps import store_extras

                p.store.recipe = store_extras(self.recipe, p.xf, box, None if p.priority else keep_body)
            p.bake_seconds = time.perf_counter() - t
            report[p.name] = {"bricks": int(len(p.store.levels[0])), "rebaked": int(len(keys)), "shape": shape,
                              "samples": n, "seconds": round(p.bake_seconds, 2)}
        if shape and self.assembly is not None:
            self.assemble()
        return report

    def _reframe_heroes(self, new_src: CharacterSource, report: dict, tol: float = 0.004) -> set[str]:
        """Hero stores whose region no longer fits their cover box (a longer arm moves the hand) are baked again
        whole in the new frame, so the skin never leaves its hero store; a region still inside its old box (within
        ``tol``, the margin the boxes are cut with) keeps its frame and is rebaked locally. Returns their names."""
        regions_ = hero_regions(new_src)
        out = set()
        corners = np.array([[(k >> a) & 1 for a in range(3)] for k in range(8)], np.float64)
        for p in self.parts:
            if p.priority == 0 or p.name not in regions_ or p.cover is None:
                continue
            xf, box = regions_[p.name]
            c = _inverse(p.xf, _apply(xf, box[0] + corners * (box[1] - box[0])))  # new box in the old frame
            lo, hi = np.asarray(p.cover, np.float64)
            if (c >= lo - tol).all() and (c <= hi + tol).all():
                continue
            t = time.perf_counter()
            p.store = skin_store(new_src, p.name, p.store.cell, TILE_R["hero"], xf, box, self.sun, self.nail_list,
                                 self.vein_list, SKIN_CODEC["hero"], self.recipe)
            if p.name == "face":
                _open_eyes(new_src, p.store, xf)
            p.xf, p.cover = xf, box
            p.bake_seconds = time.perf_counter() - t
            report[p.name] = {"bricks": int(len(p.store.levels[0])), "rebuilt": True, "shape": True,
                              "seconds": round(p.bake_seconds, 2)}
            out.add(p.name)
        return out

    def _move_marks(self, new_src: CharacterSource):
        """Place nails and veins on the changed member. Returns skin points around every nail and vein that moved
        (old and new places) and the hand sides whose nails moved."""
        old_n, old_v = self.nail_list, self.vein_list
        new_n, new_v = nails(new_src), veins(new_src, int(new_src.seed))
        pts, sides = [], set()
        s = new_src.surface
        for a, b in zip(old_n, new_n, strict=False):
            if np.allclose(a.centre, b.centre, atol=1e-7) and np.allclose(a.axes, b.axes, atol=1e-7):
                continue
            sides.add(a.side)
            for nl in (a, b):
                reach = max(nl.half) * 1.6 + nl.overhang
                pts.append(s.points[np.linalg.norm(s.points - nl.centre, axis=1) < reach])
        for a, b in zip(old_v, new_v, strict=False):
            if a.points.shape == b.points.shape and np.allclose(a.points, b.points, atol=1e-7):
                continue
            pts += [a.points, b.points]
        self.nail_list, self.vein_list = new_n, new_v
        return (np.concatenate(pts) if pts else np.zeros((0, 3))), sides


def _store_box(st: B.BrickStore):
    lo, hi = st.bounds()
    return np.stack([lo, hi])


def _moved_surface(old, new_points):
    from .skin_surface import SkinSurface

    s = SkinSurface(old.points, old.faces, old.stencil, old.control, old.control_faces)
    s.points = s.moved(new_points)
    return s


def rebake_shape(store: B.BrickStore, distance, moved_local: np.ndarray):
    """Re-sample the shape of the level-0 bricks within reach of ``moved_local`` points (store-local; old and new
    skin positions of everything that moved), adding bricks the surface now reaches and dropping ones it left,
    and the same for their parents at every level. Other bricks keep their SDF and voxels. Returns the level-0
    Morton keys rebaked and the level-0 tiles as they were (``{channel: (coord, facing, texels)}``) for
    :func:`retile`."""
    moved_local = np.asarray(moved_local, np.float64)
    # a level's distances change up to its band (BAND cells < one brick) from the moved skin: its own brick and
    # the 26 around it, at that level's brick size
    offs = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)])
    kept = _level0_tiles(store)
    top = len(store.levels) - 1
    keys0 = np.zeros(0, np.uint64)
    # top down, as ``from_distance`` builds: a brick below the top exists only under a kept parent
    for lv in range(top, -1, -1):
        L = store.levels[lv]
        cl = store.cell_at(lv)
        b = np.unique(np.floor((moved_local - store.origin) / (B.BRICK * cl)).astype(np.int64), axis=0)
        cand = np.unique((b[:, None, :] + offs[None]).reshape(-1, 3), axis=0)
        cand = cand[(cand >= 0).all(1)]
        dense = lv == top and store.dense_top
        if dense:
            cand = cand[L.find(cand) >= 0]
            old_live = np.ones(len(L), bool)
        else:
            up = store.levels[lv + 1] if lv < top else None
            if up is not None:
                cand = cand[up.find(cand >> 1) >= 0]
                old_live = up.find(L.coord.astype(np.int64) >> 1) >= 0
            else:
                old_live = np.ones(len(L), bool)
        if len(cand):
            d = np.asarray(distance(store.corners(lv, cand).reshape(-1, 3)), np.float64).reshape(-1, 512)
            sdf = store.quantise(d, lv)
            keep = np.ones(len(cand), bool) if dense else np.abs(d).min(1) <= B.KEEP * cl
        else:
            sdf, keep = np.zeros((0, 512), np.uint8), np.zeros(0, bool)
        stay = ~np.isin(L.key, B.morton(cand)) & old_live
        coord = np.concatenate([L.coord[stay], cand[keep]])
        sdfs = np.concatenate([np.asarray(L.sdf)[stay], sdf[keep]])
        order = np.argsort(B.morton(coord), kind="stable")
        new = B.Level(coord[order], sdfs[order])
        for name, ch in store.voxel_channels.items():
            old_v = np.asarray(L.voxels[name])[stay]
            pad = np.zeros((int(keep.sum()),) + old_v.shape[1:], old_v.dtype)
            new.voxels[name] = np.concatenate([old_v, pad])[order]
        store.levels[lv] = new
        if lv == 0:
            keys0 = np.union1d(B.morton(cand), L.key[~stay & ~np.isin(L.key, B.morton(cand))])
    return keys0, kept


def _level0_tiles(store: B.BrickStore) -> dict:
    """Every level-0 tile of each tile channel: (brick coords, facing, texels, encoded blocks (t, blocks, bytes))."""
    L0 = store.levels[0]
    out = {}
    for name, ch in store.tile_channels.items():
        bi, f, img = store._texels(0, ch)
        blocks = np.asarray(L0.tiles[name]).reshape(len(bi), -1, L0.tiles[name].shape[-1]).copy() \
            if name in L0.tiles else None
        out[name] = (L0.coord[bi].astype(np.int64), f, img, blocks)
    return out


def retile(src: CharacterSource, store: B.BrickStore, xf, box, r: int, keys: np.ndarray, sun=None,
           nail_list=None, vein_list=None, kept: dict | None = None, rs=None, kind: str = "hero") -> int:
    """Re-fit the skin tiles of the level-0 bricks with Morton ``keys`` (and the marks layer there), and re-set the
    C2 recipe tiles there when ``rs`` (a ``recipe_maps.RecipeSource``) is given; every other tile is kept as it was
    (``kept``: the tiles before a shape rebake, else the store's own), and so is every channel not re-fitted.
    Returns the samples used."""
    from .skin_maps import NAMES

    texel = B.BRICK * store.cell / r
    smp = skin_samples(src, store, xf, box, texel / 2 if r <= 4 else texel, keys=keys)
    if len(smp.rel):
        v = generate(src, src.probe(smp.world, smp.face, smp.bary), smp.normal, sun, nail_list, vein_list)
    else:
        from .skin_maps import SkinValues

        v = SkinValues(np.zeros((0, len(NAMES)), np.float32), np.zeros((0, len(NAMES)), np.float32),
                       np.zeros(0, np.float32))
    pts = smp.rel.astype(np.float64) + store.origin
    L0 = store.levels[0]
    if kept is None:
        kept = _level0_tiles(store)
    fits = {name: _tile_values(name, v.base[:, [NAMES.index(c) for c in cols]]) for name, cols in CHANNELS.items()}
    lay = {}
    for name, ch in store.tile_channels.items():
        vals = fits.get(name)
        if vals is not None and len(vals):
            t = Tiles(B.BRICK * store.cell, ch.r).fit(smp.rel, smp.facing, _three(vals))
            tkeys, timg = t.keys, t.img[..., :3]
        else:
            tkeys, timg = np.zeros(0, np.int64), np.zeros((0, ch.r * ch.r, 3), np.float32)
        f = (tkeys & 1023).astype(np.int64)
        bp = tkeys >> 10
        bc = np.stack([bp >> 34, (bp >> 17) & ((1 << 17) - 1), bp & ((1 << 17) - 1)], 1)
        oc, of, oimg, oraw = kept.get(name, (np.zeros((0, 3), np.int64), np.zeros(0, np.int64),
                                             np.zeros((0, ch.r * ch.r, 3), np.float32), None))
        # a channel not re-fitted keeps every tile; a re-fitted one (the recipe is re-set below) keeps those outside
        # the keys, so no facing the new skin lost stays in the layout
        refit = vals is not None or (rs is not None and ch.encoding == "recipe")
        out = (~np.isin(B.morton(oc), keys) if refit else np.ones(len(oc), bool)) if len(oc) else np.zeros(0, bool)
        nbi = L0.find(bc)
        blocks = None
        if oraw is not None:  # kept tiles keep their encoded blocks; new ones (zero rows) are encoded
            blocks = np.concatenate([oraw[out], np.zeros((len(nbi),) + oraw.shape[1:], np.uint8)])
        lay[name] = (np.concatenate([L0.find(oc[out]), nbi]), np.concatenate([of[out], f]),
                     np.concatenate([oimg[out], timg]), blocks)
    for lv in range(len(store.levels)):  # lay the channels out afresh (facing masks may have changed)
        L = store.levels[lv]
        L.facing = np.zeros(len(L), np.uint8)
        L.tile_first = np.zeros(len(L), np.uint32)
        L.tiles = {}
        L._decoded = {}
    mask = np.zeros(len(L0), np.int64)  # every channel's facings first, so no channel is laid out twice
    for bi, f, _img, _blocks in lay.values():
        ok = bi >= 0
        np.bitwise_or.at(mask, bi[ok], 1 << f[ok])
    L0.facing = mask.astype(np.uint8)
    L0.tile_first = store._firsts(L0.facing)
    for name, (bi, f, img, blocks) in lay.items():
        store._set_tiles(0, store.tile_channels[name], bi, f, img, blocks)
    for name in lay:
        for lv in range(1, len(store.levels)):
            store._tiles_from_finer(store.tile_channels[name], lv)
    if rs is not None:  # the recipe is set texel by texel over the new layout (recipe_maps.bake_recipe_tiles)
        from . import recipe_maps as RM

        extras = store.recipe
        RM.bake_recipe_tiles(src, rs, store, xf, box, kind, keys=keys)
        store.recipe = extras  # the caller sets the store's minutiae and creases
    # the marks layer: drop its bricks in the region and paint them again from the new samples
    marks = [ly for ly in store.layers if ly.name == "marks"]
    hit = v.marks > 0.02
    store.layers = [ly for ly in store.layers if ly.name != "marks"]
    cols = [NAMES.index(c) for c in CHANNELS["skin_epi"]]
    if marks or hit.any():
        _repaint_marks(store, marks[0] if marks else None, keys, pts, smp.facing, v.marked[:, cols], hit)
    return int(len(pts))


def _repaint_marks(store, old_layer, keys, pts, facing, marked, hit):
    """Rebuild the marks layer: its tiles outside ``keys`` kept, inside re-baked from the new samples."""
    side = B.BRICK * store.cell
    kb = np.floor((pts - store.origin) / side).astype(np.int64)
    new_keys = np.unique(B.morton(kb[hit])) if hit.any() else np.zeros(0, np.uint64)
    sel = np.isin(B.morton(kb), new_keys)
    keep_pts, keep_f, keep_v = [], [], []
    if old_layer is not None:
        ls = old_layer.store
        ch = ls.tile_channels["skin_epi"]
        bi, f, img = ls._texels(0, ch)
        c = ls.levels[0].coord[bi].astype(np.int64)
        out = ~np.isin(B.morton(c), keys)
        # texel centres of the kept tiles, as samples (exact for the bilinear tiles they came from)
        r = ch.r
        tu, tv = np.meshgrid((np.arange(r) + 0.5) / r, (np.arange(r) + 0.5) / r, indexing="xy")
        uv = np.stack([tu.ravel(), tv.ravel()], 1)
        for k in np.nonzero(out)[0]:
            a = f[k] // 2
            ua, va = B._AX[a]
            loc = np.full((r * r, 3), 0.5)
            loc[:, ua], loc[:, va] = uv[:, 0], uv[:, 1]
            keep_pts.append(store.origin + (c[k] + loc) * side)
            keep_f.append(np.full(r * r, f[k]))
            keep_v.append(img[k])
    P = np.concatenate(keep_pts + [pts[sel]]) if keep_pts or sel.any() else np.zeros((0, 3))
    if not len(P):
        return
    F = np.concatenate(keep_f + [facing[sel]])
    V = np.concatenate(keep_v + [marked[sel]])
    store.paint("skin_epi", P, F, V, layer="marks")


ALL_PARTS = ("body", "hands", "face", "nails", "eyes", "teeth", "tongue", "deep", "hand_deep")


def _open_eyes(src: CharacterSource, st: B.BrickStore, xf: np.ndarray) -> None:
    """Open the lids over the eyes: a smooth subtract layer of each eye's fissure on the face store."""
    for side in SIDES:
        if src.has(f"{side}_eye"):
            ex = eye_frame(src, side)
            ext = np.array([FISSURE[0] + 0.004, FISSURE[1] + 0.004, 0.0])
            c = _inverse(xf, ex[:, 3][None])[0]
            st.edit(lambda q, ex=ex, xf=xf: fissure_sdf(_inverse(ex, _apply(xf, q))),
                    (c - ext - 0.02, c + ext + 0.02), op="subtract", blend="smooth", radius=0.0012,
                    name=f"eye_opening_{side}")


def outside_heroes(regions_: dict):
    """World points -> True where no hero region's cover box holds them (what the body store keeps of the recipe's
    minutiae and creases)."""

    def keep(w):
        w = np.asarray(w, np.float64)
        out = np.ones(len(w), bool)
        for xf, box in regions_.values():
            q = _inverse(xf, w)
            out &= ~((q >= box[0]) & (q <= box[1])).all(1)
        return out

    return keep


def build(src: CharacterSource, parts: tuple[str, ...] = ALL_PARTS,
          cells: dict | None = None, sun: float | None = None, neutral_points: np.ndarray | None = None,
          log=None, detail: bool = True) -> CharacterStores:
    """Bake a character's stores. ``parts`` picks which (tests bake a hand alone); ``cells`` overrides cell sizes
    (``CELLS`` keys); ``neutral_points`` is the species' neutral mesh the anatomy body was built on (default: the
    bundled MHR neutral body); ``detail`` adds the C2 detail recipe to the skin stores."""
    cs = {**CELLS, **(cells or {})}
    out = CharacterStores(src, sun=sun)
    out.nail_list = nails(src)
    out.vein_list = veins(src, int(src.seed))
    regions_ = hero_regions(src)
    if detail:
        from .recipe_maps import recipe_source

        out.recipe = recipe_source(src, out.nail_list)

    def say(msg):
        if log:
            log(msg)

    def timed(fn):
        t = time.perf_counter()
        r = fn()
        return r, time.perf_counter() - t

    built = {k: v for k, v in regions_.items() if ("hands" if k.startswith("hand_") else k) in parts}
    if "body" in parts:
        lo, hi = src.surface.points.min(0) - 0.01, src.surface.points.max(0) + 0.01
        xf = frame_xf(np.zeros(3), np.eye(3))
        st, sec = timed(lambda: skin_store(src, "body", cs["body"], TILE_R["body"], xf, (lo, hi), sun,
                                           out.nail_list, out.vein_list, SKIN_CODEC["body"], out.recipe,
                                           outside_heroes(built)))
        out.parts.append(Part("body", "skin", st, xf, "skin", bake_seconds=sec))
        say(f"body: {len(st.levels[0])} bricks, {sec:.1f} s")
    for name, (xf, box) in regions_.items():
        want = "hands" if name.startswith("hand_") else name
        if want not in parts:
            continue
        st, sec = timed(lambda xf=xf, box=box, name=name: skin_store(src, name, cs["hero"], TILE_R["hero"], xf, box,
                                                                      sun, out.nail_list, out.vein_list,
                                                                      SKIN_CODEC["hero"], out.recipe))
        if name == "face":
            _open_eyes(src, st, xf)
        out.parts.append(Part(name, "skin", st, xf, "skin", priority=1, cover=box, band=BLEND, bake_seconds=sec))
        say(f"{name}: {len(st.levels[0])} bricks, {sec:.1f} s")
    if "nails" in parts:
        for side in SIDES:
            if f"hand_{side}" not in regions_:
                continue
            xf = regions_[f"hand_{side}"][0]
            st, sec = timed(lambda side=side, xf=xf: nails_store(src, side, out.nail_list, xf, cs["nails"]))
            if st is not None:
                out.parts.append(Part(f"nails_{side}", "nails", st, xf, "nail", bake_seconds=sec))
    if "eyes" in parts:
        out.parts += eye_parts(src, cs["eye"])
    an = None
    if any(k in parts for k in ("teeth", "tongue", "deep", "hand_deep")):
        if neutral_points is None:
            from splatchar.family import human_species

            neutral_points = human_species().base
        an = Anatomy(src, neutral_points)
    if an is not None and "teeth" in parts and src.has("c_teeth"):
        st, sec = timed(lambda: _teeth_store(an, src, cs["teeth"]))
        if st is not None:
            out.parts.append(Part("teeth", "teeth", st, frame_xf(np.zeros(3), np.eye(3)), "enamel", bake_seconds=sec))
    if an is not None and "tongue" in parts:
        rows = an.rows((2,), ("c_tongue",))
        if len(rows):
            f = an.body.inner
            r = np.maximum(f.ra[rows], f.rb[rows])[:, None]
            box = (np.minimum(f.a[rows] - r, f.b[rows] - r).min(0), np.maximum(f.a[rows] + r, f.b[rows] + r).max(0))
            st, sec = timed(lambda: B.BrickStore.from_distance(lambda q: an.sdf(q, rows), box, cs["tongue"],
                                                               edges=None, name="tongue"))
            out.parts.append(Part("tongue", "tongue", st, frame_xf(np.zeros(3), np.eye(3)), "tongue",
                                  bake_seconds=sec))
    if an is not None and "deep" in parts:
        st, sec = timed(lambda: deep_store(an, "deep", cs["deep"]))
        out.parts.append(Part("deep", "deep", st, frame_xf(np.zeros(3), np.eye(3)), "tissue", bake_seconds=sec))
        say(f"deep: {len(st.levels[0])} bricks, {sec:.1f} s")
    if an is not None and "hand_deep" in parts:
        for side in SIDES:
            if f"hand_{side}" not in regions_:
                continue
            xf, box = regions_[f"hand_{side}"]
            rows = an.rows((2,), tuple(f"{side}_{j}" for j in HAND_JOINTS))
            extra = hand_extra(src, side, out.nail_list, out.vein_list)

            def dist(q, xf=xf, rows=rows, extra=extra):
                w = _apply(xf, q)
                return np.minimum(an.sdf(w, rows), extra(w)[0])

            def build_one(xf=xf, box=box, dist=dist, extra=extra, side=side):
                st = B.BrickStore.from_distance(dist, box, cs["hand_deep"], edges=None, name=f"hand_deep_{side}")

                def tissue(q):
                    w = _apply(xf, q)
                    d, code = extra(w)
                    return np.where(d <= 0, code, an.tissue(w))

                st.add_channel(B.VoxelChannel("tissue", "u8", 1, 2, 0.0, 255.0, 0.0), tissue)
                return st

            st, sec = timed(build_one)
            out.parts.append(Part(f"hand_deep_{side}", "hand_deep", st, xf, "tissue", bake_seconds=sec))
            say(f"hand_deep_{side}: {len(st.levels[0])} bricks, {sec:.1f} s")
    out.assemble()
    return out


def _teeth_store(an: Anatomy, src: CharacterSource, cell: float) -> B.BrickStore | None:
    """The teeth: Z-Anatomy's tooth chains (incisors to second molars, upper on the head, lower on the jaw) from
    the anatomy data, as round cones, carried onto the member."""
    import json as _json
    from importlib import resources

    from splatchar.muscles import round_cone_sdf

    data = _json.loads(resources.files("splatchar").joinpath("data/zanatomy_mhr.json").read_text())
    chains = []
    for _joint, rows in data["bones"].items():
        for r in rows:
            s = r["source"].lower()
            if any(k in s for k in ("tooth", "incisor", "premolar", "canine")):
                chains.append((np.asarray(r["points"], np.float64), np.asarray(r["radii"], np.float64)))
    if not chains:
        return None
    allp = np.concatenate([c[0] for c in chains])
    rmax = max(float(c[1].max()) for c in chains)

    def dist(q):
        qn = an.neutral(np.asarray(q, np.float64))
        d = np.full(len(qn), np.inf)
        for pts, rad in chains:
            for k in range(len(pts) - 1):
                d = np.minimum(d, round_cone_sdf(qn, pts[k], pts[k + 1], rad[k], rad[k + 1]))
        return d

    shift = an.src.at_surface(allp.mean(0)[None], an.disp)[0] if np.abs(an.disp).max() > 0 else np.zeros(3)
    lo, hi = allp.min(0) - rmax - 0.002 + shift, allp.max(0) + rmax + 0.002 + shift
    return B.BrickStore.from_distance(dist, (lo, hi), cell, edges=None, name="teeth")
