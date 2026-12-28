# SPDX-License-Identifier: GPL-3.0-or-later
"""The skin of a person made by age (``person``): the same skin the creator's bodies wear (``skin_recipe``), worked out on the
MakeHuman body: pigment and blood by part, moles, pores at their real width, fine lines, fingerprints and an uneven sheen."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from os import cpu_count

import numpy as np

from ..unified import bricks as B
from . import recipe_maps as RM
from . import skin_recipe as R
from . import skin_relief as RL
from .regions import Nail, nails, vein_field, veins
from .skin_maps import CHANNELS, NAMES
from .skin_surface import CharacterSource, SkinSurface

# A child's oil glands are at rest until about 8 and at work from the late teens, so its pores hardly show. (years), (pore size)
PORES = ((8.0, 18.0), (0.35, 1.0))
# Judged in the first studio picture: at the creator's 0.5 with full oiliness a nose and forehead shone in sharp-edged patches, like
# plastic, and full unevenness with many freckles looked like dirt.
SHEEN = {"roughness": 0.56, "oiliness": 0.5}
# A child's skin is the evenest: at a grown-up's settings a ten year old looked blotchy and made up (judged; no measurements).
# At 0.7 a woman of 30 looked like clay: her forehead varied twice as much over 2.5 to 6 mm as a detailed scanned-style head's under the
# same light (0.47 against 0.24 L*). The heads the amounts were measured on differ by 2 to 3 times, so 0.4 is still a real face.
UNEVEN = ((10.0, 25.0), (0.2, 0.4))  # (years), (unevenness)
DEFINITION = ((8.0, 18.0), (0.25, 1.0))  # also how much redder than the face the lips are
MOLES = 0.9  # a year up to 30: about 25 to 30 on a grown body
MOLE_SPREAD = 0.6  # none over 6 mm, as most people's are: at 1 a woman had one of 8 mm on her throat, a gray blot
PART = 200_000  # points at a time


def recipe(tone: float, age: float, seed: int = 0) -> R.Skin:
    """A person's skin: their tone, a few freckles where it is light, moles that come with the years, and the definition of their age.
    ``seed``: the person's own, so no two have the same moles."""
    lay = [
        R.Layer(
            "tone", {**R.TONE, "tone": float(tone), "age": float(age), "unevenness": float(np.interp(age, *UNEVEN))}
        )
    ]
    freckles = 0.8 * max(0.0, 1.0 - tone / 0.3) * float(np.clip((age - 3.0) / 6.0, 0.0, 1.0))
    if freckles > 0:
        lay.append(R.Layer("freckles", {**R.MARK["freckles"], "density": freckles, "seed": seed}))
    if n := round(MOLES * min(age, 30.0)):
        lay.append(R.Layer("moles", {**R.MARK["moles"], "count": n, "variation": MOLE_SPREAD, "seed": seed}))
    return R.Skin(tuple(lay), {"definition": float(np.interp(age, *DEFINITION)), **SHEEN})


def source(
    points, tris, names, joints, weights, masks: dict, age: float = 30.0, sex: float = 0.0, seed: int = 0
) -> CharacterSource:
    """The whole body, also what clothes hide, as the skin tools take it. ``sex``: -1 woman to 1 man."""
    from scipy.sparse import identity

    p, t = np.asarray(points, np.float64), np.asarray(tris, np.int64)
    # the mesh as it is: it is fine already, and open at the eyes, which the smoothing of the creator's bodies can't take
    same = SkinSurface(p, t, identity(len(p), format="csr"), None, t)
    src = CharacterSource("person", p, t, list(names), np.asarray(joints, np.float64), np.asarray(weights, np.float64),
                          masks=masks, modifiers={"age": float(age), "sex": float(sex)}, seed=seed, _surface=same)  # fmt: skip
    src.distance, src.vertex_normals  # noqa: B018  (made before threads share them)
    return src


def _reference(src: CharacterSource, nail_list) -> R.Reference:
    s = src.surface
    tri = s.points[s.faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(fn, axis=1)
    centre = tri.mean(1)
    pr = src.probe(centre, np.arange(len(tri)), np.full((len(tri), 3), 1 / 3))
    w = R.part_weights(src, pr, fn / np.maximum(size, 1e-30)[:, None], nail_list)
    _masked(src, pr, w)  # no freckle in the mouth, no mole on a toenail
    return R.Reference(0.5 * size, centre, w)


def colours(src: CharacterSource, skin: R.Skin) -> np.ndarray:
    """(n, 3) sRGB 0..255 at the body's own points, without marks: the live view's colours."""
    from .look_read import _to_srgb

    s = src.surface
    corner = np.zeros((len(s.points), 2), np.int64)
    corner[s.faces] = np.stack(np.broadcast_arrays(np.arange(len(s.faces))[:, None], np.arange(3)), -1)
    nail_list = nail_plates(src)
    w = R.part_weights(src, src.probe(s.points, corner[:, 0], np.eye(3)[corner[:, 1]]), src.vertex_normals, nail_list)
    _masked(src, src.probe(s.points, corner[:, 0], np.eye(3)[corner[:, 1]]), w)
    at = R.Points(s.points, src.vertex_normals, w, None, _reference(src, nail_list), lambda m: m.points(s))
    plain = R.Skin(tuple(y for y in skin.layers if y.kind not in R.MARKS), skin.surface)
    return np.clip(_to_srgb(R.shown(R.values(plain, at))), 0, 1) * 255.0


def nail_plates(src: CharacterSource) -> list[Nail]:
    """The fingernails where the body has them. The bones only say which finger is which (their guess of the plate is up to
    24 mm off): each nail is a patch of its own in the artists' mask, and the plate takes that patch's place, tilt and size."""
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    guess, on = nails(src), src.masks["fingernails"] > 0.5
    f = src.mesh_faces[on[src.mesh_faces].all(1)]
    if not guess or not len(f):
        return guess
    n = len(src.mesh_points)
    a, b = np.concatenate([f[:, :2], f[:, 1:]]).T
    label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)[1]
    patches = [np.nonzero(label == k)[0] for k in np.unique(label[f])]
    middle = np.array([src.mesh_points[i].mean(0) for i in patches])
    far = np.linalg.norm(np.array([g.centre for g in guess])[:, None] - middle[None], axis=2)
    out = list(guess)
    for g, k in zip(*linear_sum_assignment(far), strict=True):
        p, nl = src.mesh_points[patches[k]], guess[g]
        up = src.vertex_normals[patches[k]].mean(0)
        up /= np.linalg.norm(up)
        along = nl.axes[0] - up * (nl.axes[0] @ up)
        along /= np.linalg.norm(along)
        nl = replace(nl, centre=middle[k], axes=np.stack([along, np.cross(up, along), up]))
        lo, hi = nl.local(p).min(0), nl.local(p).max(0)
        half = 0.5 * (hi - lo)
        top = nl.centre + 0.5 * (lo + hi)[:2] @ nl.axes[:2]
        out[g] = replace(nl, centre=src.distance.closest(top[None])[0][0], half=(float(half[0]), float(half[1])))
    return out


def _masked(src, probe, w) -> None:
    """What only the masks know: the mouth's lining, as bare of horn as the lips, and the toenails."""
    inside = np.clip(src.at_surface(probe, src.masks["inside-mouth"]), 0, 1)
    w["lips"] = np.maximum(w["lips"], inside)
    w["nail_bed"] = np.maximum(w["nail_bed"], np.clip(src.at_surface(probe, src.masks["toenails"]), 0, 1))


def wear(st: B.BrickStore, src: CharacterSource, skin: R.Skin, age: float, seed: int = 0) -> None:
    """Puts ``skin`` on the baked store ``st`` in place of the skin guessed from a colour picture."""
    from .stores import frame_xf

    r = st.tile_channels["skin_epi"].r
    brick, facing = st.tile_layout()
    s, nail_list, vein_list = src.surface, nail_plates(src), veins(src, seed)
    lines = RM.recipe_source(src, nail_list) if st.cell <= RL.FINEST else None
    if lines is not None:
        lines.crease_distance(s.points[:1])  # what the parts share is made before they start
    n = r * r

    def some(a: int) -> tuple:
        t = slice(a, a + PART // n)
        p = RM._tile_lines(st, brick[t], facing[t], r).reshape(-1, 3)
        q, face, bary = src.distance.closest(p)
        nrm = np.einsum("mk,mkc->mc", bary, src.vertex_normals[s.faces[face]])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)
        pr = src.probe(q, face, bary)
        w = R.part_weights(src, pr, nrm, nail_list)
        _masked(src, pr, w)
        way = np.zeros((len(q), 2))
        w["friction"] = np.zeros(len(q))
        if lines is not None:
            w["friction"] = RM._ridge_mask(src, lines, q, nrm, w)
            way = RM._facing_vector(*RM.tension(src, q, nrm, w), np.repeat(facing[t], n))
        return q, nrm, *vein_field(vein_list, q), way, {k: np.asarray(v, np.float32) for k, v in w.items()}

    with ThreadPoolExecutor(min(4, cpu_count() or 1)) as pool:
        *got, ws = zip(*pool.map(some, range(0, len(brick), PART // n)), strict=True)
    p, nrm, dv, rv, flow = (np.concatenate(x) for x in got)
    w = {k: np.concatenate([x[k] for x in ws]).astype(np.float64) for k in ws[0]}
    at = R.Points(p, nrm, w, (dv, rv), _reference(src, nail_list), lambda m: m.points(s))
    v = R.values(skin, at, seed)
    for name in ("skin_epi", "skin_derm"):
        cols = [NAMES.index(c) for c in CHANNELS[name]]
        RL.put(
            st,
            B.TileChannel(name, "f16", r, "skin", tuple(float(x) for x in np.median(v.v[:, cols], 0))),
            brick,
            facing,
            v.v[:, cols],
        )
    rough = v.roughness * 255.0
    RL.put(
        st, B.TileChannel("roughmetal", "bc5", r, "linear", (float(np.median(rough)), 0.0, 0.0)), brick, facing, rough
    )
    if lines is not None:
        lo, hi = s.points.min(0) - 0.004, s.points.max(0) + 0.004
        RL.bake_shape(
            src, st, lines, frame_xf(np.zeros(3), np.eye(3)), np.stack([lo, hi]), brick, facing, w["friction"], flow, r
        )
    pores = float(np.interp(age, *PORES))
    RL.wear(st, brick, facing, p, w, r, age, pores, 1.0, seed, float({**R.SURFACE, **skin.surface}["definition"]))
    # the body file has no bumps of its own, only its smooth normals. The renderer lights stored normals in place of the
    # relief's, so with them here the pores and lines got neither light nor shine (a third of Cycles' contrast, now all of it)
    st.tile_channels.pop("normal", None)
    for level in st.levels:
        level.tiles.pop("normal", None)
    st.hair_cov = (np.zeros((0, 3)), np.zeros(0), 1.0)  # ty: ignore[missing-attribute]  (dark spots here are moles, not hair)
