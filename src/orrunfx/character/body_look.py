# SPDX-License-Identifier: GPL-3.0-or-later
"""An imported body's look: its file's textures and materials on our character (docs/plans/import-body-textures.md).

``bake`` turns the file's materials (``look_read``) into brick stores at the body's rest pose: skin as biophysical skin
(``scan_skin.import_scan``), eyes, teeth, clothes and the like as textured parts (``materials.import_parts``). They are
kept in the character package's ``look`` folder with the rest points they were baked on. A render poses each part with a
shell map over the posed skin mesh (``posed_parts``), so nothing is baked twice; the live view draws one colour a mesh
point (``live``). See-through parts of the file (cornea, tear line, lash and hair cards) are not drawn as solid."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import zipfile
import zlib
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..core import progress
from .skin_apart import TooFine, hold_apart

FOLDER = "look"
MARK = "has_look"  # a file beside the folder: a package that lost its look folder says so
VERSION = 4  # 2: skin parts that share one shell (``shell``, ``own``). 3: see-through sheets, ``apart``, ``exact``. 4: ``wrinkles``. Written only when a look has them
SKIN_MM = 1.0  # skin cell and texel; a whole body at 1 mm is ~43,000 bricks and needs ~5 GB while it bakes
AUTO = 0.0  # skin_mm: 1 mm cells with texels as fine as the file's own pictures (``skin_detail``)
SKIN_MM_RANGE = (0.3, 4.0)
MOST_LEVELS = 9  # of one store in the renderer (orrunrender.slang.renderer.MAX_LEVELS)
MOST_R = 64  # texels across a brick's tile, at most
PART_BRICKS = 20000  # a textured part's cell is its texture's own texel, but no finer than this many bricks allow
SEE_THROUGH = 0.9  # a part whose mean opacity is under this is not solid: it is drawn as the sheet it is
SHEET_PX = 2048  # a sheet's picture is kept up to this size
SMOOTH_EDGE_M = 2.5e-3  # skin coarser than this gets one Loop step, as scans do (its shell gets the same)
SKIN_FIT_DE = 9.0  # a part whose typical colour is further than this from any skin is a painted or dressed surface
SKIN_LIGHT = 0.4  # lightness counts this much of that: the darkest and palest people lie outside the skin model's range
SHELL_LEAST = 3e-4  # metres: the shell's layers where skin touches skin (eyelids): more than the baked surface is off there
NOT_SKIN = re.compile(
    r"eye|cornea|iris|sclera|pupil|teeth|tooth|tongue|gum|mouth|lash|hair|brow|beard|tear|occlu|cloth|shirt|pant|short|"
    r"brief|underwear|bra\b|bikini|sock|shoe|boot|dress|skirt|glove|jacket|hat\b|glass|jewel|belt|metal|lens|nail", re.I)
HAIR_CARDS = re.compile("brow|beard|stubble|lash|hair|scalp", re.I)
CLOTH = re.compile(r"cloth|shirt|pant|short|sock|dress|skirt|jacket|trouser|blouse|sweater|hoodie", re.I)
IS_SKIN = re.compile(r"skin|body|head|face|torso|arm|leg|hand|foot|feet|limb|human", re.I)
SAYS_SKIN = re.compile(r"(?<![a-z])skin(?![a-z])", re.I)  # the word itself outweighs a word that hides in a name


# -- sorting --------------------------------------------------------------------------------------------------------
def welded(points: np.ndarray) -> np.ndarray:
    """(V,) for each point the first point at the same place (files split points along texture seams)."""
    _u, first, inv = np.unique(np.round(np.asarray(points, np.float64) / 1e-7).astype(np.int64), axis=0,
                               return_index=True, return_inverse=True)  # fmt: skip
    return first[inv.ravel()]


def _areas(p, t):
    return 0.5 * np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1)


_BARY = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]], float)
_BARY /= _BARY.sum(1, keepdims=True)


def _read(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """The image at (T, 3, 2) corner coordinates: (T, 4 samples, channels)."""
    from ..unified.colour import bilinear

    at = np.einsum("sk,tkc->tsc", _BARY, uv).reshape(-1, 2)
    im = img if img.ndim == 3 else img[..., None]
    return bilinear(im, at).reshape(len(uv), len(_BARY), -1)


def sort_parts(points, tris, look, person: bool = True) -> tuple[list[str], list[str]]:
    """("skin", "part", "sheet" (see-through, with its picture), "clear" (cornea, tears) or "left out" per material, notes)."""
    from .core.bodyrig.mesh import components

    from . import scan_skin as SS

    rep = welded(points)
    comp = components(rep[tris], len(points))[rep[tris[:, 0]]]
    area = _areas(points, tris)
    main = comp == int(np.argmax(np.bincount(comp, area)))
    names = [m.name for m in look.materials]
    solid_eye = any(re.search("eye|sclera|iris", n, re.I) and not re.search("cornea|occlu|lash|brow|tear", n, re.I)
                    for n in names)  # fmt: skip
    kinds, notes, left = [], [], []
    for i, m in enumerate(look.materials):
        sel = np.nonzero(look.material == i)[0]
        if not len(sel):
            kinds.append("left out")
            continue
        w = area[sel]
        opacity = 1.0
        if (m.alpha < 255).any():
            opacity = float((_read(m.alpha, look.uv[sel])[..., 0].mean(1) * w).sum() / max(w.sum(), 1e-30) / 255.0)
        if re.search("tear", m.name, re.I) or (solid_eye and re.search("cornea", m.name, re.I)):
            kinds.append("clear")
            continue
        if opacity < 0.002 or opacity >= SEE_THROUGH and re.search("occlu", m.name, re.I):  # (a solid shade over the eye)
            kinds.append("left out")
            left.append(m.name or f"material {i}")
            continue
        if opacity < SEE_THROUGH:
            kinds.append("sheet")
            continue
        if re.search("lash", m.name, re.I) and not SAYS_SKIN.search(m.name):  # cards: solid, they are dark strips
            kinds.append("left out")
            notes.append(f"{m.name}: not drawn, because the file has no opacity map for the lashes")
            continue
        on_body = w[main[sel]].sum() > 0.5 * w.sum()
        other = bool(NOT_SKIN.search(m.name)) and not SAYS_SKIN.search(m.name)
        skin = person and not other and (on_body or bool(IS_SKIN.search(m.name)))
        if skin:
            pick = sel[np.linspace(0, len(sel) - 1, min(len(sel), 4000)).astype(int)]
            c = _read(m.colour, look.uv[pick])[:, 0]
            P, feat = SS.cached_grid()
            from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

            near = np.array([SKIN_LIGHT, 1.0, 1.0, 1.0])
            lab = np.c_[SS.srgb_to_lab(c), np.zeros(len(c))]
            d, _ = cKDTree(feat * near).query(lab * near, workers=-1)
            _d, fit = cKDTree(feat).query(lab, workers=-1)  # as the bake fits it
            off = float(np.median(lab[:, 0] - feat[fit, 0]))
            if np.median(d) > SKIN_FIT_DE:
                skin = False
                notes.append(f"{m.name or 'the body'}: its colors are no skin's, so it is kept as a textured surface")
            elif abs(off) > 8.0:
                notes.append(f"{m.name or 'the body'}: {'paler' if off > 0 else 'darker'} than our skin model goes, so "
                             f"it renders a little {'darker' if off > 0 else 'lighter'} than the file")
        kinds.append("skin" if skin else "part")
    if left:
        notes.append("parts with nothing to see in them are not drawn: " + ", ".join(left))
    return kinds, notes


# -- baking ---------------------------------------------------------------------------------------------------------
@dataclass
class _Mesh:
    """Some of the body's triangles with their coordinates: points split along texture seams."""

    points: np.ndarray
    tris: np.ndarray
    uv: np.ndarray
    of_tri: np.ndarray  # (t,) the material of each


def _mesh(points, tris, look, sel) -> _Mesh:
    rep = welded(points)
    v = rep[tris[sel]].reshape(-1)
    uv = look.uv[sel].reshape(-1, 2)
    key = np.c_[v, np.round(uv * 2**22).astype(np.int64), np.repeat(look.material[sel], 3)]
    _u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return _Mesh(points[v[first]], inv.reshape(-1, 3), uv[first], look.material[sel])


def _split(m: _Mesh, normals, look) -> dict[str, list]:
    """One part per material as ``import_scan`` and ``import_parts`` take them."""
    from ..unified.colour import Part

    out: dict[str, list] = {"colour": [], "orm": [], "normal": []}
    for i in np.unique(m.of_tri):
        t = m.tris[m.of_tri == i]
        mat = look.materials[i]
        flat = np.full((4, 4, 3), (128, 128, 255), np.uint8)
        maps = {"colour": mat.colour, "orm": mat.orm, "normal": flat if mat.normal is None else mat.normal}
        e = m.uv[t[:, 1:]] - m.uv[t[:, :1]]
        if np.abs(e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0]).sum() < 1e-9:  # a palette, or no coordinates
            used, inv, uv, maps = _palette(m, t, maps)
        else:
            used, inv = np.unique(t, return_inverse=True)
            uv = m.uv[used]
        for k, tex in maps.items():
            out[k].append(Part(m.points[used], inv.reshape(-1, 3), uv, tex, mat.name, normals[used]))
    return out


def _palette(m: _Mesh, t, maps: dict) -> tuple:
    """A part whose triangles each sit on one point of the texture has no area there to bake from: its few colours
    become cells of a small image, and each triangle covers a piece of its cell. (points used, triangles, uv, maps)."""
    from ..unified.colour import bilinear

    at, cell = np.unique(np.round(m.uv[t].mean(1), 6), axis=0, return_inverse=True)
    side = int(np.ceil(np.sqrt(len(at))))
    if side > 1024:
        raise ValueError("its texture coordinates have no area")
    small = {}
    for k, tex in maps.items():
        c = np.zeros((side * side, 3), np.uint8)
        c[: len(at)] = np.round(bilinear(tex, at))
        small[k] = c.reshape(side, side, 3).repeat(8, 0).repeat(8, 1)
    corner = np.array([[0.3, 0.3], [0.7, 0.3], [0.3, 0.7]])
    uv = (np.stack([cell.ravel() % side, cell.ravel() // side], 1)[:, None] + corner[None]).reshape(-1, 2) / side
    return t.ravel(), np.arange(3 * len(t)), uv, small


def _skin_maps(points, tris, look, sel) -> tuple[dict, int]:
    """The skin as ``import_scan`` takes it (Y up), and the Loop steps it got."""
    from . import scan_skin as SS

    m = _mesh(points, tris, look, sel)
    edge = float(np.linalg.norm(m.points[m.tris[:, [1, 2, 0]]] - m.points[m.tris], axis=2).mean())
    steps = int(edge > SMOOTH_EDGE_M)
    for _ in range(steps):  # the whole skin at once: skin split over several materials stays one surface
        n = len(m.tris)
        p, t, uv = SS.loop_subdivide(m.points, m.tris, m.uv)
        m = _Mesh(p, t, uv, np.tile(m.of_tri, len(t) // n))
    up = np.asarray(SS.Y_UP_TO_Z_UP)
    normals = SS.vertex_normals(m.points, m.tris) @ up
    return _split(_Mesh(m.points @ up, m.tris, m.uv, m.of_tri), normals, look), steps  # the importer turns it back Z up


def _bake_skin(points, tris, look, sel, cell_mm, log, wear=None, tiles=None, maps=None):
    """(the skin as one store, Loop steps). ``tiles``: only these tiles, at the finest level, for ``skin_detail.refine`` to read."""
    from . import scan_skin as SS

    maps, steps = maps or _skin_maps(points, tris, look, sel)
    relief = any(look.materials[i].normal is not None for i in np.unique(look.material[sel]))
    st = SS.import_scan(maps, cell_mm=cell_mm, face=True, flip="off", subdiv=0, log=log, parts="all",
                        recipe=not relief and wear is None, keep_normals=True, tiles=tiles)  # fmt: skip
    if wear is not None:
        wear(st)
    names = [m.name or "" for m in look.materials]
    if any(HAIR_CARDS.search(n) for n in names):
        # its hair is in the file: what is dark on the skin is skin (a tear duct, a lip's corner, a sole) or painted on
        # (brows), and grows none
        p, cover, a_s = st.hair_cov
        st.hair_cov = (p[:0], cover[:0], a_s)
    return st, steps


def _bake_pieces(points, tris, look, sel, skin_mm, log) -> tuple[list, int, list[str]] | None:
    """The skin as fine as its pictures: ([(store, its triangles as a mask of ``sel``, name)], Loop steps, notes). None when
    one plain store says it all: a size was asked for or nothing is finer than it, and no roughness picture either."""
    from . import scan_skin as SS
    from . import skin_detail as SD

    cell = skin_mm or SKIN_MM
    pieces, notes = SD.plan(points, tris, look, sel, cell * 1e-3)
    used = np.unique(look.material[sel])
    if skin_mm:
        pieces, notes = [SD.Piece([int(i) for i in used], SD.BASE_R, SD.BASE_R, 0.0)], []
    if all(q.r == SD.BASE_R for q in pieces) and not look.skin_roughness and not any(
            look.materials[i].rough_mapped or look.materials[i].shine is not None or look.materials[i].creases is not None for i in used):
        return None
    both = _skin_maps(points, tris, look, sel)
    need = ("skin_epi", "skin_derm") + (() if all(look.materials[i].rough_mapped for i in used) else ("roughmetal",))
    st, steps = _bake_skin(points, tris, look, sel, cell, log, tiles=need, maps=both)
    maps = both[0]
    back = np.asarray(SS.Y_UP_TO_Z_UP).T
    maps = {k: [replace(pt, points=pt.points @ back, normals=pt.normals @ back) for pt in v] for k, v in maps.items()}
    stores = SD.refine(st, maps, used, pieces, [look.materials[i].rough_mapped for i in used], look.skin_roughness, log,
                       [look.materials[i].shine for i in used], [look.materials[i].creases for i in used])
    names = ["skin" if len(pieces) == 1 else f"skin {' '.join(look.materials[i].name for i in q.materials)}".strip() for q in pieces]
    return [(s, np.isin(look.material[sel], q.materials), n) for s, q, n in zip(stores, pieces, names, strict=True)], steps, notes


def plain_cloth(m) -> list | None:
    """The linear colour of a garment in one colour (None: anything else). It has nothing to bake and is drawn as the
    sheet it is, like simulated cloth: a store has no room for a hem folded back on itself."""
    from .look_read import _to_linear

    c = np.asarray(m.colour)[..., :3].reshape(-1, 3)
    rough = np.asarray(m.orm).reshape(-1, 3)[:, 1:]
    if (not CLOTH.search(m.name or "") or np.ptp(c, axis=0).max() > 0 or m.normal is not None or np.min(m.alpha) < 255
            or np.ptp(rough, axis=0).max() > 0 or rough[0, 0] < 153 or rough[0, 1] > 0):  # leather, sequins, lace
        return None
    return [round(float(x), 5) for x in _to_linear(c[:1] / 255.0)[0]]


def _sheet(points, tris, look, sel, picture: Path | None) -> tuple[dict, dict]:
    """A see-through part as triangles of its own, (arrays, what look.json says of it): body points, so any pose carries it,
    and with ``picture`` the coordinates in the picture written there (colour and opacity, v up)."""
    rep, i = welded(points), int(look.material[sel[0]])
    _u, first = np.unique(np.sort(rep[tris[sel]], axis=1), axis=0, return_index=True)
    sel = sel[np.sort(first)]  # a card with a back of its own is one sheet
    v = tris[sel].reshape(-1)  # its own points: a lash and the lid it stands on may move apart
    if picture is None:
        ids, inv = np.unique(v, return_inverse=True)
        return {"ids": ids.astype(np.int32), "tris": inv.reshape(-1, 3).astype(np.int32)}, {}
    m = look.materials[i]
    uv = look.uv[sel].reshape(-1, 2).astype(np.float64)
    uv -= np.floor(uv.min(0) + 1e-6)
    h, w = (max(m.colour.shape[k], m.alpha.shape[k]) for k in (0, 1))
    img = np.concatenate([_sized(m.colour[..., :3], w, h), _sized(m.alpha.reshape(*m.alpha.shape[:2], -1)[..., :1], w, h)], -1)
    whole = uv.max() > 1.0 + 1e-6 or uv.min() < 0.0  # repeats
    if not whole and min(h, w) > 16:  # only what is used
        lo = np.maximum(np.floor(uv.min(0) * (w, h)).astype(int) - 2, 0)
        hi = np.minimum(np.ceil(uv.max(0) * (w, h)).astype(int) + 2, (w, h))
        img = img[lo[1]:hi[1], lo[0]:hi[0]]
        uv = (uv * (w, h) - lo) / (hi - lo)
    big = max(img.shape[:2])
    if big > SHEET_PX:
        img = _sized(img, *(max(1, round(n * SHEET_PX / big)) for n in (img.shape[1], img.shape[0])))
    _write_png(picture, img)
    uv[:, 1] = 1.0 - uv[:, 1]
    key = np.c_[v, np.round(uv * 2**22).astype(np.int64)]
    _u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    arrays = {"ids": v[first].astype(np.int32), "tris": inv.reshape(-1, 3).astype(np.int32), "uv": uv[first].astype(np.float32)}
    rough = float(_read(m.orm, look.uv[sel])[..., 1].mean() / 255.0)
    return arrays, {"picture": picture.name, "roughness": round(rough, 4), "repeats": bool(whole), **({"shade": True} if m.shade else {}),
                    **({} if m.shine is None else {"shine": round(float(m.shine.mean()) / 255.0, 4)})}


def _sized(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """(h, w, 1, 3 or 4) uint8 at another size, smoothly."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage

    H, W, n = img.shape
    if (H, W) == (h, w):
        return img
    a = np.full((H, W, 4), 255, np.uint8)
    a[..., :n] = img
    kind = QImage.Format.Format_RGBA8888 if n == 4 else QImage.Format.Format_RGBX8888
    q = QImage(a.tobytes(), W, H, 4 * W, kind).scaled(
        w, h, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation).convertToFormat(kind)  # fmt: skip
    return np.frombuffer(q.constBits(), np.uint8, count=4 * w * h).reshape(h, w, 4)[..., :n].copy()


def _write_png(path: Path, img: np.ndarray) -> None:
    from PySide6.QtGui import QImage

    h, w = img.shape[:2]
    if not QImage(np.ascontiguousarray(img).tobytes(), w, h, 4 * w, QImage.Format.Format_RGBA8888).save(str(path), "PNG"):  # ty: ignore[no-matching-overload]
        raise OSError(f"{path} can't be written")


def _halves(points, tris, sel) -> tuple[np.ndarray, np.ndarray] | None:
    """The triangles ``sel`` cut in two at the widest gap between its loose pieces along any axis (None: no gap)."""
    from .core.bodyrig.mesh import components

    t = welded(points)[tris[sel]]
    pieces, of = np.unique(components(t, len(points))[t[:, 0]], return_inverse=True)
    lo, hi = np.full((len(pieces), 3), np.inf), np.full((len(pieces), 3), -np.inf)
    np.minimum.at(lo, of, points[t].min(1))
    np.maximum.at(hi, of, points[t].max(1))
    best, cut = 0.0, None
    for k in range(3):
        order = np.argsort(lo[:, k])
        gap = lo[order[1:], k] - np.maximum.accumulate(hi[order, k])[:-1]
        if len(gap) and gap.max() > best:
            best, cut = gap.max(), order[: int(gap.argmax()) + 1]
    if cut is None:
        return None
    first = np.isin(of, cut)
    return sel[first], sel[~first]


def _bake_part(points, tris, look, sel, log) -> list[tuple[Any, np.ndarray]]:
    """The part as [(store, its triangles)]: one store, or several where its pieces lie too far apart for one (nails on
    hands and feet: a store as fine as their pictures can't reach from one to the other in the renderer's levels)."""
    maps, t, cell = _part_maps(points, tris, look, sel)
    out, todo = [], [sel]
    while todo:
        own = todo.pop(0)
        least = _finest_cell(points[tris[own]])
        if cell < least and (two := _halves(points, tris, own)) is not None:
            todo = [*two, *todo]
            continue
        if len(own) < len(sel):
            maps, t, _cell = _part_maps(points, tris, look, own)
        out.append((_part_store(maps, t, cell, least, log), own))
    return out


def _finest_cell(p) -> float:
    """The finest cell a store around ``p`` can have in the renderer's levels."""
    p = p.reshape(-1, 3)
    return float(np.ptp(p, axis=0).max()) * 1.02 / (8 << MOST_LEVELS)


def _part_store(maps, t: float, cell: float, least: float, log):
    from ..unified import materials as UM

    r = 8
    if cell < least:  # one long piece: bigger cells with more texels in each keep the picture's detail
        r = min(4 * int(np.ceil(2 * least / cell)), MOST_R)
        cell = max(cell * r / 8, least)
    return UM.import_parts(maps, step=8 * cell / (t * r), r=r, log=log).refs[0]


def _part_maps(points, tris, look, sel) -> tuple[dict, float, float]:
    """(maps as ``import_parts`` takes them, texel size, the cell their detail asks for)."""
    from ..unified import colour as C
    from ..unified import materials as UM
    from . import scan_skin as SS

    m = _mesh(points, tris, look, sel)
    maps = _split(m, SS.vertex_normals(m.points, m.tris), look)
    maps["normal"] = [replace(pt, tangents=UM.green_up_tangents(pt)) for pt in maps["normal"]]
    t = C.texel_size(maps["colour"])
    fine = np.sqrt(C.surface_area(maps["colour"]) / (64 * PART_BRICKS))
    cell = float(np.clip(0.75 * t, max(fine, 5e-5), max(np.ptp(m.points, axis=0).max() / 40, fine, 5e-5)))
    return maps, t, cell


def _live_colours(points, tris, look, kinds) -> np.ndarray:
    """(V, 3) uint8 sRGB: each point's colour, averaged over its triangles in linear light by area."""
    from .look_read import _to_linear, _to_srgb

    rep = welded(points)
    acc, wt = np.zeros((len(points), 3)), np.zeros(len(points))
    area = _areas(points, tris)
    for i, m in enumerate(look.materials):
        sel = np.nonzero(look.material == i)[0]
        if not len(sel) or kinds[i] not in ("skin", "part"):
            continue
        c = _to_linear(_read(m.colour, look.uv[sel]) / 255.0)
        for k in range(3):  # each corner takes the sample nearest it, and a little of the middle
            v = rep[tris[sel, k]]
            w = area[sel] + 1e-12
            for j in range(3):
                acc[:, j] += np.bincount(v, w * (0.75 * c[:, 1 + k, j] + 0.25 * c[:, 0, j]), len(points))
            wt += np.bincount(v, w, len(points))
    rgb = _to_srgb(acc / np.maximum(wt, 1e-30)[:, None])
    rgb[wt == 0] = 0.6
    return np.round(rgb[rep] * 255.0).astype(np.uint8)


def topology(tris) -> str:
    return hashlib.sha256(np.ascontiguousarray(tris, "<i4").tobytes()).hexdigest()[:16]


def bake(package: str | Path, points, tris, look, skin_mm: float = SKIN_MM, log=lambda _s: None, wear=None, skin: bool = True) -> dict | None:
    """Bakes ``look`` on the rest body (``points`` metres, Z up, facing -Y; ``tris`` in the file's order) into the
    ``look`` folder beside the package's root layer. Returns what the command reports, or None when the file has no
    colours of its own (what it names but can't be read is still reported). The folder appears only when it is complete.
    ``skin_mm``: one detail size for all skin, or ``AUTO``. ``wear(store)`` may put a skin of our own on the baked
    skin in place of the one read from the file's colours (all skin then stays in one store). ``skin`` False: an animal or a
    creature, whose hide is a textured surface whatever its colour."""
    if len(look.material) != len(tris):
        raise ValueError(f"the file's materials cover {len(look.material):,} triangles, its shape has {len(tris):,}")
    if skin_mm != AUTO and not SKIN_MM_RANGE[0] <= skin_mm <= SKIN_MM_RANGE[1]:
        raise ValueError(f"skin_mm must be {SKIN_MM_RANGE[0]} to {SKIN_MM_RANGE[1]}")
    if not any(m.mapped for m in look.materials):
        return {"parts": [], "notes": look.notes} if look.notes else None
    points, tris = np.asarray(points, np.float64), np.asarray(tris, np.int64)
    ok = _areas(points, tris) > 0
    kinds, notes = sort_parts(points, tris, look, skin)
    kind_of = np.array(kinds)[look.material]
    final = Path(package).parent / FOLDER
    tmp = final.with_name(FOLDER + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    rep = welded(points)
    parts, arrays = [], {}
    apart = points  # the skin's own rest shape: touching skin (closed lips) held apart, or the store would merge it
    if skin_mm != AUTO and (kind_of == "skin").any():
        least = np.ceil(_finest_cell(points[tris[kind_of == "skin"]]) * 1e5) / 100
        if skin_mm < least:
            notes.append(f"the skin is kept at {least:g} mm, not {skin_mm:g}: finer can't be drawn on a body this tall")
            skin_mm = float(least)

    def add(name: str, kind: str, st, sel, steps: int):
        from . import scan_skin as SS

        k = len(parts)
        SS.save_scan(st, tmp / f"part{k}")
        ids, inv = np.unique(rep[tris[sel]], return_inverse=True)
        arrays[f"ids{k}"], arrays[f"tris{k}"] = ids.astype(np.int32), inv.reshape(-1, 3).astype(np.int32)
        parts.append({"name": name, "kind": kind, "store": f"part{k}", "steps": steps, "bricks": len(st.levels[0])})
        if kind == "part" or any(look.materials[i].normal is not None for i in np.unique(look.material[sel])):
            parts[-1]["on_mesh"] = True  # (skin without a bump picture gets a relief of ours, which only the store has)

    try:
        sel = np.nonzero((kind_of == "skin") & ok)[0]
        if len(sel):
            try:
                held = hold_apart(points, rep[tris[sel]], min(skin_mm or SKIN_MM, SKIN_MM) * 1e-3)  # (coarser would bend the face)
            except TooFine:
                held = None
                notes.append("skin that touches skin is stored as it is: there is too much of it at this detail, so closed lips may look torn")
            if held is not None:
                apart = arrays["apart"] = held[rep]
                log("skin that touches skin held apart for the bake")
        pieces = _bake_pieces(apart, tris, look, sel, skin_mm, log) if len(sel) and wear is None else None
        if pieces:
            found, steps, more = pieces
            notes += more
            for st, own, name in found:
                add(name, "skin", st, sel, steps)
                parts[-1]["exact"] = True
                mats = np.unique(look.material[sel][own])
                parts[-1]["file_roughness"] = all(look.materials[i].rough_mapped for i in mats)
                if len(found) > 1:
                    k = len(parts) - 1
                    arrays[f"own{k}"] = own
                    parts[k]["shell"] = 0
                    if k:
                        del arrays[f"ids{k}"], arrays[f"tris{k}"]
            if (creased := _crease_points(look, rep, tris, sel)) is not None:
                parts[0]["wrinkles"], more = creased
                arrays.update(more)
                notes.append("its skin creases as its face moves; the edges of the creases are " + (
                    "Character Creator's own" if parts[0]["wrinkles"].pop("own_masks") else "ours (Character Creator isn't on this computer)"))
        elif len(sel):
            st, steps = _bake_skin(apart, tris, look, sel, skin_mm or SKIN_MM, log, wear)
            add("skin", "skin", st, sel, steps)
        for i, k in enumerate(kinds):
            progress.step("Storing eyes, clothes and other parts", i, len(kinds))
            sel = np.nonzero((look.material == i) & ok)[0]
            if k == "part" and len(sel) and (cloth := plain_cloth(look.materials[i])) is not None:
                ids, inv = np.unique(rep[tris[sel]], return_inverse=True)
                arrays[f"ids{len(parts)}"], arrays[f"tris{len(parts)}"] = ids.astype(np.int32), inv.reshape(-1, 3).astype(np.int32)
                parts.append({"name": look.materials[i].name, "kind": "cloth", "colour": cloth, "steps": 0, "bricks": 0})
            elif k == "part" and len(sel):
                for st, own in _bake_part(points, tris, look, sel, log):
                    add(look.materials[i].name or f"part {i}", "part", st, own, 0)
        if not parts:
            raise ValueError("every part of the file is see-through")
        for i, k in enumerate(kinds):
            progress.step("Storing hair and other sheets", i, len(kinds))
            sel = np.nonzero((look.material == i) & ok)[0]
            if k not in ("sheet", "clear") or not len(sel):
                continue
            n = len(parts)
            got, says = _sheet(points, tris, look, sel, tmp / f"sheet{n}.png" if k == "sheet" else None)
            arrays.update({f"{a}{n}": x for a, x in got.items()})
            parts.append({"name": look.materials[i].name or f"part {i}", "kind": k, **says, "steps": 0, "bricks": 0})
        progress.step("Saving the look")
        np.savez(tmp / "mesh.npz", rest=points, rgb=_live_colours(points, tris, look, kinds),
                 shown=np.nonzero(np.isin(kind_of, ("skin", "part")))[0].astype(np.int32), **arrays)  # fmt: skip
        version = VERSION if any("wrinkles" in p for p in parts) else 3 if "apart" in arrays or any(p["kind"] in ("sheet", "clear") or "exact" in p for p in parts) else 2 if any("shell" in p for p in parts) else 1
        doc = {"version": version, "topology": topology(tris), "points": len(points), "parts": parts,
               "notes": notes + look.notes, "skin_mm": skin_mm,
               "files": {p.relative_to(tmp).as_posix(): p.stat().st_size for p in sorted(tmp.rglob("*")) if p.is_file()}}
        (tmp / "look.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        if final.exists():
            shutil.rmtree(final)
        os.replace(tmp, final)
        final.with_name(MARK).touch()
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {"parts": [f"{p['name']} ({p['kind']})" for p in parts], "notes": doc["notes"]}


def _crease_points(look, rep, tris, sel) -> tuple[dict, dict] | None:
    """Where the moving wrinkles are on the skin triangles ``sel``: (what look.json says of them, arrays); None without any.
    One head has them: a second material's are left out."""
    from . import wrinkles as W

    i = next((int(i) for i in np.unique(look.material[sel]) if look.materials[i].creases is not None), None)
    if i is None:
        return None
    from ..unified.colour import bilinear

    c = look.materials[i].creases
    ids, inv = np.unique(rep[tris[sel]], return_inverse=True)  # the part's points, as ``add`` numbers them
    inv = inv.reshape(-1, 3)
    here = look.material[sel] == i
    at, uv = inv[here].reshape(-1), look.uv[sel][here].reshape(-1, 2)
    count = np.maximum(np.bincount(at, minlength=len(ids)), 1)
    mean = lambda x: np.bincount(at, x, len(ids)) / count  # noqa: E731  (a point on a seam has several places in the picture)
    own = W.installed_masks()
    rules = list(c.rules)
    masks = np.stack([mean(W.region(r, uv, own)) for r in rules], 1)
    flow = np.stack([np.ones(len(ids)) if f is None else mean(bilinear(f[..., None], uv)[:, 0] / 255.0) for f in c.flows], 1)
    on = np.nonzero(masks.max(1) > 0.0)[0]
    says = {"rules": [r.key for r in rules], "weights": [round(c.strength * c.rules[r], 5) for r in rules], "own_masks": own is not None}
    return says, {"crease_at": on.astype(np.int32), "crease_masks": masks[on].astype(np.float32), "crease_flow": flow[on].astype(np.float32)}


# -- reading back ---------------------------------------------------------------------------------------------------
def _load(path: Path) -> dict[str, np.ndarray]:
    try:
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    except (zipfile.BadZipFile, zlib.error, EOFError) as e:
        raise ValueError(f"{path}: damaged ({e})") from None


class BodyLook:
    """A baked look on disk: ``live`` colours and triangles at once, its stores and shells when a render asks."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.doc = json.loads((folder / "look.json").read_text(encoding="utf-8"))
        if not isinstance(self.doc, dict):
            raise ValueError(f"{folder}: damaged look")
        if self.doc.get("version") not in range(1, VERSION + 1):
            raise ValueError(f"{folder}: look version {self.doc.get('version')} (this reads up to {VERSION})")
        for name, size in self.doc["files"].items():
            if not (folder / name).is_file() or (folder / name).stat().st_size != size:
                raise ValueError(f"{folder}: {name} is missing or damaged")
        self.arrays = _load(folder / "mesh.npz")
        self.rgb, self.shown, self.rest = (self.arrays[k] for k in ("rgb", "shown", "rest"))
        if len(self.rgb) != len(self.rest) or len(self.rest) != self.doc["points"]:
            raise ValueError(f"{folder}: damaged look")
        self._stores: list | None = None
        self._shells: list | None = None
        self._bared: dict = {}
        self._tris: tuple | None = None

    def __reduce__(self):  # a playing scene's frames cross to the app one by one: only the folder goes along
        return reopen, (str(self.folder),)

    def fits(self, tris) -> bool:
        return topology(tris) == self.doc["topology"]

    def live(self, tris) -> np.ndarray:
        """The triangles to draw (see-through parts left out); the same array as long as ``tris`` is. Fewer than the body's have
        been through here already, and lost what lies under clothes."""
        if len(tris) <= len(self.shown):  # (``shown`` numbers the triangles to draw, not all of the body's)
            return tris
        if self._tris is None or self._tris[0] is not tris:
            self._tris = (tris, np.asarray(tris)[self.shown])
        return self._tris[1]

    def stores(self) -> list:
        if self._stores is None:
            from .scan_skin import open_scan

            try:
                self._stores = [open_scan(self.folder / p["store"]) if "store" in p else None for p in self.doc["parts"]]
            except (zipfile.BadZipFile, zlib.error, EOFError) as e:
                raise ValueError(f"{self.folder}: damaged ({e})") from None
        return self._stores

    def baked(self, part: dict) -> np.ndarray:
        """The rest points ``part``'s store was made from: the body's own, or its skin's with touching places held apart."""
        return self.arrays.get("apart", self.rest) if part["kind"] == "skin" else self.rest

    @cached_property
    def skin_points(self) -> np.ndarray:
        """(V,) which of the body's points are on its skin, and not on clothes, eyes or teeth."""
        out = np.zeros(len(self.rest), bool)
        for k, p in enumerate(self.doc["parts"]):
            if p["kind"] == "skin":
                out[self.arrays[f"ids{k}"]] = True
        return out

    @property
    def cloth_points(self) -> np.ndarray:
        """(V,) which of the body's points are on clothes."""
        out = np.zeros(len(self.rest), bool)
        for k, p in enumerate(self.doc["parts"]):
            if p["kind"] == "cloth":
                out[self.arrays[f"ids{k}"]] = True
        return out

    @property
    def exact(self) -> set[str]:
        """The skin parts whose colour tiles hold the file's own colour, to be drawn as that and not as the skin fit's."""
        return {p["name"] for p in self.doc["parts"] if p.get("exact")}

    @property
    def bare_shine(self) -> set[str]:
        """The skin parts whose roughness is the file's own: it says all of the shine, so no oily coat goes on top."""
        return {p["name"] for p in self.doc["parts"] if p.get("file_roughness")}

    def eyes(self, posed: np.ndarray):
        """The real eyes of a person made by age (``person_eyes.places``), to draw in place of the "eyes" part, or None."""
        from .person_eyes import places

        return places(self.folder, posed)

    def _shell(self, k: int, part: dict, shell_map):
        """Part ``k``'s shell at rest. Measuring its room takes half a minute on a whole body, so the layers' depths are
        kept in the look folder (left out where it can't be written)."""
        rest, tris = self.baked(part)[self.arrays[f"ids{k}"]], self.arrays[f"tris{k}"]
        kept = self.folder / f"shell{k}.npz"
        depths = None
        try:
            z = _load(kept)
            depths = (z["h_in"], z["h_out"])
        except (OSError, ValueError, KeyError):
            pass
        sh = shell_map.build(rest, tris, name=part["name"], subdivide=part["steps"], least=SHELL_LEAST, depths=depths)
        if depths is None:
            tmp = self.folder / f"shell{k}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
            try:
                np.savez(tmp, h_in=sh.depths[0], h_out=sh.depths[1])
                os.replace(tmp, kept)
            except OSError:
                tmp.unlink(missing_ok=True)
        return sh

    def _bare(self, k: int, shell, hidden: np.ndarray) -> np.ndarray:
        """Which of part ``k``'s shell is not under clothes (``hidden``: (P,) body points that are)."""
        from scipy.spatial import KDTree

        key = (k, hash(hidden.tobytes()))
        if key not in self._bared:
            if len(self._bared) > 32:
                self._bared.clear()
            mid = np.asarray(shell.rest_shell, float)[shell.tets].mean(1)
            ids = self.arrays[f"ids{k}"]
            self._bared[key] = ~hidden[ids[KDTree(self.baked(self.doc["parts"][k])[ids]).query(mid, workers=-1)[1]]]
        return self._bared[key]

    @property
    def creases(self) -> bool:
        """Whether its skin has moving wrinkles."""
        return any("wrinkles" in p for p in self.doc["parts"])

    def crease_gains(self, part: dict, points: int, face: dict | None, settings: dict | None) -> np.ndarray | None:
        """(points, 3) how far each wrinkle skin of ``part`` is in at its points for the face shapes ``face``; None at rest."""
        from . import wrinkles as W

        if "wrinkles" not in part or not face:
            return None
        rules = [W.Rule.of(k) for k in part["wrinkles"]["rules"]]
        a = W.amounts(rules, np.asarray(part["wrinkles"]["weights"]), face, settings)
        if not a.any():
            return None
        out = np.zeros((points, W.SETS))
        out[self.arrays["crease_at"]] = W.gains(rules, a, self.arrays["crease_masks"], self.arrays["crease_flow"], settings)
        return out

    def posed_parts(self, posed: np.ndarray, shell_map, hidden=None, face=None, wrinkles=None) -> list[tuple[str, str, Any, Any]]:
        """[(name, "skin" or "part", rest store, shell posed to ``posed``)], and for a plain garment (name, "cloth",
        linear colour, (points, triangles)). See-through parts are (name, "sheet" or "clear", {"picture": Path, "roughness",
        "repeats"}, (points, triangles, normals, picture coordinates or None)). ``shell_map``: ``orrunrender.shell.ShellMap`` (the caller's: character code
        doesn't import the renderer). ``hidden``: (P,) points under an outfit, whose part of all this is left out. ``face``: the face shapes
        ({name: 0 to 1}) that crease its skin, by the character's ``wrinkles`` settings."""
        import copy

        if len(posed) != len(self.rest):
            raise ValueError(f"the look has {len(self.rest):,} points, the body {len(posed):,}")
        if self._shells is None:  # (parts of one skin share the shell of the first of them)
            self._shells = [self._shell(k, p, shell_map) if "store" in p and p.get("shell", k) == k else None
                            for k, p in enumerate(self.doc["parts"])]
        out, whole = [], {}
        for k, (p, st) in enumerate(zip(self.doc["parts"], self.stores(), strict=True)):
            if p["kind"] == "cloth":
                ids, tris = self.arrays[f"ids{k}"], self.arrays[f"tris{k}"]
                if hidden is not None:
                    tris = tris[~hidden[ids][tris].all(1)]
                if len(tris):
                    out.append((p["name"], "cloth", p["colour"], (np.asarray(posed, np.float64)[ids], tris)))
                continue
            if p["kind"] in ("sheet", "clear"):
                ids, tris = self.arrays[f"ids{k}"], self.arrays[f"tris{k}"]
                if hidden is not None:
                    tris = tris[~hidden[ids][tris].all(1)]
                if len(tris):
                    pts = np.asarray(posed, np.float64)[ids]
                    says = {"picture": self.folder / p["picture"], "roughness": p["roughness"], "repeats": p["repeats"], "shade": p.get("shade", False),
                            "shine": p.get("shine", 1.0)} if "picture" in p else {}
                    out.append((p["name"], p["kind"], says, (pts, tris, _smooth(pts, tris, self.rest[ids]), self.arrays.get(f"uv{k}"))))
                continue
            j = p.get("shell", k)
            if j not in whole:
                sh = copy.copy(self._shells[j])  # the rest shell is shared; a pose replaces the posed arrays
                bare = None if hidden is None else self._bare(j, sh, hidden)
                if bare is not None and not bare.any():
                    whole[j] = None
                    continue
                sh.pose(np.asarray(posed, np.float64)[self.arrays[f"ids{j}"]])
                sh.crease(self.crease_gains(self.doc["parts"][j], len(self.arrays[f"ids{j}"]), face, wrinkles))
                if bare is not None:
                    sh.keep_tets(bare)
                if p.get("on_mesh"):  # its stores have no shape beyond the mesh: draw the mesh, as Blender does
                    sh.on_sheet()
                else:
                    sh.drop_inverted()
                sh.trims = True  # a body file is open at the eyes and mouth; what the bake closes over there isn't drawn
                whole[j] = sh
            sh = whole[j]
            if sh is not None and "shell" in p:
                sh = sh.carve(self.arrays[f"own{k}"], p["name"])
            if sh is not None and len(sh.tets):
                out.append((p["name"], p["kind"], st, sh))
        return out


def _smooth(pts, tris, rest) -> np.ndarray:
    """Normals smooth over the sheet, also where points stand on one place at rest (the seams of its picture)."""
    n = np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]])
    _u, at = np.unique(np.round(rest * 1e7).astype(np.int64), axis=0, return_inverse=True)
    at = at.reshape(-1)
    out = np.stack([np.bincount(at[tris].ravel(), np.repeat(n[:, k], 3), len(_u)) for k in range(3)], 1)[at]
    size = np.linalg.norm(out, axis=1, keepdims=True)
    return np.where(size > 1e-30, out / np.maximum(size, 1e-30), (0.0, 0.0, 1.0))


@lru_cache(maxsize=64)  # every textured body of a scene, each frame
def _open(folder: str, _stamp: int) -> BodyLook:
    return BodyLook(Path(folder))


def reopen(folder: str) -> BodyLook | None:
    """The look in ``folder``, kept open between calls; None when it is gone or damaged (the plain body is drawn)."""
    try:
        return _open(folder, (Path(folder) / "look.json").stat().st_mtime_ns)
    except (OSError, ValueError, KeyError):
        return None


def find(package: str | Path, tris) -> BodyLook | None:
    """The baked look of a character package, or None when it was made without one. ValueError, KeyError or OSError
    when its look is missing, can't be read or is for a skin with other triangles."""
    folder = Path(package).parent / FOLDER
    if not package or not (folder / "look.json").is_file():
        if package and folder.with_name(MARK).is_file():
            raise ValueError(f"{folder} is missing")
        return None
    got = _open(str(folder), (folder / "look.json").stat().st_mtime_ns)
    if not got.fits(tris):
        raise ValueError(f"{folder} belongs to another mesh")
    return got
