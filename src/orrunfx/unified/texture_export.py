# SPDX-License-Identifier: GPL-3.0-or-later
"""Texture export: a brick store's surface tiles baked onto an F6 quad mesh's UVs (``quadmesh.remesh``, ``uv`` and
``chart`` per face), written as glTF 2.0 (metallic-roughness + KHR_materials_*), OpenUSD (UsdPreviewSurface, and
the same material as an OpenPBR MaterialX shader) and MaterialX OpenPBR (``orrunfx.look.openpbr.write_mtlx``).

The store keeps no UVs: tiles sit per (brick, facing) and the renderer reads them by position. Export is the only
place a UV layout exists (direction: poly only for export). Each texel of the UV atlas that a mesh triangle covers is
a point on the mesh, read from the store the way the renderer reads it (``BrickStore.sample``; the mesh normal picks
the facing); texels no triangle covers are filled from their neighbours (``pad`` texels) so mip levels don't bleed.

Maps (each written only when the store has the channel; otherwise the material's constant stands):

* base colour: ``colour`` (sRGB, as stored), alpha = OpenPBR geometry_opacity from ``openpbr_mask`` x.
* ORM (glTF packing): occlusion R, roughness G, metal B from ``occlusion`` and ``roughmetal``.
* normal: tangent space, glTF convention (+y up; MikkTSpace-style per-vertex tangents written as TANGENT), from
  ``normal`` (facing frame or facing axes).
* emission: ``emission`` (linear radiance in Material units), written max-normalised as sRGB with the scale as
  KHR_materials_emissive_strength / OpenPBR emission_luminance (x 683 nits).
* coat weight: ``openpbr_mask`` y (KHR_materials_clearcoat texture, OpenPBR coat_weight).
* height: ``openpbr_mask`` z in mm, a 16-bit displacement map (MaterialX displacement, USD primvar note; glTF has no
  displacement, so it is listed in the material's extras).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import bricks as B
from .quadmesh import QuadMesh

NITS_PER_UNIT = 683.0  # look.openpbr.NITS_PER_UNIT: emission = colour * luminance / 683


@dataclass
class Maps:
    """Baked maps of one mesh, rows = v (row 0 at v = 0, glTF's first image row). ``None`` = not in the store."""

    size: int
    covered: np.ndarray  # (s, s) bool: a triangle covers the texel centre
    base_color: np.ndarray  # (s, s, 4) uint8 sRGB + alpha (opacity)
    orm: np.ndarray | None = None  # (s, s, 3) uint8 linear
    normal: np.ndarray | None = None  # (s, s, 3) uint8 tangent space
    emission: np.ndarray | None = None  # (s, s, 3) float32 linear
    coat: np.ndarray | None = None  # (s, s) float32 0..1
    height_mm: np.ndarray | None = None  # (s, s) float32 mm
    has_colour: bool = False
    has_opacity: bool = False
    has_roughmetal: bool = False  # False: the ORM's G and B are placeholders (the material's constants stand)
    has_occlusion: bool = False
    stats: dict = field(default_factory=dict)


@dataclass
class ExportMesh:
    """The quad mesh split at UV seams (one vertex per position + UV), triangulated as the bake was."""

    P: np.ndarray  # (n, 3)
    N: np.ndarray  # (n, 3) unit normals, face normals summed per split vertex (creases stay crisp at seams)
    UV: np.ndarray  # (n, 2) glTF convention (v down the image)
    T: np.ndarray  # (n, 4) tangent xyz + bitangent sign
    tris: np.ndarray  # (m, 3)
    faces: list  # the quads / triangles in split-vertex ids (USD keeps the quads)


def _corners(qm: QuadMesh):
    """Face-corner table: face index, corner slot, vertex id (triangles skip slot 3)."""
    f_idx, slot = np.nonzero(qm.F >= 0)
    return f_idx, slot, qm.F[f_idx, slot]


def export_mesh(qm: QuadMesh) -> ExportMesh:
    if qm.uv is None:
        raise ValueError("the quad mesh has no UVs: remesh(..., uv=True)")
    f_idx, slot, vid = _corners(qm)
    uv = qm.uv[f_idx, slot]
    key = np.concatenate([vid[:, None].astype(np.float64), np.round(uv * 2**20)], 1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    corner_id = np.full(qm.F.shape, -1, np.int64)
    corner_id[f_idx, slot] = inv
    P = qm.V[vid[first]]
    UV = uv[first]
    quads = qm.F[:, 3] >= 0
    t0 = corner_id[:, [0, 1, 2]]
    t1 = corner_id[quads][:, [0, 2, 3]]
    tris = np.concatenate([t0, t1])
    # normals: area-weighted face normals per split vertex
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, tris[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)
    # tangents from the UV gradient (Lengyel), summed per vertex, Gram-Schmidt against the normal
    ua, ub, uc = UV[tris[:, 0]], UV[tris[:, 1]], UV[tris[:, 2]]
    e1, e2, d1, d2 = b - a, c - a, ub - ua, uc - ua
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(det) > 1e-20, 1.0 / np.where(det == 0, 1.0, det), 0.0)[:, None]
    tu = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r
    tv = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r
    Tu, Tv = np.zeros_like(P), np.zeros_like(P)
    for k in range(3):
        np.add.at(Tu, tris[:, k], tu)
        np.add.at(Tv, tris[:, k], tv)
    T = Tu - (Tu * N).sum(1, keepdims=True) * N
    bad = np.linalg.norm(T, axis=1) < 1e-20
    T[bad] = np.cross(N[bad], [0.0, 0.0, 1.0]) + np.cross(N[bad], [0.0, 1.0, 0.0]) * 1e-3
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-30)
    w = np.where((np.cross(N, T) * Tv).sum(1) < 0, -1.0, 1.0)
    faces = [corner_id[i][qm.F[i] >= 0] for i in range(len(qm.F))]
    return ExportMesh(P, N, UV, np.concatenate([T, w[:, None]], 1), tris, faces)


def raster(em: ExportMesh, size: int, batch: int = 4_000_000):
    """Texel centres covered by the triangles: (row, col, triangle, barycentrics). A texel on a shared edge goes to
    one triangle."""
    uv = em.UV[em.tris] * size - 0.5  # (m, 3, 2) in texel-centre coordinates
    lo = np.clip(np.ceil(uv.min(1) - 1e-9), 0, size - 1).astype(np.int64)
    hi = np.clip(np.floor(uv.max(1) + 1e-9), 0, size - 1).astype(np.int64)
    w = np.maximum(hi[:, 0] - lo[:, 0] + 1, 0)
    h = np.maximum(hi[:, 1] - lo[:, 1] + 1, 0)
    area = w * h
    ok = (uv.max(1) >= -0.5).all(1) & (area > 0)
    rows, cols, tri, bar = [], [], [], []
    order = np.nonzero(ok)[0]
    start = 0
    while start < len(order):
        csum = np.cumsum(area[order[start:]])
        stop = start + max(1, int(np.searchsorted(csum, batch)))
        sel = order[start:stop]
        n = area[sel]
        t = np.repeat(sel, n)
        k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        x = lo[t, 0] + k % w[t]
        y = lo[t, 1] + k // w[t]
        a, b, c = uv[t, 0], uv[t, 1], uv[t, 2]
        v0, v1 = b - a, c - a
        q = np.stack([x, y], 1) - a
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        den = np.where(np.abs(den) < 1e-30, 1e-30, den)
        l1 = (q[:, 0] * v1[:, 1] - v1[:, 0] * q[:, 1]) / den
        l2 = (v0[:, 0] * q[:, 1] - q[:, 0] * v0[:, 1]) / den
        l0 = 1.0 - l1 - l2
        inside = (l0 >= -1e-7) & (l1 >= -1e-7) & (l2 >= -1e-7)
        rows.append(y[inside])
        cols.append(x[inside])
        tri.append(t[inside])
        bar.append(np.stack([l0, l1, l2], 1)[inside])
        start = stop
    if not rows:
        z = np.zeros(0, np.int64)
        return z, z, z, np.zeros((0, 3))
    r, c, t, bb = map(np.concatenate, (rows, cols, tri, bar))
    _, keep = np.unique(r * size + c, return_index=True)
    return r[keep], c[keep], t[keep], bb[keep]


def decode_normals(store: B.BrickStore, stored: np.ndarray, n: np.ndarray) -> np.ndarray:
    """A ``normal`` channel's stored values (m, 3) 0..255 -> unit normals in the store's space (``n``: the field
    normals, for the facing and the facing frame)."""
    enc = next(s.tile_channels["normal"].encoding for s in [store, *getattr(store, "refs", [])]
               if "normal" in s.tile_channels)
    f = B.facing_of(n)
    v = np.asarray(stored, np.float64)[:, :2] / 127.5 - 1.0
    z = np.sqrt(np.clip(1.0 - (v**2).sum(1), 0.0, 1.0))
    rr = np.arange(len(f))
    if enc == "normal-axis":
        ax = np.array([[1, 2], [0, 2], [0, 1]])[f // 2]
        out = np.zeros((len(f), 3))
        out[rr, ax[:, 0]] = v[:, 0]
        out[rr, ax[:, 1]] = v[:, 1]
        out[rr, f // 2] = np.where(f % 2 == 0, 1.0, -1.0) * z
    else:
        e = np.eye(3)[np.where(f // 2 == 0, 1, 0)]
        tf = e - (e * n).sum(1, keepdims=True) * n
        tf /= np.maximum(np.linalg.norm(tf, axis=1, keepdims=True), 1e-30)
        bf = np.cross(n, tf)
        out = v[:, :1] * tf + v[:, 1:2] * bf + z[:, None] * n
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)


def _dilate(img: np.ndarray, filled: np.ndarray, steps: int) -> np.ndarray:
    """Fill texels next to filled ones with their filled neighbours' mean, ``steps`` rings out."""
    img = img.astype(np.float32).copy()
    filled = filled.copy()
    sh = img.shape
    flat = img.reshape(sh[0], sh[1], -1)
    for _ in range(steps):
        acc = np.zeros_like(flat)
        cnt = np.zeros(sh[:2], np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            m = np.roll(filled, (dy, dx), (0, 1))
            acc += np.roll(flat, (dy, dx), (0, 1)) * m[..., None]
            cnt += m
        grow = ~filled & (cnt > 0)
        if not grow.any():
            break
        flat[grow] = acc[grow] / cnt[grow][:, None]
        filled = filled | grow
    return flat.reshape(sh)


class Placed:
    """Stores placed in the field by 3x4 local-to-world matrices (``import_nodes.textured_parts``: an import moved,
    turned, scaled or joined to others), read at world points as one store: each point from the part whose surface
    is nearest, its tile normals turned back to world space."""

    def __init__(self, parts: list):
        self.parts = []
        for st, m in parts:
            m = np.asarray(m, np.float64).reshape(3, 4)
            a = m[:, :3]
            self.parts.append((st, a, m[:, 3], np.linalg.inv(a)))
        self.refs = [x for st, *_ in self.parts for x in (st, *getattr(st, "refs", []))]
        self.tile_channels: dict = {}
        for x in self.refs:
            self.tile_channels.update({k: v for k, v in x.tile_channels.items() if k not in self.tile_channels})
        self.levels: list = []

    def _split(self, p):
        p = np.asarray(p, np.float64).reshape(-1, 3)
        if len(self.parts) == 1:
            return [np.arange(len(p))]
        d = np.stack([np.abs(st.distance((p - t) @ ai.T)) * np.cbrt(abs(np.linalg.det(a)))
                      for st, a, t, ai in self.parts], 1)
        who = np.argmin(d, 1)
        return [np.nonzero(who == k)[0] for k in range(len(self.parts))]

    def _each(self, p, n, fn, width):
        p = np.asarray(p, np.float64).reshape(-1, 3)
        out = np.zeros((len(p), width), np.float64)
        for (st, a, t, ai), sel in zip(self.parts, self._split(p), strict=True):
            if len(sel):
                pl = (p[sel] - t) @ ai.T
                nl = None
                if n is not None:
                    nl = np.asarray(n, np.float64)[sel] @ a  # normals turn by the inverse transpose
                    nl /= np.maximum(np.linalg.norm(nl, axis=1, keepdims=True), 1e-30)
                out[sel] = fn(st, a, ai, pl, nl)
        return out

    def sample(self, name, p, n=None):
        width = self.tile_channels[name].width if name in self.tile_channels else 1
        return self._each(p, n, lambda st, a, ai, pl, nl: st.sample(name, pl, nl)[:, :width], width)

    def normal(self, p):
        def fn(st, a, ai, pl, nl):
            w = st.normal(pl) @ ai  # local -> world normal: inverse transpose
            return w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-30)

        return self._each(p, None, fn, 3)

    def world_normals(self, p, n):
        """The ``normal`` tiles as unit world normals (decoded in each part's frame, turned back)."""
        def fn(st, a, ai, pl, nl):
            w = decode_normals(st, st.sample("normal", pl, nl), nl) @ ai
            return w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-30)

        return self._each(p, n, fn, 3)


def bake(store, qm: QuadMesh, size: int = 1024, pad: int = 8, em: ExportMesh | None = None) -> Maps:
    """Every tile channel the store has, read at the mesh's covered texels (see the module notes). ``store``: a
    ``BrickStore`` in the mesh's space, a :class:`Placed`, or a list of (store, 3x4 matrix) for one."""
    if isinstance(store, list):
        store = Placed(store)
    em = export_mesh(qm) if em is None else em
    r, c, t, bar = raster(em, size)
    tri = em.tris[t]
    P = np.einsum("nk,nkc->nc", bar, em.P[tri])
    nm = np.einsum("nk,nkc->nc", bar, em.N[tri])
    nm /= np.maximum(np.linalg.norm(nm, axis=1, keepdims=True), 1e-30)
    # the mesh normal picks the facing; the field's gradient (24 s for 1.6 M texels) only where two facings are
    # nearly tied, where the two normals' small difference would pick the other facing's tile
    nf = nm.copy()
    a = np.sort(np.abs(nm), 1)
    tied = np.nonzero(a[:, 2] - a[:, 1] < 0.15)[0]
    if len(tied) and hasattr(store, "normal"):
        g = store.normal(P[tied])
        agree = (g * nm[tied]).sum(1) > 0.5  # thin parts or a mesh a cell off: keep the mesh's
        nf[tied[agree]] = g[agree]
    covered = np.zeros((size, size), bool)
    covered[r, c] = True
    parts = [store, *getattr(store, "refs", [])]

    def img(vals, width, default):
        out = np.zeros((size, size, width), np.float32)
        out[...] = default
        out[r, c] = vals[:, :width]
        return _dilate(out, covered, pad)

    def has(name):  # the store's own tiles, or an assembly's (an import is one store per part)
        return any(name in s.tile_channels and any(name in lv.tiles for lv in s.levels) for s in parts)

    m = Maps(size, covered, np.zeros((size, size, 4), np.uint8))
    if not any(has(k) for k in ("colour", "openpbr_mask", "roughmetal", "occlusion", "normal", "emission")):
        m.stats = {"texels": int(covered.sum()), "fill": float(covered.mean()), "size": size}
        return m  # shape only: the material's constants stand
    rgb = img(store.sample("colour", P, nf), 3, 255.0) if has("colour") else np.full((size, size, 3), 255.0)
    m.has_colour = has("colour")
    alpha = np.full((size, size, 1), 255.0, np.float32)
    if has("openpbr_mask"):
        mask = store.sample("openpbr_mask", P, nf)
        alpha = img(np.clip(mask[:, :1], 0, 1) * 255.0, 1, 255.0)
        m.has_opacity = bool((mask[:, 0] < 0.999).any())
        m.coat = img(np.clip(mask[:, 1:2], 0, 1), 1, 1.0)[..., 0]
        m.height_mm = img(mask[:, 2:3], 1, 0.0)[..., 0]
    m.base_color = np.round(np.clip(np.concatenate([rgb, alpha], 2), 0, 255)).astype(np.uint8)
    if has("roughmetal") or has("occlusion"):
        orm = np.zeros((len(P), 3), np.float32)
        orm[:, 0] = store.sample("occlusion", P, nf)[:, 0] if has("occlusion") else 255.0
        if has("roughmetal"):
            orm[:, 1:3] = store.sample("roughmetal", P, nf)[:, :2]
        else:
            orm[:, 1:3] = 255.0  # placeholders: only the occlusion map is written (write_images)
        m.has_roughmetal, m.has_occlusion = has("roughmetal"), has("occlusion")
        m.orm = np.round(np.clip(img(orm, 3, (255.0, 255.0, 255.0)), 0, 255)).astype(np.uint8)
    if has("normal"):
        if isinstance(store, Placed):
            N = store.world_normals(P, nf)
        else:
            N = decode_normals(store, store.sample("normal", P, nf), nf)
        T = np.einsum("nk,nkc->nc", bar, em.T[tri, :3])
        T -= (T * nm).sum(1, keepdims=True) * nm
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-30)
        Bt = np.cross(nm, T) * em.T[tri[:, 0], 3:4]
        ts = np.stack([(N * T).sum(1), (N * Bt).sum(1), (N * nm).sum(1)], 1)
        ts[:, 2] = np.maximum(ts[:, 2], 1e-3)
        ts /= np.linalg.norm(ts, axis=1, keepdims=True)
        m.normal = np.round(np.clip(img((ts + 1.0) * 127.5, 3, (127.5, 127.5, 255.0)), 0, 255)).astype(np.uint8)
    if has("emission"):
        m.emission = np.maximum(img(store.sample("emission", P, nf), 3, 0.0), 0.0)
    m.stats = {"texels": int(covered.sum()), "fill": float(covered.mean()), "size": size}
    return m


# -- writing images ----------------------------------------------------------------------------------------------
def _srgb_encode(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def save_png(path: Path, arr: np.ndarray) -> None:
    """uint8 grey / RGB / RGBA or uint16 grey (h, w[, c]) as a PNG, with Qt (a core dependency)."""
    from PySide6.QtGui import QImage

    a = np.ascontiguousarray(arr)
    h, w = a.shape[:2]
    c = 1 if a.ndim == 2 else a.shape[2]
    fmt = {(1, np.uint8): QImage.Format.Format_Grayscale8, (3, np.uint8): QImage.Format.Format_RGB888,
           (4, np.uint8): QImage.Format.Format_RGBA8888, (1, np.uint16): QImage.Format.Format_Grayscale16}
    f = fmt[(c, a.dtype.type)]
    buf = a.tobytes()  # kept alive until the save
    img = QImage(buf, w, h, int(a.strides[0]), f)
    if not img.save(str(path)):  # format from the .png suffix
        raise OSError(f"could not write {path}")


def read_png16(path: Path) -> np.ndarray:
    """A 16-bit grey PNG (the height map) as (h, w) uint16."""
    from PySide6.QtGui import QImage

    im = QImage(str(path)).convertToFormat(QImage.Format.Format_Grayscale16)
    h, w = im.height(), im.width()
    rows = np.frombuffer(im.constBits(), np.uint16, count=im.bytesPerLine() // 2 * h).reshape(h, -1)
    return rows[:, :w].copy()


def write_images(maps: Maps, folder: Path, name: str) -> dict[str, tuple[str, dict]]:
    """PNG files beside the documents: role -> (file name, numbers a material needs: scales, ranges)."""
    folder.mkdir(parents=True, exist_ok=True)
    out: dict[str, tuple[str, dict]] = {}

    def save(role, arr, **info):
        f = f"{name}_{role}.png"
        save_png(folder / f, arr)
        out[role] = (f, info)

    if maps.has_colour or maps.has_opacity:
        save("base_color", maps.base_color if maps.has_opacity else np.ascontiguousarray(maps.base_color[..., :3]))
    if maps.has_colour:  # MaterialX / USD read colour and opacity from separate files
        save("base_color_rgb", np.ascontiguousarray(maps.base_color[..., :3]))
    if maps.has_opacity:
        save("opacity", np.ascontiguousarray(maps.base_color[..., 3]))
    if maps.orm is not None and maps.has_roughmetal:
        save("orm", maps.orm)
        save("roughness", np.ascontiguousarray(maps.orm[..., 1]))
        save("metalness", np.ascontiguousarray(maps.orm[..., 2]))
    if maps.orm is not None and maps.has_occlusion:
        save("occlusion", np.ascontiguousarray(maps.orm[..., 0]))
    if maps.normal is not None:
        save("normal", maps.normal)
    if maps.emission is not None:
        k = float(maps.emission.max())
        e = maps.emission / k if k > 0 else maps.emission
        save("emission", np.round(_srgb_encode(e) * 255).astype(np.uint8), strength=k)
    if maps.coat is not None and (maps.coat < 0.999).any():
        save("coat", np.round(np.clip(maps.coat, 0, 1) * 255).astype(np.uint8))
    if maps.height_mm is not None and np.abs(maps.height_mm).max() > 0:
        lo, hi = float(maps.height_mm.min()), float(maps.height_mm.max())
        span = max(hi - lo, 1e-9)
        h16 = np.round((maps.height_mm - lo) / span * 65535).astype(np.uint16)
        save("height", h16, min_mm=lo, max_mm=hi)
    return out


# -- glTF ------------------------------------------------------------------------------------------------------------
def gltf_material(o, images: dict, tex_index: dict) -> tuple[dict, list[str]]:
    """An OpenPBR surface (``orrunfx.look.openpbr.OpenPBR``) as a glTF material with KHR_materials_* extensions
    (Khronos' OpenPBR-to-glTF notes), its textures by ``tex_index`` role -> texture index."""
    ext: dict = {}
    used: list[str] = []

    def tex(role):
        return {"index": tex_index[role]} if role in tex_index else None

    bw = float(o.base_weight)
    pbr: dict = {"baseColorFactor": [bw * float(x) for x in o.base_color] + [float(o.geometry_opacity)],
                 "metallicFactor": float(o.base_metalness), "roughnessFactor": float(o.specular_roughness)}
    if "base_color" in tex_index:
        pbr["baseColorTexture"] = tex("base_color")
        if images.get("_has_colour"):
            pbr["baseColorFactor"][:3] = [bw] * 3
    if "orm" in tex_index:
        pbr["metallicRoughnessTexture"] = tex("orm")
        pbr["metallicFactor"] = pbr["roughnessFactor"] = 1.0
    mat: dict = {"name": o.name or "material", "pbrMetallicRoughness": pbr, "doubleSided": bool(o.geometry_thin_walled)}
    if "occlusion" in tex_index or ("orm" in tex_index and "occlusion" in images):
        mat["occlusionTexture"] = tex("orm" if "orm" in tex_index else "occlusion")
    if "normal" in tex_index:
        mat["normalTexture"] = tex("normal")
    if images.get("_has_opacity") or o.geometry_opacity < 1.0:
        mat["alphaMode"] = "BLEND"
    lum = float(o.emission_luminance) * float(max(o.emission_color)) if o.emission_luminance > 0 else 0.0
    if "emission" in tex_index:
        mat["emissiveTexture"] = tex("emission")
        mat["emissiveFactor"] = [1.0, 1.0, 1.0]
        strength = images["emission"][1]["strength"]
    elif lum > 0:
        mx = float(max(o.emission_color))
        mat["emissiveFactor"] = [float(x) / mx for x in o.emission_color]
        strength = lum / NITS_PER_UNIT
    else:
        strength = 0.0
    if strength > 1.0:
        ext["KHR_materials_emissive_strength"] = {"emissiveStrength": strength}
    elif strength > 0:
        mat["emissiveFactor"] = [x * strength for x in mat["emissiveFactor"]]
    if o.specular_ior != 1.5:
        ext["KHR_materials_ior"] = {"ior": float(o.specular_ior)}
    if o.specular_weight != 1.0 or tuple(o.specular_color) != (1.0, 1.0, 1.0):
        ext["KHR_materials_specular"] = {"specularFactor": min(float(o.specular_weight), 1.0),
                                         "specularColorFactor": [float(x) for x in o.specular_color]}
    if o.transmission_weight > 0:
        ext["KHR_materials_transmission"] = {"transmissionFactor": float(o.transmission_weight)}
        if o.transmission_depth > 0 and not o.geometry_thin_walled:
            ext["KHR_materials_volume"] = {"thicknessFactor": 1.0, "attenuationDistance": float(o.transmission_depth),
                                           "attenuationColor": [float(x) for x in o.transmission_color]}
        if o.transmission_dispersion_scale > 0:
            ext["KHR_materials_dispersion"] = {
                "dispersion": 20.0 * float(o.transmission_dispersion_scale) / float(o.transmission_dispersion_abbe_number)}
    if o.coat_weight > 0:
        cc = {"clearcoatFactor": float(o.coat_weight), "clearcoatRoughnessFactor": float(o.coat_roughness)}
        if "coat" in tex_index:
            cc["clearcoatTexture"] = tex("coat")
        ext["KHR_materials_clearcoat"] = cc
    if o.fuzz_weight > 0:
        ext["KHR_materials_sheen"] = {"sheenColorFactor": [float(o.fuzz_weight) * float(x) for x in o.fuzz_color],
                                      "sheenRoughnessFactor": float(o.fuzz_roughness)}
    if o.specular_roughness_anisotropy > 0:
        ext["KHR_materials_anisotropy"] = {"anisotropyStrength": float(o.specular_roughness_anisotropy)}
    if o.thin_film_weight > 0:
        nm = float(o.thin_film_thickness) * 1000.0  # OpenPBR micrometres, glTF nanometres
        ext["KHR_materials_iridescence"] = {"iridescenceFactor": float(o.thin_film_weight),
                                            "iridescenceIor": float(o.thin_film_ior),
                                            "iridescenceThicknessMinimum": nm, "iridescenceThicknessMaximum": nm}
    if o.subsurface_weight > 0:
        ext["KHR_materials_diffuse_transmission"] = {"diffuseTransmissionFactor": float(o.subsurface_weight),
                                                     "diffuseTransmissionColorFactor": [float(x) for x in o.subsurface_color]}
    if ext:
        mat["extensions"] = ext
        used = sorted(ext)
    if "height" in images:
        f, info = images["height"]
        mat["extras"] = {"orrunfx_displacement": {"uri": f, "min_mm": info["min_mm"], "max_mm": info["max_mm"]}}
    return mat, used


def write_gltf(path: str | Path, em: ExportMesh, images: dict, surface, flags: dict | None = None) -> Path:
    """A .gltf with its .bin beside it: one mesh (POSITION, NORMAL, TANGENT, TEXCOORD_0), one material."""
    path = Path(path)
    flags = flags or {}
    blobs, views, accessors = [], [], []
    off = 0

    def add(arr, target, kind, comp=5126, minmax=False):
        nonlocal off
        b = np.ascontiguousarray(arr).tobytes()
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(b), "target": target})
        acc = {"bufferView": len(views) - 1, "componentType": comp, "count": len(arr), "type": kind}
        if minmax:
            acc["min"] = arr.min(0).tolist()
            acc["max"] = arr.max(0).tolist()
        accessors.append(acc)
        blobs.append(b + b"\0" * (-len(b) % 4))
        off += len(blobs[-1])
        return len(accessors) - 1

    pos = add(em.P.astype(np.float32), 34962, "VEC3", minmax=True)
    nrm = add(em.N.astype(np.float32), 34962, "VEC3")
    tan = add(em.T.astype(np.float32), 34962, "VEC4")
    uv = add(em.UV.astype(np.float32), 34962, "VEC2")
    idx = add(em.tris.astype(np.uint32).reshape(-1), 34963, "SCALAR", comp=5125)
    roles = [r for r in ("base_color", "orm", "normal", "emission", "coat") if r in images]
    if "orm" not in images and "occlusion" in images:  # occlusion alone (R of a grey map)
        roles.append("occlusion")
    tex_index = {r: k for k, r in enumerate(roles)}
    mat, used = gltf_material(surface, {**images, **flags}, tex_index)
    doc = {
        "asset": {"version": "2.0", "generator": "Orrastra texture export"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": path.stem, "rotation": [-0.7071067811865476, 0.0, 0.0, 0.7071067811865476]}],  # glTF is Y up
        "meshes": [{"name": path.stem, "primitives": [{
            "attributes": {"POSITION": pos, "NORMAL": nrm, "TANGENT": tan, "TEXCOORD_0": uv},
            "indices": idx, "material": 0}]}],
        "materials": [mat],
        "buffers": [{"uri": path.stem + ".bin", "byteLength": off}],
        "bufferViews": views, "accessors": accessors,
    }
    if roles:
        doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
        doc["images"] = [{"uri": images[r][0]} for r in roles]
        doc["textures"] = [{"sampler": 0, "source": k} for k in range(len(roles))]
    if used:
        doc["extensionsUsed"] = used
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / (path.stem + ".bin")).write_bytes(b"".join(blobs))
    path.write_text(json.dumps(doc, indent=1))
    return path


# -- MaterialX and USD -----------------------------------------------------------------------------------------------
def mtlx_material(surface, images: dict, unit_mm: float):
    """The OpenPBR surface with the exported maps bound to its inputs (``orrunfx.look.openpbr.MtlxMaterial``)."""
    from dataclasses import replace

    from ..look.openpbr import MtlxMaterial

    tex = {}
    if "base_color_rgb" in images:
        tex["base_color"] = images["base_color_rgb"][0]
        surface = replace(surface, base_color=(1.0, 1.0, 1.0))  # the map is the colour (base_weight still scales)
    if "roughness" in images:
        tex["specular_roughness"] = images["roughness"][0]
        tex["base_metalness"] = images["metalness"][0]
    if "opacity" in images:
        tex["geometry_opacity"] = images["opacity"][0]
    if "coat" in images:
        tex["coat_weight"] = images["coat"][0]
    if "emission" in images:
        tex["emission_color"] = images["emission"][0]
        surface = replace(surface, emission_luminance=images["emission"][1]["strength"] * NITS_PER_UNIT)
    disp = None
    if "height" in images:
        f, info = images["height"]
        span_units = (info["max_mm"] - info["min_mm"]) / unit_mm
        disp = (f, span_units, -info["min_mm"] / max(info["max_mm"] - info["min_mm"], 1e-12))
    return MtlxMaterial(surface, tex, "lin_rec709", images["normal"][0] if "normal" in images else "", disp)


def write_usd(path: str | Path, em: ExportMesh, images: dict, surface, mtlx_file: str | None = None,
              unit_mm: float = 1000.0) -> Path:
    """A .usda: the quads (faceVarying st, USD's v up), a UsdPreviewSurface material reading the maps, and the
    material's OpenPBR shader (``ND_open_pbr_surface_surfaceshader``, MaterialX render context) with the same
    constants; ``mtlx_file`` is noted on the material for tools that load the .mtlx."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    from ..look.openpbr import INPUTS, OpenPBR

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/root/mesh")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(em.P.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([len(f) for f in em.faces])
    mesh.CreateFaceVertexIndicesAttr(np.concatenate(em.faces).astype(np.int32).tolist())
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(em.N.astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy(np.stack([em.UV[:, 0], 1.0 - em.UV[:, 1]], 1).astype(np.float32)))
    mat = UsdShade.Material.Define(stage, "/root/material")
    if mtlx_file:
        mat.GetPrim().SetCustomDataByKey("orrunfx:mtlx", mtlx_file)
    reader = UsdShade.Shader.Define(stage, "/root/material/st")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    ps = UsdShade.Shader.Define(stage, "/root/material/preview")
    ps.CreateIdAttr("UsdPreviewSurface")

    def tex(role, out, cs="raw"):
        t = UsdShade.Shader.Define(stage, f"/root/material/{role}_tex")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(images[role][0])
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(cs)
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        kind = Sdf.ValueTypeNames.Float3 if out == "rgb" else Sdf.ValueTypeNames.Float
        return t, t.CreateOutput(out, kind)

    o = surface
    bw = float(o.base_weight)
    if "base_color_rgb" in images:
        t, c = tex("base_color_rgb", "rgb", "sRGB")
        t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(bw, bw, bw, 1.0))
        ps.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(c)
    else:
        ps.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[bw * float(x) for x in o.base_color]))
    for role, inp, const in (("roughness", "roughness", o.specular_roughness), ("metalness", "metallic", o.base_metalness),
                             ("opacity", "opacity", o.geometry_opacity), ("occlusion", "occlusion", 1.0),
                             ("coat", "clearcoat", o.coat_weight)):
        if role in images:
            _t, c = tex(role, "r")
            ps.CreateInput(inp, Sdf.ValueTypeNames.Float).ConnectToSource(c)
        elif role != "occlusion":
            ps.CreateInput(inp, Sdf.ValueTypeNames.Float).Set(float(const))
    ps.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(float(o.coat_roughness))
    ps.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(float(o.specular_ior))
    if "normal" in images:
        t, c = tex("normal", "rgb")
        t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
        t.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
        ps.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(c)
    if "emission" in images:
        k = images["emission"][1]["strength"]
        t, c = tex("emission", "rgb", "sRGB")
        t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(k, k, k, 1.0))
        ps.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(c)
    if "height" in images:
        info = images["height"][1]
        t, c = tex("height", "r")
        span = (info["max_mm"] - info["min_mm"]) / unit_mm  # the 16-bit map holds 0..1 over [min_mm, max_mm]
        t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(span, span, span, 1.0))
        b = info["min_mm"] / unit_mm
        t.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(b, b, b, 0.0))
        ps.CreateInput("displacement", Sdf.ValueTypeNames.Float).ConnectToSource(c)
        mat.GetPrim().SetCustomDataByKey("orrunfx:height_mm", Vt.Vec2dArray([(info["min_mm"], info["max_mm"])]))
    mat.CreateSurfaceOutput().ConnectToSource(ps.ConnectableAPI(), "surface")
    # OpenPBR in the MaterialX render context: the constants (maps live in the .mtlx, which binds them by name)
    op = UsdShade.Shader.Define(stage, "/root/material/open_pbr")
    op.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
    default = OpenPBR()
    for name in INPUTS:
        v = getattr(o, name)
        if v == getattr(default, name):
            continue
        if isinstance(v, bool):
            op.CreateInput(name, Sdf.ValueTypeNames.Bool).Set(v)
        elif isinstance(v, tuple):
            op.CreateInput(name, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, v)))
        else:
            op.CreateInput(name, Sdf.ValueTypeNames.Float).Set(float(v))
    mat.CreateSurfaceOutput("mtlx").ConnectToSource(op.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()
    return path


def export(store, qm: QuadMesh, folder: str | Path, name: str = "model", surface=None,
           size: int = 1024, formats=("gltf", "usd", "mtlx"), unit_mm: float = 1000.0) -> dict:
    """Bake and write: ``{format: path, "maps": [files], "stats": {...}}``. ``store`` as :func:`bake` takes it.
    ``surface``: the material's OpenPBR
    constants (default OpenPBR()); ``unit_mm``: millimetres a store unit (metres: 1000), for the height map."""
    from ..look.openpbr import OpenPBR, write_mtlx

    surface = OpenPBR(name=name) if surface is None else surface
    folder = Path(folder)
    em = export_mesh(qm)
    maps = bake(store, qm, size, em=em)
    images = write_images(maps, folder, name)
    out: dict = {"maps": sorted(f for f, _ in images.values()), "stats": maps.stats}
    flags = {"_has_colour": maps.has_colour, "_has_opacity": maps.has_opacity}
    mtlx_name = f"{name}.mtlx"
    if "mtlx" in formats:
        out["mtlx"] = write_mtlx(folder / mtlx_name, [mtlx_material(surface, images, unit_mm)])
    if "gltf" in formats:
        out["gltf"] = write_gltf(folder / f"{name}.gltf", em, images, surface, flags)
    if "usd" in formats:
        out["usd"] = write_usd(folder / f"{name}.usda", em, images, surface, mtlx_name if "mtlx" in formats else None,
                               unit_mm)
    return out
