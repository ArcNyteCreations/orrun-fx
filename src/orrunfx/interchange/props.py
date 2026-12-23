# SPDX-License-Identifier: GPL-3.0-or-later
"""A still prop from any file as the GLB that Field Import reads (core/import_nodes.py).

Field Import bakes a prop's textures into surface tiles and reads glTF for it. A USD, Alembic or FBX prop is written as
a GLB once, beside the import cache, and that one is imported; it is written again when the file or a texture changes.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import READS, images, read
from . import gltf_io, usd_io
from .model import Doc, Image, InterchangeError, Material, Mesh, Node, moved, triangles

VERSION = 1
NATIVE = (".gltf", ".glb")  # Field Import reads these itself
EXTS = tuple(e for e in READS if e not in NATIVE)
PLAIN = 64  # texels a side of the flat picture a surface without a texture gets


def as_glb(path: str | Path, folder: str | Path) -> Path:
    """The GLB of the prop at ``path``, made in ``folder`` when there is none for this version of the file."""
    path, folder = Path(path), Path(folder)
    if not path.is_file():
        raise InterchangeError(f"no file at {path}")
    base = hashlib.sha256(f"v{VERSION}|{path.resolve()}".encode()).hexdigest()[:24]
    out, note = folder / f"{base}.glb", folder / f"{base}.json"
    try:
        seen = json.loads(note.read_text("utf-8"))
        if out.is_file() and seen and all(_stamp(p) == s for p, s in seen.items()):
            return out
    except (OSError, ValueError, AttributeError):
        pass
    d = read(path)
    reads = {str(path)} | {im.path for m in d.materials for im in m.images.values() if im.path} | _layers(path)
    stamps = {p: _stamp(p) for p in reads}
    folder.mkdir(parents=True, exist_ok=True)
    gltf_io.write(prop(d), out)
    tmp = note.with_name(f"{note.name}.{os.getpid()}")
    tmp.write_text(json.dumps(stamps), "utf-8")
    tmp.replace(note)
    return out


def _stamp(p: str) -> list:
    try:
        st = os.stat(p)
        return [st.st_size, st.st_mtime_ns]
    except OSError:
        return []


def _layers(path: Path) -> set[str]:
    """A USD file's other layers on disk."""
    if not path.suffix.lower().startswith(".usd"):
        return set()
    from pxr import Usd

    stage = Usd.Stage.Open(str(path))
    return {x.realPath for x in stage.GetUsedLayers() if x.realPath and os.path.isfile(x.realPath)}


def prop(d: Doc) -> Doc:
    """``d`` standing still at its first frame as separate meshes in the scene's own space, one material each, every one
    with texture coordinates and a colour picture (what the tile baker needs)."""
    s = d.at(float(d.frames[0]))
    out = Doc(fps=d.fps)
    grey = Material("plain", (0.8, 0.8, 0.8))
    for i, n in enumerate(s.nodes):
        x = n.data
        if not isinstance(x, Mesh) or not len(x.counts):
            continue
        p = s.world_points(i)
        N = None
        if x.normals is not None and x.skin is None:
            N = np.asarray(x.normals, float) @ np.linalg.pinv(s.world(i)[:3, :3])
            size = np.linalg.norm(N, axis=1, keepdims=True)
            N = N / np.where(size > 0, size, 1.0)
        corner, poly = triangles(x.counts, x.indices)
        which = np.zeros(len(x.counts), int) - 1 if x.material is None else np.asarray(x.material)
        for k in np.unique(which[poly]):
            c = corner[which[poly] == k].reshape(-1)
            m = grey if k < 0 else s.materials[k]
            idx = np.asarray(x.indices)[c]
            uv = None if x.uv is None else np.asarray(x.uv, float)[c]
            if uv is None or "colour" not in m.images:
                m, uv = _flat(m, p[idx]) if not m.images or uv is None else (_coloured(m), uv)
            used, idx = np.unique(idx, return_inverse=True)
            out.materials.append(m)
            out.add(Node(f"{n.name}_{len(out.nodes)}", -1, np.eye(4), Mesh(
                p[used], np.full(len(idx) // 3, 3), idx, uv, None if N is None else N[c],
                np.full(len(idx) // 3, len(out.materials) - 1))))
    if not out.nodes:
        raise InterchangeError("the file holds no mesh")
    return out


def body_usd(path: str | Path, folder: str | Path) -> Path:
    """A body in an FBX or Alembic file as a USD of its meshes in their rest shape (Import Body reads USD: it keeps
    points shared across texture seams, which glTF splits)."""
    d = read(path)
    s = d.at(float(d.frames[0]))
    out = Doc(fps=d.fps, materials=s.materials)
    for i, n in enumerate(s.nodes):
        x = n.data
        if isinstance(x, Mesh) and len(x.counts):
            place = s.world(i) if x.skin is None else s.world(x.skin.skeleton) @ x.skin.bind
            out.add(Node(n.name, -1, np.eye(4), replace(x, points=moved(place, x.points), skin=None, normals=None)))
    if not out.nodes:
        raise InterchangeError("the file holds no visible mesh")
    to = Path(folder) / f"{Path(path).stem}.usdc"
    usd_io.write(out, to)
    return to


def _solid(name: str, rgb) -> Image:
    px = np.full((PLAIN, PLAIN, 4), 255, np.uint8)
    px[..., :3] = np.asarray(rgb)
    return images.png(px, name)


def _srgb(c) -> np.ndarray:
    c = np.clip(np.asarray(c, float), 0.0, 1.0)
    return np.round(255 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)).astype(int)


def _coloured(m: Material) -> Material:
    return replace(m, colour=(1.0, 1.0, 1.0), images={**m.images, "colour": _solid("colour", _srgb(m.colour))})


def _flat(m: Material, c: np.ndarray) -> tuple[Material, np.ndarray]:
    """A material without pictures as flat ones, and made-up coordinates: each triangle seen along its main axis."""
    t = c.reshape(-1, 3, 3)
    axis = np.argmax(np.abs(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])), 1)
    keep = np.array([[1, 2], [0, 2], [0, 1]])[axis]
    lo, size = c.min(0), float(np.ptp(c, axis=0).max()) or 1.0
    uv = np.take_along_axis((t - lo) / size, keep[:, None, :].repeat(3, 1), 2).reshape(-1, 2)
    rough = _solid("metal_rough", [255, round(255 * m.roughness), round(255 * m.metallic)])
    flat = replace(m, colour=(1.0, 1.0, 1.0), roughness=1.0, metallic=1.0,
                   images={"colour": _solid("colour", _srgb(m.colour)), "metal_rough": rough})
    return flat, uv


__all__ = ["EXTS", "NATIVE", "as_glb", "body_usd", "prop"]
