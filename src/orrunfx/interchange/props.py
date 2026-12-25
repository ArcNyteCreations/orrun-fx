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

from . import READS, gltf_io, images, read, usd_io
from .files import parts
from .model import Doc, Image, InterchangeError, Material, Mesh, Node, Skeleton, Skin, facing, moved, triangles

VERSION = 2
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
    reads = {str(path)} | {im.path for m in d.materials for im in m.images.values() if im.path} | set(parts(path))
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


def prop(d: Doc) -> Doc:
    """``d`` standing still at its first frame as separate meshes in the scene's own space, one material each, every one
    with texture coordinates and a colour picture (what the tile baker needs)."""
    s = d.at(float(d.frames[0]))
    s.materials = [replace(m, images=images.for_web(m.images)[0]) for m in s.materials]
    out = Doc(fps=d.fps)
    grey = Material("plain", (0.8, 0.8, 0.8))
    for i, n in enumerate(s.nodes):
        x = n.data
        if not isinstance(x, Mesh) or not len(x.counts):
            continue
        p = s.world_points(i)
        place = s.world(i) if x.skin is None else s.world(x.skin.skeleton) @ x.skin.bind
        x = facing(x, place)
        N = None
        if x.normals is not None and x.skin is None:
            N = np.asarray(x.normals, float) @ np.linalg.pinv(place[:3, :3])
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


SIZED = 0.005  # a bone stretched by this much more or less than the figure's others carries a size
SIZED_SHARE = 0.05  # and this share of a figure's points must follow such bones: a scaled prop or hair bone is no proportion


def _sized(sk: Skeleton) -> np.ndarray:
    """(J, 4, 4) what takes each bone's points from the bind pose to the same pose with the bones' sizes: a joint keeps
    the turn it was bound with and takes its length and stretch from the frame."""
    local = np.array(sk.local, float)
    for j, p in enumerate(sk.parents):
        rest = sk.bind[j] if p < 0 else np.linalg.inv(sk.bind[p]) @ sk.bind[j]
        u, _, vt = np.linalg.svd(rest[:3, :3])
        local[j, :3, :3] = u @ vt * np.linalg.norm(local[j, :3, :3], axis=0)
    return replace(sk, local=local).posed() @ np.linalg.inv(sk.bind)


def _uneven(m: np.ndarray, skins: list[Skin]) -> bool:
    """Whether a good part of the points that follow bones ``m`` are stretched unlike the rest."""
    size = np.abs(np.linalg.det(m[:, :3, :3])) ** (1 / 3)
    each = np.concatenate([(k.weights * size[k.joints]).sum(1) for k in skins])
    return bool((np.abs(each / max(np.median(each), 1e-30) - 1.0) > SIZED).mean() > SIZED_SHARE)


def body_parts(s: Doc) -> list[tuple[Node, Mesh, np.ndarray]]:
    """The visible meshes of a still scene, and the matrix (4, 4) that puts each in its rest shape in the scene. Where the
    bones carry sizes (Character Creator keeps part of a figure's proportions there) the rest shape alone is another
    person, so the sizes are put on, with one matrix a point (N, 4, 4)."""
    meshes = [(i, n, n.data) for i, n in enumerate(s.nodes) if isinstance(n.data, Mesh) and len(n.data.counts)]
    # asked of the whole figure: an eyeball that follows one bone can't tell by itself. The reader may hold one set of
    # bones twice, for meshes bound in different poses, so figures are told apart by their bones' names.
    figures: dict[tuple, list[Skin]] = {}
    bones: dict[int, np.ndarray] = {}
    for _, _, x in meshes:
        if x.skin is not None:
            sk = s.nodes[x.skin.skeleton].skeleton()
            figures.setdefault(tuple(sk.names), []).append(x.skin)
            if x.skin.skeleton not in bones:
                bones[x.skin.skeleton] = _sized(sk)
    sized = {names: any(_uneven(bones[k], [q for q in skins if q.skeleton == k]) for k in {q.skeleton for q in skins})
             for names, skins in figures.items()}  # fmt: skip
    out = []
    for i, n, x in meshes:
        if x.skin is None:
            out.append((n, x, s.world(i)))
            continue
        k = x.skin
        home = s.world(k.skeleton)
        if sized[tuple(s.nodes[k.skeleton].skeleton().names)]:
            m = np.einsum("nk,nkab->nab", k.weights, bones[k.skeleton][k.joints])
            out.append((n, x, home @ m @ k.bind))
        else:
            out.append((n, x, home @ k.bind))
    return out


def body_joints(s: Doc, x: Mesh, m: np.ndarray) -> np.ndarray:
    """(J, 3) where the bones that ``x`` follows stand in the scene, for a part and its matrix from :func:`body_parts`."""
    assert x.skin is not None
    sk = s.nodes[x.skin.skeleton].skeleton()
    at = _sized(sk) @ sk.bind if m.ndim == 3 else sk.bind
    return (s.world(x.skin.skeleton) @ at)[:, :3, 3]


def through(m: np.ndarray, p: np.ndarray, at=slice(None)) -> np.ndarray:
    """Points ``p`` (those numbered ``at``) through a part's matrix from :func:`body_parts`."""
    return moved(m, p) if m.ndim == 2 else np.einsum("nab,nb->na", m[at, :3, :3], p) + m[at, :3, 3]


def body_scene(path: str | Path) -> Doc:
    """A body file standing still at its first frame."""
    d = read(path)
    return d.at(float(d.frames[0]))


def body_usd(path: str | Path, folder: str | Path, scene: Doc | None = None) -> Path:
    """A body in an FBX or Alembic file as a USD of its meshes in their rest shape (Import Body reads USD: it keeps
    points shared across texture seams, which glTF splits). ``scene``: the file, where it is read already."""
    s = body_scene(path) if scene is None else scene
    out = Doc(fps=s.fps, materials=s.materials)
    for n, x, m in body_parts(s):
        one = m if m.ndim == 2 else m[0]
        out.add(Node(n.name, -1, np.eye(4), replace(facing(x, one), points=through(m, x.points), skin=None, normals=None,
                                                    shapes={})))  # fmt: skip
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


__all__ = ["EXTS", "NATIVE", "as_glb", "body_joints", "body_parts", "body_scene", "body_usd", "prop", "through"]
