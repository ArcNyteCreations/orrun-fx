# SPDX-License-Identifier: GPL-3.0-or-later
"""Field Import: a textured prop (glTF or GLB with PBR textures, or a saved brick store) in as a field.

The prop becomes U1 brick stores with surface tiles (``unified.materials.import_parts``: one store per textured
mesh, its colour, roughness + metal, occlusion and normal maps baked into 4x4-block tiles), kept on disk under the
file's content hash, so a second import (or reopening the scene) only maps the saved store. On the field wire it is
an ``external`` shape whose distance is the store's; every field node works on it as on any shape.

The tiles are what the renderer shades with: :func:`textured_parts` says which imported stores a field is made of
(and where they sit) when it is only those, moved or joined, so Rendered and pictures draw their textures. A field
that cuts into or blends an import shows the display colour: carrying tiles through cuts is later work.

glTF is Y-up; the app is Z-up, so an import is turned +90 degrees about X (glTF's -Z forward becomes +Y).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import weakref
from pathlib import Path

import numpy as np

from ..fields.model import FieldError, FieldModel
from .field_nodes import FIELD_OUT
from .nodegraph import GraphError, node
from .params import ParamSpec

VERSION = 1  # of the import (cache key): bump when import_parts' output changes
EXTS = (".gltf", ".glb")
ALL_EXTS = (*EXTS, ".usd", ".usda", ".usdc", ".usdz", ".abc", ".fbx")  # the rest go through interchange/props.py
MAX_BYTES = 2 << 30  # a prop's files together
Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
_LOCK = threading.Lock()  # one import at a time (an import holds the prop's textures in memory)
_STORES: weakref.WeakValueDictionary = weakref.WeakValueDictionary()  # content key -> store, while a field holds it


def readable(path: str | Path) -> bool:
    """Whether Field Import reads this kind of file."""
    return Path(path).suffix.lower() in ALL_EXTS


def cache_dir() -> Path:
    """``ORRUNFX_IMPORT_CACHE_DIR``, else ``imports`` beside the disk node cache folder."""
    env = os.environ.get("ORRUNFX_IMPORT_CACHE_DIR")
    if env:
        return Path(env)
    from .nodecache import default_dir

    return default_dir().parent / "imports"


def _gltf_json(path: Path) -> dict:
    """A .gltf's JSON, or a .glb's JSON chunk (without reading its binary chunk)."""
    with open(path, "rb") as f:
        head = f.read(20)
        if len(head) >= 20 and int.from_bytes(head[:4], "little") == 0x46546C67:  # GLB: header, then JSON chunk
            n = int.from_bytes(head[12:16], "little")
            return json.loads(f.read(n).decode("utf-8")) if head[16:20] == b"JSON" else {}
    return json.loads(path.read_text(encoding="utf-8"))


def _files(path: Path) -> list[Path]:
    """The prop file and every file it reads (its external buffers and images, .gltf or .glb), for the key."""
    from ..unified.materials import _uri

    g = _gltf_json(path)
    return [path] + [_uri(path, x["uri"]) for x in (*g.get("buffers", []), *g.get("images", [])) if "uri" in x]


_KEYS: dict[tuple, str] = {}  # (files' paths, sizes and change times, settings) -> content key: hashed once


def content_key(path: str | Path, scale: float, detail: float) -> str:
    """What an import's cache entry is named by: the bytes of the prop's files and the import settings (hashed
    once per version of the files: a recook with unchanged files reuses the key)."""
    path = Path(path)
    files = _files(path)
    stamp = (tuple((str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files), float(scale),
             float(detail))
    key = _KEYS.get(stamp)
    if key is None:
        key = _KEYS[stamp] = _hash(files, scale, detail)
    return key


def _hash(files: list[Path], scale: float, detail: float) -> str:
    h = hashlib.sha256(f"v{VERSION}-s{float(scale)!r}-d{float(detail)!r}".encode())
    total = 0
    for p in files:
        total += p.stat().st_size
        if total > MAX_BYTES:
            raise ValueError(f"{files[0].name}: the prop's files are over {MAX_BYTES >> 30} GB")
        with open(p, "rb") as f:
            for block in iter(lambda f=f: f.read(1 << 22), b""):
                h.update(block)
    return h.hexdigest()[:32]


def _turned(maps: dict, scale: float) -> dict:
    """The prop's parts turned Z-up and scaled to metres (points, normals and tangents alike)."""
    from dataclasses import replace

    R = Y_UP_TO_Z_UP * float(scale)
    out = {}
    for k, parts in maps.items():
        out[k] = []
        for pt in parts:
            vt = None
            if pt.tangents is not None:
                vt = np.asarray(pt.tangents, np.float64).copy()
                vt[:, :3] = vt[:, :3] @ Y_UP_TO_Z_UP.T
            vn = None if pt.normals is None else np.asarray(pt.normals, np.float64) @ Y_UP_TO_Z_UP.T
            out[k].append(replace(pt, points=np.asarray(pt.points, np.float64) @ R.T, normals=vn, tangents=vt))
    return out


def import_store(path: str | Path, scale: float = 1.0, detail: float = 0.75, log=lambda _s: None):
    """The prop at ``path`` as a U1 brick store with surface tiles: a saved store folder is opened as is; a glTF
    or GLB is imported once (``detail``: tile texels per texture texel, 0.75 keeps full quality) and then read
    from the import cache. Returns (store, content key)."""
    from ..unified import bricks as B

    path = Path(path)
    if path.is_dir():
        if not (path / "meta.json").is_file():
            raise ValueError(f"{path}: a folder without a brick store (meta.json)")
        meta = (path / "meta.json").stat()  # meta.json is written last: a re-saved store gets a new key
        key = "store-" + hashlib.sha256(f"{path.resolve()}|{meta.st_mtime_ns}|{meta.st_size}".encode()).hexdigest()[:24]
        st = _STORES.get(key)
        if st is None:
            st = B.open_store(path)
            _STORES[key] = st
        return st, key
    if not readable(path):
        raise ValueError(f"{path.name}: Field Import reads {', '.join(ALL_EXTS)} files (or a saved brick store folder)")
    if not path.is_file():
        raise ValueError(f"no file at {path}")
    name = path.stem
    if path.suffix.lower() not in EXTS:  # another tool's file: written once as the GLB this reads
        from ..interchange.props import as_glb

        path = as_glb(path, cache_dir().with_name(cache_dir().name + "-glb"))
    if not (0 < float(scale) < 1e6) or not (0.1 <= float(detail) <= 4.0):
        raise ValueError("scale must be above 0 and detail from 0.1 to 4")
    key = content_key(path, scale, detail)
    st = _STORES.get(key)
    if st is not None:
        return st, key
    with _LOCK:
        st = _STORES.get(key)
        if st is not None:
            return st, key
        folder = cache_dir() / key
        if (folder / "meta.json").is_file():
            st = B.open_store(folder)
        else:
            from . import progress
            from ..unified import materials as M

            progress.report(0, 3, f"reading {path.name}")
            maps = _turned(M.load_maps(path), scale)
            progress.report(1, 3, f"baking {path.name} into bricks and surface tiles")
            st = M.import_parts(maps, step=float(detail), log=log)
            st.name = name
            progress.report(2, 3, "saving the import")
            tmp = folder.with_name(folder.name + f".part{os.getpid()}")
            B.save(st, tmp)
            _save_meshes(tmp / MESHES, [(pt.points, pt.tris) for pt in maps["colour"]])
            try:
                tmp.rename(folder)
            except OSError:  # another process saved it first: use theirs
                import shutil

                shutil.rmtree(tmp, ignore_errors=True)
            st = B.open_store(folder)  # mapped from disk: the arrays don't stay in memory twice
            progress.report(3, 3, "")
        _STORES[key] = st
    return st, key


MESHES = "meshes.npz"  # beside an import's store: each part's welded triangles (its exact distance)


def _save_meshes(path: Path, parts: list) -> None:
    from ..unified import meshsdf

    arrays = {}
    for i, (P, T) in enumerate(parts):
        V, W = meshsdf.weld(P, T)
        arrays[f"V{i}"], arrays[f"T{i}"] = V, W.astype(np.int64)
    np.savez(path, **arrays)


def load_meshes(folder: Path) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """An import's part meshes (welded points, triangles), or None for a store saved without them."""
    p = Path(folder) / MESHES
    if not p.is_file():
        return None
    with np.load(p) as z:
        n = len([k for k in z.files if k.startswith("V")])
        return [(np.asarray(z[f"V{i}"], np.float64), np.asarray(z[f"T{i}"], np.int64)) for i in range(n)]


SHELL_CELLS = 1.25  # an open mesh's shell half thickness, in cells of the bake: 0.75 and 1.0 showed dashes (both walls in one cell), 1.5 swells
SHELL_VIEW_CELLS = 256  # outside a bake: cells across the prop, as the view's full bake (field_store.VIEW_CELLS)


def is_open(T: np.ndarray) -> bool:
    """True when a welded mesh has an edge with only one triangle: it has no inside to sign its distance by."""
    T = np.asarray(T, np.int64).reshape(-1, 3)
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return bool((cnt == 1).any())


def _mesh_distance(V: np.ndarray, T: np.ndarray):
    """The exact distance to one part's triangles, as ``materials.part_store`` reads it: the compiled core, else
    the numpy twin for small meshes and a BVH (Warp) for big ones."""
    from . import native
    from ..unified import meshsdf
    from ..unified.colour import Part

    if native.wants("sdf_eval", None) or len(T) <= meshsdf.TWIN_MAX:
        return meshsdf.distance(V, T)[0]
    from ..unified.materials import exact_mesh_distance

    return exact_mesh_distance(Part(V, T, np.zeros((len(V), 2)), np.zeros((1, 1, 3), np.uint8)))


class StoreShape:
    """An imported store as an ``external`` recipe shape: its distance, bounds and Lipschitz bound. With the
    import's ``meshes`` the distance is the exact distance to their triangles (what the store was baked from; the
    compiled core reads them as "mesh" nodes, ``sdf_native``); without, the store's own trilinear read.

    An OPEN mesh (an edge with one triangle: most game props, like the SciFi Helmet's 18 open edge loops) has no
    inside, and signing its distance by the nearest face's side made phantom sheets across the openings that
    buried detail in the shape-only view (13% of its surface 2+ cm off the mesh). It is read as a shell instead,
    ``SHELL_CELLS`` (1.25) cells of the bake thick on each side (``sdf_native.BAKE_CELL``): every surface stays, nothing
    is added, at the cost of the shell's swelling and of being hollow when cut. Closed meshes keep their sign."""

    def __init__(self, store, key: str, meshes: list | None = None):
        self.store = store
        self.ref = "import-" + key
        self.meshes = meshes
        self.open = [is_open(T) for _V, T in meshes] if meshes else []
        self._dist = None
        self.unpainted: FieldModel | None = None  # Field Paint's result: the field before the paint (view_bricks)
        self.parts: list[StoreShape] = []  # a group's variants, held so that another group reuses them

    def shell_halves(self) -> list[float]:
        """Per part mesh: the half thickness of its shell at the cell being baked (0 for closed meshes)."""
        from ..unified.sdf_native import BAKE_CELL

        cell = BAKE_CELL.get()
        if cell is None:
            lo, hi = self.store.bounds()
            cell = float(np.max(np.asarray(hi) - np.asarray(lo))) / SHELL_VIEW_CELLS
        return [SHELL_CELLS * cell if o else 0.0 for o in self.open]

    def distance(self, p):
        p = np.asarray(p, np.float64)
        if not self.meshes:
            return self.store.distance(p)
        if self._dist is None:
            self._dist = [_mesh_distance(V, T) for V, T in self.meshes]
        out = None
        for d, half in zip(self._dist, self.shell_halves(), strict=True):
            e = d(p)
            if half > 0:
                e = np.abs(e) - half
            out = e if out is None else np.minimum(out, e)
        return out

    def bounds(self):
        lo, hi = self.store.bounds()
        pad = 2.0 * self.store.cell + max(self.shell_halves(), default=0.0)  # an open mesh's shell sticks out
        return np.asarray(lo, np.float64) - pad, np.asarray(hi, np.float64) + pad

    def lipschitz(self) -> float:
        return float(getattr(self.store, "lipschitz", 1.0) or 1.0)

    def register(self) -> StoreShape:
        """The registered shape for this content (a live twin when there is one: see sculpt_nodes.BodyShape)."""
        from splatchar.model.recipe import EXTERNALS

        return EXTERNALS.setdefault(self.ref, self)


def store_of(f: FieldModel):
    """The imported store a field's root is, or None."""
    from splatchar.model.recipe import EXTERNALS

    n = f.nodes[f.root]
    if n.get("kind") != "external":
        return None
    return getattr(EXTERNALS.get(n["ref"]), "store", None)


def _matrix(t: dict | None) -> np.ndarray:
    """A recipe transform (scale, then rotate, then move) as a 3x4 local-to-world matrix."""
    m = np.eye(3, 4)
    if not t:
        return m
    from splatchar.model import sdf

    R = sdf.rotation_matrix(t["rotate"]) if "rotate" in t else np.eye(3)
    m[:, :3] = R * float(t.get("scale", 1.0))
    m[:, 3] = np.asarray(t.get("translate", (0.0, 0.0, 0.0)), np.float64)
    return m


def _then(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    m = np.eye(3, 4)
    m[:, :3] = outer[:, :3] @ inner[:, :3]
    m[:, 3] = outer[:, :3] @ inner[:, 3] + outer[:, 3]
    return m


def textured_parts(f: FieldModel, ground: bool = False) -> list[tuple[object, np.ndarray]] | None:
    """The imported stores ``f`` is made of, each with its 3x4 local-to-world matrix, when ``f`` is only imports
    with surface tiles, moved, turned, scaled or joined by sharp unions (so drawing each store where it sits
    is the field's surface). None when anything else is in it (a cut, a blend, another shape, a material tag
    on part of it is fine). ``ground`` (what draws the picture passes it): terrain and rocks count too, whose surface
    is scanned layers mixed by weights in their bricks and not tiles (fields/ground.py)."""
    from splatchar.model.recipe import EXTERNALS

    nodes = f.nodes
    out: list[tuple[object, np.ndarray]] = []

    def walk(nid: str, m: np.ndarray) -> bool:
        n = nodes.get(nid)
        if n is None:
            return False
        m = _then(m, _matrix(n.get("transform")))
        k = n.get("kind")
        if k == "external":
            st = getattr(EXTERNALS.get(n["ref"]), "store", None)
            if st is None or not (has_tiles(st) or (ground and has_ground(st))):
                return False
            out.append((st, m))
            return True
        if k == "union" and n.get("blend", "sharp") == "sharp" and float(n.get("radius", 0.0)) == 0.0:
            return all(walk(c, m) for c in n.get("children", ()))
        return False

    return out if walk(f.root, np.eye(3, 4)) and out else None


def store_instances(store, matrix=None) -> list[tuple[object, np.ndarray]]:
    """A store's own bricks and its assembly's referenced stores, each with its 3x4 local-to-world matrix (the
    store's ``matrix``, default identity, then each instance's)."""
    m = np.eye(3, 4) if matrix is None else np.asarray(matrix, np.float64).reshape(3, 4)
    out = []
    if store.levels and len(store.levels[0]) and store.levels[0].sdf is not None:
        out.append((store, m))
    for ref_i, xf in zip(np.asarray(store.inst_ref, np.int64), np.asarray(store.inst_xf, np.float64), strict=True):
        inner = np.empty((3, 4))
        inner[:, :3] = m[:, :3] @ xf[:, :3]
        inner[:, 3] = m[:, :3] @ xf[:, 3] + m[:, 3]
        out += store_instances(store.refs[int(ref_i)], inner)
    return out


def has_tiles(store) -> bool:
    """A store (or an assembly's referenced stores) with colour, material or normal tiles at level 0."""
    if store.levels and len(store.levels[0]) and store.tile_channels and store.levels[0].ntiles:
        return True
    return any(has_tiles(r) for r in getattr(store, "refs", ()))


def has_ground(store) -> bool:
    """A store, or an assembly's referenced stores, with a ground surface (scanned layers by weight)."""
    return getattr(store, "ground", None) is not None or any(has_ground(r) for r in getattr(store, "refs", ()))


@node("field_import", "Field Import", "field", "field", outputs=[FIELD_OUT],
      params={"path": ParamSpec("File", text=True, max_len=4096,
                                help="A textured prop: a glTF, USD, Alembic or FBX file with PBR textures (base colour, metal + "
                                     "roughness, occlusion, normal map), or a saved brick store folder"),
              "scale": ParamSpec("Scale", "", 1e-4, 1e4, 0.01, 10.0, 0.01, 4,
                                 help="The file's units in metres (glTF is in metres: 1)"),
              "detail": ParamSpec("Texture detail", "", 0.1, 4.0, 0.25, 2.0, 0.05, 2,
                                  help="Tile texels per texture texel: 0.75 keeps the textures' full quality; "
                                       "lower is coarser and smaller")},
      defaults={"path": "", "scale": 1.0, "detail": 0.75},
      summary="A textured prop (glTF or GLB) with its textures as surface tiles")  # fmt: skip
def _field_import(ctx, inputs, p):
    """A textured prop in as a field: its shape as bricks and its textures as surface tiles, which Rendered and
    pictures shade with (also when the prop is moved or joined to other imports). The first import of a file
    bakes it (minutes for a big prop); after that it opens from the import cache."""
    path = str(p["path"]).strip()
    if not path:
        raise GraphError(f"node {ctx.node_id!r}: pick a glTF, USD, Alembic or FBX file (File)")
    try:
        st, key = import_store(Path(path).expanduser(), float(p["scale"]), float(p["detail"]))
    except (OSError, ValueError, KeyError, IndexError) as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    if not st.levels and not len(getattr(st, "refs", ())):
        raise GraphError(f"node {ctx.node_id!r}: the prop has no surface")
    shape = StoreShape(st, key, load_meshes(st.folder) if st.folder is not None else None).register()
    try:
        return {"field": FieldModel({ctx.node_id: {"kind": "external", "ref": shape.ref}}, ctx.node_id)}
    except FieldError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
