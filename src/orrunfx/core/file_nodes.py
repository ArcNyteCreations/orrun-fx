# SPDX-License-Identifier: GPL-3.0-or-later
"""File Geometry: the meshes, points and curves of a USD, Alembic, glTF or FBX file, moving as they do in the file.

For what other tools animated or simulated: a cache, a walking character, a blocked-out set. It is geometry on the
wire, so geometry nodes work on it and it renders; a prop to model with comes in through Field Import instead.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ..interchange import model as M
from ..interchange.files import parts, stamp
from .geometry import Geometry
from .geo_nodes import GEO_OUT
from .nodegraph import KEY_EXTRA, GraphError, node
from .params import ParamSpec

KEEP = 2  # files held in memory
_DOCS: OrderedDict[tuple, M.Doc] = OrderedDict()
_LOCK = threading.Lock()


def version(path: str | Path) -> tuple:
    """What tells one version of a scene file from the next, the files it is made of included."""
    return tuple(stamp(p) for p in parts(path))


def file_doc(path: str | Path, fps: float) -> M.Doc:
    """The file read at ``fps``, kept while it is among the last ones used."""
    from ..interchange import read

    key = (str(path), version(path), float(fps))
    with _LOCK:
        d = _DOCS.get(key)
        if d is None:
            d = _DOCS[key] = read(path, fps=fps)
            while len(_DOCS) > KEEP:
                _DOCS.popitem(last=False)
        _DOCS.move_to_end(key)
        return d


def _wanted(d: M.Doc, names: str) -> list[int]:
    """The nodes that ``names`` lists (words, ``*`` allowed), with everything under them; all when it is empty."""
    from fnmatch import fnmatchcase

    words = names.replace(",", " ").split()
    if not words:
        return list(range(len(d.nodes)))
    on: set[int] = set()
    for i, n in enumerate(d.nodes):
        if n.parent in on or any(fnmatchcase(n.name, w) for w in words):
            on.add(i)
    return sorted(on)


def doc_geometry(d: M.Doc, frame: float, names: str = "", scale: float = 1.0) -> Geometry:
    """``d`` at ``frame`` as one geometry: points P (and pscale), faces with ``name``, ``file_material`` and Cd, UVs and
    normals on their corners, curves as open lines."""
    s = d.at(frame)
    points, start, corners, closed, owner, colour, mats = [], [0], [], [], [], [], []
    uvs, normals, widths = [], [], []
    base = 0
    for i in _wanted(s, names):
        n = s.nodes[i]
        x = n.data
        if not isinstance(x, (M.Mesh, M.Points, M.Curves)):
            continue
        p = s.world_points(i) * scale
        if isinstance(x, M.Mesh):
            x = M.facing(x, s.world(i) if x.skin is None else s.world(x.skin.skeleton) @ x.skin.bind)
        wide = np.zeros(len(p))
        if isinstance(x, M.Mesh):
            k = int(np.sum(x.counts))
            corners.append(np.asarray(x.indices, np.int64) + base)
            start.extend((start[-1] + np.cumsum(x.counts)).tolist())
            closed.append(np.ones(len(x.counts), bool))
            which = x.material if x.material is not None else np.full(len(x.counts), -1)
            table = np.array([*(m.colour for m in s.materials), (0.8, 0.8, 0.8)], float)
            colour.append(table[which])
            mats.append(np.array([*(m.name for m in s.materials), ""], object)[which])
            uvs.append(np.asarray(x.uv, float) if x.uv is not None else np.zeros((k, 2)))
            normals.append(_corner_normals(x, p, s, i))
        elif isinstance(x, M.Curves):
            k = int(np.sum(x.counts))
            corners.append(np.arange(k) + base)
            start.extend((start[-1] + np.cumsum(x.counts)).tolist())
            closed.append(np.zeros(len(x.counts), bool))
            colour.append(np.full((len(x.counts), 3), 0.8))
            mats.append(np.full(len(x.counts), "", object))
            uvs.append(np.zeros((k, 2)))
            normals.append(np.zeros((k, 3)))
        if not isinstance(x, M.Mesh):
            w = np.asarray(x.widths, float)
            wide[:] = scale * (w if w.ndim == 0 or len(w) == len(p) else float(np.mean(w)))
        if closed and not isinstance(x, M.Points):
            owner.append(np.full(len(x.counts), n.name, object))
        points.append(p)
        widths.append(wide)
        base += len(p)
    g = Geometry.from_points(np.concatenate(points) if points else np.zeros((0, 3)))
    if any((w > 0).any() for w in widths):
        g.set_attrib("point", "pscale", 0.5 * np.concatenate(widths))
    if corners:
        g.vertex_point = np.concatenate(corners)
        g.prim_start = np.asarray(start, np.int64)
        g.prim_closed = np.concatenate(closed)
        g.set_attrib("prim", "name", np.concatenate(owner), type="string")
        g.set_attrib("prim", "file_material", np.concatenate(mats), type="string")
        g.set_attrib("prim", "Cd", np.concatenate(colour))
        g.set_attrib("vertex", "uv", np.concatenate(uvs))
        g.set_attrib("vertex", "N", np.concatenate(normals))
    return g


def _corner_normals(x: M.Mesh, p: np.ndarray, s: M.Doc, i: int) -> np.ndarray:
    """The file's normals turned into the scene, or the faces' own where it has none (or a skeleton bends them)."""
    if x.normals is not None and x.skin is None:
        n = np.asarray(x.normals, float) @ np.linalg.pinv(s.world(i)[:3, :3])
    else:
        tri, poly = M.triangles(x.counts, x.indices)
        c = p[np.asarray(x.indices)[tri]]
        face = np.zeros((len(x.counts), 3))
        np.add.at(face, poly, np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]))
        n = np.repeat(face, x.counts, axis=0)
    size = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.where(size > 0, size, 1.0)


@node("file_geometry", "File Geometry", "geometry", "geometry", outputs=[GEO_OUT], time_dependent=True,
      params={"path": ParamSpec("File", text=True, max_len=4096,
                                help="A USD (.usd .usda .usdc .usdz), Alembic (.abc), glTF (.gltf .glb) or FBX file"),
              "objects": ParamSpec("Objects", text=True,
                                   help="Names from the file to keep, with everything under them (* allowed); empty "
                                        "keeps them all"),
              "scale": ParamSpec("Scale", "", 1e-6, 1e6, 0.01, 10.0, 0.01, 4,
                                 help="On top of the file's own units. An Alembic file names none and is read as metres: "
                                      "0.01 for one made in centimetres"),
              "offset": ParamSpec("Start later", "frames", -1e6, 1e6, -100.0, 100.0, 1.0, 1,
                                  help="Frames to move the file's motion along the timeline"),
              "speed": ParamSpec("Speed", "", 0.0, 100.0, 0.1, 4.0, 0.05, 2,
                                 help="1 plays the file at its own speed; 0 holds its first frame")},
      defaults={"path": "", "objects": "", "scale": 1.0, "offset": 0.0, "speed": 1.0},
      summary="The meshes, points and curves in a file, moving as they do there")  # fmt: skip
def _file_geometry(ctx, inputs, p):
    """The meshes, points and curves of a USD, Alembic, glTF or FBX file, moving as they do in the file: a cache from
    another tool, a walking character, a set. Faces get name, file_material and Cd; corners get uv and N. Before the
    file's first frame and after its last it stands still."""
    path = str(p["path"]).strip()
    if not path:
        raise GraphError(f"node {ctx.node_id!r}: pick a file (File)")
    try:
        d = file_doc(Path(path).expanduser(), ctx.fps)
        first = float(d.frames[0])
        g = doc_geometry(d, first + (ctx.frame - p["offset"] - first) * p["speed"], str(p["objects"]), float(p["scale"]))
    except (OSError, ValueError) as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    if not len(g.P) and str(p["objects"]).strip():
        raise GraphError(f"node {ctx.node_id!r}: nothing in the file is called {p['objects']!r}")
    return {"geometry": g}


def _key(run, node_id: str):
    """The file's version: saving it again in the other tool brings the new one in."""
    return version(Path(str(run.params_of(node_id)["path"]).strip()).expanduser())


KEY_EXTRA["file_geometry"] = _key
__all__ = ["doc_geometry", "file_doc", "version"]
