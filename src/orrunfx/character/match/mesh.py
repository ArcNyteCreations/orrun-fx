# SPDX-License-Identifier: GPL-3.0-or-later
"""A body file as the match tool reads it: every triangle corner keeps its own vertex and UV index, so a mesh that
goes out again is the artist's, with only the changed region different."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

SUFFIXES = (".obj", ".gltf", ".glb")
HEIGHTS = (1.2, 2.3)  # metres: a standing person
GUESS_HEIGHT = 1.7  # when the file's units say nothing


@dataclass
class BodyMesh:
    path: str
    V: np.ndarray  # (n, 3) in the file's units
    VT: np.ndarray  # (t, 2), OBJ convention (v up)
    F: np.ndarray  # (m, 3) into V
    FT: np.ndarray  # (m, 3) into VT, -1 without UVs
    M: np.ndarray  # (m,) into mats, -1 for none
    mats: list[str]
    images: list[np.ndarray | None] = field(default_factory=list)  # one colour map per material
    mtllib: list[str] = field(default_factory=list)
    poly: np.ndarray | None = None  # (m,) the file's polygon each triangle is cut from, -1 for none
    not_kept: list[str] = field(default_factory=list)  # what the file has and a written OBJ will not

    @property
    def height_axis(self) -> int:
        """1 (Y up, the usual) or 2 (Z up)."""
        ext = np.ptp(self.V[np.unique(self.F)], axis=0)
        return 2 if ext[2] > 1.2 * ext[1] else 1

    @property
    def height(self) -> float:
        return float(np.ptp(self.V[np.unique(self.F)][:, self.height_axis]))

    def guess_scale(self) -> tuple[float, bool]:
        """(file units to metres, whether the units were recognised)."""
        for s in (1.0, 0.01, 0.001, 0.0254):
            if HEIGHTS[0] <= self.height * s <= HEIGHTS[1]:
                return s, True
        return GUESS_HEIGHT / max(self.height, 1e-12), False


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_body(path: str | Path, images: bool = True) -> BodyMesh:
    path = Path(path)
    if path.suffix.lower() not in SUFFIXES:
        raise ValueError(f"{path.name}: a body is an OBJ, glTF or GLB file")
    body = _load_obj(path, images) if path.suffix.lower() == ".obj" else _load_gltf(path)
    if not len(body.F):
        raise ValueError(f"{path.name}: no triangles")
    if body.F.min() < 0 or body.F.max() >= len(body.V) or not np.isfinite(body.V).all():
        raise ValueError(f"{path.name}: damaged mesh (a face points outside the vertex list, or a position is not a "
                         "number)")
    return body


def _load_obj(path: Path, images: bool) -> BodyMesh:
    from ...unified.colour import read_image
    from ..scan_skin import read_mtl, read_obj

    V, VT, C, M, mats = read_obj(path)
    F, FT = C[..., 0], C[..., 1]
    libs, corners, seen = [], [], set()
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if ln.startswith("mtllib"):
                libs.append(ln.split(None, 1)[1].strip())
            elif ln.startswith("f "):
                corners.append(max(len(ln.split()) - 3, 0))  # triangles this polygon is read as
            elif ln[:2] == "l ":
                seen.add("loose lines")
            elif ln[:2] == "v " and len(ln.split()) >= 7:
                seen.add("vertex colours")
            elif ln[:2] in ("vn", "g ", "o ", "s "):
                seen.add("normals" if ln[:2] == "vn" else "groups")
    poly = np.repeat(np.arange(len(corners)), corners)
    table: dict[str, dict[str, str]] = {}
    for n in libs:
        if (path.parent / n).is_file():
            at = (path.parent / n).resolve().parent  # pictures are named from the material file's own folder
            table.update({k: {w: str(at / f) for w, f in v.items()} for k, v in read_mtl(path.parent / n).items()})
    maps: list[np.ndarray | None] = []
    for name in mats:
        f = path.parent / table.get(name, {}).get("colour", "")
        img = None
        if images and f.is_file():
            try:
                img = np.asarray(read_image(f))[..., :3]
            except ValueError:  # a format Qt can't read: the body shows plain grey there
                pass
        maps.append(img)
    if len(FT) and FT.max(initial=-1) >= len(VT):
        FT = np.full_like(FT, -1)
    return BodyMesh(str(path), V, VT, F, FT, M, mats, maps, libs, poly, sorted(seen))


def _load_gltf(path: Path) -> BodyMesh:
    """Every triangle of the file, with or without a material, UVs or a colour map."""
    from ...unified import colour as C
    from ...unified import materials as UM

    g, buffers = UM.read_gltf(path)
    V, VT, F, FT, M = [], [], [], [], []
    mats: list[str] = []
    images: list[np.ndarray | None] = []
    rows: dict[int, int] = {}  # glTF material -> row of mats
    count = [0, 0]

    def picture(mat: dict) -> np.ndarray | None:
        tex = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture", {}).get("index")
        if tex is None or "source" not in g["textures"][tex]:
            return None
        im = g["images"][g["textures"][tex]["source"]]
        try:
            if "bufferView" not in im:
                return C.read_image(path.parent / im["uri"])[..., :3]
            bv = g["bufferViews"][im["bufferView"]]
            at = int(bv.get("byteOffset", 0))
            return C.read_image_bytes(buffers[bv["buffer"]][at:at + int(bv["byteLength"])])[..., :3]
        except ValueError:  # a format Qt can't read: plain grey there
            return None

    def row(i: int | None) -> int:
        if i is None:
            return -1
        if i not in rows:
            rows[i] = len(mats)
            mats.append("_".join((g["materials"][i].get("name") or f"material{i}").split()))
            images.append(picture(g["materials"][i]))
        return rows[i]

    def walk(ni: int, parent: np.ndarray) -> None:
        node = g["nodes"][ni]
        m = parent @ C._node_matrix(node)
        for prim in g["meshes"][node["mesh"]]["primitives"] if "mesh" in node else []:
            if prim.get("mode", 4) != 4:
                continue
            att = prim["attributes"]
            p = C._accessor(g, buffers, att["POSITION"]).astype(np.float64) @ m[:3, :3].T + m[:3, 3]
            idx = (C._accessor(g, buffers, prim["indices"]) if "indices" in prim else np.arange(len(p)))
            idx = idx.reshape(-1, 3).astype(np.int64)
            if np.linalg.det(m[:3, :3]) < 0:  # a mirrored node turns its triangles round
                idx = idx[:, ::-1]
            V.append(p)
            F.append(idx + count[0])
            if "TEXCOORD_0" in att:
                uv = C._accessor(g, buffers, att["TEXCOORD_0"]).astype(np.float64)
                VT.append(np.stack([uv[:, 0], 1.0 - uv[:, 1]], 1))
                FT.append(idx + count[1])
                count[1] += len(uv)
            else:
                FT.append(np.full_like(idx, -1))
            count[0] += len(p)
            M.append(np.full(len(idx), row(prim.get("material"))))
        for c in node.get("children", []):
            walk(c, m)

    for ni in g["scenes"][g.get("scene", 0)]["nodes"]:
        walk(ni, np.eye(4))
    if not V:
        raise ValueError(f"{path.name}: no triangles")
    return BodyMesh(str(path), np.concatenate(V), np.concatenate([np.zeros((0, 2)), *VT]), np.concatenate(F),
                    np.concatenate(FT), np.concatenate(M), mats, images, not_kept=["normals", "materials' settings"])


NO_MATERIAL = "orrunfx_no_material"  # OBJ has no way to end a usemtl; faces without one get this name after it


def _polygons(body: BodyMesh):
    """(first triangle, count) of each run of triangles that is one of the file's polygons, or a part of one."""
    m = len(body.F)
    if body.poly is None:
        return zip(range(m), [1] * m, strict=True)
    p, F, FT = body.poly, body.F, body.FT
    joins = np.zeros(m, bool)  # carries on the fan of the triangle before it
    joins[1:] = (p[1:] >= 0) & (p[1:] == p[:-1]) & (F[1:, 0] == F[:-1, 0]) & (F[1:, 1] == F[:-1, 2]) \
        & (FT[1:, 0] == FT[:-1, 0]) & (FT[1:, 1] == FT[:-1, 2])
    start = np.flatnonzero(~joins)
    return zip(start.tolist(), np.diff(np.r_[start, m]).tolist(), strict=True)


def write_obj(path: str | Path, body: BodyMesh, source_dir: str | Path | None = None) -> Path:
    """Write ``body``, its polygons whole. Never over an existing file, and never half a file. Material libraries are
    named as the source file named them, with their path when the new file goes to another folder."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path.name} already exists")
    lines = ["# Orrun FX match transfer"]
    for lib in body.mtllib:
        p = Path(source_dir) / lib if source_dir and Path(source_dir).resolve() != path.parent.resolve() else Path(lib)
        lines.append(f"mtllib {p.as_posix()}")
    lines += [f"v {x!r} {y!r} {z!r}" for x, y, z in body.V.tolist()]
    lines += [f"vt {u!r} {v!r}" for u, v in body.VT.tolist()]
    lines.append("s 1")  # shade smoothly: without it many apps show every triangle flat
    F, FT, M, last = (body.F + 1).tolist(), (body.FT + 1).tolist(), body.M.tolist(), -1
    for i, n in _polygons(body):
        if M[i] != last:
            last = M[i]
            lines.append(f"usemtl {body.mats[last] if last >= 0 else NO_MATERIAL}")
        f, t = F[i] + [F[k][2] for k in range(i + 1, i + n)], FT[i] + [FT[k][2] for k in range(i + 1, i + n)]
        lines.append("f " + (" ".join(f"{a}/{b}" for a, b in zip(f, t, strict=True)) if min(t) > 0
                             else " ".join(map(str, f))))
    part = path.with_name(f".{path.name}.part")
    try:
        part.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        part.rename(path)
    finally:
        part.unlink(missing_ok=True)
    return path


THIN = 0.030  # m: skin with other skin this close behind it is a finger, a toe or an ear
BESIDE = 0.012  # m round thin skin that counts as thin: a finger's tip looks down the length of the finger


def thin_parts(V: np.ndarray, F: np.ndarray, metre: float) -> np.ndarray:
    """Mask of the triangles on fingers, toes, ears and other thin parts. ``metre``: V's units in one metre."""
    from scipy.spatial import KDTree

    from . import surface as S

    first, wid = weld(V)
    P, G = V[first], wid[F]
    n = S.vertex_normals(P, G)
    Q = P - P.mean(0)
    if np.einsum("ij,ij->", Q[G[:, 0]], np.cross(Q[G[:, 1]], Q[G[:, 2]])) < 0:  # wound inside out: the volume is negative
        n = -n
    t = S.query(P, G).ray(P - n * (0.0005 * metre), -n, THIN * metre)[0]
    near = np.zeros(len(P), bool)
    if (t >= 0).any():
        near = KDTree(P[t >= 0]).query(P, distance_upper_bound=BESIDE * metre)[0] <= BESIDE * metre
    return near[G].any(1)


def smoother(body: BodyMesh, steps: int, metre: float = 1.0, only: np.ndarray | None = None) -> BodyMesh:
    """The same body with its triangles cut into four, ``steps`` times, and rounded (Loop subdivision). Loop alone
    shrinks a body a little, so the coarse points are first moved out until the smooth skin passes through them.
    ``thin_parts`` stay as they are: rounded finger skin crosses itself by the nails, and in a fist finer triangles
    there stretch more. ``metre``: the body's units in one metre. ``only``: a mask of the triangles to round; all others
    stay, thin or not, in the file's own polygons."""
    from ..scan_skin import loop_subdivide
    from . import surface as S

    stay = ~only if only is not None else thin_parts(body.V, body.F, metre) if steps else np.zeros(0, bool)
    for _ in range(steps):
        pairs, inv = np.unique(np.stack([body.F.ravel(), body.FT.ravel()], 1), axis=0, return_inverse=True)
        key = np.asarray(pairs, np.int64)
        T = inv.reshape(-1, 3)
        VT = body.VT if len(body.VT) else np.zeros((1, 2))
        want, uv, n = body.V[key[:, 0]], VT[key[:, 1]], len(key)
        size = float(np.ptp(want, axis=0).max()) or 1.0  # loop_subdivide welds at 1e-7, meant for metres
        P = want / size
        for _ in range(4):
            P = P + 0.8 * (want / size - loop_subdivide(P, T, uv)[0][:n])
        V, _, U = loop_subdivide(P, T, uv)  # the old points, then one per edge in the order of ``edges_of``
        V = V * size
        _, wid = weld(want)
        G = wid[T]
        held = np.zeros(int(wid.max()) + 1, bool)
        held[G[stay]] = True
        V[:n][held[wid]] = want[held[wid]]
        _, te = S.edges_of(G)
        whole = np.zeros(int(te.max()) + 1, bool)
        whole[te[stay]] = True  # no point on an edge of a triangle that stays, on either side of a UV seam
        cut = ~whole[te]
        mid = n + S.edges_of(T)[1]
        (F,), src = S.split_triangles(cut, [(T, mid)])
        used, F = np.unique(F, return_inverse=True)
        F = F.reshape(-1, 3)
        plain = (body.FT.min(1) < 0)[src]
        # the next step leaves the triangles round these as they are too, so sizes change gradually
        stay = (~cut.all(1) | held[G].any(1))[src]
        poly = None if only is None or body.poly is None else np.where(cut.any(1), -1, body.poly)[src]
        body = replace(body, V=V[used], VT=U[used] if len(body.VT) else body.VT, F=F,
                       FT=np.where(plain[:, None], -1, F), M=body.M[src], poly=poly)
    return body


def weld(V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(first vertex of each distinct position, position id of every vertex): files split vertices at UV seams."""
    size = float(np.ptp(V, axis=0).max()) or 1.0
    _, first, inv = np.unique(np.round(V / (size * 1e-7)).astype(np.int64), axis=0, return_index=True,
                              return_inverse=True)
    return first, inv.ravel()


def parts_under(V: np.ndarray, F: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Mask of the triangles joined to any of ``faces`` (a body file also holds eyes, teeth and lashes)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V))), False)
    return np.isin(lab[F[:, 0]], lab[F[faces, 0]])
