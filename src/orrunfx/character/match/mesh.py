# SPDX-License-Identifier: GPL-3.0-or-later
"""A body file as the match tool reads it: every triangle corner keeps its own vertex and UV index, so a mesh that
goes out again is the artist's, with only the changed region different."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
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
    libs = [ln.split(None, 1)[1].strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.startswith("mtllib")]
    table: dict[str, dict[str, str]] = {}
    for n in libs:
        if (path.parent / n).is_file():
            table.update(read_mtl(path.parent / n))
    maps: list[np.ndarray | None] = []
    for name in mats:
        f = path.parent / table.get(name, {}).get("colour", "")
        maps.append(np.asarray(read_image(f))[..., :3] if images and f.is_file() else None)
    if len(FT) and FT.max(initial=-1) >= len(VT):
        FT = np.full_like(FT, -1)
    return BodyMesh(str(path), V, VT, F, FT, M, mats, maps, libs)


def _load_gltf(path: Path) -> BodyMesh:
    from ...unified import materials as UM

    V, VT, F, M, mats, maps = [], [], [], [], [], []
    n = 0
    for i, p in enumerate(UM.load_maps(path)["colour"]):
        V.append(np.asarray(p.points, np.float64))
        uv = np.array(p.uv, np.float64)
        uv[:, 1] = 1.0 - uv[:, 1]
        VT.append(uv)
        F.append(np.asarray(p.tris, np.int64).reshape(-1, 3) + n)
        M.append(np.full(len(F[-1]), i))
        mats.append(getattr(p, "name", "") or f"part{i}")
        maps.append(np.asarray(p.texture)[..., :3])
        n += len(V[-1])
    if not V:
        raise ValueError(f"{path.name}: no triangles")
    F_ = np.concatenate(F)
    return BodyMesh(str(path), np.concatenate(V), np.concatenate(VT), F_, F_.copy(), np.concatenate(M), mats, maps)


def write_obj(path: str | Path, body: BodyMesh, source_dir: str | Path | None = None) -> Path:
    """Write ``body``. Never over an existing file. Material libraries are named as the source file named them, with
    their path when the new file goes to another folder."""
    path = Path(path)
    lines = ["# Orrun FX match transfer"]
    for lib in body.mtllib:
        p = Path(source_dir) / lib if source_dir and Path(source_dir).resolve() != path.parent.resolve() else Path(lib)
        lines.append(f"mtllib {p.as_posix()}")
    lines += [f"v {x!r} {y!r} {z!r}" for x, y, z in body.V.tolist()]
    lines += [f"vt {u!r} {v!r}" for u, v in body.VT.tolist()]
    last = -2
    for f, t, m in zip((body.F + 1).tolist(), (body.FT + 1).tolist(), body.M.tolist(), strict=True):
        if m != last:
            last = m
            if m >= 0:
                lines.append(f"usemtl {body.mats[m]}")
        lines.append("f " + (" ".join(f"{a}/{b}" for a, b in zip(f, t, strict=True)) if min(t) > 0
                             else " ".join(map(str, f))))
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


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
