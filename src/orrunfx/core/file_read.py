# SPDX-License-Identifier: GPL-3.0-or-later
"""Small file formats as geometry (docs/VALUES.md "Files"): tables (CSV), and shapes from PLY, STL and OBJ. Numbers only, nothing is
downloaded or run. Places stay as they are in the file."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import numpy as np

from .geometry import Geometry, GeometryError
from .pictures import to_screen

MOST = 1 << 31  # bytes of one file
_PLY = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2", "int": "i4",
        "int32": "i4", "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}  # fmt: skip


def load(path: str) -> bytes:
    p = Path(path)
    try:
        if p.stat().st_size > MOST:
            raise GeometryError(f"{path!r} is more than 2 GB")
        return p.read_bytes()
    except FileNotFoundError:
        raise GeometryError(f"there is no file {path!r}") from None
    except OSError as e:
        raise GeometryError(f"can't read {path!r}: {e}") from None


def plain_name(text: str) -> str:
    """A column's or property's name as an attribute's name."""
    s = re.sub(r"\W+", "_", text.strip(), flags=re.ASCII).strip("_")
    return f"_{s}" if s[:1].isdigit() else s


def table(raw: bytes, between: str = ",") -> tuple[int, dict[str, np.ndarray]]:
    """The rows of a table and its columns by the names in its first row. A column where some cell is no number is left out; whole
    numbers stay whole."""
    try:
        rows = [r for r in csv.reader(io.StringIO(raw.decode("utf-8-sig", "replace"), newline=""), delimiter=between) if r]
    except csv.Error as e:
        raise GeometryError(f"the table can't be read: {e}") from None
    if not rows:
        return 0, {}
    names, rows = rows[0], rows[1:]
    out: dict[str, np.ndarray] = {}
    for i, name in enumerate(names):
        cells = [r[i].strip() if i < len(r) else "" for r in rows]
        name = plain_name(name)
        if not name or name in out:
            continue
        try:
            out[name] = np.array([int(c) for c in cells], np.int32)
        except (ValueError, OverflowError):
            try:
                out[name] = np.array([float(c) for c in cells], float)
            except ValueError:
                continue
    return len(rows), out


def _ply_head(raw: bytes):
    end = raw.find(b"end_header")
    if not raw.startswith(b"ply") or end < 0:
        raise ValueError("it is not a PLY file")
    kind, parts = "", []
    for line in raw[:end].decode("latin-1").splitlines()[1:]:
        w = line.split()
        if not w or w[0] in ("comment", "obj_info"):
            continue
        if w[0] == "format":
            kind = w[1]
        elif w[0] == "element":
            parts.append((w[1], int(w[2]), []))
        elif w[0] == "property":
            parts[-1][2].append((w[-1], _PLY[w[1]]) if w[1] != "list" else (w[-1], _PLY[w[2]], _PLY[w[3]]))
    return kind, parts, raw.index(b"\n", end) + 1


def ply(raw: bytes) -> Geometry:
    kind, parts, at = _ply_head(raw)
    if kind not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise ValueError(f"PLY format {kind!r} is not known")
    order = ">" if "big" in kind else "<"
    words = raw[at:].split() if kind == "ascii" else []
    k = 0
    got: dict[str, dict] = {}
    for name, n, props in parts:
        cols: dict = {}
        if n > len(raw):
            raise ValueError("the file is cut short")
        if all(len(q) == 2 for q in props):
            if kind == "ascii":
                a = np.array(words[k : k + n * len(props)], float).reshape(n, len(props))
                k += n * len(props)
                cols = {q[0]: a[:, i].astype(q[1]) for i, q in enumerate(props)}
            else:
                t = np.dtype([(f"p{i}", order + q[1]) for i, q in enumerate(props)])
                a = np.frombuffer(raw, t, n, at)
                at += n * t.itemsize
                cols = {q[0]: a[f"p{i}"].astype(q[1]) for i, q in enumerate(props)}
        else:
            cols = {q[0]: [] for q in props}
            for _ in range(n):
                for q in props:
                    m = 1
                    if len(q) == 3:
                        if kind == "ascii":
                            m, k = int(words[k]), k + 1
                        else:
                            m = int(np.frombuffer(raw, order + q[1], 1, at)[0])
                            at += np.dtype(q[1]).itemsize
                    if m < 0:
                        raise ValueError("a face has a negative size")
                    if kind == "ascii":
                        v = np.array(words[k : k + m], float).astype(q[-1])
                        k += m
                    else:
                        v = np.frombuffer(raw, order + q[-1], m, at)
                        at += m * np.dtype(q[-1]).itemsize
                    if len(v) != m:
                        raise ValueError("the file is cut short")
                    cols[q[0]].append(v if len(q) == 3 else v[0])
        got[name] = cols
    v = got.get("vertex", {})
    if not {"x", "y", "z"} <= set(v):
        raise ValueError("it has no points")
    P = np.stack([np.asarray(v.pop(a), float) for a in "xyz"], 1)
    faces = got.get("face", {})
    index = faces.get("vertex_indices", faces.get("vertex_index", []))
    g = Geometry.from_polys(P, [np.asarray(q, np.int64) for q in index]) if len(index) else Geometry.from_points(P)
    if {"nx", "ny", "nz"} <= set(v):
        g.set_attrib("point", "N", np.stack([np.asarray(v.pop(a), float) for a in ("nx", "ny", "nz")], 1))
    for names, out in ((("s", "t"), "uv"), (("u", "v"), "uv")):
        if set(names) <= set(v) and not g.has_attrib("point", "uv"):
            g.set_attrib("point", out, np.stack([*(np.asarray(v.pop(a), float) for a in names), np.zeros(len(P))], 1))
    if {"red", "green", "blue"} <= set(v):
        rgb = [np.asarray(v.pop(a)) for a in ("red", "green", "blue")]
        whole = rgb[0].dtype.kind == "u"
        c = np.stack(rgb, 1) / (np.iinfo(rgb[0].dtype).max if whole else 1.0)
        g.set_attrib("point", "Cd", c if whole else to_screen(c))
        if "alpha" in v:
            a = np.asarray(v.pop("alpha"))
            g.set_attrib("point", "Alpha", a / (np.iinfo(a.dtype).max if a.dtype.kind == "u" else 1.0))
    for name, a in v.items():
        a = np.asarray(a)
        if a.ndim == 1 and plain_name(name) and a.dtype.kind in "biuf":
            g.set_attrib("point", plain_name(name), a.astype(np.int64 if a.dtype.kind in "biu" else float))
    return g


def stl(raw: bytes) -> Geometry:
    n = int(np.frombuffer(raw, "<u4", 1, 80)[0]) if len(raw) >= 84 else -1
    if len(raw) == 84 + 50 * n:
        t = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        v = np.frombuffer(raw, t, n, 84)["v"].reshape(-1, 3).astype(float)
    elif raw.lstrip()[:5].lower() == b"solid":
        v = np.array([m.split() for m in re.findall(rb"vertex\s+(\S+\s+\S+\s+\S+)", raw)], float).reshape(-1, 3)
        if len(v) % 3:
            raise ValueError("a triangle is cut short")
    else:
        raise ValueError("it is not an STL file")
    if not len(v):
        return Geometry.from_points(np.zeros((0, 3)))
    _, first, back = np.unique(v, axis=0, return_index=True, return_inverse=True)  # corners at one place are one point
    order = np.argsort(first)
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    tri = rank[back.reshape(-1)].reshape(-1, 3)
    flat = (tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 0] == tri[:, 2])
    return Geometry.from_polys(v[first[order]], tri[~flat])


def obj(raw: bytes) -> Geometry:
    P: list = []
    C: dict[int, list] = {}
    T: list = []
    N: list = []
    polys, corners, piece, made, lines = [], [], [], [], []
    what, stuff = "", ""
    text = raw.decode("utf-8", "replace").replace("\\\r\n", " ").replace("\\\n", " ")
    for line in text.splitlines():
        w = line.split("#", 1)[0].split()
        if not w:
            continue
        if w[0] == "v":
            if len(w) >= 7:
                C[len(P)] = [float(x) for x in w[4:7]]
            P.append([float(x) for x in w[1:4]])
        elif w[0] == "vt":
            T.append([float(x) for x in w[1:3]] + [0.0] * (4 - min(len(w), 3)))
        elif w[0] == "vn":
            N.append([float(x) for x in w[1:4]])
        elif w[0] in ("f", "l"):
            c = []
            for token in w[1:]:
                i = [int(x) if x else 0 for x in token.split("/")] + [0, 0]
                c.append([k - 1 if k > 0 else n + k if k < 0 else -1 for k, n in zip(i[:3], (len(P), len(T), len(N)), strict=True)])
            polys.append([k[0] for k in c])
            corners.extend(c)
            piece.append(what)
            made.append(stuff)
            lines.append(w[0] == "l")
        elif w[0] in ("o", "g"):
            what = " ".join(w[1:])
        elif w[0] == "usemtl":
            stuff = " ".join(w[1:])
    P_ = np.array(P, float).reshape(-1, 3)
    if not polys:
        return Geometry.from_points(P_)
    g = Geometry.from_polys(P_, polys, [not x for x in lines])
    c = np.array(corners, np.int64)
    for j, name, a in ((1, "uv", T), (2, "N", N)):
        if a and (c[:, j] >= 0).any():
            b = np.array(a, float)[:, :3]
            if (c[:, j] >= len(b)).any():
                raise ValueError("a corner names a uv or normal that isn't there")
            g.set_attrib("vertex", name, np.where(c[:, j : j + 1] >= 0, b[np.maximum(c[:, j], 0)], 0.0))
    if C:
        rgb = np.ones((len(P), 3))
        rgb[list(C)] = list(C.values())
        g.set_attrib("point", "Cd", rgb)
    if any(piece):
        g.set_attrib("prim", "piece", np.array(piece, object))
    if any(made):
        g.set_attrib("prim", "material", np.array(made, object))
    return g


SHAPES = {".ply": ply, ".stl": stl, ".obj": obj}


def shape(path: str) -> Geometry:
    end = Path(path).suffix.lower()
    if end not in SHAPES:
        raise GeometryError(f"{path!r} is not a PLY, STL or OBJ file")
    raw = load(path)
    try:
        return SHAPES[end](raw)
    except (ValueError, KeyError, IndexError, OverflowError) as e:
        raise GeometryError(f"can't read {path!r}: {e}") from None
