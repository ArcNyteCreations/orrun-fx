# SPDX-License-Identifier: GPL-3.0-or-later
"""Values worked out on geometry (docs/VALUES.md): on its points, corners, faces or as one number for all of it.

An attribute that lives on another part of the geometry is carried over as Blender does it: a face gets the average of its
corners, a point the average of its faces."""

from __future__ import annotations

import numpy as np

from . import gpupoints as GP
from . import values as V
from .geometry import CLASSES, Geometry, GeometryError, check_name
from .values import Matrix, Value

COLUMNS = ("_x", "_y", "_z", "_w")  # a matrix attribute is four attributes, its rows


def average(a: np.ndarray, to: np.ndarray, n: int) -> np.ndarray:
    """The mean of the rows of ``a`` that go to each of ``n`` places (0 where none do)."""
    count = np.maximum(np.bincount(to, minlength=n), 1)
    if a.ndim == 1:
        return np.bincount(to, a, minlength=n) / count
    return np.column_stack([np.bincount(to, a[:, k], minlength=n) for k in range(a.shape[1])]) / count[:, None]


def carried(g: Geometry, a, cls: str, to: str) -> np.ndarray:
    """An attribute of ``cls`` as ``to`` elements see it."""
    a = np.asarray(a, float)
    n = g.count(to)
    if cls == to:
        return a
    if cls == "detail":
        return np.broadcast_to(a[0], (n, *a.shape[1:]))
    if to == "detail":
        return a.mean(0, keepdims=True) if len(a) else np.zeros((1, *a.shape[1:]))
    v, vp, own = None, g.vertex_point, g.vertex_prim()
    v = a[vp] if cls == "point" else a[own] if cls == "prim" else a
    return v if to == "vertex" else average(v, vp if to == "point" else own, n)


def face_normals(g: Geometry) -> np.ndarray:
    """One normal a primitive, as long as twice its area (Newell); lines have none."""
    out = np.zeros((g.count("prim"), 3))
    if not g.count("vertex"):
        return out
    P, vp, own = np.asarray(g.P), g.vertex_point, g.vertex_prim()
    nxt = np.arange(len(vp)) + 1
    ends = g.prim_start[1:][np.diff(g.prim_start) > 0] - 1
    nxt[ends] = g.prim_start[:-1][np.diff(g.prim_start) > 0]
    start = P[vp[g.prim_start[:-1][own]]]  # near the origin of each face: less rounding
    c = np.cross(P[vp] - start, P[vp[nxt]] - start)
    out = np.column_stack([np.bincount(own, c[:, k], minlength=len(out)) for k in range(3)])
    out[~g.prim_closed] = 0.0
    return out


def unit(v: np.ndarray, spare=(0.0, 0.0, 1.0)) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-30, v / np.maximum(n, 1e-30), spare)


def normals(g: Geometry, cls: str) -> np.ndarray:
    """Which way elements face: their N, or worked out from the faces."""
    for c in (cls, "point", "vertex", "prim"):
        if g.has_attrib(c, "N"):
            return unit(carried(g, g.read(c, "N"), c, cls))
    f = face_normals(g)
    if cls == "prim":
        return unit(f)
    if cls == "vertex":
        return unit(f)[g.vertex_prim()]
    if cls == "detail":
        return unit(f.sum(0, keepdims=True))
    own, vp = g.vertex_prim(), g.vertex_point
    return unit(np.column_stack([np.bincount(vp, f[own, k], minlength=g.count("point")) for k in range(3)]))


class Here:
    """Where values are worked out: the elements of one class of a geometry."""

    def __init__(self, g: Geometry, cls: str = "point", ctx=None):
        if cls not in CLASSES:
            raise GeometryError(f"element class must be one of {', '.join(CLASSES)}; got {cls!r}")
        self.g, self.cls, self.ctx = g, cls, ctx
        self.n = g.count(cls)
        self._seen: dict[int, tuple] = {}  # host step -> (the step, its numbers)
        self._env: dict[str, np.ndarray | None] = {}
        self._on: dict[str, Here] = {cls: self}
        self._once: dict = {}

    def once(self, key, make):
        """What ``make()`` gave the first time it was asked for under ``key`` (outputs of one node share their work)."""
        key = (key, *map(id, V.FILLED.get()))  # (a function gives its lookups other inputs at each use)
        if key not in self._once:
            self._once[key] = make()
        return self._once[key]

    def on(self, cls: str) -> Here:
        """The same geometry's other elements."""
        if cls not in self._on:
            h = self._on[cls] = Here(self.g, cls, self.ctx)
            h._on = self._on
        return self._on[cls]

    def find(self, name: str) -> np.ndarray | None:
        """An attribute or group by name, here or carried over; None when there is none."""
        if name not in self._env:
            self._env[name] = self._look(name)
        return self._env[name]

    def _look(self, name: str):
        g, cls = self.g, self.cls
        if name == "N":
            return normals(g, cls) if g.count("prim") or g.has_attrib("point", "N") else None
        for c in dict.fromkeys((cls, "point", "vertex", "prim", "detail")):
            if g.has_attrib(c, name):
                a = g.read(c, name)
                if a.dtype == object:
                    raise GeometryError(f"{c} attribute {name!r} holds text, not numbers")
                return carried(g, a, c, cls)
            if name in g.groups.get(c, {}):
                return carried(g, g._read_group(c, name), c, cls)
        return None

    def read(self, *values) -> list[np.ndarray]:
        """The numbers of values here: (n,) or (n, size) each; a matrix as (n, 4, 4)."""
        filled = V.FILLED.get()
        if filled:  # inside a function: what its inputs are here
            values = tuple(V.fill_all(v, filled) for v in values)
            inside = V.FILLED.set(())
            try:
                return self.read(*values)
            finally:
                V.FILLED.reset(inside)
        flat, back = [], []
        for v in values:
            back.append((len(flat), isinstance(v, Matrix)))
            flat += v.rows if isinstance(v, Matrix) else [v if isinstance(v, Value) else V.lit(v)]
        got = self._numbers(flat)
        return [np.stack(got[i:i + 4], 1) if m else got[i] for i, m in back]

    def _numbers(self, flat: list[Value]) -> list[np.ndarray]:
        env: dict[str, np.ndarray] = {}

        def change(v: Value):
            if v.op != "host":
                return None
            if id(v) not in self._seen:
                a = np.asarray(v.args[0](self), np.float32)
                self._seen[id(v)] = (v, np.broadcast_to(a, (self.n,) if v.size == 1 else (self.n, v.size)))
            name = f"host_{id(v)}"
            env[name] = self._seen[id(v)][1]
            return V.attr(name, v.size, v.kind)

        flat = V.rebuilt(flat, change)
        for name in V.attrs_of(flat):
            if name not in env:
                a = self.find(name)
                if a is not None:
                    env[name] = a
        c = self.ctx
        out = V.evaluate(flat, self.n, env, float(getattr(c, "time", 0.0)), float(getattr(c, "frame", 0.0)), float(getattr(c, "step", 0.0)))
        for v, a in zip(flat, out, strict=True):
            if not np.isfinite(a).all():
                raise GeometryError("a value is not a number or is infinite somewhere (a division by zero, or a power that is too large?)")
            del v
        return out

    def mask(self, where) -> np.ndarray | None:
        """A selection as true and false; None for everything."""
        return None if where is None else self.read(where)[0] > 0.5


def _on_card(g: Geometry, values: list[Value]) -> dict[str, int] | None:
    """The sizes of the point attributes that ``values`` read, when points alone can answer; None when they can't."""
    names = V.attrs_of(values)
    if any(v.op in ("host", "image") for v in V.order(values)):
        return None
    A, sizes = g.attribs["point"], {}
    for name in names:
        a = dict.get(A, name)
        if a is None:
            if name == "N" and g.count("prim"):
                return None
            if any(g.has_attrib(c, name) for c in ("vertex", "prim", "detail")) or any(name in d for d in g.groups.values()):
                return None
        elif getattr(a, "dtype", None) == object:
            raise GeometryError(f"point attribute {name!r} holds text, not numbers")
        else:
            sizes[name] = GP.size_of(a)
    return sizes


def store(g: Geometry, cls: str, outs: dict[str, Value | Matrix], where: Value | None = None, ctx=None) -> Geometry:
    """A copy of ``g`` with attributes set from values, only on the elements ``where`` says (the others keep theirs, or get 0)."""
    flat: dict[str, Value] = {}
    for name, v in outs.items():
        check_name(name)
        if isinstance(v, Matrix):
            flat |= {name + c: r for c, r in zip(COLUMNS, v.rows, strict=True)}
        else:
            flat[name] = v
    if cls == "point" and "P" in flat:
        flat["P"] = V.to(flat["P"], 3)
    if where is not None:
        flat = {k: V.where(where, v, V.attr(k, v.size)).as_(v.kind) for k, v in flat.items()}
    if cls == "point" and not any(v.kind in ("integer", "yes/no") for v in flat.values()):
        sizes = _on_card(g, list(flat.values()))
        A = g.attribs["point"]
        if sizes is not None and all(k not in A or getattr(dict.get(A, k), "dtype", None) != object and GP.size_of(dict.get(A, k)) == v.size
                                     for k, v in flat.items()):  # fmt: skip
            t, params = V.program(flat, sizes)
            return GP.apply_typed(g, t, params, ctx)
    got = Here(g, cls, ctx).read(*flat.values())
    out = g.copy()
    for (name, v), a in zip(flat.items(), got, strict=True):
        whole = v.kind in ("integer", "yes/no")
        out.set_attrib(cls, name, np.floor(a.astype(np.float64) + 0.5).astype(np.int64) if whole else a.astype(np.float64), type="int" if whole else "float")
    return out


def stored_matrix(name: str) -> Matrix:
    """The matrix that :func:`store` wrote under ``name``."""
    one = np.eye(4)
    return Matrix([V.attr(name + c, 4, "", one[k]) for k, c in enumerate(COLUMNS)])
