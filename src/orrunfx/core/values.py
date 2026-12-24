# SPDX-License-Identifier: GPL-3.0-or-later
"""What a ``value`` wire carries: a formula that is worked out where it is used (docs/VALUES.md).

A :class:`Value` says how to get 1 to 4 numbers at any place: from a constant, the position, an attribute, a texture or
other values. Nothing is worked out while wires are followed. Whoever uses it (Store Attribute, a volume grid, a material)
compiles it with :func:`program` into the typed program of ``core/pointprog.py``, which NumPy, the point kernels and the film
renderer all run. Constants become parameters, so moving a slider changes no program and compiles nothing.

:class:`Matrix` is four rows of four numbers, each a Value; a rotation is a quaternion (w, x, y, z) as Blender's.
"""

from __future__ import annotations

import math
from contextvars import ContextVar
from typing import Any

import numpy as np

from . import pointprog as PP
from . import radial_tiling
from . import texture_math as TM

KINDS = ("number", "integer", "yes/no", "vector", "colour", "rotation")
SIZE = {"number": 1, "integer": 1, "yes/no": 1, "vector": 3, "colour": 3, "rotation": 4}
LUMA = (0.2126729, 0.7151522, 0.0721750)


class ValueError_(ValueError):
    """Values that can't go together; the message says why."""


class Value:
    """One step of a formula. ``op`` is an instruction of ``core/pointprog.py``, or "const" (numbers set by a slider)."""

    __slots__ = ("op", "size", "args", "kind")

    def __init__(self, op: str, size: int, args: tuple, kind: str = ""):
        self.op, self.size, self.args = op, size, args
        self.kind = kind or ("number" if size == 1 else "vector" if size == 3 else "rotation" if size == 4 else "")

    def as_(self, kind: str) -> Value:
        """The same numbers, called something else (a vector read as a colour)."""
        return self if kind == self.kind else Value(self.op, self.size, self.args, kind)

    def __repr__(self) -> str:
        return f"<{self.kind or self.size} {self.op}>"

    # arithmetic; numbers beside a Value are written into the program
    def __add__(self, o): return two("+", self, o)
    def __radd__(self, o): return two("+", o, self)
    def __sub__(self, o): return two("-", self, o)
    def __rsub__(self, o): return two("-", o, self)
    def __mul__(self, o): return two("*", self, o)
    def __rmul__(self, o): return two("*", o, self)
    def __truediv__(self, o): return two("/", self, o)
    def __rtruediv__(self, o): return two("/", o, self)
    def __neg__(self): return Value("neg", self.size, (self,), self.kind)
    def __lt__(self, o): return two("<", self, o)
    def __le__(self, o): return two("<=", self, o)
    def __gt__(self, o): return two(">", self, o)
    def __ge__(self, o): return two(">=", self, o)

    def __getitem__(self, k: int) -> Value:
        if not 0 <= k < self.size:
            raise IndexError(k)
        if self.size == 1:
            return self
        if self.op == "vec" and all(a.size == 1 for a in self.args):
            return self.args[k]
        return Value("comp", 1, (self, k))

    def __iter__(self):
        return (self[k] for k in range(self.size))

    def __len__(self) -> int:
        return self.size

    __hash__ = object.__hash__

    @property
    def x(self): return self[0]
    @property
    def y(self): return self[1]
    @property
    def z(self): return self[2]
    @property
    def w(self): return self[3]


# -- making values --------------------------------------------------------------------------------------------
def lit(x: float) -> Value:
    """A number written into the program: part of the formula, not a setting."""
    return Value("num", 1, (float(x),))


def const(v, kind: str = "") -> Value:
    """A setting: changing it compiles nothing."""
    a = tuple(float(x) for x in np.atleast_1d(np.asarray(v, np.float64)).ravel())
    if not 1 <= len(a) <= 4:
        raise ValueError_("a value has 1 to 4 numbers")
    return Value("const", len(a), (a,), kind)


def attr(name: str, size: int = 1, kind: str = "", default=0.0) -> Value:
    """An attribute where it is used; ``default`` where there is none (a number, or a Value)."""
    d = default if isinstance(default, Value) else tuple(np.broadcast_to(np.asarray(default, float), (size,)).tolist())
    return Value("attr", size, (name, d), kind)


def glob(name: str) -> Value:
    return Value("global", 1, (name,))


def is_value(v) -> bool:
    return isinstance(v, (Value, Matrix))


def to(v, size: int) -> Value:
    """``v`` with ``size`` numbers, as Blender turns sockets into each other: a number fills a vector, a vector gives its
    average, a colour its brightness."""
    if isinstance(v, Matrix):
        raise ValueError_("a matrix can't be used as a number or vector")
    if not isinstance(v, Value):
        return to(lit(v), size)
    if v.size == size:
        return v
    if v.size == 1:
        return Value("vec", size, (v,) * size)
    if size == 1:
        if v.kind == "colour":
            return v.x * LUMA[0] + v.y * LUMA[1] + v.z * LUMA[2]
        return sum_([v[k] for k in range(v.size)]) / float(v.size)
    if v.size > size:
        return Value("vec", size, tuple(v[k] for k in range(size)))
    return Value("vec", size, (*(v[k] for k in range(v.size)), *(lit(0.0),) * (size - v.size)))


def sum_(vs) -> Value:
    out = vs[0]
    for v in vs[1:]:
        out = out + v
    return out


_CMP = ("<", "<=", ">", ">=", "==", "!=", "and", "or")


def two(op: str, a, b) -> Value:
    a = a if isinstance(a, Value) else lit(a)
    b = b if isinstance(b, Value) else lit(b)
    if op in _CMP:
        return Value(op, 1, (to(a, 1), to(b, 1)), "yes/no")
    k = max(a.size, b.size)
    if a.op == "num" and b.op == "num" and op in "+-*":
        x, y = a.args[0], b.args[0]
        return lit(x + y if op == "+" else x - y if op == "-" else x * y)
    kind = a.kind if a.size == k else b.kind
    if a.size not in (1, k) or b.size not in (1, k):
        a, b = to(a, k), to(b, k)
    return Value(op, k, (a, b), "number" if k == 1 else kind)


def f(name: str, *args) -> Value:
    """A function of point code by its name (``pointprog.FUNCS``), sizes made to fit."""
    v = [a if isinstance(a, Value) else lit(a) for a in args]
    k = max(a.size for a in v)
    v = [to(a, k) for a in v]
    one = name in ("length", "dot", "distance")
    if name in ("cross", "normalize") and k == 1:
        v = [to(a, 3) for a in v]
        k = 3
    return Value(name, 1 if one else k, tuple(v), "" if one else v[0].kind)


def vec(*v) -> Value:
    v = [a if isinstance(a, Value) else lit(a) for a in v]
    return Value("vec", sum(a.size for a in v), tuple(v))


def where(c, a, b) -> Value:
    a, b = (x if isinstance(x, Value) else lit(x) for x in (a, b))
    k = max(a.size, b.size)
    c = to(c, 1)
    if c.op == "num":
        return to(a if c.args[0] else b, k)
    return Value("where", k, (c, to(a, k), to(b, k)), (a if a.size == k else b).kind)


def not_(a) -> Value:
    return Value("not", 1, (to(a, 1),), "yes/no")


def native(name: str, size: int, ints: tuple, *args, kind: str = "") -> Value:
    return Value("native", size, (name, tuple(ints), *(a if isinstance(a, Value) else lit(a) for a in args)), kind)


def image(src: tuple, uv, wrap: int = 0, smooth: int = 1, kind: str = "colour") -> Value:
    """The four numbers of a picture (core/pictures.py ``source``) at a place (u, v)."""
    return Value("image", 4, (tuple(src), (int(wrap), int(smooth)), to(uv, 2)), kind)


def host(size: int, fn, kind: str = "") -> Value:
    """A step that needs the whole geometry it is used on: ``fn(here)`` gives (n,) or (n, size) numbers, ``here`` a
    :class:`orrunfx.core.value_use.Here`. It runs in NumPy, so materials can't hold one."""
    return Value("host", size, (fn,), kind)


def call(name: str, *args, kind: str = "") -> Value:
    d = PP.DEFINED[name]
    return Value("call", d.size, (name, *(to(a, s) for (_n, s), a in zip(d.args, args, strict=True))), kind)


def mix(a, b, t) -> Value:
    a, b = (x if isinstance(x, Value) else lit(x) for x in (a, b))
    return a * (1.0 - to(t, 1)) + b * to(t, 1)


# -- walking and changing formulas -------------------------------------------------------------------------------
def parts(v: Value) -> list[Value]:
    """The values a step reads (what a :func:`host` step reads is its own affair)."""
    return [a for a in v.args if isinstance(a, Value)]


def order(roots) -> list[Value]:
    """Every step under ``roots`` once, inputs first."""
    seen: set[int] = set()
    out: list[Value] = []
    stack = [(r, False) for r in reversed(list(roots))]
    while stack:
        v, done = stack.pop()
        if done:
            out.append(v)
        elif id(v) not in seen:
            seen.add(id(v))
            stack.append((v, True))
            stack += [(a, False) for a in reversed(parts(v))]
    return out


def rebuilt(roots: list, change) -> list:
    """``roots`` with every step passed through ``change(step) -> step`` (None: as it is), inputs first."""
    new: dict[int, Value] = {}
    for v in order(roots):
        args = tuple(new[id(a)] if isinstance(a, Value) else a for a in v.args)
        w = v if all(a is b for a, b in zip(args, v.args, strict=True)) else Value(v.op, v.size, args, v.kind)
        got = change(w)
        new[id(v)] = w if got is None else got
    return [new[id(r)] for r in roots]


def with_attrs(roots: list, given: dict) -> list:
    """``roots`` reading other values in place of the attributes in ``given`` (the height a small step to the side)."""
    return rebuilt(roots, lambda v: to(given[v.args[0]], v.size) if v.op == "attr" and v.args[0] in given else None)


FILLED: ContextVar[tuple] = ContextVar("FILLED", default=())  # the inputs of the functions we are inside, outermost first


def fill(roots: list, given: dict) -> list:
    """``roots`` with the inputs ``given`` of a function filled in, also those that a :func:`host` step reads when it runs."""

    def change(v: Value) -> Value | None:
        if v.op == "attr" and v.args[0] in given:
            return to(given[v.args[0]], v.size)
        if v.op != "host":
            return None

        def inside(here, fn=v.args[0]):
            was = FILLED.set((*FILLED.get(), given))
            try:
                return fn(here)
            finally:
                FILLED.reset(was)

        return Value("host", v.size, (inside,), v.kind)

    return rebuilt(roots, change)


def fill_all(v, filled: tuple):
    """A value or matrix with the inputs of every function in ``filled``, the innermost first."""
    if not is_value(v):
        return v
    cells = list(v.rows) if isinstance(v, Matrix) else [v]
    for given in reversed(filled):
        cells = fill(cells, given)
    return Matrix(cells) if isinstance(v, Matrix) else cells[0]


def attrs_of(roots) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in order(roots):
        if v.op == "attr":
            out[v.args[0]] = max(out.get(v.args[0], 0), v.size)
    return out


# -- programs ---------------------------------------------------------------------------------------------------------
def program(outs: dict[str, Value], attrs: dict[str, int], prefix: str = "", pixels: bool = True) -> tuple[PP.Typed, dict]:
    """A program that sets each attribute of ``outs``, and its parameters. ``attrs``: size of each attribute there is; one that
    is missing gives its default. Every step is worked out once. ``prefix`` keeps parameters of joined programs apart.
    Without ``pixels`` a picture's parameter is only its size."""
    roots = list(outs.values())
    params: dict = {}  # name -> table, pixels or Picture
    now: dict[int, tuple] = {}
    body: list = []
    local: dict[str, int] = {}
    reads: dict[str, int] = {}

    def keep(ir: tuple) -> tuple:
        name = f"v{len(local)}"
        local[name] = ir[1]
        body.append(("set", "L", name, None, ir))
        return ("local", ir[1], name)

    def resize(ir: tuple, size: int) -> tuple:
        have = ir[1]
        if have == size:
            return ir
        if have == 1:
            return ("vec", size, *(ir,) * size)
        comps = [("comp", 1, ir, k) for k in range(have)]
        if size == 1:
            total = comps[0]
            for c in comps[1:]:
                total = ("+", 1, total, c)
            return ("/", 1, total, ("num", 1, float(have)))
        return ("vec", size, *(comps + [("num", 1, 0.0)] * size)[:size])

    todo = order(roots)
    # an attribute's default may itself be a value: it is only needed where the attribute is missing
    for v in todo:
        op, size, a = v.op, v.size, v.args
        if op == "const":
            name = f"{prefix}c{len(params)}"
            params[name] = a[0]
            ir = ("param", size, name)
        elif op == "num":
            ir = ("num", 1, a[0])
        elif op == "global":
            ir = ("global", 1, a[0])
        elif op == "attr":
            name, default = a
            if name in attrs:
                reads[name] = attrs[name]
                ir = resize(("attr", attrs[name], name), size)
                ir = ir if ir[0] == "attr" else keep(ir)
            elif isinstance(default, Value):
                ir = resize(now[id(default)], size)
            else:
                nums = [("num", 1, float(x)) for x in default]
                ir = nums[0] if size == 1 else ("vec", size, *nums)
        elif op == "table":
            name = f"{prefix}c{len(params)}"
            params[name] = a[0]
            ir = keep(("table", 1, name, now[id(a[1])]))
        elif op == "image":
            from .pictures import Picture, texels

            name = f"{prefix}c{len(params)}"
            px = texels(a[0])
            params[name] = px.reshape(-1) if pixels else Picture(px.shape[:2])
            ir = keep(("image", 4, name, a[0], *a[1], now[id(a[2])]))
        elif op == "comp":
            ir = ("comp", 1, now[id(a[0])], a[1])
        elif op == "host":
            raise ValueError_("this value looks at whole geometry; put it on the geometry with Set Attribute and read it with Attribute")
        elif op == "native":
            ir = keep(("native", size, a[0], a[1], *(now[id(x)] for x in a[2:])))
        elif op == "call":
            ir = keep(("call", size, a[0], *(now[id(x)] for x in a[1:])))
        else:
            ir = keep((op, size, *(now[id(x)] for x in a)))
        now[id(v)] = ir
    last = [now[id(v)] for v in roots]
    if len(last) > 1:  # none may see what another one just wrote
        last = [ir if ir[0] in ("local", "num", "param") else keep(ir) for ir in last]
    for name, ir in zip(outs, last, strict=True):
        body.append(("set", "A", name, None, ir))
    t = PP.Typed(body, reads, {k: v.size for k, v in outs.items()}, {k: len(v) for k, v in params.items()}, local)
    return t, params


def evaluate(values, n: int, env: dict | None = None, time: float = 0.0, frame: float = 0.0, dt: float = 0.0) -> list[np.ndarray]:
    """The numbers of ``values`` at ``n`` places, by NumPy: arrays (n,) or (n, size). ``env``: attributes there are."""
    env = {k: np.asarray(v, np.float32) for k, v in (env or {}).items()}
    outs = {f"out{k}_": v for k, v in enumerate(values)}
    t, params = program(outs, {k: 1 if v.ndim == 1 else v.shape[1] for k, v in env.items()})
    got = PP.run_numpy(t, n, env, params, {"time": time, "frame": frame, "dt": dt, "count": n})
    return [got[k] for k in outs]


def constant(v) -> tuple | None:
    """The numbers of a value that is the same everywhere, or None."""
    steps = order([v])
    if any(s.op in ("attr", "global", "host") for s in steps):
        return None
    return tuple(float(x) for x in np.atleast_1d(evaluate([v], 1)[0][0]))


# -- textures ----------------------------------------------------------------------------------------------------------
def _native(name: str, host, gpu) -> None:
    PP.NATIVE[name] = PP.Native(host, gpu)


def _call(fn: str):
    """A Slang call: the ints are generic numbers."""
    return lambda ints, *a: f"{fn}<{', '.join(str(int(i)) for i in ints)}>({', '.join(a)})"


_native("white", lambda i, p: TM.white_noise(p, i[0]), _call("tx_white"))
_native("white3", lambda i, p: TM.white_noise(p, i[0], True), _call("tx_white3"))
_native("snoise", lambda i, p: TM.snoise(p, i[0]), _call("tx_snoise"))
_native("tnoise", lambda i, p, *a: TM.noise(p, i[0], TM.NOISES[i[1]], bool(i[2]), False, *a), _call("tx_noise"))
_native("tnoise3", lambda i, p, *a: TM.noise(p, i[0], TM.NOISES[i[1]], bool(i[2]), True, *a), _call("tx_noise3"))
_PARTS = ("distance", "colour", "position")


def _voronoi(i, p, scale, detail, rough, lac, smooth, e, random):
    got = TM.voronoi(p, i[0], TM.FEATURES[i[1]], TM.METRICS[i[2]], bool(i[3]), _PARTS[i[4]], scale, detail, rough, lac, smooth, e, random)
    return np.repeat(got[:, None], 4, 1) if got.ndim == 1 else np.column_stack([got, np.zeros(len(p), np.float32)]) if got.shape[1] == 3 else got


_ONE = np.ones(1, np.float32)
_native("voronoi", _voronoi, _call("tx_voronoi"))
_native("voedge", lambda i, p, detail, rough, lac, random: TM.voronoi(
    p, i[0], "distance_to_edge", "euclidean", bool(i[1]), "distance", _ONE, detail, rough, lac, _ONE, _ONE, random), _call("tx_voedge"))
_native("voradius", lambda i, p, random: TM.voronoi(p, i[0], "n_sphere_radius", "euclidean", False, "distance", _ONE, _ONE, _ONE, _ONE, _ONE,
                                                    _ONE, random), _call("tx_voradius"))
_native("gabor", lambda i, p, *a: TM.gabor(p, i[0], *a), _call("tx_gabor"))
_native("brick", lambda i, p, *a: TM.brick(p, i[0], i[1], *a), _call("tx_brick"))
PP.DEFINED["radial"] = PP.Defined((("at", 2), ("sides", 1), ("round", 1), ("normal", 1)), 4, radial_tiling.CODE)


def coords(p, w, dim: int) -> Value:
    """Where a texture is read, as its functions take it: Blender's 1D textures read W."""
    if dim == 1:
        return vec(to(w, 1), 0.0, 0.0, 0.0)
    p = to(p, 3)
    return vec(p.x, p.y, p.z if dim > 2 else 0.0, to(w, 1) if dim == 4 else 0.0)


def noise(p4, dim=3, kind="fbm", normalize=True, colour=False, detail=2.0, rough=0.5, lac=2.0, offset=0.0, gain=1.0, distortion=0.0):
    ints = (dim, TM.NOISES.index(kind), int(normalize))
    a = [to(x, 1) for x in (detail, rough, lac, offset, gain, distortion)]
    return native("tnoise3", 3, ints, p4, *a, kind="colour") if colour else native("tnoise", 1, ints, p4, *a)


# -- matrices ----------------------------------------------------------------------------------------------------------
class Matrix:
    """A 4 x 4 matrix: ``rows`` of four Values with four numbers. It turns column vectors, as Blender's does."""

    __slots__ = ("rows",)
    kind = "matrix"

    def __init__(self, rows):
        self.rows = tuple(rows)

    def __getitem__(self, rc) -> Value:
        return self.rows[rc[0]][rc[1]]

    @classmethod
    def of(cls, m) -> Matrix:
        return cls([const(r) for r in np.asarray(m, float).reshape(4, 4)])

    @classmethod
    def cells(cls, c) -> Matrix:
        return cls([vec(*r) for r in c])

    def __repr__(self) -> str:
        return "<matrix>"


def identity() -> Matrix:
    return Matrix.cells([[lit(float(r == c)) for c in range(4)] for r in range(4)])


def matmul(a: Matrix, b: Matrix) -> Matrix:
    return Matrix([a[r, 0] * b.rows[0] + a[r, 1] * b.rows[1] + a[r, 2] * b.rows[2] + a[r, 3] * b.rows[3] for r in range(4)])


def transpose(m: Matrix) -> Matrix:
    return Matrix.cells([[m[c, r] for c in range(4)] for r in range(4)])


def _minors(m: Matrix):
    s = [m[0, a] * m[1, b] - m[1, a] * m[0, b] for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))]
    c = [m[2, a] * m[3, b] - m[3, a] * m[2, b] for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))]
    return s, c


def _svd(i, x, y, z):
    """Singular values by turning pairs of columns until they stand square (one-sided Jacobi). ``i[0]``: 0 U's row, 1 the
    values, 2 V's row; ``i[1]``: which row. Largest first."""
    n = max(len(x), len(y), len(z))
    b = np.stack([np.broadcast_to(r, (n, 3)) for r in (x, y, z)], 1).astype(np.float32)  # rows, then columns
    v = np.broadcast_to(np.eye(3, dtype=np.float32), (n, 3, 3)).copy()
    for _ in range(8):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            g = (b[:, :, p] * b[:, :, q]).sum(1)
            far = ((b[:, :, q] ** 2).sum(1) - (b[:, :, p] ** 2).sum(1)) / np.where(g == 0, 1, 2 * g)
            t = np.where(g == 0, 0, np.where(far < 0, -1, 1) / (np.abs(far) + np.sqrt(1 + far * far)))
            c = 1 / np.sqrt(1 + t * t)
            c, t = c[:, None].astype(np.float32), (c * t)[:, None].astype(np.float32)
            for m in (b, v):
                m[:, :, p], m[:, :, q] = c * m[:, :, p] - t * m[:, :, q], t * m[:, :, p] + c * m[:, :, q]
    size = np.sqrt((b * b).sum(1))
    for p, q in ((0, 1), (0, 2), (1, 2)):
        swap = (size[:, q] > size[:, p])[:, None]
        for m in (b, v):
            m[:, :, p], m[:, :, q] = np.where(swap, m[:, :, q], m[:, :, p]), np.where(swap, m[:, :, p], m[:, :, q])
        size[:, p], size[:, q] = np.where(swap[:, 0], size[:, q], size[:, p]), np.where(swap[:, 0], size[:, p], size[:, q])
    if i[0] == 1:
        return size
    if i[0] == 2:
        return v[:, i[1]]
    least = (size[:, 0] * 1e-6)[:, None]
    u0 = np.where(size[:, :1] > 0, b[:, :, 0] / np.maximum(size[:, :1], 1e-30), np.array([1, 0, 0], np.float32))
    side = np.where(np.abs(u0[:, :1]) < 0.7, np.array([1, 0, 0], np.float32), np.array([0, 1, 0], np.float32))
    side = np.cross(u0, side)
    side /= np.sqrt((side * side).sum(1))[:, None]
    u1 = np.where(size[:, 1:2] > least, b[:, :, 1] / np.maximum(size[:, 1:2], 1e-30), side)
    u2 = np.where(size[:, 2:] > least, b[:, :, 2] / np.maximum(size[:, 2:], 1e-30), np.cross(u0, u1))
    return np.stack([u0[:, i[1]], u1[:, i[1]], u2[:, i[1]]], 1)


_native("svd", _svd, _call("tx_svd"))


def svd(m: Matrix) -> tuple[Matrix, Value, Matrix]:
    """``m`` (its turn and stretch) as U, three stretches and V: m = U * stretch * transposed V."""
    rows = [to(r, 3) for r in m.rows[:3]]
    last = vec(0.0, 0.0, 0.0, 1.0)
    u, v = (Matrix([*(vec(*native("svd", 3, (k, r), *rows), 0.0) for r in range(3)), last]) for k in (0, 2))
    return u, native("svd", 3, (1, 0), *rows), v


def determinant(m: Matrix) -> Value:
    s, c = _minors(m)
    return s[0] * c[5] - s[1] * c[4] + s[2] * c[3] + s[3] * c[2] - s[4] * c[1] + s[5] * c[0]


def inverse(m: Matrix) -> tuple[Matrix, Value]:
    """The inverse and whether there is one (else all zeros)."""
    s, c = _minors(m)
    det = determinant(m)
    k = where(two("!=", det, 0.0), 1.0 / det, 0.0)
    M = m.__getitem__
    r = [
        [M((1, 1)) * c[5] - M((1, 2)) * c[4] + M((1, 3)) * c[3], -M((0, 1)) * c[5] + M((0, 2)) * c[4] - M((0, 3)) * c[3],
         M((3, 1)) * s[5] - M((3, 2)) * s[4] + M((3, 3)) * s[3], -M((2, 1)) * s[5] + M((2, 2)) * s[4] - M((2, 3)) * s[3]],
        [-M((1, 0)) * c[5] + M((1, 2)) * c[2] - M((1, 3)) * c[1], M((0, 0)) * c[5] - M((0, 2)) * c[2] + M((0, 3)) * c[1],
         -M((3, 0)) * s[5] + M((3, 2)) * s[2] - M((3, 3)) * s[1], M((2, 0)) * s[5] - M((2, 2)) * s[2] + M((2, 3)) * s[1]],
        [M((1, 0)) * c[4] - M((1, 1)) * c[2] + M((1, 3)) * c[0], -M((0, 0)) * c[4] + M((0, 1)) * c[2] - M((0, 3)) * c[0],
         M((3, 0)) * s[4] - M((3, 1)) * s[2] + M((3, 3)) * s[0], -M((2, 0)) * s[4] + M((2, 1)) * s[2] - M((2, 3)) * s[0]],
        [-M((1, 0)) * c[3] + M((1, 1)) * c[1] - M((1, 2)) * c[0], M((0, 0)) * c[3] - M((0, 1)) * c[1] + M((0, 2)) * c[0],
         -M((3, 0)) * s[3] + M((3, 1)) * s[1] - M((3, 2)) * s[0], M((2, 0)) * s[3] - M((2, 1)) * s[1] + M((2, 2)) * s[0]],
    ]  # fmt: skip
    return Matrix([vec(*row) * k for row in r]), two("!=", det, 0.0)


def transform_point(m: Matrix, p) -> Value:
    p = to(p, 3)
    return vec(*(f("dot", vec(p.x, p.y, p.z, 1.0), m.rows[r]) for r in range(3)))


def transform_direction(m: Matrix, p) -> Value:
    p = to(p, 3)
    return vec(*(f("dot", vec(p.x, p.y, p.z, 0.0), m.rows[r]) for r in range(3)))


def project_point(m: Matrix, p) -> Value:
    p = to(p, 3)
    return transform_point(m, p) / f("abs", f("dot", vec(p.x, p.y, p.z, 1.0), m.rows[3]))  # (Blender's, without a sign)


# -- rotations (quaternions w, x, y, z) -------------------------------------------------------------------------------
def quat(w, x, y, z) -> Value:
    return vec(w, x, y, z).as_("rotation")


def qmul(a: Value, b: Value) -> Value:
    return quat(a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0])  # fmt: skip


def qinv(q: Value) -> Value:
    return quat(q[0], -q[1], -q[2], -q[3])


def rotate(q: Value, v) -> Value:
    v = to(v, 3)
    u = vec(q[1], q[2], q[3])
    t = 2.0 * f("cross", u, v)
    return v + q[0] * t + f("cross", u, t)


def axis_angle(axis, angle) -> Value:
    """Around ``axis`` by ``angle`` radians; no turn for an axis of length 0."""
    axis = to(axis, 3)
    n, h = f("normalize", axis), to(angle, 1) * 0.5
    s = f("sin", h)
    ok = two("!=", f("length", axis), 0.0)
    return where(ok, vec(f("cos", h), n * s), vec(1.0, 0.0, 0.0, 0.0)).as_("rotation")


def from_euler(e) -> Value:
    """From angles round X, then Y, then Z, in radians."""
    e = to(e, 3)
    c, s = [f("cos", a * 0.5) for a in e], [f("sin", a * 0.5) for a in e]
    return quat(c[0] * c[1] * c[2] + s[0] * s[1] * s[2], s[0] * c[1] * c[2] - c[0] * s[1] * s[2],
                c[0] * s[1] * c[2] + s[0] * c[1] * s[2], c[0] * c[1] * s[2] - s[0] * s[1] * c[2])  # fmt: skip


def q3x3(q: Value) -> list[list[Value]]:
    """The rotation as rows of a matrix."""
    w, x, y, z = q
    return [[1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)]]  # fmt: skip


def euler_of(m) -> Value:
    """Angles round X, Y, Z of rotation rows: of the two ways to say it, the one with the smaller angles (Blender's)."""
    cy = f("sqrt", m[0][0] * m[0][0] + m[1][0] * m[1][0])
    ok = cy > 16.0 * 1.1920929e-07
    at = lambda a, b: f("atan2", a, b)  # noqa: E731
    a = where(ok, vec(at(m[2][1], m[2][2]), at(-m[2][0], cy), at(m[1][0], m[0][0])), vec(at(-m[1][2], m[1][1]), at(-m[2][0], cy), 0.0))
    b = where(ok, vec(at(-m[2][1], -m[2][2]), at(-m[2][0], -cy), at(-m[1][0], -m[0][0])), a)
    size = lambda e: sum_([f("abs", c) for c in e])  # noqa: E731
    return where(size(a) > size(b), b, a)


def to_axis_angle(q: Value) -> tuple[Value, Value]:
    """The axis and the angle in radians."""
    u = vec(q[1], q[2], q[3])
    n = f("length", u)
    small = n < 1e-7
    return where(small, vec(0.0, 1.0, 0.0), f("normalize", u)), where(small, 0.0, 2.0 * f("atan2", n, q[0]))


def q_of(m) -> Value:
    """The quaternion of rotation rows (no scale, right-handed), w not negative."""
    a, b, c = m
    tr = a[0] + b[1] + c[2]
    q0 = vec(1.0 + tr, c[1] - b[2], a[2] - c[0], b[0] - a[1])
    qx = vec(c[1] - b[2], 1.0 + a[0] - b[1] - c[2], b[0] + a[1], a[2] + c[0])
    qy = vec(a[2] - c[0], b[0] + a[1], 1.0 - a[0] + b[1] - c[2], c[1] + b[2])
    qz = vec(b[0] - a[1], a[2] + c[0], c[1] + b[2], 1.0 - a[0] - b[1] + c[2])
    q = where(tr > 0.0, q0, where(Value("and", 1, (a[0] >= b[1], a[0] >= c[2])), qx, where(b[1] >= c[2], qy, qz)))
    q = f("normalize", q)
    return where(q[0] < 0.0, -q, q).as_("rotation")


def slerp(a: Value, b: Value, t) -> Value:
    """From one rotation to another the short way."""
    d = f("dot", a, b)
    b, d = where(d < 0.0, -b, b), f("abs", d)
    t, w = to(t, 1), f("acos", d)
    s = f("sin", w)
    near = d > 0.9999
    ka = where(near, 1.0 - t, f("sin", (1.0 - t) * w) / s)
    kb = where(near, t, f("sin", t * w) / s)
    return f("normalize", a * ka + b * kb).as_("rotation")


def combine_transform(move, turn: Value, scale) -> Matrix:
    r, s, t = q3x3(turn), to(scale, 3), to(move, 3)
    return Matrix.cells([[r[k][0] * s.x, r[k][1] * s.y, r[k][2] * s.z, t[k]] for k in range(3)] + [[0.0, 0.0, 0.0, 1.0]])


def separate_transform(m: Matrix) -> tuple[Value, Value, Value]:
    """Move, rotation and scale; a mirrored matrix has all three scales negative."""
    cols = [vec(m[0, c], m[1, c], m[2, c]) for c in range(3)]
    neg = f("dot", f("cross", cols[0], cols[1]), cols[2]) < 0.0
    size = vec(*(f("length", c) for c in cols))
    n = [f("normalize", c) for c in cols]
    n = [where(neg, -c, c) for c in n]
    return vec(m[0, 3], m[1, 3], m[2, 3]), q_of([[n[c][r] for c in range(3)] for r in range(3)]), where(neg, -size, size)


def is_matrix(v: Any) -> bool:
    return isinstance(v, Matrix)


TAU = 2.0 * math.pi
