# SPDX-License-Identifier: GPL-3.0-or-later
"""Point programs: small per-point code, the same text run by a GPU kernel or by NumPy (docs/EFFECTS.md "Point code").

    @v += curl(@P / 0.5, time, 1) * 3 * dt
    if @age > 1: @Cd = vec(1, 0.2, 0)

``@name`` is a point attribute (made on first assignment), a plain name is a local, ``$name`` a node's parameter. The
syntax is Python's (one statement a line, or ``;``; ``if``/``elif``/``else``), with vectors of 2 to 4 numbers, ``.x .y .z``
and ``.r .g .b``, and the functions in ``FUNCS``. All numbers are 32-bit floats on both sides.

``parse`` checks a program, ``lower`` finds every value's size and gives a :class:`Typed` program, ``slang`` writes that as
kernel code and ``run_numpy`` runs it on arrays. Programs do no input or output: the text can only do arithmetic.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, cast

import numpy as np

MAX_TEXT = 20_000
GLOBALS = ("time", "frame", "dt", "index", "count")
CONSTS = {"pi": math.pi, "tau": 2.0 * math.pi, "e": math.e}
# attributes that may be read before anything made them
ZERO = {"v": 3, "glow": 3, "N": 3, "age": 1, "life": 1, "id": 1}
WHITE = {"Cd": 3}
_COMP = {**{c: k for k, c in enumerate("xyzw")}, **{c: k for k, c in enumerate("rgba")}}


class ProgramError(ValueError):
    """What is wrong in a point program, with its line."""


# name: (arguments (least, most), kind). Kinds: "each" acts per component (sizes match or are 1); the rest have own rules
FUNCS = {
    **{k: ((1, 1), "each") for k in ("sin", "cos", "tan", "asin", "acos", "atan", "exp", "log", "sqrt", "abs", "floor", "ceil",
                                     "round", "fract", "sign")},
    "atan2": ((2, 2), "each"), "pow": ((2, 2), "each"), "min": ((2, 2), "each"), "max": ((2, 2), "each"), "mod": ((2, 2), "each"),
    "step": ((2, 2), "each"), "clamp": ((3, 3), "each"), "mix": ((3, 3), "each"), "smoothstep": ((3, 3), "each"),
    "fit": ((5, 5), "each"),  # fit(x, a, b, c, d): x from the range a..b into c..d, held at the ends
    "length": ((1, 1), "one"), "dot": ((2, 2), "one"), "distance": ((2, 2), "one"),
    "normalize": ((1, 1), "same"), "cross": ((2, 2), "three"), "vec": ((1, 4), "vec"),
    "rand": ((1, 2), "one"), "rand3": ((1, 2), "three"),  # rand(what, seed): 0..1, the same for the same what
    "noise": ((1, 3), "one"), "noise3": ((1, 3), "three"), "fbm": ((1, 4), "one"), "curl": ((1, 4), "three"),
    "rotate": ((3, 3), "three"),  # rotate(v, axis, degrees)
    "where": ((3, 3), "where"), "temperature": ((1, 1), "three"),  # the colour hot things glow in, by kelvin
}  # fmt: skip


@dataclass
class Program:
    text: str
    body: list
    reads: tuple[str, ...]  # attributes it reads, first use first
    writes: tuple[str, ...]
    params: tuple[str, ...]


def _fail(node, what: str):
    line = getattr(node, "lineno", None)
    raise ProgramError(f"line {line}: {what}" if line else what)


_WORD = re.compile(r"([@$])([A-Za-z_][A-Za-z0-9_]*)")


@lru_cache(maxsize=512)
def parse(text: str) -> Program:
    """Check ``text`` and read it; raises :class:`ProgramError` with the line that is wrong."""
    if len(text) > MAX_TEXT:
        raise ProgramError(f"the code is longer than {MAX_TEXT:,} characters")
    if re.search(r"\b[AU]_[A-Za-z]", text):
        raise ProgramError("names can't start with A_ or U_")
    src = _WORD.sub(lambda m: ("A_" if m[1] == "@" else "U_") + m[2], text)
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError) as e:
        line = getattr(e, "lineno", None)
        raise ProgramError(f"line {line}: this can't be read as code ({getattr(e, 'msg', e)})" if line else str(e)) from None
    reads, writes, params = dict(), dict(), dict()
    local: set[str] = set()

    def expr(n):
        if isinstance(n, ast.Name):
            k = n.id
            if k.startswith("A_"):
                if k[2:] not in writes:
                    reads[k[2:]] = 1
            elif k.startswith("U_"):
                params[k[2:]] = 1
            elif k not in local and k not in GLOBALS and k not in CONSTS:
                hint = f"; for the point attribute write @{k}" if k not in FUNCS else ""
                _fail(n, f"{k!r} has no value yet{hint}")
        elif isinstance(n, ast.Constant):
            if type(n.value) not in (int, float, bool) or not math.isfinite(n.value):
                _fail(n, "only numbers can be written here")
        elif isinstance(n, ast.BinOp):
            if not isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod)):
                _fail(n, "use + - * / ** %")
            expr(n.left), expr(n.right)
        elif isinstance(n, ast.UnaryOp):
            if not isinstance(n.op, (ast.USub, ast.UAdd, ast.Not)):
                _fail(n, "use - or not")
            expr(n.operand)
        elif isinstance(n, ast.BoolOp):
            for v in n.values:
                expr(v)
        elif isinstance(n, ast.Compare):
            if not all(isinstance(o, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)) for o in n.ops):
                _fail(n, "compare with < <= > >= == !=")
            for v in (n.left, *n.comparators):
                expr(v)
        elif isinstance(n, ast.IfExp):
            expr(n.test), expr(n.body), expr(n.orelse)
        elif isinstance(n, ast.Attribute):
            if n.attr not in _COMP:
                _fail(n, f".{n.attr} is not a component (x y z w or r g b a)")
            expr(n.value)
        elif isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.func.id not in FUNCS or n.keywords:
                _fail(n, f"no function {getattr(n.func, 'id', '')!r}; there are {', '.join(sorted(FUNCS))}")
            lo, hi = FUNCS[n.func.id][0]
            if not lo <= len(n.args) <= hi:
                _fail(n, f"{n.func.id} takes {lo if lo == hi else f'{lo} to {hi}'} values")
            for v in n.args:
                expr(v)
        else:
            _fail(n, "this can't be used in point code")

    def target(t):
        base = t.value if isinstance(t, ast.Attribute) else t
        if isinstance(t, ast.Attribute) and t.attr not in _COMP or not isinstance(base, ast.Name):
            _fail(t, "assign to @name, a name, or one component of them")
        k = base.id
        if k.startswith("U_") or k in GLOBALS or k in CONSTS or k in FUNCS:
            _fail(t, f"{k.removeprefix('U_')!r} can't be changed")
        return base, k, isinstance(t, ast.Attribute)

    def block(body, depth=0):
        if depth > 8:
            raise ProgramError("too many ifs inside each other")
        for s in body:
            if isinstance(s, ast.Assign):
                if len(s.targets) != 1:
                    _fail(s, "assign one thing at a time")
                expr(s.value)
                base, k, part = target(s.targets[0])
                if part or depth:  # what it had stays in part
                    if k.startswith("A_"):  # (under an if, an attribute there isn't yet starts at 0)
                        expr(base) if part else None
                    elif k not in local:
                        _fail(s, f"give {k!r} a value before {'one of its components' if part else 'the if'}")
                if k.startswith("A_"):
                    writes[k[2:]] = 1
                else:
                    local.add(k)
            elif isinstance(s, ast.AugAssign):
                if not isinstance(s.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                    _fail(s, "use += -= *= /=")
                base, k, _part = target(s.target)
                expr(base), expr(s.value)
                if k.startswith("A_"):
                    writes[k[2:]] = 1
            elif isinstance(s, ast.If):
                expr(s.test)
                block(s.body, depth + 1), block(s.orelse, depth + 1)
            elif isinstance(s, ast.Pass) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)):
                pass
            else:
                _fail(s, "write assignments (@name = ...) and ifs")

    block(tree.body)
    return Program(text, tree.body, tuple(reads), tuple(writes), tuple(params))


# -- sizes -------------------------------------------------------------------------------------------------
# A lowered value is (op, size, *arguments); a truth value is the number 1 or 0.
@dataclass
class Typed:
    body: list  # ("set", kind "A" or "L", name, component or None, value) and ("if", test, body, orelse)
    reads: dict  # attribute: size
    writes: dict
    params: dict
    locals: dict


@dataclass(frozen=True)
class Native:
    """A function that values can call (core/values.py) with a hand-written twin on each side. ``ints`` are choices fixed
    when the code is written: ``host(ints, *arrays)`` and ``gpu(ints, *texts)``, the call as text."""

    host: Callable
    gpu: Callable


@dataclass(frozen=True)
class Defined:
    """A function in point code: ``text`` sets the local ``out_`` from its arguments (name: size)."""

    args: tuple
    size: int
    text: str

    def typed(self) -> Typed:
        return _defined(self)


NATIVE: dict[str, Native] = {}
DEFINED: dict[str, Defined] = {}


@lru_cache(maxsize=64)
def _defined(d: Defined) -> Typed:
    return lower(parse(d.text), {}, dict(d.args))


def replaced(t: Typed) -> set[str]:
    """The attributes that ``t`` gives a new value whatever they held: never read, and set whole outside any if."""
    return {s[2] for s in t.body if s[0] == "set" and s[1] == "A" and s[3] is None} - set(t.reads)


_BIN = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "pow", ast.Mod: "mod"}
_CMP = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}


def lower(p: Program, attrs: dict, params: dict) -> Typed:
    """``attrs``: size of each point attribute there is; ``params``: size of each parameter."""
    size: dict[str, int] = {}
    reads: dict[str, int] = {}
    for k in p.reads:
        size["A_" + k] = reads[k] = attrs.get(k) or ZERO.get(k) or WHITE.get(k) or 0
        if not reads[k]:
            raise ProgramError(f"the points have no attribute @{k}; there are {', '.join('@' + a for a in sorted(attrs))}")
    for k in p.params:
        if k not in params:
            raise ProgramError(f"no parameter ${k}")

    def same(n, *v):
        k = max(x[1] for x in v)
        if any(x[1] not in (1, k) for x in v):
            _fail(n, "these have different sizes: " + " and ".join(str(x[1]) for x in v))
        return k

    def one(n, v, what):
        if v[1] != 1:
            _fail(n, f"{what} must be one number, this has {v[1]}")
        return v

    def three(n, v, what):
        if v[1] != 3:
            _fail(n, f"{what} must have 3 numbers, this has {v[1]}")
        return v

    def ex(n):
        if isinstance(n, ast.Name):
            k = n.id
            if k in CONSTS:
                return ("num", 1, CONSTS[k])
            if k in GLOBALS:
                return ("global", 1, k)
            if k.startswith("U_"):
                return ("param", params[k[2:]], k[2:])
            return ("attr" if k.startswith("A_") else "local", size[k], k[2:] if k.startswith("A_") else k)
        if isinstance(n, ast.Constant):
            return ("num", 1, float(n.value))
        if isinstance(n, ast.BinOp):
            a, b, op = ex(n.left), ex(n.right), _BIN[type(n.op)]
            if op == "pow" and b[0] == "num" and b[2] in (2.0, 3.0, 4.0):
                return ("powi", a[1], a, int(b[2]))
            return (op, same(n, a, b), a, b)
        if isinstance(n, ast.UnaryOp):
            a = ex(n.operand)
            return ("not", 1, one(n, a, "what 'not' turns round")) if isinstance(n.op, ast.Not) else \
                a if isinstance(n.op, ast.UAdd) else ("neg", a[1], a)
        if isinstance(n, ast.BoolOp):
            v = [one(n, ex(x), "a condition") for x in n.values]
            out = v[0]
            for x in v[1:]:
                out = ("and" if isinstance(n.op, ast.And) else "or", 1, out, x)
            return out
        if isinstance(n, ast.Compare):
            v = [one(n, ex(x), "what is compared") for x in (n.left, *n.comparators)]
            out = None
            for o, a, b in zip(n.ops, v, v[1:], strict=False):
                c = (_CMP[cast(Any, type(o))], 1, a, b)
                out = c if out is None else ("and", 1, out, c)
            return out
        if isinstance(n, ast.IfExp):
            c, a, b = one(n, ex(n.test), "a condition"), ex(n.body), ex(n.orelse)
            return ("where", same(n, a, b), c, a, b)
        if isinstance(n, ast.Attribute):
            a, c = ex(n.value), _COMP[n.attr]
            if c >= a[1]:
                _fail(n, f"it has no .{n.attr}: it has {a[1]} number{'s' * (a[1] > 1)}")
            return a if a[1] == 1 else ("comp", 1, a, c)
        name, v = n.func.id, [ex(x) for x in n.args]
        rule = FUNCS[name][1]
        if name in ("noise", "noise3", "fbm", "curl"):
            if v[0][1] > 3:
                _fail(n, f"{name} works in up to 3 directions")
            v = [v[0], *(one(n, x, f"value {k + 2} of {name}") for k, x in enumerate(v[1:]))]
            for k in range(len(v), 4 if name in ("fbm", "curl") else 3):
                v.append(("num", 1, 3.0 if k == 2 and name == "fbm" else 1.0 if k == 2 and name == "curl" else 0.0))
            return (name, 1 if rule == "one" else 3, *v)
        if name in ("rand", "rand3"):
            v = [v[0], one(n, v[1], "the seed") if len(v) > 1 else ("num", 1, 0.0)]
            return (name, 1 if rule == "one" else 3, *v)
        if name == "vec":
            if len(v) == 1:
                return v[0] if v[0][1] > 1 else ("vec", 3, v[0], v[0], v[0])
            k = sum(x[1] for x in v)
            if k > 4:
                _fail(n, f"a vector has at most 4 numbers; these are {k}")
            return ("vec", k, *v)
        if name == "where":
            return ("where", same(n, v[1], v[2]), one(n, v[0], "a condition"), v[1], v[2])
        if name == "temperature":
            return (name, 3, one(n, v[0], "a temperature"))
        if name == "rotate":
            return (name, 3, three(n, v[0], "what is turned"), three(n, v[1], "the axis"), one(n, v[2], "the angle"))
        if name == "cross":
            return (name, 3, three(n, v[0], "cross's first value"), three(n, v[1], "cross's second value"))
        if name in ("dot", "distance"):
            same(n, *v)
        k = same(n, *v)
        if name == "atan2" or name in ("length", "dot", "distance", "normalize") or rule == "each":
            v = [x if x[1] == k else ("vec", k, *[x] * k) for x in v]
        return (name, 1 if rule == "one" else k, *v)

    def put(n, k, part, v):
        if part is not None:
            c = _COMP[part]
            if c >= size[k]:
                _fail(n, f"it has no .{part}")
            one(n, v, "a component's value")
            return ("set", k[0] if k.startswith("A_") else "L", k[2:] if k.startswith("A_") else k, c, v)
        want = size.get(k) or (3 if k == "A_P" else attrs.get(k[2:]) if k.startswith("A_") else None) or \
            (ZERO.get(k[2:]) or WHITE.get(k[2:]) if k.startswith("A_") else None) or v[1]
        if v[1] == 1 and want > 1:
            v = ("vec", want, *[v] * want)
        if v[1] != want:
            _fail(n, f"{'@' + k[2:] if k.startswith('A_') else k} has {want} number{'s' * (want > 1)}, this value has {v[1]}")
        size[k] = want
        return ("set", "A" if k.startswith("A_") else "L", k[2:] if k.startswith("A_") else k, None, v)

    def block(body):
        out = []
        for s in body:
            if isinstance(s, ast.If):
                out.append(("if", one(s, ex(s.test), "a condition"), block(s.body), block(s.orelse)))
            elif isinstance(s, (ast.Assign, ast.AugAssign)):
                t = s.targets[0] if isinstance(s, ast.Assign) else s.target
                part = t.attr if isinstance(t, ast.Attribute) else None
                v = ex(s.value)
                if isinstance(s, ast.AugAssign):
                    now = ex(t)
                    v = (_BIN[type(s.op)], same(s, now, v), now, v)
                r = put(s, (t.value if part else t).id, part, v)
                out.append(("set", "A" if (t.value if part else t).id.startswith("A_") else "L", *r[2:]))
        return out

    body = block(p.body)
    return Typed(body, reads, {k: size["A_" + k] for k in p.writes}, {k: params[k] for k in p.params},
                 {k: v for k, v in size.items() if not k.startswith("A_")})


# -- the colour of heat --------------------------------------------------------------------------------------
_T0, _T1, _TN = 800.0, 20_000.0, 48  # the table is even in 1/T


def _heat_table() -> np.ndarray:
    """Linear sRGB of a black body, its largest part 1: Planck's law through the CIE 1931 fits of Wyman et al. 2013."""
    T = 1.0 / np.linspace(1.0 / _T0, 1.0 / _T1, _TN)
    w = np.arange(380.0, 781.0, 5.0)

    def g(mu, a, b):
        return np.exp(-0.5 * ((w - mu) / np.where(w < mu, a, b)) ** 2)

    xyz = np.stack([1.056 * g(599.8, 37.9, 31.0) + 0.362 * g(442.0, 16.0, 26.7) - 0.065 * g(501.1, 20.4, 26.2),
                    0.821 * g(568.8, 46.9, 40.5) + 0.286 * g(530.9, 16.3, 31.1),
                    1.217 * g(437.0, 11.8, 36.0) + 0.681 * g(459.0, 26.0, 13.8)])  # fmt: skip
    le = w[:, None] ** -5.0 / np.expm1(1.4388e7 / (w[:, None] * T))
    m = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    rgb = np.maximum(m @ (xyz @ le), 0.0)
    return (rgb / rgb.max(0)).T.astype(np.float32)


HEAT = _heat_table()


# -- NumPy --------------------------------------------------------------------------------------------------
F = np.float32
_U = np.uint32


def _mix32(h):
    h = h ^ (h >> _U(16))
    h = h * _U(0x85EBCA6B)
    h = h ^ (h >> _U(13))
    h = h * _U(0xC2B2AE35)
    return h ^ (h >> _U(16))


def _cell(x):
    return np.clip(np.floor(x), -2.0e9, 2.0e9).astype(np.int32).astype(_U)


def _seed32(s):
    return np.clip(np.asarray(s, F), -2.0e9, 2.0e9).astype(np.int32).astype(_U)


def noise4(p: np.ndarray, t, seed, grad: bool = True):
    """Gradient noise in space and time at ``p`` (n, 3): (value, its slope (n, 3)); values stay within -1..1."""
    n = len(p)
    x = np.column_stack([p, np.broadcast_to(np.asarray(t, F), (n,))]).astype(F)
    fl = np.floor(x)
    f = x - fl
    c = _cell(x)
    q = f * f * f * (f * (f * F(6) - F(15)) + F(10))
    dq = F(30) * f * f * (f * (f - F(2)) + F(1))
    s = np.broadcast_to(_seed32(seed), (n,)) * _U(0x9E3779B9)
    val, der = np.zeros(n, F), np.zeros((n, 3), F)
    for k in range(16):
        b = np.array([k & 1, k >> 1 & 1, k >> 2 & 1, k >> 3 & 1])
        i = c + b.astype(_U)
        h = _mix32((i[:, 0] * _U(73856093)) ^ (i[:, 1] * _U(19349663)) ^ (i[:, 2] * _U(83492791)) ^ (i[:, 3] * _U(39916801)) ^ s)
        g = np.stack([(h >> _U(8 * a) & _U(255)).astype(F) for a in range(4)], 1) * F(2.0 / 255.0) - F(1)
        v = (g * (f - b.astype(F))).sum(1, dtype=F)
        w = np.where(b, q, F(1) - q)
        W = w[:, 0] * w[:, 1] * w[:, 2] * w[:, 3]
        val += W * v
        if grad:
            sg = np.where(b, F(1), F(-1))
            der[:, 0] += W * g[:, 0] + sg[0] * dq[:, 0] * w[:, 1] * w[:, 2] * w[:, 3] * v
            der[:, 1] += W * g[:, 1] + sg[1] * dq[:, 1] * w[:, 0] * w[:, 2] * w[:, 3] * v
            der[:, 2] += W * g[:, 2] + sg[2] * dq[:, 2] * w[:, 0] * w[:, 1] * w[:, 3] * v
    return np.clip(val, F(-1), F(1)), der


def _pad3(p):
    p = p[:, None] if p.ndim == 1 else p
    return np.column_stack([p, np.zeros((len(p), 3 - p.shape[1]), F)]).astype(F) if p.shape[1] < 3 else p


def _octaves(p, t, octaves, seed, one):
    k = np.clip(np.floor(np.broadcast_to(np.asarray(octaves, F), (len(p),))), 1, 8)
    out = None
    for o in range(int(k.max())):
        v = one(p * F(2.0**o), np.asarray(t, F) * F(2.0**o), np.asarray(seed, F) + F(37 * o)) * F(0.5**o)
        on = k > o
        v = v * (on if v.ndim == 1 else on[:, None])
        out = v if out is None else out + v
    return out


def _curl1(p, t, seed):
    a, b, c = (noise4(p, t, np.asarray(seed, F) + F(101 * j))[1] for j in range(3))
    return np.stack([c[:, 1] - b[:, 2], a[:, 2] - c[:, 0], b[:, 0] - a[:, 1]], 1)


def _rand(x, seed, k=0):
    x = x[:, None] if x.ndim == 1 else x
    h = np.broadcast_to(_mix32(_seed32(seed) * _U(0x9E3779B9) + _U(k) * _U(0x7F4A7C15)), (len(x),))
    for a in range(x.shape[1]):
        h = _mix32(h ^ (x[:, a] + F(0)).astype(F).view(_U)) + _U(0x632BE59B)
    return (_mix32(h) >> _U(8)).astype(F) * F(1.0 / 16777216.0)


def _div(a, b):
    z = b == 0
    return np.where(z, F(0), a / np.where(z, F(1), b))


def _len(a):
    return np.abs(a) if a.ndim == 1 else np.sqrt((a * a).sum(1, dtype=F))


def _unit(a):
    d = _len(a)
    return _div(a, d if a.ndim == 1 else d[:, None])


def _rotate(v, axis, deg):
    k, a = _unit(axis), deg * F(math.pi / 180.0)
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    return v * c + np.cross(k, v).astype(F) * s + k * ((k * v).sum(1, dtype=F)[:, None] * (F(1) - c))


def _heat(T):
    u = np.clip((F(1) / np.maximum(T, F(1)) - F(1 / _T0)) / F(1 / _T1 - 1 / _T0), F(0), F(1)) * F(_TN - 1)
    i = np.minimum(u.astype(np.int32), _TN - 2)
    f = (u - i.astype(F))[:, None]
    return HEAT[i] * (F(1) - f) + HEAT[i + 1] * f


def _smooth(a, b, x):
    t = np.clip(_div(x - a, b - a), F(0), F(1))
    return t * t * (F(3) - F(2) * t)


def _fit(x, a, b, c, d):
    return c + (d - c) * np.clip(_div(x - a, b - a), F(0), F(1))


_NP = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "atan": np.arctan, "abs": np.abs, "floor": np.floor, "ceil": np.ceil,
    "sign": np.sign, "round": lambda a: np.floor(a + F(0.5)), "fract": lambda a: a - np.floor(a),
    "asin": lambda a: np.arcsin(np.clip(a, F(-1), F(1))), "acos": lambda a: np.arccos(np.clip(a, F(-1), F(1))),
    "exp": lambda a: np.exp(np.minimum(a, F(80))), "log": lambda a: np.log(np.maximum(a, F(1e-30))),
    "sqrt": lambda a: np.sqrt(np.maximum(a, F(0))), "atan2": np.arctan2, "min": np.minimum, "max": np.maximum,
    "pow": lambda a, b: np.power(np.maximum(a, F(1e-30)), b), "mod": lambda a, b: a - b * np.floor(_div(a, b)),
    "step": lambda a, x: (x >= a).astype(F), "clamp": lambda x, a, b: np.minimum(np.maximum(x, a), b),
    "mix": lambda a, b, t: a + (b - a) * t, "smoothstep": _smooth, "fit": _fit, "length": _len,
    "dot": lambda a, b: a * b if a.ndim == 1 else (a * b).sum(1, dtype=F), "distance": lambda a, b: _len(a - b),
    "normalize": _unit, "cross": lambda a, b: np.cross(a, b).astype(F), "rand": _rand,
    "rand3": lambda x, s: np.stack([_rand(x, s, k) for k in range(3)], 1), "rotate": _rotate, "temperature": _heat,
    "noise": lambda p, t, s: noise4(_pad3(p), t, s, False)[0],
    "noise3": lambda p, t, s: np.stack([noise4(_pad3(p), t, s + F(101 * k), False)[0] for k in range(3)], 1),
    "fbm": lambda p, t, o, s: _octaves(_pad3(p), t, o, s, lambda a, b, c: noise4(a, b, c, False)[0]),
    "curl": lambda p, t, o, s: _octaves(_pad3(p), t, o, s, _curl1),
    "+": np.add, "-": np.subtract, "*": np.multiply, "/": _div,
    "<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal, "==": np.equal, "!=": np.not_equal,
}  # fmt: skip
CHUNK = 1 << 16


def run_numpy(t: Typed, n: int, attrs: dict, params: dict, glob: dict, mask=None) -> dict:
    """The attributes the program writes, for ``n`` points. ``attrs``: (n,) or (n, size) arrays; points outside ``mask``
    keep what they have."""
    out = {k: np.zeros((n, s) if s > 1 else n, F) for k, s in t.writes.items()}
    with np.errstate(all="ignore"):
        for a in range(0, n, CHUNK):
            sl = slice(a, min(n, a + CHUNK))
            got = _run(t, sl, {k: np.asarray(v[sl], F) for k, v in attrs.items()}, params, glob, None if mask is None else mask[sl])
            for k, v in got.items():
                out[k][sl] = v
    return out


def _run(t: Typed, sl: slice, A: dict, params: dict, glob: dict, mask, want: str | None = None):
    """The attributes ``t`` writes, or its local ``want``."""
    n = sl.stop - sl.start
    env = {("A", k): v for k, v in A.items()}

    def ex(v):
        op, size = v[0], v[1]
        if op == "num":
            return np.full(n, v[2], F)
        if op in ("attr", "local"):
            return env["A" if op == "attr" else "L", v[2]]
        if op == "global":
            return np.arange(sl.start, sl.stop).astype(F) if v[2] == "index" else np.full(n, glob[v[2]], F)
        if op == "param":
            u = np.asarray(params[v[2]], F)
            return np.broadcast_to(u, (n, size) if size > 1 else (n,))
        if op == "comp":
            return ex(v[2])[:, v[3]]
        if op == "vec":
            return np.column_stack([ex(x) for x in v[2:]])
        if op == "powi":
            a = ex(v[2])
            return a * a if v[3] == 2 else a * a * a if v[3] == 3 else (a * a) * (a * a)
        if op == "table":
            u, x = np.asarray(params[v[2]], F), np.clip(ex(v[3]), F(0), F(1)) * F(len(params[v[2]]) - 1)
            i = np.minimum(x.astype(np.int32), len(u) - 2)
            return u[i] + (u[i + 1] - u[i]) * (x - i.astype(F))
        if op == "image":
            from .pictures import read

            return read(v[3], v[4], v[5], ex(v[6]))
        if op == "native":
            r = NATIVE[v[2]].host(v[3], *(ex(x) for x in v[4:]))
            return r.astype(F) if r.dtype != F else r
        if op == "call":
            d = DEFINED[v[2]]
            given = {k: _wide(ex(x), n, size) for (k, size), x in zip(d.args, v[3:], strict=True)}
            return _run(d.typed(), slice(0, n), {}, given, glob, None, "out_")
        a = [ex(x) for x in v[2:]]
        if op == "neg":
            return -a[0]
        if op == "not":
            return (a[0] == 0).astype(F)
        if op == "and":
            return ((a[0] != 0) & (a[1] != 0)).astype(F)
        if op == "or":
            return ((a[0] != 0) | (a[1] != 0)).astype(F)
        if op == "where":
            c = a[0] != 0
            return np.where(c[:, None] if size > 1 else c, _wide(a[1], n, size), _wide(a[2], n, size))
        if op in ("+", "-", "*", "/", "pow", "mod"):
            a = [_wide(x, n, size) for x in a]
        r = _NP[op](*a)
        return r.astype(F) if r.dtype != F else r

    def block(body, m):
        for s in body:
            if s[0] == "if":
                c = ex(s[1]) != 0
                block(s[2], c if m is None else m & c)
                if s[3]:
                    block(s[3], ~c if m is None else m & ~c)
                continue
            _, kind, name, comp, v = s
            new, old = ex(v), env.get((kind, name))
            if comp is not None:
                assert old is not None
                full = np.array(_wide(old, n, old.shape[1] if old.ndim > 1 else 1), F)
                if full.ndim == 1:
                    full = new
                else:
                    full[:, comp] = new
                new = full
            if m is not None:
                new = np.where(m[:, None] if new.ndim > 1 else m, new, F(0) if old is None else old)
            env[kind, name] = new

    block(t.body, mask)
    if want is not None:
        return env["L", want]
    return {k: env["A", k] for k in t.writes}


def _wide(a, n, size):
    if size == 1 or a.ndim == 2:
        return a
    return np.broadcast_to(a[:, None], (n, size))


# -- Slang --------------------------------------------------------------------------------------------------
_TYPE = {1: "float", 2: "float2", 3: "float3", 4: "float4"}
_SL = {"atan2": "pp_atan2", "pow": "pp_pow", "/": "pp_div", "mod": "pp_mod", "asin": "pp_asin", "acos": "pp_acos", "exp": "pp_exp", "log": "pp_log",
       "sqrt": "pp_sqrt", "round": "pp_round", "fract": "pp_fract", "mix": "pp_mix", "smoothstep": "pp_smooth", "fit": "pp_fit",
       "length": "pp_len", "distance": "pp_dist", "normalize": "pp_unit", "rand": "pp_rand", "rand3": "pp_rand3",
       "rotate": "pp_rotate", "temperature": "pp_heat", "noise": "pp_noise", "noise3": "pp_noise3", "fbm": "pp_fbm",
       "curl": "pp_curl", "clamp": "pp_clamp", "step": "pp_step"}  # fmt: skip


def heat_slang() -> str:
    """``pp_heat``, with the table NumPy uses."""
    rows = ", ".join(f"float3({', '.join(f'{float(x)!r}f' for x in r)})" for r in HEAT)
    return f"""static const float3 PP_HEAT[{_TN}] = {{ {rows} }};
float3 pp_heat(float T)
{{
    float u = clamp((1.0f / max(T, 1.0f) - {float(F(1 / _T0))!r}f) / {float(F(1 / _T1 - 1 / _T0))!r}f, 0.0f, 1.0f) * {_TN - 1}.0f;
    int i = min(int(u), {_TN - 2});
    return lerp(PP_HEAT[i], PP_HEAT[i + 1], u - float(i));
}}"""


def slang(t: Typed, pre: str, tables: Callable | None = None) -> str:
    """``t`` as statements of a kernel: attributes are ``A_<name>``, parameters ``<pre><name>``, globals ``G_<name>``.
    ``tables(name, count, t)`` writes a look into a parameter that is a list of numbers."""

    def ex(v) -> str:
        op, size = v[0], v[1]
        T = _TYPE[size]
        if op == "num":
            return f"{float(np.float32(v[2]))!r}f"
        if op in ("attr", "local"):
            return ("A_" if op == "attr" else "L_") + v[2]
        if op == "global":
            return "G_" + v[2]
        if op == "param":
            return pre + v[2]
        if op == "comp":
            return f"({ex(v[2])})[{v[3]}]"
        if op == "vec":
            return f"{T}({', '.join(ex(x) for x in v[2:])})"
        if op == "powi":
            return f"pp_pow{v[3]}({ex(v[2])})"
        if op == "table":
            assert tables is not None
            return tables(v[2], t.params[v[2]], ex(v[3]))
        if op == "image":  # (``tables`` of materials only: point code with a picture runs in NumPy)
            assert tables is not None
            return tables(v[2], t.params[v[2]], ex(v[6]), v[3:6])
        if op == "native":
            return NATIVE[v[2]].gpu(v[3], *(ex(x) for x in v[4:]))
        if op == "call":
            return f"df_{v[2]}({', '.join(ex(x) for x in v[3:])})"
        a = [ex(x) for x in v[2:]]
        if op == "neg":
            return f"(-({a[0]}))"
        if op == "not":
            return f"(({a[0]}) == 0.0f ? 1.0f : 0.0f)"
        if op in ("and", "or"):
            return f"((({a[0]}) != 0.0f) {'&&' if op == 'and' else '||'} (({a[1]}) != 0.0f) ? 1.0f : 0.0f)"
        if op in ("<", "<=", ">", ">=", "==", "!="):
            return f"(({a[0]}) {op} ({a[1]}) ? 1.0f : 0.0f)"
        if op == "where":
            return f"(({a[0]}) != 0.0f ? {T}({a[1]}) : {T}({a[2]}))"
        if op in ("+", "-", "*"):
            return f"(({a[0]}) {op} ({a[1]}))"
        if op in ("/", "pow", "mod"):
            a = [f"{T}({x})" for x in a]
        if op in ("noise", "noise3", "fbm", "curl"):
            k = v[2][1]
            a[0] = a[0] if k == 3 else f"float3({a[0]}{', 0.0f' * (3 - k)})"
        return f"{_SL.get(op, op)}({', '.join(a)})"

    def block(body, pad) -> list[str]:
        out = []
        for s in body:
            if s[0] == "if":
                out += [f"{pad}if (({ex(s[1])}) != 0.0f)", pad + "{", *block(s[2], pad + "    "), pad + "}"]
                if s[3]:
                    out += [pad + "else", pad + "{", *block(s[3], pad + "    "), pad + "}"]
                continue
            _, kind, name, comp, v = s
            size = (t.writes if kind == "A" else t.locals)[name]
            to = f"{'A_' if kind == 'A' else 'L_'}{name}" + (f"[{comp}]" if comp is not None and size > 1 else "")
            out.append(f"{pad}{to} = {ex(v)};")
        return out

    head = [f"        {_TYPE[s]} L_{k} = {_TYPE[s]}(0.0f);" for k, s in t.locals.items()]
    return "\n".join([*head, *block(t.body, "        ")])


def defined_slang(code: str) -> str:
    """The functions of :data:`DEFINED` that ``code`` calls, to stand before it."""
    out = []
    for name, d in DEFINED.items():
        if f"df_{name}(" in code:
            args = ", ".join(f"{_TYPE[s]} U_{k}" for k, s in d.args)
            out.append(f"{_TYPE[d.size]} df_{name}({args})\n{{\n{slang(d.typed(), 'U_')}\n    return L_out_;\n}}")
    return "\n".join(out)
