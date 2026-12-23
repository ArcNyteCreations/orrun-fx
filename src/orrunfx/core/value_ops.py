# SPDX-License-Identifier: GPL-3.0-or-later
# Formulas after Cycles' kernel/svm (math_util.h, color_util.h, checker.h, magic.h, wave.h, gradient.h, map_range.h, fresnel.h)
# and util/color.h, SPDX-FileCopyrightText: 2011-2026 Blender Foundation, Apache-2.0; tables from kernel/tables.h.
"""The operations of value nodes, as formulas of :mod:`core.values`: Blender's maths, vector, integer, colour and texture
nodes with the same results (checked against Blender 5.3.1 in tests/core/test_values_reference.py)."""

from __future__ import annotations

import math

import numpy as np

from . import pointprog as PP
from . import texture_math as TM
from . import values as V
from .values import Value, f, lit, to, two, vec, where

PI = math.pi


def _n(x) -> Value:
    return to(x, 1)


def eq(a, b) -> Value:
    return two("==", a, b)


def ne(a, b) -> Value:
    return two("!=", a, b)


def both(a, b) -> Value:
    return two("and", a, b)


def clamp(x, lo=0.0, hi=1.0) -> Value:
    return f("min", f("max", x, lo), hi)


def safe_pow(a, b) -> Value:
    """A negative number only to a whole power (else 0), as Blender does."""
    if a.size > 1 or (isinstance(b, Value) and b.size > 1):
        k = max(a.size, b.size)
        a, b = to(a, k), to(b, k)
        return vec(*(safe_pow(a[i], b[i]) for i in range(k)))
    p = f("pow", f("abs", a), b)
    odd = ne(fmod(f("abs", b), 2.0), 0.0)
    return where(a < 0.0, where(eq(b, f("floor", b)), where(odd, -p, p), 0.0), where(both(eq(a, 0.0), eq(b, 0.0)), 1.0, p))


def trunc(a) -> Value:
    if a.size > 1:
        return vec(*(trunc(c) for c in a))
    return where(a >= 0.0, f("floor", a), f("ceil", a))


def fmod(a, b) -> Value:
    """The remainder with the sign of ``a`` (C's); 0 for ``b`` 0."""
    a = a if isinstance(a, Value) else lit(a)
    b = b if isinstance(b, Value) else lit(b)
    if max(a.size, b.size) > 1:
        k = max(a.size, b.size)
        a, b = to(a, k), to(b, k)
        return vec(*(fmod(a[i], b[i]) for i in range(k)))
    return where(eq(b, 0.0), 0.0, a - b * trunc(a / b))


def wrap(v, high, low) -> Value:
    r = high - low
    if v.size > 1:
        return vec(*(wrap(v[k], to(high, v.size)[k], to(low, v.size)[k]) for k in range(v.size)))
    return where(ne(r, 0.0), v - r * f("floor", (v - low) / r), low)


def pingpong(a, b) -> Value:
    return where(ne(b, 0.0), f("abs", f("fract", (a - b) / (b * 2.0)) * b * 2.0 - b), 0.0)


def smooth_min(a, b, k) -> Value:
    h = f("max", k - f("abs", a - b), 0.0) / k
    return where(ne(k, 0.0), f("min", a, b) - h * h * h * k * (1.0 / 6.0), f("min", a, b))


def _log(a, b) -> Value:
    return where(both(a > 0.0, b > 0.0), f("log", a) / f("log", b), 0.0)


# what each does, and how many inputs it reads
MATH = {
    "add": (2, lambda a, b, c: a + b), "subtract": (2, lambda a, b, c: a - b), "multiply": (2, lambda a, b, c: a * b),
    "divide": (2, lambda a, b, c: a / b), "multiply_add": (3, lambda a, b, c: a * b + c),
    "power": (2, lambda a, b, c: safe_pow(a, b)), "logarithm": (2, lambda a, b, c: _log(a, b)),
    "square_root": (1, lambda a, b, c: f("sqrt", a)), "inverse_square_root": (1, lambda a, b, c: where(a > 0.0, 1.0 / f("sqrt", a), 0.0)),
    "absolute": (1, lambda a, b, c: f("abs", a)), "exponent": (1, lambda a, b, c: f("exp", a)),
    "minimum": (2, lambda a, b, c: f("min", a, b)), "maximum": (2, lambda a, b, c: f("max", a, b)),
    "less_than": (2, lambda a, b, c: a < b), "greater_than": (2, lambda a, b, c: a > b), "sign": (1, lambda a, b, c: f("sign", a)),
    "compare": (3, lambda a, b, c: f("abs", a - b) <= f("max", c, 1.1920929e-07)),
    "smooth_minimum": (3, smooth_min), "smooth_maximum": (3, lambda a, b, c: -smooth_min(-a, -b, c)),
    "round": (1, lambda a, b, c: f("round", a)), "floor": (1, lambda a, b, c: f("floor", a)), "ceil": (1, lambda a, b, c: f("ceil", a)),
    "truncate": (1, lambda a, b, c: trunc(a)), "fraction": (1, lambda a, b, c: f("fract", a)),
    "truncated_modulo": (2, lambda a, b, c: fmod(a, b)), "floored_modulo": (2, lambda a, b, c: f("mod", a, b)),
    "wrap": (3, wrap), "snap": (2, lambda a, b, c: f("floor", a / b) * b), "ping_pong": (2, lambda a, b, c: pingpong(a, b)),
    "sine": (1, lambda a, b, c: f("sin", a)), "cosine": (1, lambda a, b, c: f("cos", a)), "tangent": (1, lambda a, b, c: f("tan", a)),
    "arcsine": (1, lambda a, b, c: f("asin", a)), "arccosine": (1, lambda a, b, c: f("acos", a)),
    "arctangent": (1, lambda a, b, c: f("atan", a)), "arctan2": (2, lambda a, b, c: f("atan2", a, b)),
    "hyperbolic_sine": (1, lambda a, b, c: (f("exp", a) - f("exp", -a)) * 0.5),
    "hyperbolic_cosine": (1, lambda a, b, c: (f("exp", a) + f("exp", -a)) * 0.5),
    "hyperbolic_tangent": (1, lambda a, b, c: 1.0 - 2.0 / (f("exp", 2.0 * a) + 1.0)),
    "to_radians": (1, lambda a, b, c: a * (PI / 180.0)), "to_degrees": (1, lambda a, b, c: a * (180.0 / PI)),
}  # fmt: skip


def maths(op: str, a, b=0.0, c=0.0) -> Value:
    return MATH[op][1](_n(a), _n(b), _n(c))


def _reflect(a, n) -> Value:
    n = f("normalize", n)
    return a - 2.0 * n * f("dot", a, n)


def _refract(a, n, eta) -> Value:
    n = f("normalize", n)
    d = f("dot", n, a)
    k = 1.0 - eta * eta * (1.0 - d * d)
    return where(k < 0.0, vec(0.0, 0.0, 0.0), eta * a - (eta * d + f("sqrt", k)) * n)


def _project(a, b) -> Value:
    return (f("dot", a, b) / f("dot", b, b)) * b


# (vectors it reads, whether it reads the number, what it does)
VECTOR_MATH = {
    **{k: (MATH[k][0], False, (lambda fn: lambda a, b, c, s: fn(a, b, c))(MATH[k][1]))
       for k in ("add", "subtract", "multiply", "divide", "multiply_add", "absolute", "minimum", "maximum", "floor", "ceil",
                 "fraction", "wrap", "snap", "sine", "cosine", "tangent", "power", "sign", "round")},
    "modulo": (2, False, lambda a, b, c, s: fmod(a, b)), "cross": (2, False, lambda a, b, c, s: f("cross", a, b)),
    "project": (2, False, lambda a, b, c, s: _project(a, b)), "reflect": (2, False, lambda a, b, c, s: _reflect(a, b)),
    "refract": (2, True, lambda a, b, c, s: _refract(a, b, s)),
    "faceforward": (3, False, lambda a, b, c, s: where(f("dot", c, b) < 0.0, a, -a)),
    "dot": (2, False, lambda a, b, c, s: f("dot", a, b)), "distance": (2, False, lambda a, b, c, s: f("distance", a, b)),
    "length": (1, False, lambda a, b, c, s: f("length", a)), "scale": (1, True, lambda a, b, c, s: a * s),
    "normalize": (1, False, lambda a, b, c, s: f("normalize", a)),
}  # fmt: skip


def vector_math(op: str, a, b=0.0, c=0.0, scale=1.0) -> Value:
    return VECTOR_MATH[op][2](to(a, 3), to(b, 3), to(c, 3), _n(scale))


# -- whole numbers (exact up to 16 million: values are 32-bit floats) ---------------------------------------------------
def whole(a, how: str = "round") -> Value:
    """A number made whole. Where a number goes into an integer socket, Blender cuts off what is after the point."""
    return {"round": lambda x: f("round", x), "floor": lambda x: f("floor", x), "ceil": lambda x: f("ceil", x),
            "truncate": trunc}[how](to(a, a.size if isinstance(a, Value) else 1)).as_("integer")  # fmt: skip


def _idiv(a, b) -> Value:
    return trunc(a / b)


def _iround(a, b) -> Value:
    m, s = f("abs", b), f("sign", b)
    q = f("floor", (2.0 * f("abs", a) + m) / (2.0 * m))
    return where(eq(b, 0.0), 0.0, where(a >= 0.0, q, -q) * s)


BITS = ("and", "or", "exclusive_or", "not", "shift", "rotate", "gcd", "lcm", "power")


def _bit(op: str, a, b) -> Value:
    return V.native("bits", 1, (BITS.index(op),), a, b, kind="integer")


INTEGER_MATH = {
    "add": (2, lambda a, b, c: a + b), "subtract": (2, lambda a, b, c: a - b), "multiply": (2, lambda a, b, c: a * b),
    "divide": (2, lambda a, b, c: _idiv(a, b)), "multiply_add": (3, lambda a, b, c: a * b + c),
    "power": (2, lambda a, b, c: _bit("power", a, b)), "absolute": (1, lambda a, b, c: f("abs", a)),
    "negate": (1, lambda a, b, c: -a), "minimum": (2, lambda a, b, c: f("min", a, b)), "maximum": (2, lambda a, b, c: f("max", a, b)),
    "sign": (1, lambda a, b, c: f("sign", a)), "divide_round": (2, lambda a, b, c: _iround(a, b)),
    "divide_floor": (2, lambda a, b, c: f("floor", a / b)), "divide_ceil": (2, lambda a, b, c: f("ceil", a / b)),
    "floored_modulo": (2, lambda a, b, c: where(eq(b, 0.0), 0.0, f("mod", a, b))), "modulo": (2, lambda a, b, c: fmod(a, b)),
    "greatest_common_divisor": (2, lambda a, b, c: _bit("gcd", a, b)), "least_common_multiple": (2, lambda a, b, c: _bit("lcm", a, b)),
    "bit_and": (2, lambda a, b, c: _bit("and", a, b)), "bit_or": (2, lambda a, b, c: _bit("or", a, b)),
    "bit_exclusive_or": (2, lambda a, b, c: _bit("exclusive_or", a, b)), "bit_not": (1, lambda a, b, c: _bit("not", a, lit(0.0))),
    "bit_shift": (2, lambda a, b, c: _bit("shift", a, b)), "bit_rotate": (2, lambda a, b, c: _bit("rotate", a, b)),
}  # fmt: skip


def integer_math(op: str, a, b=0.0, c=0.0) -> Value:
    a, b, c = (whole(_n(x), "truncate") for x in (a, b, c))
    return INTEGER_MATH[op][1](a, b, c).as_("integer")


def _bits(i, a, b):
    a, b = (np.clip(x, -2147483648.0, 2147483520.0).astype(np.int32) for x in np.broadcast_arrays(a, b))
    op = BITS[i[0]]
    if op == "and":
        r = a & b
    elif op == "or":
        r = a | b
    elif op == "exclusive_or":
        r = a ^ b
    elif op == "not":
        r = ~a
    elif op == "shift":
        s = np.minimum(np.abs(b.astype(np.int64)), 32).astype(np.int64)
        u = a.view(np.uint32).astype(np.uint64)
        r = np.where(b >= 0, u << s.astype(np.uint64), u >> s.astype(np.uint64)).astype(np.uint32).view(np.int32)
    elif op == "rotate":
        s = (b % 32).astype(np.uint64)
        u = a.view(np.uint32).astype(np.uint64)
        r = ((u << s) | (u >> ((np.uint64(32) - s) % np.uint64(32)))).astype(np.uint32).view(np.int32)
    elif op == "gcd":
        r = np.gcd(a, b)
    elif op == "lcm":
        r = np.where((a == 0) & (b == 0), 0, np.abs(a // np.where(np.gcd(a, b) == 0, 1, np.gcd(a, b)) * b))
    else:
        r, square, e = np.ones_like(a), a.copy(), np.maximum(b, 0)
        with np.errstate(over="ignore"):
            while np.any(e):  # runs over the end of 32 bits as Blender's does
                r = np.where(e & 1, r * square, r)
                square, e = square * square, e >> 1
        r = np.where(b < 0, np.where(a == 1, 1, np.where(a == -1, np.where(b & 1, -1, 1), 0)), r)
    return np.asarray(r, np.float32)


PP.NATIVE["bits"] = PP.Native(_bits, V._call("tx_bits"))


# -- comparing ----------------------------------------------------------------------------------------------------------
COMPARE = ("less_than", "less_equal", "greater_than", "greater_equal", "equal", "not_equal", "brighter", "darker")
COMPARE_BY = ("element", "length", "average", "dot", "direction")


def compare(op: str, a, b, by: str = "element", epsilon=0.001, limit=0.0) -> Value:
    """Two numbers, or two vectors: by every part, length, average, dot product (against ``limit``) or angle between."""
    size = max(x.size if isinstance(x, Value) else 1 for x in (a, b))
    a, b = to(a, size), to(b, size)
    if op in ("brighter", "darker"):
        x, y = to(a.as_("colour"), 1), to(b.as_("colour"), 1)
        return x > y if op == "brighter" else x < y
    if size > 1:
        if by == "length":
            a, b = f("length", a), f("length", b)
        elif by == "average":
            a, b = to(a.as_("vector"), 1), to(b.as_("vector"), 1)
        elif by == "dot":
            a, b = f("dot", a, b), _n(limit)
        elif by == "direction":
            a, b = f("acos", f("dot", f("normalize", a), f("normalize", b))), _n(limit)
        else:
            each = [compare(op, a[k], b[k], "element", epsilon) for k in range(size)]
            out = each[0]
            for e in each[1:]:
                out = two("or" if op == "not_equal" else "and", out, e)
            return out
    if op == "equal":
        return f("abs", a - b) <= _n(epsilon)
    if op == "not_equal":
        return f("abs", a - b) > _n(epsilon)
    return two({"less_than": "<", "less_equal": "<=", "greater_than": ">", "greater_equal": ">="}[op], a, b)


BOOLEAN = {
    "and": (2, lambda a, b: two("and", a, b)), "or": (2, lambda a, b: two("or", a, b)), "not": (1, lambda a, b: V.not_(a)),
    "nand": (2, lambda a, b: V.not_(two("and", a, b))), "nor": (2, lambda a, b: V.not_(two("or", a, b))),
    "equal": (2, lambda a, b: eq(ne(a, 0.0), ne(b, 0.0))), "not_equal": (2, lambda a, b: ne(ne(a, 0.0), ne(b, 0.0))),
    "imply": (2, lambda a, b: two("or", V.not_(a), b)), "subtract": (2, lambda a, b: two("and", a, V.not_(b))),
}  # fmt: skip


# -- colours --------------------------------------------------------------------------------------------------------------
def rgb_to_hsv(c) -> Value:
    r, g, b = to(c, 3)
    hi, lo = f("max", r, f("max", g, b)), f("min", r, f("min", g, b))
    d = hi - lo
    s = where(ne(hi, 0.0), d / hi, 0.0)
    x, y, z = (hi - r) / d, (hi - g) / d, (hi - b) / d
    h = where(eq(r, hi), z - y, where(eq(g, hi), 2.0 + x - z, 4.0 + y - x)) / 6.0
    return vec(where(ne(s, 0.0), where(h < 0.0, h + 1.0, h), 0.0), s, hi)


def hsv_to_rgb(c) -> Value:
    h, s, v = to(c, 3)
    h = where(eq(h, 1.0), 0.0, h) * 6.0
    i = f("floor", h)
    q = h - i
    p, q, t = v * (1.0 - s), v * (1.0 - s * q), v * (1.0 - s * (1.0 - q))
    out = vec(v, p, q)
    for k, x in ((4.0, vec(t, p, v)), (3.0, vec(p, q, v)), (2.0, vec(p, v, t)), (1.0, vec(q, v, p)), (0.0, vec(v, t, p))):
        out = where(eq(i, k), x, out)
    return where(ne(s, 0.0), out, vec(v, v, v)).as_("colour")


def rgb_to_hsl(c) -> Value:
    r, g, b = to(c, 3)
    hi, lo = f("max", r, f("max", g, b)), f("min", r, f("min", g, b))
    d, m = hi - lo, f("min", 1.0, (hi + lo) / 2.0)
    s = where(m > 0.5, d / (2.0 - hi - lo), d / (hi + lo))
    h = where(eq(hi, r), (g - b) / d + where(g < b, 6.0, 0.0), where(eq(hi, g), (b - r) / d + 2.0, (r - g) / d + 4.0)) / 6.0
    return where(eq(d, 0.0), vec(0.0, 0.0, m), vec(h, s, m))


def hsl_to_rgb(c) -> Value:
    h, s, m = to(c, 3)
    rgb = vec(clamp(f("abs", h * 6.0 - 3.0) - 1.0), clamp(2.0 - f("abs", h * 6.0 - 2.0)), clamp(2.0 - f("abs", h * 6.0 - 4.0)))
    return ((rgb - 0.5) * ((1.0 - f("abs", 2.0 * m - 1.0)) * s) + m).as_("colour")


COLOUR_MODES = {"rgb": (lambda c: c, lambda c: c), "hsv": (hsv_to_rgb, rgb_to_hsv), "hsl": (hsl_to_rgb, rgb_to_hsl)}


def _each(fn, a, b) -> Value:
    return vec(*(fn(a[k], b[k]) for k in range(3)))


def _overlay(a, b, t) -> Value:
    m = 1.0 - t
    return _each(lambda x, y: where(x < 0.5, x * (m + 2.0 * t * y), 1.0 - (m + 2.0 * t * (1.0 - y)) * (1.0 - x)), a, b)


def _dodge(a, b, t) -> Value:
    def one(x, y):
        d = 1.0 - t * y
        return where(eq(x, 0.0), x, where(d <= 0.0, 1.0, f("min", x / d, 1.0)))
    return _each(one, a, b)


def _burn(a, b, t) -> Value:
    def one(x, y):
        d = 1.0 - t + t * y
        return where(d <= 0.0, 0.0, clamp(1.0 - (1.0 - x) / d))
    return _each(one, a, b)


def _hue(a, b, t) -> Value:
    h, k = rgb_to_hsv(b), rgb_to_hsv(a)
    return where(ne(h.y, 0.0), V.mix(a, hsv_to_rgb(vec(h.x, k.y, k.z)), t), a)


def _saturation(a, b, t) -> Value:
    k = rgb_to_hsv(a)
    return where(ne(k.y, 0.0), hsv_to_rgb(vec(k.x, V.mix(k.y, rgb_to_hsv(b).y, t), k.z)), a)


def _value(a, b, t) -> Value:
    k = rgb_to_hsv(a)
    return hsv_to_rgb(vec(k.x, k.y, V.mix(k.z, rgb_to_hsv(b).z, t)))


def _colour(a, b, t) -> Value:
    h = rgb_to_hsv(b)
    return where(ne(h.y, 0.0), V.mix(a, hsv_to_rgb(vec(h.x, h.y, rgb_to_hsv(a).z)), t), a)


def _soft(a, b, t) -> Value:
    return (1.0 - t) * a + t * ((1.0 - a) * b * a + a * (1.0 - (1.0 - b) * (1.0 - a)))


BLENDS = {
    "mix": V.mix, "darken": lambda a, b, t: V.mix(a, f("min", a, b), t), "multiply": lambda a, b, t: a * (1.0 - t + t * b),
    "burn": _burn, "lighten": lambda a, b, t: V.mix(a, f("max", a, b), t),
    "screen": lambda a, b, t: 1.0 - (1.0 - t + t * (1.0 - b)) * (1.0 - a), "dodge": _dodge, "add": lambda a, b, t: a + t * b,
    "overlay": _overlay, "soft_light": _soft, "linear_light": lambda a, b, t: a + t * (2.0 * b - 1.0),
    "difference": lambda a, b, t: V.mix(a, f("abs", a - b), t),
    "exclusion": lambda a, b, t: f("max", V.mix(a, a + b - 2.0 * a * b, t), 0.0), "subtract": lambda a, b, t: a - t * b,
    "divide": lambda a, b, t: _each(lambda x, y: where(ne(y, 0.0), (1.0 - t) * x + t * x / y, x), a, b),
    "hue": _hue, "saturation": _saturation, "colour": _colour, "value": _value,
}  # fmt: skip


def blend(mode: str, a, b, t, clamp_result: bool = False) -> Value:
    out = BLENDS[mode](to(a, 3), to(b, 3), clamp(_n(t))).as_("colour")
    return clamp(out).as_("colour") if clamp_result else out


def gamma(c, g) -> Value:
    c, g = to(c, 3), _n(g)
    return where(eq(g, 0.0), vec(1.0, 1.0, 1.0), vec(*(where(x > 0.0, f("pow", x, g), x) for x in c))).as_("colour")


def brightness_contrast(c, bright, contrast) -> Value:
    return f("max", to(c, 3) * (1.0 + _n(contrast)) + (_n(bright) - _n(contrast) * 0.5), 0.0).as_("colour")


def hue_saturation(c, hue, saturation, value, factor) -> Value:
    c = to(c, 3)
    k = rgb_to_hsv(c)
    new = hsv_to_rgb(vec(f("fract", k.x + _n(hue) + 0.5), clamp(k.y * _n(saturation)), k.z * _n(value)))
    return f("max", V.mix(c, new, factor), 0.0).as_("colour")


def invert(c, t) -> Value:
    c, t = to(c, 3), _n(t)
    return (t * (1.0 - c) + (1.0 - t) * c).as_("colour")


_BB = ((800.0, (1.61919106e3, -2.05010916e-3, 5.02995757), (-4.88999748e2, 6.04330754e-4, -7.55807526e-2),
        (5.96945309e-11, -4.85742887e-8, -9.70622247e-5, -4.07936148e-3)),
       (965.0, (2.48845471e3, -1.11330907e-3, 3.22621544), (-7.55994277e2, 3.16730098e-4, 4.78306139e-1),
        (2.40430366e-11, 5.55021075e-8, -1.98503712e-4, 2.89312858e-2)),
       (1167.0, (3.34143193e3, -4.86551192e-4, 1.76486769), (-1.02363977e3, 1.20223470e-4, 9.36662319e-1),
        (-1.40949732e-11, 1.89878968e-7, -3.56632824e-4, 9.10767778e-2)),
       (1449.0, (4.09461742e3, -1.27446582e-4, 7.25731635e-1), (-1.26571316e3, 4.87340896e-6, 1.27054498),
        (-3.61460868e-11, 2.84822009e-7, -4.93211319e-4, 1.56723440e-1)),
       (1902.0, (4.67028036e3, 2.91258199e-5, 1.26703442e-1), (-1.42529332e3, -4.01150431e-5, 1.43972784),
        (-1.97075738e-11, 1.75359352e-7, -2.50542825e-4, -2.22783266e-2)),
       (3315.0, (4.59509185e3, 2.87495649e-5, 1.50345020e-1), (-1.17554822e3, -2.16378048e-5, 1.30408023),
        (-1.61997957e-13, -1.64216008e-8, 3.86216271e-4, -7.38077418e-1)),
       (6365.0, (3.78717450e3, 9.35907826e-6, 3.99075871e-1), (-5.00799571e2, -4.59832026e-6, 1.09098763),
        (6.72650283e-13, -2.73078809e-8, 4.24098264e-4, -7.52335691e-1)))  # fmt: skip


def blackbody(kelvin) -> Value:
    """The colour of something hot, about as bright at every temperature (not the light it gives)."""
    t = _n(kelvin)
    out = vec(5.413294490189271, -0.20319390035873933, -0.0822535242887164)
    for low, r, g, b in _BB:
        c = vec(r[0] / t + r[1] * t + r[2], g[0] / t + g[1] * t + g[2], ((b[0] * t + b[1]) * t + b[2]) * t + b[3])
        out = where(t >= low, c, out)
    return f("max", where(t >= 12000.0, vec(0.8262954810464208, 0.9945080501520986, 1.566307710274283), out), 0.0).as_("colour")


_CIE = """\
14,0,65 22,1,105 42,1,201 76,2,362 143,4,679 232,6,1102 435,12,2074 776,22,3713 1344,40,6456 2148,73,10391 2839,116,13856
3285,168,16230 3483,230,17471 3481,298,17826 3362,380,17721 3187,480,17441 2908,600,16692 2511,739,15281 1954,910,12876
1421,1126,10419 956,1390,8130 580,1693,6162 320,2080,4652 147,2586,3533 49,3230,2720 24,4073,2123 93,5030,1582 291,6082,1117
633,7100,782 1096,7932,573 1655,8620,422 2257,9149,298 2904,9540,203 3597,9803,134 4334,9950,87 5121,10000,57 5945,9950,39
6784,9786,27 7621,9520,21 8425,9154,18 9163,8700,17 9786,8163,14 10263,7570,11 10567,6949,10 10622,6310,8 10456,5668,6
10026,5030,3 9384,4412,2 8544,3810,2 7514,3210,1 6424,2650,0 5419,2170,0 4479,1750,0 3608,1382,0 2835,1070,0 2187,816,0
1649,610,0 1212,446,0 874,320,0 636,232,0 468,170,0 329,119,0 227,82,0 158,57,0 114,41,0 81,29,0 58,21,0 41,15,0 29,10,0
20,7,0 14,5,0 10,4,0 7,2,0 5,2,0 3,1,0 2,1,0 2,1,0 1,0,0 1,0,0 1,0,0 0,0,0
"""
_CIE_ROWS = np.array([[float(x) for x in r.split(",")] for r in _CIE.split()]) * 1e-4
_XYZ_RGB = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]])


def wavelength(nm) -> Value:
    """The colour of light of one wavelength, in nanometres (380 to 780)."""
    t = (_n(nm) - 380.0) / 400.0
    rgb = _CIE_ROWS @ _XYZ_RGB.T / 2.52
    on = both(t >= 0.0, t < 1.0)
    return where(on, f("max", vec(*(table(rgb[:, k], t) for k in range(3))), 0.0), vec(0.0, 0.0, 0.0)).as_("colour")


# -- curves and ramps ------------------------------------------------------------------------------------------------------
def table(numbers, t) -> Value:
    """Straight lines between evenly spaced ``numbers``, for ``t`` 0..1. The numbers are a setting."""
    a = tuple(float(x) for x in numbers)
    return Value("table", 1, (a, _n(t)))


RAMPS = ("linear", "ease", "constant", "spline", "cardinal")


def _ramp_weights(u: Value, how: str) -> tuple[Value, ...]:
    """How much of four stops in a row a place ``u`` between the middle two takes."""
    v = 1.0 - u
    if how == "spline":  # a B-spline: soft, near the stops and not through them
        side = lambda x: x * x * x * (1.0 / 6.0)  # noqa: E731
        mid = lambda x: 0.5 * x * x * x - x * x + 2.0 / 3.0  # noqa: E731
        return side(v), mid(u), mid(v), side(u)
    c = 0.71  # Blender's cardinal curve: through the stops
    side = lambda x: c * x * x * (x - 1.0)  # noqa: E731
    mid = lambda x: (2.0 - c) * x * x * x + (c - 3.0) * x * x + 1.0  # noqa: E731
    return side(v), mid(u), mid(v), side(u)


def ramp(stops, t, how: str = "linear") -> Value:
    """A colour ramp: ``stops`` are (place, colour) in order; colours may have 1, 3 or 4 numbers."""
    t = _n(t)
    pos = [p for p, _c in stops]
    col = [V.const(c, "colour" if len(np.atleast_1d(c)) == 3 else "") for _p, c in stops]
    curved = how in ("spline", "cardinal") and len(stops) > 1
    if curved:  # the curve goes on to both ends
        pos, col = [min(0.0, pos[0]), *pos, max(1.0, pos[-1])], [col[0], *col, col[-1]]
    out = col[0]
    for k in range(1, len(col)):
        if how == "constant":
            out = where(t >= V.const(pos[k]), col[k], out)
            continue
        u = clamp((t - V.const(pos[k - 1])) / V.const(max(pos[k] - pos[k - 1], 1e-9)))
        if how == "ease":
            u = u * u * (3.0 - 2.0 * u)
        if curved:
            four = [col[min(max(j, 0), len(col) - 1)] for j in (k - 2, k - 1, k, k + 1)]
            w = _ramp_weights(u, how)
            seg = clamp(w[0] * four[0] + w[1] * four[1] + w[2] * four[2] + w[3] * four[3])
        else:
            seg = V.mix(col[k - 1], col[k], u)
        out = seg if curved and k == 1 else where(t >= V.const(pos[k - 1]), seg, out)
    return out


def curve_points(text: str) -> list[tuple[float, float]]:
    """"0,0  0.5,0.8  1,1" as points from left to right."""
    out = []
    for part in text.replace(";", " ").split():
        x, _, y = part.partition(",")
        try:
            out.append((float(x), float(y)))
        except ValueError:
            raise V.ValueError_(f"a curve is points like 0,0 0.5,0.8 1,1; can't read {part!r}") from None
    if len(out) < 2 or len(out) > 64 or not all(math.isfinite(v) for p in out for v in p):
        raise V.ValueError_("a curve has 2 to 64 points, like 0,0 0.5,0.8 1,1")
    return sorted(out)


def curve_table(points, lo: float = 0.0, hi: float = 1.0, n: int = 257) -> np.ndarray:
    """The curve through ``points`` at ``n`` even places: Bezier pieces with automatic handles, flat past the ends."""
    p = np.asarray(points, float)
    n_p = len(p)
    h1, h2 = p.copy(), p.copy()
    for k in range(n_p):
        a = p[k] - (p[k - 1] if k else 2 * p[0] - p[1])
        b = (p[k + 1] if k + 1 < n_p else 2 * p[-1] - p[-2]) - p[k]
        la, lb = float(np.hypot(*a)) or 1.0, float(np.hypot(*b)) or 1.0
        t = a / la + b / lb
        ln = float(np.hypot(*t)) * 2.5614
        if ln:
            h1[k], h2[k] = p[k] - t * (la / ln), p[k] + t * (lb / ln)
    if n_p > 2:  # the ends point at their neighbour's handle
        for end, near, sign in ((0, h1[1], 1.0), (-1, h2[-2], -1.0)):
            h = h2 if end == 0 else h1
            v = near - p[end]
            v[0] = max(v[0] * sign, 0.0) * sign
            ln = float(np.hypot(*v))
            if ln > 1e-5:
                h[end] = p[end] + v * (float(np.hypot(*(h[end] - p[end]))) / ln)
    xs, ys = [], []
    s = np.linspace(0, 1, 32)
    for k in range(len(p) - 1):
        u, v, room = h2[k] - p[k], h1[k + 1] - p[k + 1], p[k + 1][0] - p[k][0]
        if abs(u[0]) + abs(v[0]) > room:  # handles that would make it run backwards
            u, v = (x * room / (abs(u[0]) + abs(v[0])) for x in (u, v))
        q = [p[k], p[k] + u, p[k + 1] + v, p[k + 1]]
        c = sum(np.outer(w, v) for w, v in zip(((1 - s) ** 3, 3 * s * (1 - s) ** 2, 3 * s * s * (1 - s), s**3), q, strict=True))
        xs.append(c[:, 0]), ys.append(c[:, 1])
    x, y = np.concatenate(xs), np.concatenate(ys)
    return np.interp(np.linspace(lo, hi, n), np.maximum.accumulate(x), y)


def curve(points, x) -> Value:
    """The curve at ``x``; past its first and last point it stays level."""
    lo, hi = points[0][0], points[-1][0]
    hi = hi if hi > lo else lo + 1.0
    return table(curve_table(points, lo, hi), clamp((_n(x) - V.const(lo)) / (V.const(hi) - V.const(lo))))


# -- ranges ----------------------------------------------------------------------------------------------------------------
RANGES = ("linear", "stepped", "smooth", "smoother")


def map_range(x, a, b, c, d, how: str = "linear", steps=4.0, clamp_result: bool = True) -> Value:
    k = max(v.size if isinstance(v, Value) else 1 for v in (x, a, b, c, d))
    x, a, b, c, d = (to(v, k) for v in (x, a, b, c, d))
    t = (x - a) / (b - a)
    if how == "stepped":
        s = to(steps, k)
        t = vec(*(where(s[i] > 0.0, f("floor", t[i] * (s[i] + 1.0)) / s[i], 0.0) for i in range(k))) if k > 1 else \
            where(s > 0.0, f("floor", t * (s + 1.0)) / s, 0.0)
    elif how != "linear":
        t = clamp(t)
        t = t * t * (3.0 - 2.0 * t) if how == "smooth" else t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    r = c + t * (d - c)
    if clamp_result and how in ("linear", "stepped"):
        r = f("min", f("max", r, f("min", c, d)), f("max", c, d))
    if k == 1:
        r = where(eq(a, b), 0.0, r)
    return r


# -- rotating vectors --------------------------------------------------------------------------------------------------------
def vector_rotate(v, centre, axis=None, angle=0.0, euler=None, invert_: bool = False) -> Value:
    q = V.from_euler(euler) if euler is not None else V.axis_angle(axis, angle)
    c = to(centre, 3)
    return V.rotate(V.qinv(q) if invert_ else q, to(v, 3) - c) + c


def mapping(kind: str, v, move, turn, scale) -> Value:
    v, move, scale, q = to(v, 3), to(move, 3), to(scale, 3), V.from_euler(turn)
    if kind == "point":
        return V.rotate(q, v * scale) + move
    if kind == "texture":
        return V.rotate(V.qinv(q), v - move) / scale
    out = V.rotate(q, v * scale if kind == "vector" else v / scale)
    return f("normalize", out) if kind == "normal" else out


# -- textures --------------------------------------------------------------------------------------------------------------------
def checker(p, scale) -> Value:
    """1 in one half of the cubes, 0 in the other."""
    p = f("abs", f("floor", (to(p, 3) * _n(scale) + 0.000001) * 0.999999))
    x, y, z = (fmod(c, 2.0) for c in p)
    return eq(eq(x, y), z)


GRADIENTS = ("linear", "quadratic", "easing", "diagonal", "spherical", "quadratic_sphere", "radial")


def gradient(p, how: str) -> Value:
    p = to(p, 3)
    x = p.x
    if how == "quadratic":
        x = f("max", x, 0.0) * f("max", x, 0.0)
    elif how == "easing":
        r = clamp(x)
        x = r * r * (3.0 - 2.0 * r)
    elif how == "diagonal":
        x = (p.x + p.y) * 0.5
    elif how == "radial":
        x = f("atan2", p.y, p.x) / V.TAU + 0.5
    elif how != "linear":
        x = f("max", 0.999999 - f("length", p), 0.0)
        x = x * x if how == "quadratic_sphere" else x
    return clamp(x)


def magic(p, scale, depth: int, distortion) -> Value:
    p, d = fmod(to(p, 3) * _n(scale), V.TAU), _n(distortion)
    px, py, pz = p
    x, y, z = f("sin", (px + py + pz) * 5.0), f("cos", (py - px - pz) * 5.0), -f("cos", (pz - px - py) * 5.0)
    if depth > 0:
        x, y, z = x * d, y * d, z * d
        y = -f("cos", x - y + z) * d
    steps = (lambda x, y, z: (f("cos", x - y - z) * d, y, z), lambda x, y, z: (x, y, f("sin", -x - y - z) * d),
             lambda x, y, z: (-f("cos", y - x - z) * d, y, z), lambda x, y, z: (x, -f("sin", y - x + z) * d, z),
             lambda x, y, z: (x, -f("cos", y - x + z) * d, z), lambda x, y, z: (f("cos", x + y + z) * d, y, z),
             lambda x, y, z: (x, y, f("sin", x + y - z) * d), lambda x, y, z: (-f("cos", z - x - y) * d, y, z),
             lambda x, y, z: (x, -f("sin", x - y + z) * d, z))  # fmt: skip
    for k in range(min(max(depth - 1, 0), 9)):
        x, y, z = steps[k](x, y, z)
    q = where(ne(d, 0.0), 1.0 / (2.0 * d), 1.0)
    return (0.5 - vec(x, y, z) * q).as_("colour")


WAVES = ("bands", "rings")
WAVE_WAYS = ("x", "y", "z", "diagonal", "spherical")
PROFILES = ("sine", "saw", "triangle")


def wave(p, kind: str, way: str, profile: str, scale, distortion, detail, detail_scale, rough, phase) -> Value:
    p = (to(p, 3) * _n(scale) + 0.000001) * 0.999999
    if kind == "bands":
        n = {"x": p.x * 20.0, "y": p.y * 20.0, "z": p.z * 20.0}.get(way, (p.x + p.y + p.z) * 10.0)
    else:
        n = f("length", vec(*(lit(0.0) if way == a else c for a, c in zip("xyz", p, strict=True)))) * 20.0
    d = _n(distortion)
    n = n + _n(phase) + d * (V.noise(V.coords(p * _n(detail_scale), 0.0, 3), 3, "fbm", True, False, detail, rough, 2.0) * 2.0 - 1.0)
    if profile == "sine":
        return 0.5 + 0.5 * f("sin", n - PI / 2)
    n = n / V.TAU
    return f("fract", n) if profile == "saw" else f("abs", n - f("floor", n + 0.5)) * 2.0


def voronoi(p, w, dim: int, feature: str, metric: str, normalize: bool, part: str, scale, detail, rough, lac, smooth, exponent, random) -> Value:
    """``part``: distance, colour, position (a vector), w, or radius."""
    at = V.coords(to(p, 3) * _n(scale), _n(w) * _n(scale), dim)
    if feature == "n_sphere_radius":
        return V.native("voradius", 1, (dim,), at, _n(random)) if part == "radius" else to(lit(0.0), 3 if part in ("colour", "position") else 1)
    if feature == "distance_to_edge":
        got = V.native("voedge", 1, (dim, int(normalize)), at, *(_n(x) for x in (detail, rough, lac, random)))
        return got if part == "distance" else to(lit(0.0), 3 if part in ("colour", "position") else 1)
    if part == "radius":
        return lit(0.0)
    which = {"distance": 0, "colour": 1, "position": 2, "w": 2}[part]
    got = V.native("voronoi", 4, (dim, TM.FEATURES.index(feature), TM.METRICS.index(metric), int(normalize), which), at,
                   *(_n(x) for x in (scale, detail, rough, lac, smooth, exponent, random)))
    return got[0] if part == "distance" else got[3] if part == "w" else to(got, 3).as_("colour" if part == "colour" else "vector")


def white_noise(p, w, dim: int, colour: bool = False) -> Value:
    at = V.coords(p, w, dim)
    return V.native("white3", 3, (dim,), at, kind="colour") if colour else V.native("white", 1, (dim,), at)


def gabor(p, dim: int, scale, frequency, anisotropy, turn, axis) -> Value:
    """Value, phase and intensity in one vector."""
    return V.native("gabor", 3, (dim,), V.coords(to(p, 3) * _n(scale), 0.0, 3), _n(frequency), _n(anisotropy), _n(turn), to(axis, 3))


def brick(p, scale, c1, c2, mortar_colour, mortar, smooth, bias, width, height, offset, offset_every: int, squash, squash_every: int):
    """The colour, and how much is mortar."""
    got = V.native("brick", 2, (offset_every, squash_every), V.coords(to(p, 3) * _n(scale), 0.0, 3),
                   *(_n(x) for x in (mortar, smooth, bias, width, height, offset, squash)))
    tint, m = got[0], got[1]
    return V.mix(V.mix(to(c1, 3), to(c2, 3), tint), to(mortar_colour, 3), m).as_("colour"), m


def radial_tiling(p, sides, roundness, normalize: bool):
    """(where in the slice, which slice, how wide it is, which way it points)."""
    p, sides = to(p, 3), f("max", _n(sides), 2.0)
    got = V.call("radial", vec(p.x, p.y), sides, clamp(_n(roundness)), lit(float(normalize)))
    turn = f("atan2", p.y, p.x) / V.TAU + (p.y < 0.0)
    return vec(got[1], got[0], 0.0), f("floor", sides * turn), got[2], got[3]


# -- looking along a surface ------------------------------------------------------------------------------------------------------
def fresnel_dielectric(cos, eta) -> Value:
    c = f("abs", cos)
    g = eta * eta - 1.0 + c * c
    k = f("sqrt", g)
    a, b = (k - c) / (k + c), (c * (k + c) - 1.0) / (c * (k - c) + 1.0)
    return where(g > 0.0, 0.5 * a * a * (1.0 + b * b), 1.0)


def fresnel(cos, ior, back) -> Value:
    n = f("max", _n(ior), 1e-5)
    return fresnel_dielectric(cos, where(back, 1.0 / n, n))


def layer_weight(cos, blend_, back) -> tuple[Value, Value]:
    """Fresnel and facing."""
    b = _n(blend_)
    n = f("max", 1.0 - b, 1e-5)
    k = clamp(b, 0.0, 1.0 - 1e-5)
    k = where(k < 0.5, 2.0 * k, 0.5 / (1.0 - k))
    return fresnel_dielectric(cos, where(back, n, 1.0 / n)), 1.0 - f("pow", f("abs", cos), k)


# -- pointing rotations ----------------------------------------------------------------------------------------------------------
_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def _zero(v) -> Value:
    return f("dot", v, v) < 1e-12


def align(turn, vector, factor, axis: str, pivot: str) -> Value:
    """``turn``, turned so that its ``axis`` points along ``vector``, about any direction ("auto") or one of its own axes."""
    q, v, t = to(turn, 4), to(vector, 3), _n(factor)
    if axis == pivot:
        return q.as_("rotation")
    old = V.rotate(q, vec(*_AXES[axis]))
    if pivot == "auto":
        new = f("normalize", v)
        about = f("cross", old, new)
        spare = f("cross", old, vec(1.0, 0.0, 0.0))
        about = where(_zero(about), where(_zero(spare), f("cross", old, vec(0.0, 1.0, 0.0)), spare), about)
        angle = f("atan2", f("length", f("cross", old, new)), f("dot", old, new))
    else:
        about = V.rotate(q, vec(*_AXES[pivot]))
        a, b = v - about * f("dot", v, about), old
        angle = f("atan2", f("dot", f("cross", b, a), about), f("dot", a, b))
    return where(_zero(v), q, V.qmul(V.axis_angle(about, angle * t), q)).as_("rotation")


def axes_to_rotation(first, second, a: str, b: str) -> Value:
    """The rotation whose axis ``a`` points along ``first`` and whose axis ``b`` as near to ``second`` as it can."""
    if a == b:
        raise V.ValueError_("choose two different axes")
    p, s = f("normalize", to(first, 3)), to(second, 3)
    i, j = "xyz".index(a), "xyz".index(b)
    k = 3 - i - j
    side = f("cross", p, f("normalize", s))
    any_ = where(f("abs", p.x + p.y) > 1e-6, vec(-p.y, p.x, 0.0),  # what stands across it where they are parallel
                 where(f("abs", p.x + p.z) > 1e-6, vec(-p.z, 0.0, p.x), vec(0.0, -p.z, p.y)))
    side = f("normalize", where(_zero(side), any_, side))
    col: list = [None] * 3
    col[i], col[j], col[k] = p, f("cross", side, p), side if (j - i) % 3 == 1 else -side
    return where(_zero(p), vec(1.0, 0.0, 0.0, 0.0), V.q_of([[col[c][r] for c in range(3)] for r in range(3)])).as_("rotation")
