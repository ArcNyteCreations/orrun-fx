# SPDX-License-Identifier: GPL-3.0-or-later
"""Value nodes (docs/VALUES.md): numbers, vectors, colours, rotations and matrices as formulas on a ``value`` wire.

A wire carries a formula (:mod:`orrunfx.core.values`), not numbers: the same wire can set an attribute, move points, fill a
field or drive a material. What a node leaves unwired comes from its own setting of the same name. Angles are degrees in
settings and radians on wires, as in Blender."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from . import texture_math as TM
from . import value_ops as O
from . import values as V
from .nodegraph import GraphError, Socket, node
from .params import LinesSpec, ParamSpec
from .pictures import IES_SIZE, WRAPS, source
from .values import Matrix, Value, f, to, vec

BIG = 1e9


@dataclass(frozen=True)
class In:
    """A value input: the setting that stands in for it, or what it reads when nothing is wired in."""

    kind: str  # number, vector, colour, rotation, integer, yes/no, matrix, any
    spec: ParamSpec | None = None
    default: object = None
    free: Callable | None = None  # () -> Value for an input with no setting
    degrees: bool = False


def num(label, d=0.0, lo=-BIG, hi=BIG, soft=(0.0, 1.0), step=0.01, dec=3, unit="", help="") -> In:
    return In("number", ParamSpec(label, unit, lo, hi, soft[0], soft[1], step, dec, help=help), float(d))


def whole(label, d=0, lo=-1_000_000_000, hi=1_000_000_000, soft=(0, 20), help="") -> In:
    return In("integer", ParamSpec(label, "", lo, hi, soft[0], soft[1], 1, 0, integer=True, help=help), int(d))


def yes(label, d=True, help="") -> In:
    return In("yes/no", ParamSpec(label, toggle=True, help=help), d)


def vec3(label, d=(0.0, 0.0, 0.0), soft=(-2.0, 2.0), unit="", help="") -> In:
    return In("vector", ParamSpec(label, unit, -BIG, BIG, soft[0], soft[1], 0.01, 3, vector=True, help=help), tuple(map(float, d)))


def colour(label, d=(0.8, 0.8, 0.8), help="") -> In:
    return In("colour", ParamSpec(label, "", -BIG, BIG, 0.0, 1.0, 0.01, 3, vector=True, help=help or "Red, green, blue"), tuple(map(float, d)))


def angle(label, d=0.0, help="") -> In:
    return In("number", ParamSpec(label, "°", -1e6, 1e6, -180.0, 180.0, 1.0, 2, help=help), float(d), degrees=True)


def turn(label, d=(0.0, 0.0, 0.0), help="") -> In:
    return In("rotation", ParamSpec(label, "°", -1e6, 1e6, -180.0, 180.0, 1.0, 2, vector=True, help=help or "Turn about x, then y, then z"),
              tuple(map(float, d)), degrees=True)


def place() -> In:
    """Where a texture is read: the position when nothing is wired in."""
    return In("vector", free=lambda: V.attr("P", 3, "vector"))


def matrix() -> In:
    return In("matrix", free=V.identity)


def free(kind: str, make: Callable | None = None) -> In:
    return In(kind, free=make)


def words(label, d="", help="", most=4096) -> In:
    """A text: typed into the setting, or from a text wire."""
    return In("text", (LinesSpec if most >= 20_000 else ParamSpec)(label, text=True, max_len=most, help=help), d)


def wire(name: str, s: In) -> Socket:
    return Socket(name, "text" if s.kind == "text" else "value")


def choice(label, options, help="") -> ParamSpec:
    return ParamSpec(label, choices=tuple(options), help=help)


SIZE = {"number": 1, "integer": 1, "yes/no": 1, "vector": 3, "colour": 3, "rotation": 4}


def as_kind(v, kind: str):
    """A wire's value as an input of ``kind`` takes it."""
    if kind in ("any", "text"):
        return v
    if kind == "matrix":
        if not isinstance(v, Matrix):
            raise V.ValueError_("this input takes a matrix")
        return v
    if isinstance(v, Matrix):
        if kind != "rotation":
            raise V.ValueError_("a matrix can't be used as a number or vector; take it apart first")
        return V.separate_transform(v)[1]
    if kind == "rotation":
        return v if v.kind == "rotation" and v.size == 4 else V.from_euler(to(v, 3))
    if v.kind == "rotation" and v.size == 4 and kind != "any":
        v = V.euler_of(V.q3x3(v))
    if kind == "integer" and v.kind not in ("integer", "yes/no"):
        return O.whole(to(v, 1), "truncate").as_("integer")
    if kind == "yes/no":
        return v if v.kind == "yes/no" else to(v, 1) > 0.0
    return to(v, SIZE[kind]).as_(kind)


def setting(spec: In, v):
    """A setting as a value: changing it compiles nothing. A text stays a text."""
    if spec.kind == "text":
        return v
    if spec.kind == "yes/no":
        return V.const(1.0 if v else 0.0, "yes/no")
    if spec.degrees:
        v = np.radians(np.asarray(v, float))
    if spec.kind == "rotation":
        x, y, z = (0.5 * float(a) for a in v)
        cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
        return V.const((cx * cy * cz + sx * sy * sz, sx * cy * cz - cx * sy * sz, cx * sy * cz + sx * cy * sz, cx * cy * sz - sx * sy * cz), "rotation")
    return V.const(v, "" if spec.kind == "any" else spec.kind)


def read_inputs(ctx, sockets: dict[str, In], inputs: dict, p: dict) -> dict:
    out = {}
    for name, s in sockets.items():
        v = inputs.get(name)
        if v is not None:
            out[name] = as_kind(v, s.kind)
        elif s.spec is not None:
            out[name] = setting(s, p[name])
        else:
            out[name] = s.free() if s.free else None
    return out


def by_wire(p: dict, inputs: dict, texts) -> dict:
    """The settings, with those in ``texts`` that a wire gives."""
    got = {k: inputs[k] for k in texts if inputs.get(k) is not None}
    return {**p, **got} if got else p


def value_node(name: str, label: str, sockets: dict[str, In] | None = None, options: dict | None = None, outs=("value",), category="value",
               summary="", texts=(), **kw):
    """Register a node whose function is ``fn(S, p, ctx)``: ``S`` its inputs as values, ``p`` its settings. It gives one value, or
    one for each of ``outs`` (names, or sockets of another type). ``texts``: settings that a text wire can give too."""
    sockets, options = sockets or {}, options or {}
    params = {k: s for k, (s, _d) in options.items()} | {k: s.spec for k, s in sockets.items() if s.spec is not None}
    defaults = {k: d for k, (_s, d) in options.items()} | {k: s.default for k, s in sockets.items() if s.spec is not None}

    def register(fn):
        def cook(ctx, inputs, p):
            p = by_wire(p, inputs, texts)
            try:
                got = fn(read_inputs(ctx, sockets, inputs, p), p, ctx)
            except V.ValueError_ as e:
                raise GraphError(f"node {ctx.node_id!r}: {e}") from None
            got = got if isinstance(got, tuple) else (got,)
            return {getattr(k, "name", k): V.lit(v) if isinstance(v, (int, float)) else v for k, v in zip(outs, got, strict=True)}

        cook.__doc__ = fn.__doc__
        node(name, label, category, "attribute", inputs=[*(wire(k, s) for k, s in sockets.items()), *(Socket(k, "text") for k in texts)],
             outputs=[Socket(k, "value") if isinstance(k, str) else k for k in outs],
             params=params, defaults=defaults, summary=summary, **kw)(cook)
        _NAMES.append(name)
        return fn

    return register


_NAMES: list[str] = []


# -- where values come from ----------------------------------------------------------------------------------------------
@value_node("value_number", "Value", options={"number": (ParamSpec("Value", "", -1e12, 1e12, -10.0, 10.0, 0.01, 4), 1.0)}, summary="{number}")
def _number(S, p, ctx):
    """One number for as many inputs as you like. Key it to change them all over time."""
    return V.const(p["number"], "number")


@value_node("value_vector", "Vector", options={"vector": (vec3("Vector").spec, (0.0, 0.0, 0.0))}, summary="{vector}")
def _vector(S, p, ctx):
    """Three numbers: a direction, a place or a size."""
    return V.const(p["vector"], "vector")


@value_node("value_colour", "Color", options={"colour": (colour("Color").spec, (0.8, 0.8, 0.8))}, summary="{colour}")
def _colour(S, p, ctx):
    """A colour, as red, green and blue."""
    return V.const(p["colour"], "colour")


@value_node("value_position", "Position", outs=("position", "normal", "index", "random"), summary="Where it is, which way it faces")
def _position(S, p, ctx):
    """Where each point, face or place on a surface is, which way it faces, its number, and a random number of its own."""
    i = V.attr("index", 1, "integer", V.glob("index"))
    return (V.attr("P", 3, "vector"), V.attr("N", 3, "vector", (0.0, 0.0, 1.0)), i,
            V.attr("random", 1, "number", O.white_noise(vec(0.0, 0.0, 0.0), V.attr("id", 1, "integer", i), 1)))  # fmt: skip


@value_node("value_attribute", "Attribute", options={
    "name": (ParamSpec("Name", text=True, max_len=64, help="An attribute of the points or faces: Cd, uv, pscale, age, v, or your own"), "Cd"),
    "missing": (vec3("Default Value", help="Used where the geometry has no such attribute").spec, (0.0, 0.0, 0.0))},
            outs=("colour", "vector", "number", "alpha"), texts=("name",), summary="Reads {name}")  # fmt: skip
def _attribute(S, p, ctx):
    """Reads an attribute of the geometry it is used on: a colour, a direction, a number."""
    n = p["name"].strip().removeprefix("@")
    if not n.isidentifier():
        raise V.ValueError_(f"an attribute's name is like Cd or pscale; got {p['name']!r}")
    d = V.const(p["missing"])
    four = V.attr(n, 4, "", vec(d, 1.0))
    v = V.attr(n, 3, "vector", d)
    return v.as_("colour"), v, V.attr(n, 1, "number", d.x), four[3]


@value_node("value_time", "Time", outs=("seconds", "frame"), summary="The time", time_dependent=True)
def _time(S, p, ctx):
    """The time of the frame, in seconds and in frames."""
    return V.const(ctx.time, "number"), V.const(ctx.frame, "number")


# -- maths --------------------------------------------------------------------------------------------------------------------------
_A = lambda d=0.0: num("A", d, soft=(-10.0, 10.0))  # noqa: E731


@value_node("value_math", "Math", {"a": _A(0.5), "b": num("B", 0.5, soft=(-10.0, 10.0)), "c": num("C", 0.5, soft=(-10.0, 10.0))},
            {"operation": (choice("Operation", O.MATH), "add"), "clamp": (ParamSpec("Clamp", toggle=True), False)},
            summary="{operation}")  # fmt: skip
def _math(S, p, ctx):
    """One sum on numbers: add, power, sine, wrap, smooth minimum and more. C is used by the ones with three numbers."""
    v = O.maths(p["operation"], S["a"], S["b"], S["c"])
    return O.clamp(v) if p["clamp"] else v


@value_node("value_vector_math", "Vector Math",
            {"a": vec3("A"), "b": vec3("B"), "c": vec3("C"), "scale": num("Scale", 1.0, soft=(-10.0, 10.0), help="For scale and refract")},
            {"operation": (choice("Operation", O.VECTOR_MATH), "add")}, summary="{operation}")  # fmt: skip
def _vector_math(S, p, ctx):
    """One sum on vectors: add, cross, reflect, length, normalize and more."""
    return O.vector_math(p["operation"], S["a"], S["b"], S["c"], S["scale"])


@value_node("value_integer_math", "Integer Math",
            {"a": vec3("A", soft=(-20.0, 20.0)), "b": vec3("B", soft=(-20.0, 20.0)), "c": vec3("C", soft=(-20.0, 20.0))},
            {"operation": (choice("Operation", O.INTEGER_MATH), "add"),
             "parts": (choice("Data Type", ("number", "vector"), help="One whole number, or three at once"), "number")},
            summary="{operation}, whole numbers")  # fmt: skip
def _integer_math(S, p, ctx):
    """Sums on whole numbers, and on their bits: divide without a rest, common divisor, and, or, shift."""
    n = 1 if p["parts"] == "number" else 3
    a, b, c = (S[k] if n == 3 else S[k][0] if S[k].op == "const" else to(S[k], 1) for k in "abc")
    out = [O.integer_math(p["operation"], a[k], b[k], c[k]) for k in range(n)]
    return out[0] if n == 1 else vec(*out).as_("vector")


@value_node("value_round", "Float to Integer", {"value": num("Value", soft=(-10.0, 10.0))},
            {"how": (choice("Rounding Mode", ("round", "floor", "ceil", "truncate")), "round")}, summary="{how}")  # fmt: skip
def _round(S, p, ctx):
    """A whole number from any number."""
    return O.whole(S["value"], p["how"])


@value_node("value_boolean", "Boolean Math", {"a": yes("A", False), "b": yes("B", False)},
            {"operation": (choice("Operation", O.BOOLEAN), "and")}, summary="{operation}")  # fmt: skip
def _boolean(S, p, ctx):
    """Puts yes and no answers together: and, or, not and the rest."""
    return O.BOOLEAN[p["operation"]][1](S["a"], S["b"]).as_("yes/no")


@value_node("value_compare", "Compare", {"a": free("any"), "b": free("any"), "epsilon": num("Epsilon", 0.001, 0.0, soft=(0.0, 0.1), help="How near counts as equal"),
                                         "limit": num("Limit", 0.5, soft=(-1.0, 3.2), help="What a dot product or an angle is compared with")},
            {"operation": (choice("Operation", O.COMPARE), "greater_than"), "by": (choice("Mode", O.COMPARE_BY), "element"),
             "number": (_A(0.0).spec, 0.0), "than": (num("B", 0.0, soft=(-10.0, 10.0)).spec, 0.0)},
            summary="{operation}")  # fmt: skip
def _compare(S, p, ctx):
    """Yes where A is more than B, less, equal or not. Vectors are compared part by part, by length, average, dot product or angle."""
    a = S["a"] if S["a"] is not None else V.const(p["number"])
    b = S["b"] if S["b"] is not None else V.const(p["than"])
    if a.kind == "rotation" and b.kind == "rotation":
        a, b = V.euler_of(V.q3x3(a)), V.euler_of(V.q3x3(b))
    return O.compare(p["operation"], a, b, p["by"], S["epsilon"], S["limit"]).as_("yes/no")


# -- choosing and mixing --------------------------------------------------------------------------------------------------------------
def _alike(vals: list) -> list:
    """Values that take turns on one wire: of the size of the largest."""
    if any(isinstance(v, Matrix) for v in vals):
        return [v if isinstance(v, Matrix) else V.identity() for v in vals]
    if any(v.kind == "rotation" for v in vals):
        return [as_kind(v, "rotation") for v in vals]
    k = max(v.size for v in vals)
    kind = next(v.kind for v in vals if v.size == k)
    return [to(v, k).as_(kind) for v in vals]


def pick(cond, a, b):
    """``a`` where ``cond``, else ``b``, matrices too."""
    if isinstance(a, Matrix):
        return Matrix([V.where(cond, x, y) for x, y in zip(a.rows, b.rows, strict=True)])
    return V.where(cond, a, b)


@value_node("value_switch", "Switch", {"switch": yes("Switch", False), "no": free("any"), "yes": free("any")},
            {"when_no": (vec3("False").spec, (0.0, 0.0, 0.0)), "when_yes": (vec3("True").spec, (1.0, 1.0, 1.0))}, summary="One or the other")  # fmt: skip
def _switch(S, p, ctx):
    """One value where the switch is off, another where it is on. It takes numbers, vectors, colours, rotations and matrices."""
    a = S["no"] if S["no"] is not None else V.const(p["when_no"], "vector")
    b = S["yes"] if S["yes"] is not None else V.const(p["when_yes"], "vector")
    a, b = _alike([a, b])
    return pick(S["switch"], b, a)


_SLOTS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")


@value_node("value_choose", "Menu Switch", {"which": whole("Index", 0, help="0 is the first; past the last gives zero"), **{k: free("any") for k in _SLOTS}},
            {"menu": (ParamSpec("Menu Items", text=True, max_len=400, help="Names for the inputs, with commas: day, night. Then Pick chooses by name"), ""),
             "pick": (ParamSpec("Menu", text=True, max_len=64, help="One of the names; empty: by number"), "")},
            summary="Input {which}")  # fmt: skip
def _choose(S, p, ctx):
    """One of up to eight values, by number, or by a name you give it."""
    vals = [S[k] for k in _SLOTS]
    have = [k for k, v in enumerate(vals) if v is not None]
    if not have:
        raise V.ValueError_("wire at least one value in")
    n = have[-1] + 1
    names = [x.strip() for x in p["menu"].split(",") if x.strip()]
    if p["pick"].strip():
        if p["pick"].strip() not in names[:n]:
            raise V.ValueError_(f"no input is called {p['pick'].strip()!r}; the names are {', '.join(names[:n]) or 'empty'}")
        v = vals[names.index(p["pick"].strip())]
        if v is None:
            raise V.ValueError_(f"nothing is wired into {p['pick'].strip()!r}")
        return v
    vals = _alike([v if v is not None else V.lit(0.0) for v in vals[:n]])
    out = V.identity() if isinstance(vals[0], Matrix) else to(V.lit(0.0), vals[0].size).as_(vals[0].kind)
    if vals[0].kind == "rotation":
        out = V.quat(1.0, 0.0, 0.0, 0.0)
    for k, v in enumerate(vals):
        out = pick(O.eq(S["which"], float(k)), v, out)
    return out


@value_node("value_mix", "Mix", {"factor": num("Factor", 0.5, help="0 is A, 1 is B"), "a": free("any"), "b": free("any")},
            {"mode": (choice("Blending Mode", O.BLENDS, help="How colours go together; numbers, vectors and rotations always mix"), "mix"),
             "colour_a": (colour("A").spec, (0.0, 0.0, 0.0)), "colour_b": (colour("B").spec, (1.0, 1.0, 1.0)),
             "clamp_factor": (ParamSpec("Clamp Factor", toggle=True), True), "clamp": (ParamSpec("Clamp Result", toggle=True), False)},
            summary="{mode}")  # fmt: skip
def _mix(S, p, ctx):
    """Between two values: numbers, vectors, rotations, or colours in 19 ways (multiply, screen, overlay and more)."""
    a = S["a"] if S["a"] is not None else V.const(p["colour_a"], "colour")
    b = S["b"] if S["b"] is not None else V.const(p["colour_b"], "colour")
    t = O.clamp(S["factor"]) if p["clamp_factor"] else S["factor"]
    a, b = _alike([a, b])
    if isinstance(a, Matrix):
        raise V.ValueError_("take matrices apart to mix them")
    if a.kind == "rotation":
        return V.slerp(a, b, t)
    if p["mode"] == "mix" or a.size == 1:
        out = V.mix(a, b, t).as_(a.kind)
        return O.clamp(out).as_(a.kind) if p["clamp"] else out
    return O.blend(p["mode"], a, b, t, p["clamp"])


@value_node("value_range", "Map Range", {
    "value": free("any"), "from_low": num("From Min", 0.0, soft=(-10.0, 10.0)), "from_high": num("From Max", 1.0, soft=(-10.0, 10.0)),
    "to_low": num("To Min", 0.0, soft=(-10.0, 10.0)), "to_high": num("To Max", 1.0, soft=(-10.0, 10.0)),
    "steps": num("Steps", 4.0, soft=(1.0, 20.0), help="For stepped")},
            {"how": (choice("Interpolation Type", O.RANGES), "linear"), "clamp": (ParamSpec("Clamp", toggle=True), True)},
            summary="{from_low} to {from_high} becomes {to_low} to {to_high}")  # fmt: skip
def _range(S, p, ctx):
    """Turns one range of values into another, straight, in steps or with soft ends. Vectors part by part."""
    x = S["value"] if S["value"] is not None else V.const(0.5)
    if x.size > 1:
        a, b, c, d, s = (to(S[k], x.size) for k in ("from_low", "from_high", "to_low", "to_high", "steps"))
        return O.map_range(x, a, b, c, d, p["how"], s, p["clamp"])
    return O.map_range(x, S["from_low"], S["from_high"], S["to_low"], S["to_high"], p["how"], S["steps"], p["clamp"])


@value_node("value_clamp", "Clamp", {"value": free("any"), "low": num("Min", 0.0, soft=(-10.0, 10.0)), "high": num("Max", 1.0, soft=(-10.0, 10.0))},
            summary="Between {low} and {high}")  # fmt: skip
def _clamp(S, p, ctx):
    """Keeps a value between two others."""
    x = S["value"] if S["value"] is not None else V.const(0.5)
    lo, hi = f("min", S["low"], S["high"]), f("max", S["low"], S["high"])
    return O.clamp(x, lo, hi).as_(x.kind)


_CURVE_HELP = "Points of the curve, x,y with spaces: 0,0 0.5,0.8 1,1"


@value_node("value_curve", "Float Curve", {"value": free("any"), "factor": num("Factor", 1.0, help="How much of the change shows")},
            {"curve": (ParamSpec("Curve", text=True, max_len=2000, help=_CURVE_HELP), "0,0 1,1"),
             **{k: (ParamSpec(lab, text=True, max_len=2000, help=_CURVE_HELP + ". Only for vectors and colours, after the main curve; empty: none"), "")
                for k, lab in (("red", "Red / X"), ("green", "Green / Y"), ("blue", "Blue / Z"))}},
            summary="{curve}")  # fmt: skip
def _curve(S, p, ctx):
    """Bends a number along a curve you draw. A colour or vector goes through the main curve and one for each part."""
    x = S["value"] if S["value"] is not None else V.const(0.5)
    main = O.curve_points(p["curve"])
    if x.size == 1:
        out = O.curve(main, x)
    else:
        parts = []
        for k, own in enumerate((p["red"], p["green"], p["blue"])[: x.size]):
            c = O.curve(main, x[k])
            parts.append(O.curve(O.curve_points(own), c) if own.strip() else c)
        out = vec(*parts).as_(x.kind)
    return V.mix(x, out, S["factor"]).as_(x.kind)


def stops(text: str) -> list:
    """"0: 0 0 0, 1: 1 0.5 0" as (place, colour), in order."""
    out = []
    for part in text.replace(";", ",").split(","):
        if not part.strip():
            continue
        at, _, c = part.partition(":")
        try:
            nums = [float(x) for x in c.split()]
            out.append((float(at), tuple(nums * 3 if len(nums) == 1 else nums)))
        except ValueError:
            raise V.ValueError_(f"a ramp is stops like 0: 0 0 0, 1: 1 0.5 0; can't read {part.strip()!r}") from None
    if not 1 <= len(out) <= 32 or any(len(c) != 3 or not np.isfinite([a, *c]).all() for a, c in out):
        raise V.ValueError_("a ramp has 1 to 32 stops, each a place and a colour, like 0: 0 0 0, 1: 1 0.5 0")
    return sorted(out, key=lambda s: s[0])


@value_node("value_ramp", "Color Ramp", {"factor": num("Factor", 0.5)},
            {"ramp": (ParamSpec("Ramp", text=True, max_len=4000, help="Stops with commas: place: red green blue"), "0: 0 0 0, 1: 1 1 1"),
             "how": (choice("Interpolation", O.RAMPS, help="spline is soft and passes near the stops, cardinal goes through them"), "linear")}, outs=("colour", "number"),
            summary="{ramp}")  # fmt: skip
def _ramp(S, p, ctx):
    """Colours along a line: the factor picks a place on it."""
    c = O.ramp(stops(p["ramp"]), S["factor"], p["how"])
    return c.as_("colour"), to(c.as_("colour"), 1)


# -- taking apart and putting together ---------------------------------------------------------------------------------------------------
@value_node("value_combine", "Combine", {"x": num("X / Red / Hue", soft=(-1.0, 1.0)), "y": num("Y / Green / Saturation", soft=(-1.0, 1.0)),
                                         "z": num("Z / Blue / Value", soft=(-1.0, 1.0))},
            {"as": (choice("Mode", ("vector", "rgb", "hsv", "hsl")), "vector")}, summary="{as} from three numbers")  # fmt: skip
def _combine(S, p, ctx):
    """A vector or a colour from three numbers."""
    v = vec(S["x"], S["y"], S["z"])
    return v.as_("vector") if p["as"] == "vector" else O.COLOUR_MODES[p["as"]][0](v).as_("colour")


@value_node("value_separate", "Separate", {"value": free("any")}, {"as": (choice("Mode", ("vector", "rgb", "hsv", "hsl")), "vector")},
            outs=("x", "y", "z", "brightness"), summary="{as} into numbers")  # fmt: skip
def _separate(S, p, ctx):
    """The three numbers of a vector or colour (red, green, blue, or hue, saturation, value), and how bright it is."""
    v = to(S["value"] if S["value"] is not None else V.lit(0.0), 3)
    s = v if p["as"] == "vector" else O.COLOUR_MODES[p["as"]][1](v)
    return s[0], s[1], s[2], to(v.as_("colour"), 1)


# -- colours -----------------------------------------------------------------------------------------------------------------------------------
@value_node("value_colour_adjust", "Color Correction", {
    "colour": colour("Color"), "hue": num("Hue", 0.5, 0.0, 1.0, help="0.5 leaves it"), "saturation": num("Saturation", 1.0, 0.0, soft=(0.0, 2.0)),
    "value": num("Value", 1.0, 0.0, soft=(0.0, 2.0)), "brightness": num("Brightness", 0.0, soft=(-1.0, 1.0)),
    "contrast": num("Contrast", 0.0, soft=(-1.0, 1.0)), "gamma": num("Gamma", 1.0, 0.0, soft=(0.1, 4.0)),
    "invert": num("Invert", 0.0, 0.0, 1.0), "factor": num("Factor", 1.0, 0.0, 1.0, help="How much of hue, saturation and value shows")},
            summary="Colour changed")  # fmt: skip
def _adjust(S, p, ctx):
    """Hue, saturation, value, brightness, contrast, gamma and invert in one node, done in that order."""
    c, neutral = S["colour"], lambda k, d: S[k].op == "const" and S[k].args[0] == (d,)
    if not (neutral("hue", 0.5) and neutral("saturation", 1.0) and neutral("value", 1.0)):
        c = O.hue_saturation(c, S["hue"], S["saturation"], S["value"], S["factor"])
    if not (neutral("brightness", 0.0) and neutral("contrast", 0.0)):
        c = O.brightness_contrast(c, S["brightness"], S["contrast"])
    if not neutral("gamma", 1.0):
        c = O.gamma(c, S["gamma"])
    if not neutral("invert", 0.0):
        c = O.invert(c, S["invert"])
    return c.as_("colour")


@value_node("value_blackbody", "Blackbody", {"kelvin": num("Temperature", 1500.0, 0.0, 1e6, (800.0, 12000.0), 10.0, 0, "K")}, summary="{kelvin}")
def _blackbody(S, p, ctx):
    """The colour of something glowing at a temperature: red coals, a lamp, daylight."""
    return O.blackbody(S["kelvin"])


@value_node("value_wavelength", "Wavelength", {"nm": num("Wavelength", 500.0, 0.0, 1e5, (380.0, 780.0), 1.0, 0, "nm")}, summary="{nm}")
def _wavelength(S, p, ctx):
    """The colour of light of one wavelength, 380 (violet) to 780 (red)."""
    return O.wavelength(S["nm"])


# -- textures ----------------------------------------------------------------------------------------------------------------------------------
_DIM = (choice("Dimensions", ("1", "2", "3", "4"), help="1 reads only W, 4 reads the position and W"), "3")
_SCALE = num("Scale", 5.0, soft=(0.0, 50.0), step=0.1, help="More is finer")
_W = num("W", 0.0, soft=(-10.0, 10.0), help="Read by 1 and 4 dimensions. Key it to make the pattern boil")


@value_node("value_noise", "Noise Texture", {
    "at": place(), "w": _W, "scale": _SCALE, "detail": num("Detail", 2.0, 0.0, 15.0, (0.0, 15.0), 0.1, 2), "roughness": num("Roughness", 0.5, 0.0),
    "lacunarity": num("Lacunarity", 2.0, soft=(0.0, 6.0), help="How much finer each layer is"), "offset": num("Offset", 0.0, soft=(-2.0, 2.0)),
    "gain": num("Gain", 1.0, 0.0, soft=(0.0, 4.0)), "distortion": num("Distortion", 0.0, soft=(-2.0, 2.0))},
            {"kind": (choice("Type", TM.NOISES), "fbm"), "dimensions": _DIM, "normalize": (ParamSpec("Normalize", toggle=True, help="For fbm"), True)},
            outs=("value", "colour"), summary="{kind} noise, scale {scale}")  # fmt: skip
def _noise(S, p, ctx):
    """Smooth random variation, in layers from coarse to fine: clouds, dirt, ridges. The same pattern as Blender's."""
    dim = int(p["dimensions"])
    at = V.coords(S["at"] * S["scale"], S["w"] * S["scale"], dim)
    a = (dim, p["kind"], bool(p["normalize"]))
    b = tuple(S[k] for k in ("detail", "roughness", "lacunarity", "offset", "gain", "distortion"))
    return V.noise(at, *a, False, *b), V.noise(at, *a, True, *b)


@value_node("value_voronoi", "Voronoi Texture", {
    "at": place(), "w": _W, "scale": _SCALE, "detail": num("Detail", 0.0, 0.0, 15.0, (0.0, 15.0), 0.1, 2), "roughness": num("Roughness", 0.5, 0.0, 1.0),
    "lacunarity": num("Lacunarity", 2.0, soft=(0.0, 6.0)), "smoothness": num("Smoothness", 1.0, 0.0, 1.0, help="For smooth_f1"),
    "exponent": num("Exponent", 0.5, 0.0, 32.0, (0.0, 4.0), help="For minkowski"), "randomness": num("Randomness", 1.0, 0.0, 1.0)},
            {"feature": (choice("Feature", TM.FEATURES), "f1"), "metric": (choice("Distance Metric", TM.METRICS), "euclidean"), "dimensions": _DIM,
             "normalize": (ParamSpec("Normalize", toggle=True), False)},
            outs=("distance", "colour", "position", "w", "radius"), summary="Cells, scale {scale}")  # fmt: skip
def _voronoi(S, p, ctx):
    """Cells around random points (Blender's Voronoi): stones, scales, cracks. Distance, a colour and the middle of each cell."""
    b = tuple(S[k] for k in ("scale", "detail", "roughness", "lacunarity", "smoothness", "exponent", "randomness"))
    return tuple(O.voronoi(S["at"], S["w"], int(p["dimensions"]), p["feature"], p["metric"], bool(p["normalize"]), part, *b)
                 for part in ("distance", "colour", "position", "w", "radius"))  # fmt: skip


@value_node("value_wave", "Wave Texture", {
    "at": place(), "scale": _SCALE, "distortion": num("Distortion", 0.0, soft=(-10.0, 10.0)), "detail": num("Detail", 2.0, 0.0, 15.0, (0.0, 15.0), 0.1, 2),
    "detail_scale": num("Detail Scale", 1.0, soft=(-5.0, 5.0)), "roughness": num("Detail Roughness", 0.5, 0.0, 1.0), "phase": angle("Phase Offset")},
            {"kind": (choice("Type", O.WAVES), "bands"), "way": (choice("Direction", O.WAVE_WAYS, help="Spherical is for rings, diagonal for bands"), "x"),
             "profile": (choice("Profile", O.PROFILES), "sine")}, summary="{kind}, scale {scale}")  # fmt: skip
def _wave(S, p, ctx):
    """Bands or rings, bent by noise: wood, ripples, stripes."""
    return O.wave(S["at"], p["kind"], p["way"], p["profile"], *(S[k] for k in ("scale", "distortion", "detail", "detail_scale", "roughness", "phase")))


@value_node("value_magic", "Magic Texture", {"at": place(), "scale": _SCALE, "distortion": num("Distortion", 1.0, soft=(-10.0, 10.0))},
            {"depth": (ParamSpec("Depth", "", 0, 10, 0, 10, 1, 0, integer=True), 2)}, outs=("colour", "value"), summary="Depth {depth}")  # fmt: skip
def _magic(S, p, ctx):
    """Swirling rainbow colours."""
    c = O.magic(S["at"], S["scale"], int(p["depth"]), S["distortion"]).as_("colour")
    return c, (c.x + c.y + c.z) / 3.0


@value_node("value_brick", "Brick Texture", {
    "at": place(), "colour_1": colour("Color 1"), "colour_2": colour("Color 2", (0.2, 0.2, 0.2)), "mortar_colour": colour("Mortar", (0.0, 0.0, 0.0)),
    "scale": _SCALE, "mortar": num("Mortar Size", 0.02, 0.0, 0.125, (0.0, 0.125), 0.001), "smooth": num("Mortar Smooth", 0.1, 0.0, 1.0),
    "bias": num("Bias", 0.0, -1.0, 1.0, (-1.0, 1.0), help="More of colour 1 or of colour 2"), "width": num("Brick Width", 0.5, 0.01, 100.0, (0.01, 2.0)),
    "height": num("Row Height", 0.25, 0.01, 100.0, (0.01, 2.0)), "offset": num("Offset", 0.5, 0.0, 1.0), "squash": num("Squash", 1.0, 0.0, 99.0, (0.0, 4.0))},
            {"offset_every": (ParamSpec("Offset Frequency", "rows", 1, 99, 1, 8, 1, 0, integer=True), 2),
             "squash_every": (ParamSpec("Squash Frequency", "rows", 1, 99, 1, 8, 1, 0, integer=True), 2)}, outs=("colour", "mortar_mask"),
            summary="Bricks {width} by {height}")  # fmt: skip
def _brick(S, p, ctx):
    """A brick wall in two colours, and where its mortar is."""
    return O.brick(S["at"], S["scale"], S["colour_1"], S["colour_2"], S["mortar_colour"], S["mortar"], S["smooth"], S["bias"], S["width"], S["height"],
                   S["offset"], int(p["offset_every"]), S["squash"], int(p["squash_every"]))  # fmt: skip


@value_node("value_checker", "Checker Texture", {"at": place(), "colour_1": colour("Color 1"), "colour_2": colour("Color 2", (0.2, 0.2, 0.2)), "scale": _SCALE},
            outs=("colour", "value"), summary="Checker, scale {scale}")  # fmt: skip
def _checker(S, p, ctx):
    """Cubes in two colours, one next to the other."""
    k = O.checker(S["at"], S["scale"])
    return V.where(k, S["colour_1"], S["colour_2"]).as_("colour"), k.as_("number")


@value_node("value_gradient", "Gradient Texture", {"at": place()}, {"kind": (choice("Type", O.GRADIENTS), "linear")}, summary="{kind}")
def _gradient(S, p, ctx):
    """A slope from 0 to 1 along x, in a ball or around the z axis."""
    return O.gradient(S["at"], p["kind"])


@value_node("value_gabor", "Gabor Texture", {
    "at": place(), "scale": _SCALE, "frequency": num("Frequency", 2.0, 0.0, soft=(0.0, 10.0)), "anisotropy": num("Anisotropy", 1.0, 0.0, 1.0),
    "turn": angle("Direction", 45.0, "For 2 dimensions"), "axis": vec3("Axis", (1.0, 1.0, 0.0), help="For 3 dimensions")},
            {"dimensions": (choice("Dimensions", ("2", "3")), "2")}, outs=("value", "phase", "intensity"), summary="Frequency {frequency}")  # fmt: skip
def _gabor(S, p, ctx):
    """Noise made of small waves that all run one way: brushed metal, fabric, water."""
    v = O.gabor(S["at"], int(p["dimensions"]), S["scale"], S["frequency"], S["anisotropy"], S["turn"], S["axis"])
    return v[0], v[1], v[2]


@value_node("value_white_noise", "White Noise Texture", {"at": place(), "w": _W}, {"dimensions": _DIM}, outs=("value", "colour"), summary="A random number for each place")
def _white(S, p, ctx):
    """A random number and colour for each place; the next place has nothing to do with it."""
    d = int(p["dimensions"])
    return O.white_noise(S["at"], S["w"], d), O.white_noise(S["at"], S["w"], d, True)


@value_node("value_radial", "Radial Tiling", {"at": place(), "sides": num("Sides", 5.0, 2.0, 1000.0, (2.0, 20.0), 0.1), "roundness": num("Roundness", 0.0, 0.0, 1.0)},
            {"normalize": (ParamSpec("Even Slices", toggle=True, help="Each slice's sideways place runs from -1 to 1"), False)},
            outs=("slice", "number", "width", "turn"), summary="{sides} slices")  # fmt: skip
def _radial(S, p, ctx):
    """Cuts the plane into slices round the middle: a polygon, a flower, spokes. Each slice has places of its own to draw in."""
    return O.radial_tiling(S["at"], S["sides"], S["roundness"], bool(p["normalize"]))


# -- vectors, rotations, matrices ----------------------------------------------------------------------------------------------------------------
@value_node("value_image", "Image Texture", {"at": In("vector", free=lambda: V.attr("uv", 3, "vector", V.attr("P", 3)))}, {
    "image": (ParamSpec("Image", text=True, max_len=4096, help="The picture's file: PNG, JPEG, BMP, WebP or Radiance HDR"), ""),
    "holds": (choice("Color Space", ("colour", "data"), help="colour: as a screen shows it; data: numbers such as roughness or height"), "colour"),
    "outside": (choice("Extension", WRAPS), "repeat"), "smooth": (ParamSpec("Smooth", toggle=True), True)},
            outs=("colour", "alpha"), texts=("image",), summary="A picture[ from {image}]")  # fmt: skip
def _image(S, p, ctx):
    """A picture file, laid out by the geometry's uv, or by any place you wire in (x to the right and y up, 0 to 1)."""
    if not p["image"].strip():
        return V.const((1.0, 1.0, 1.0), "colour"), V.const(1.0, "number")
    c = V.image(source("image", p["image"], p["holds"]), S["at"], WRAPS.index(p["outside"]), int(p["smooth"]))
    return vec(c[0], c[1], c[2]).as_("colour"), c[3]


@value_node("value_ies", "IES Texture", {"direction": In("vector", free=lambda: V.attr("P", 3, "vector")), "strength": num("Strength", 1.0, 0.0, soft=(0.0, 10.0))}, {
    "file": (ParamSpec("File", text=True, max_len=4096, help="An .ies file, as lamp makers publish them"), "")}, summary="Shines as a real lamp does[, {file}]")  # fmt: skip
def _ies(S, p, ctx):
    """How much light a real lamp sends each way, measured by its maker: an .ies file. The direction is the way the light goes;
    down (-z) is the lamp's axis."""
    if not p["file"].strip():
        return S["strength"].as_("number")
    d = f("normalize", S["direction"])
    w, h = IES_SIZE
    u = f("fract", f("atan2", d.x, d.y) / math.tau)
    v = f("acos", f("clamp", -d.z, -1.0, 1.0)) / math.pi
    uv = vec((u * (w - 1.0) + 0.5) / w, (v * (h - 1.0) + 0.5) / h)  # (from corner pixel to corner pixel)
    return (V.image(source("ies", p["file"]), uv, 1, 1, "")[0] * S["strength"]).as_("number")


@value_node("value_mapping", "Mapping", {"vector": place(), "move": vec3("Translation", unit="m"), "turn": turn("Rotation"), "scale": vec3("Scale", (1.0, 1.0, 1.0))},
            {"kind": (choice("Type", ("point", "texture", "vector", "normal")), "point")}, summary="Moved, turned, scaled")  # fmt: skip
def _mapping(S, p, ctx):
    """Moves, turns and scales where a texture is read, or a direction."""
    v, m, q, s = S["vector"], S["move"], S["turn"], S["scale"]
    if p["kind"] == "point":
        return V.rotate(q, v * s) + m
    if p["kind"] == "texture":
        return V.rotate(V.qinv(q), v - m) / s
    out = V.rotate(q, v * s if p["kind"] == "vector" else v / s)
    return f("normalize", out) if p["kind"] == "normal" else out


@value_node("value_rotate_vector", "Rotate Vector", {
    "vector": place(), "centre": vec3("Center", unit="m"), "axis": vec3("Axis", (0.0, 0.0, 1.0)), "angle": angle("Angle"), "rotation": free("rotation")},
            {"back": (ParamSpec("Invert", toggle=True), False)}, summary="Turned by {angle}")  # fmt: skip
def _rotate_vector(S, p, ctx):
    """Turns a vector about an axis, or by a rotation when one is wired in."""
    q = S["rotation"] if S["rotation"] is not None else V.axis_angle(S["axis"], S["angle"])
    return V.rotate(V.qinv(q) if p["back"] else q, S["vector"] - S["centre"]) + S["centre"]


_WAYS = ("euler", "axis_angle", "quaternion", "align", "two_axes")


@value_node("value_rotation", "Rotation", {
    "euler": replace(vec3("Rotation", soft=(-180.0, 180.0), unit="°", help="About x, then y, then z"), degrees=True),
    "axis": vec3("Axis / Direction", (0.0, 0.0, 1.0), help="The axis to turn about, or the way to point"), "angle": angle("Angle"),
    "w": num("W", 1.0, soft=(-1.0, 1.0), help="For quaternion, with Axis as x, y, z"), "start": free("rotation", lambda: V.const((1.0, 0.0, 0.0, 0.0), "rotation")),
    "second": vec3("Second Direction", (1.0, 0.0, 0.0), help="For two_axes"), "factor": num("Factor", 1.0, 0.0, 1.0, help="How far align turns")},
            {"from": (choice("From", _WAYS), "euler"), "points": (choice("Axis", ("x", "y", "z"), help="For align and two_axes"), "z"),
             "about": (choice("Pivot Axis", ("auto", "x", "y", "z"), help="For align; for two_axes the axis of the second direction"), "auto")},
            summary="Rotation from {from}")  # fmt: skip
def _rotation(S, p, ctx):
    """A rotation from three angles, an axis and an angle, a quaternion, or by pointing an axis along a direction."""
    how = p["from"]
    if how == "euler":
        return V.from_euler(S["euler"])
    if how == "axis_angle":
        return V.axis_angle(S["axis"], S["angle"])
    if how == "quaternion":
        q = vec(S["w"], S["axis"])
        n = f("length", q)
        return V.where(n > 1e-12, q / n, vec(1.0, 0.0, 0.0, 0.0)).as_("rotation")
    if how == "align":
        return O.align(S["start"], S["axis"], S["factor"], p["points"], p["about"])
    second = p["about"] if p["about"] != "auto" else "x" if p["points"] != "x" else "y"
    return O.axes_to_rotation(S["axis"], S["second"], p["points"], second)


@value_node("value_rotation_parts", "Separate Rotation", {"rotation": turn("Rotation")}, outs=("euler", "axis", "angle", "w", "xyz"),
            summary="Angles, axis and quaternion")  # fmt: skip
def _rotation_parts(S, p, ctx):
    """A rotation as three angles, as an axis and an angle, and as a quaternion (w and x, y, z)."""
    q = S["rotation"]
    axis, a = V.to_axis_angle(q)
    return V.euler_of(V.q3x3(q)), axis, a, q[0], vec(q[1], q[2], q[3]).as_("vector")


@value_node("value_rotate_rotation", "Rotate Rotation", {"rotation": turn("Rotation"), "by": turn("Rotate By")},
            {"space": (choice("Space", ("global", "local", "invert"), help="invert: the opposite of the first, turned by nothing"), "global")},
            summary="Turned, {space}")  # fmt: skip
def _rotate_rotation(S, p, ctx):
    """One rotation after another, about the world's axes or its own; or the opposite rotation."""
    a, b = S["rotation"], S["by"]
    return V.qinv(a) if p["space"] == "invert" else V.qmul(b, a) if p["space"] == "global" else V.qmul(a, b)


@value_node("value_transform", "Combine Transform", {"move": vec3("Translation", unit="m"), "turn": turn("Rotation"), "scale": vec3("Scale", (1.0, 1.0, 1.0))},
            outs=("matrix",), summary="Move, turn, scale")  # fmt: skip
def _transform(S, p, ctx):
    """One matrix that scales, then turns, then moves."""
    return V.combine_transform(S["move"], S["turn"], S["scale"])


_CELLS = [f"c{c}r{r}" for c in range(4) for r in range(4)]


@value_node("value_matrix", "Combine Matrix", {k: num(f"Column {k[1]} Row {k[3]}", float(k[1] == k[3]), soft=(-2.0, 2.0)) for k in _CELLS}, outs=("matrix",),
            summary="16 numbers")  # fmt: skip
def _matrix(S, p, ctx):
    """A matrix from its 16 numbers, column by column."""
    return Matrix.cells([[S[f"c{c}r{r}"] for c in range(4)] for r in range(4)])


@value_node("value_matrix_cells", "Separate Matrix", {"matrix": matrix()}, outs=tuple(_CELLS), summary="16 numbers")
def _matrix_cells(S, p, ctx):
    """The 16 numbers of a matrix, column by column."""
    return tuple(S["matrix"][r, c] for c in range(4) for r in range(4))


@value_node("value_matrix_parts", "Separate Transform", {"matrix": matrix()}, outs=("move", "turn", "scale", "determinant", "u", "stretch", "v"),
            summary="Move, turn, scale")  # fmt: skip
def _matrix_parts(S, p, ctx):
    """How far a matrix moves, how it turns and scales, its determinant, and its singular value parts (U, stretch, V)."""
    m = S["matrix"]
    u, s, v = V.svd(m)
    return (*V.separate_transform(m), V.determinant(m), u, s, v)


@value_node("value_matrix_math", "Matrix Math", {"a": matrix(), "b": matrix()}, {"operation": (choice("Operation", ("multiply", "invert", "transpose")), "multiply")},
            outs=("matrix", "possible"), summary="{operation}")  # fmt: skip
def _matrix_math(S, p, ctx):
    """A times B (B happens first), or A turned back or mirrored over its diagonal. Possible is no where it can't be turned back."""
    if p["operation"] == "invert":
        return V.inverse(S["a"])
    return (V.transpose(S["a"]) if p["operation"] == "transpose" else V.matmul(S["a"], S["b"])), V.lit(1.0)


@value_node("value_matrix_apply", "Transform by Matrix", {"vector": place(), "matrix": matrix()}, {"as": (choice("Mode", ("point", "direction", "project")), "point")},
            summary="Through a matrix, as a {as}")  # fmt: skip
def _matrix_apply(S, p, ctx):
    """Puts a point, a direction, or a point seen in perspective through a matrix."""
    fn = {"point": V.transform_point, "direction": V.transform_direction, "project": V.project_point}[p["as"]]
    return fn(S["matrix"], S["vector"])


def _register_parallel() -> None:
    from .evaluator import parallel_safe

    for k in _NAMES:
        parallel_safe(k)


__all__ = ["In", "Value", "as_kind", "read_inputs", "stops", "value_node"]
_register_parallel()
