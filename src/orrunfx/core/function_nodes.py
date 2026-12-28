# SPDX-License-Identifier: GPL-3.0-or-later
"""Functions, lists and bundles (docs/VALUES.md "Functions, lists and bundles").

* A value is worked out where it is used, so it is already a function: Function Input marks what it is a function of, Use Function gives
  those inputs values, and Repeat Function feeds the result back in.
* A list is points with a value each, so sorting, picking, counting and looking up are the nodes that do that to points.
* A bundle carries several things of any kind under names in one wire."""

from __future__ import annotations

import numpy as np

from . import value_nodes as VN
from . import value_use as U
from . import values as V
from .geometry import Geometry, GeometryError, check_name
from .nodegraph import GraphError, Socket, node
from .params import ParamSpec
from .text_nodes import listed
from .value_geo_nodes import geo_node
from .value_nodes import choice, value_node, whole
from .values import Matrix

SLOT = "in:"  # how a function's input is written inside a value: an attribute no geometry can have
KINDS = ("number", "integer", "yes/no", "vector", "colour", "rotation")
_LETTERS = "abcd"
_ANY = VN.free("any")


def _cells(v) -> list:
    return list(v.rows) if isinstance(v, Matrix) else [v]


def _like(v, cells: list):
    return Matrix(cells) if isinstance(v, Matrix) else cells[0].as_(v.kind)


def given(v, things: dict[str, V.Value]):
    """The function ``v`` with its inputs ``things`` filled in."""
    return _like(v, V.fill(_cells(v), {SLOT + k: x for k, x in things.items()}))


def names_in(text: str, n: int) -> list[str]:
    got = text.replace(",", " ").split()
    if len(set(got)) != len(got) or len(got) > n:
        raise V.ValueError_(f"up to {n} different names, with spaces between; got {text!r}")
    return got


@value_node("function_input", "Function Input", {"unwired": _ANY}, {"name": (ParamSpec("Name", text=True, max_len=60, help="What the function calls it"), "a"),
                                                                    "kind": (choice("Type", KINDS), "number")}, summary="{name}: an input of a function")  # fmt: skip
def _input(S, p, ctx):
    """An input of a function. Build something out of it with other nodes; Use Function and Repeat Function then say what it is. Until
    they do, it is what you wire in, or 0."""
    name = p["name"].strip()
    if not name.isidentifier():
        raise V.ValueError_(f"an input's name is like a or height; got {p['name']!r}")
    n = VN.SIZE[p["kind"]]
    d = V.const((1.0, 0.0, 0.0, 0.0), "rotation") if p["kind"] == "rotation" else V.const((0.0,) * n if n > 1 else 0.0, p["kind"])
    if S["unwired"] is not None:
        d = VN.as_kind(S["unwired"], p["kind"])
    return V.attr(SLOT + name, n, p["kind"], d)


@value_node("function_use", "Function", {"function": _ANY, **{k: _ANY for k in _LETTERS}}, {"names": (ParamSpec("Inputs", text=True, max_len=260, help="The names of the function's inputs, in the order they are wired here"), "a b c d")},
            summary="A function of {names}")  # fmt: skip
def _use(S, p, ctx):
    """The function's result with its inputs filled in. One function can be used many times with different inputs, in materials too."""
    if S["function"] is None:
        return 0.0
    names = names_in(p["names"], len(_LETTERS))
    return given(S["function"], {n: S[k] for n, k in zip(names, _LETTERS, strict=False) if S[k] is not None})


@value_node("function_repeat", "Repeat Function", {"function": _ANY, "start": _ANY}, {"times": (whole("Iterations", 4, 0, 256, (0, 32)).spec, 4), "name": (ParamSpec("Output Name", text=True, max_len=60, help="The input that gets the last result"), "a"),
                                                                                      "count": (ParamSpec("Counter Name", text=True, max_len=60, help="The input that gets the pass, from 0"), "i")}, summary="{times} times over")  # fmt: skip
def _repeat(S, p, ctx):
    """Feeds a function its own result, again and again: fractals, folds, layers of noise. In materials and on geometry."""
    v = S["start"] if S["start"] is not None else V.const(0.0, "number")
    if S["function"] is None:
        return v
    for i in range(int(p["times"])):
        v = given(S["function"], {p["name"].strip(): v, p["count"].strip(): V.const(float(i), "integer")})
        if len(V.order(_cells(v))) > 20_000:
            raise V.ValueError_("the function grew too big: use fewer times")
    return v


# -- lists --------------------------------------------------------------------------------------------------------------------------
def _points(n: int) -> Geometry:
    return Geometry.from_points(np.c_[np.arange(n, dtype=float), np.zeros((n, 2))])


_NAME = (ParamSpec("Attribute", text=True, max_len=60, help="The points' attribute that holds the list"), "value")


@geo_node("list_make", "Create List", {"value": _ANY}, {"count": (whole("Count", 10, 0, 100_000_000, (0, 100)).spec, 10), "name": _NAME}, geos=(), category="value", outs=(Socket("list", "geometry"),),
          summary="{count} values")  # fmt: skip
def _make(G, S, p, ctx):
    """A list: that many points, each with the value worked out for its number. A function of a gets the number as a."""
    g = _points(int(p["count"]))
    n = V.glob("index")
    v = S["value"] if S["value"] is not None else n.as_("integer")
    return U.store(g, "point", {p["name"].strip(): given(v, {"a": n.as_("integer"), "i": n.as_("integer")})}, None, ctx)


@node("list_of", "Field to List", "value", "attribute", inputs=[Socket("values", "value", multi=True), Socket("texts", "text", multi=True), Socket("lists", "geometry", multi=True)],
      outputs=[Socket("list", "geometry")], params={"name": _NAME[0]}, defaults={"name": _NAME[1]}, summary="One item for each wire")  # fmt: skip
def _of(ctx, inputs, p):
    """A list of the values, or of the texts, you wire in, in that order. Lists wired in are put one after another in front."""
    name = p["name"].strip()
    try:
        check_name(name)
        parts = [g for g in inputs["lists"] if g is not None]
        vals = [v for v in inputs["values"] if v is not None]
        if any(isinstance(v, Matrix) for v in vals):
            raise V.ValueError_("a matrix can't be an item of a list; take it apart first")
        if vals:
            got = []
            for v in vals:
                c = V.constant(v)
                if c is None:
                    raise V.ValueError_("an item changes from point to point; Make List works a value out for each item")
                got.append(c)
            wide = max(len(c) for c in got)
            a = np.array([c if len(c) == wide else c * wide if len(c) == 1 else [*c, *(0.0,) * (wide - len(c))] for c in got], float)
            g = _points(len(got))
            whole_ = wide == 1 and all(v.kind in ("integer", "yes/no") for v in vals)
            g.set_attrib("point", name, a[:, 0].astype(np.int64) if whole_ else a[:, 0] if wide == 1 else a)
            parts.append(g)
        texts = [t for t in inputs["texts"] if t is not None]
        if texts:
            parts.append(listed(texts, name if not vals else "text"))
        if not parts:
            return {"list": _points(0)}
        out = parts[0] if len(parts) == 1 else Geometry.merge(parts)
        P = np.array(out.P, float)
        P[:] = _points(len(P)).P
        out = out.copy()
        out.set_attrib("point", "P", P)
        return {"list": out}
    except V.ValueError_ as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


@geo_node("list_count", "List Length", geos=(Socket("geometry", "geometry"),), outs=tuple(Socket(k, "value") for k in ("points", "faces", "curves", "corners", "copies")), category="value", copies=True, summary="How many there are")
def _count(G, S, p, ctx):
    """How many points, faces, curves, corners and copies a geometry has. A list has as many points as items."""
    from .instances import is_copy

    g = G["geometry"]
    copies = int(is_copy(g).sum())
    closed = int(np.count_nonzero(g.prim_closed))
    return tuple(V.const(float(x), "integer") for x in (g.count("point") - copies, closed, g.count("prim") - closed, g.count("vertex"), copies))


@geo_node("list_filter", "Separate Geometry", {"where": VN.free("yes/no")}, {"on": (choice("Domain", ("point", "prim")), "point")}, outs=(Socket("kept", "geometry"), Socket("rest", "geometry")), copies=True,
          summary="Keeps some {on}s")  # fmt: skip
def _filter(G, S, p, ctx):
    """Parts the points or faces where a value is yes from the others."""
    g = G["geometry"]
    m = U.Here(g, p["on"], ctx).mask(S["where"])
    if m is None:
        m = np.ones(g.count(p["on"]), bool)
    return g.delete(p["on"], ~m), g.delete(p["on"], m)


# -- bundles ------------------------------------------------------------------------------------------------------------------------
class Pack(dict):
    """What a bundle wire carries: things by name. A Pack in a Pack is a bundle in a bundle."""


HOLDS = ("value", "geometry", "text", "field", "shader", "bundle")
_KIND = {"value": "values", "geometry": "geometry", "text": "text", "field": "field", "shader": "look", "bundle": "bundle"}


def kind_of(x) -> str:
    if isinstance(x, Pack):
        return "bundle"
    if isinstance(x, str):
        return "text"
    if isinstance(x, Geometry):
        return "geometry"
    if V.is_value(x):
        return "value"
    from ..fields.model import FieldModel

    return "field" if isinstance(x, FieldModel) else "shader"


def steps(path: str) -> list[str]:
    got = [s.strip() for s in path.strip().strip("/").split("/")]
    if not all(got):
        raise GeometryError("name the thing in the bundle, like shape or car/wheel")
    if len(got) > 32:
        raise GeometryError("bundles go 32 deep at the most")
    return got


def put(b: Pack | None, path: list[str], x) -> Pack:
    out = Pack(b or {})
    out[path[0]] = x if len(path) == 1 else put(out[path[0]] if isinstance(out.get(path[0]), Pack) else None, path[1:], x)
    return out


def without(b: Pack, path: list[str]) -> Pack:
    out = Pack(b)
    if len(path) == 1:
        out.pop(path[0], None)
    elif isinstance(out.get(path[0]), Pack):
        out[path[0]] = without(out[path[0]], path[1:])
    return out


def look_up(b: Pack | None, path: list[str]):
    x = b
    for s in path:
        if not isinstance(x, Pack) or s not in x:
            return None
        x = x[s]
    return x


def _paths(b: Pack, deep: bool, front: str = "") -> list[tuple[str, str]]:
    out = []
    for k, x in b.items():
        out.append((front + k, kind_of(x)))
        if deep and isinstance(x, Pack):
            out += _paths(x, True, f"{front}{k}/")
    return out


_PATH = ParamSpec("Name", text=True, max_len=400, help="What it is called; car/wheel puts it in the bundle car inside this one")


@node("bundle_put", "Combine Bundle", "value", "attribute", inputs=[Socket("bundle", "bundle"), *(Socket(k if k != "bundle" else "inner", k) for k in HOLDS)], outputs=[Socket("bundle", "bundle")],
      params={"name": _PATH}, defaults={"name": "item"}, summary="Put in as {name}")  # fmt: skip
def _put(ctx, inputs, p):
    """Puts a thing in a bundle under a name: a value, geometry, a text, a field, a look or another bundle. With more than one wired in,
    each goes in as name/value, name/geometry and so on. Chain them to carry a whole setup in one wire."""
    things = {k: x for k in HOLDS if (x := inputs[k if k != "bundle" else "inner"]) is not None}
    path = steps(p["name"])
    out = inputs["bundle"]
    for k, x in things.items():
        out = put(out, path if len(things) == 1 else [*path, k], x)
    return {"bundle": Pack(out or {})}


@node("bundle_take", "Separate Bundle", "value", "attribute", inputs=[Socket("bundle", "bundle")],
      outputs=[*(Socket(k if k != "bundle" else "inner", k) for k in HOLDS), Socket("exists", "value"), Socket("bundle", "bundle")],
      params={"name": _PATH, "remove": ParamSpec("Take Out", toggle=True, help="The bundle goes on without it")}, defaults={"name": "item", "remove": False}, summary="Takes {name}")  # fmt: skip
def _take(ctx, inputs, p):
    """Gets a thing out of a bundle by its name. It comes out at the socket of its kind; the others stay empty."""
    path, b = steps(p["name"]), inputs["bundle"]
    x = look_up(b, path)
    out: dict = dict.fromkeys([*(k if k != "bundle" else "inner" for k in HOLDS)])
    if x is not None:
        k = kind_of(x)
        out[k if k != "bundle" else "inner"] = x
    return {**out, "exists": V.const(0.0 if x is None else 1.0, "yes/no"), "bundle": without(b, path) if p["remove"] and b is not None else b}


@node("bundle_join", "Join Bundle", "value", "attribute", inputs=[Socket("bundles", "bundle", multi=True)], outputs=[Socket("bundle", "bundle")], summary="All in one")
def _bundle_join(ctx, inputs, p):
    """Puts bundles together. Where two have the same name, the first one wired in is kept."""
    out = Pack()
    for b in inputs["bundles"]:
        for k, x in (b or {}).items():
            out.setdefault(k, x)
    return {"bundle": out}


@node("bundle_names", "Bundle Item Names", "value", "attribute", inputs=[Socket("bundle", "bundle")], outputs=[Socket("list", "geometry")],
      params={"kind": choice("Type", ("anything", *_KIND.values())), "deep": ParamSpec("Include Nested", toggle=True), "like": ParamSpec("Pattern", text=True, max_len=200, help="wheel* finds wheel_1 and wheel_2; empty for all")},
      defaults={"kind": "anything", "deep": True, "like": ""}, summary="Names of what is in it")  # fmt: skip
def _bundle_names(ctx, inputs, p):
    """A list of what is in a bundle: the names as texts, bundles inside with a / between."""
    from fnmatch import fnmatchcase

    got = _paths(inputs["bundle"] or Pack(), p["deep"])
    want = next((k for k, v in _KIND.items() if v == p["kind"]), None)
    like = p["like"].strip()
    return {"list": listed([n for n, k in got if want in (None, k) and (not like or fnmatchcase(n, like))], "name")}
