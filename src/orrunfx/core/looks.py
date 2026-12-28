# SPDX-License-Identifier: GPL-3.0-or-later
"""Looks made of nodes (docs/VALUES.md "Materials"): what a ``shader`` wire carries.

A :class:`Shader` is a list of lobes, each with a weight, beside the light the surface gives and the light it lets through.
Mix and Add only change weights, so any graph ends as one list, and the film renderer picks one lobe a hit. A lobe is a set
of the Principled surface's settings, each a :class:`~orrunfx.core.values.Value`.

:func:`dump` writes a look as text, so geometry can carry it like any attribute and caches can keep it."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace

from . import pointprog as PP
from . import values as V
from .values import Value

# the Principled settings a lobe may set (orrunrender principled.slang PMat), one number each
NUMBERS = ("metallic", "roughness", "ior", "spec_level", "transmission", "coat_w", "coat_rough", "coat_ior", "sheen_w", "sheen_rough", "thin",
           "diff_rough", "aniso", "coat_aniso", "coat_dark", "tf_w", "tf_thick", "tf_ior", "disp_vd", "opbr")  # fmt: skip
THREES = ("base", "spec", "coat", "sheen", "n", "radius", "axis", "absorb")
MODES = {"": 0, "refraction": 1, "toon": 2, "toon_glossy": 3, "translucent": 4}
MOST_LOBES = 24
ATTR = "look"  # the prim attribute that says which look a face has; its text is in the detail attribute look_<name>
MOST_TEXT = 4_000_000


@dataclass
class Lobe:
    weight: Value  # 3 numbers
    has: dict[str, Value] = field(default_factory=dict)  # of NUMBERS, THREES and "sss"
    mode: str = ""

    def times(self, k: Value) -> Lobe:
        return replace(self, weight=V.to(self.weight * k, 3))


@dataclass
class Shader:
    lobes: list[Lobe] = field(default_factory=list)
    emit: Value | None = None  # the light it gives, 3 numbers
    through: Value | None = None  # the light that passes, 3 numbers
    volume: dict[str, Value] | None = None  # density, colour, absorb, emission, anisotropy of what fills it
    outs: dict[str, Value] = field(default_factory=dict)  # values for passes of their own (AOV Output)
    hole: Value | None = None  # how much of a hole in the picture it is, 1 number (Holdout)
    lines: dict | None = None  # lines drawn round and inside it (core/anime_nodes.py Outlines): plain settings
    seen: dict | None = None  # which rays see it (core/anime_nodes.py Ray Visibility): plain settings, named as an object's

    def times(self, k: Value) -> Shader:
        by = lambda v: None if v is None else V.to(v * k, 3)  # noqa: E731
        vol = None if self.volume is None else {**self.volume, "density": self.volume["density"] * V.to(k, 1)}
        return replace(self, lobes=[x.times(k) for x in self.lobes], emit=by(self.emit), through=by(self.through), volume=vol,
                       hole=None if self.hole is None else V.to(self.hole * V.to(k, 1), 1))


def add(a: Shader | None, b: Shader | None) -> Shader:
    """Both at once: all the light of one and of the other."""
    if a is None or b is None:
        return a or b or Shader()
    plus = lambda x, y: y if x is None else x if y is None else x + y  # noqa: E731
    lobes = a.lobes + b.lobes
    if len(lobes) > MOST_LOBES:
        raise V.ValueError_(f"a look can have at most {MOST_LOBES} lobes; this one would have {len(lobes)}")
    vol = a.volume or b.volume
    if a.volume and b.volume:
        d = a.volume["density"] + b.volume["density"]
        t = b.volume["density"] / d
        vol = {k: d if k == "density" else V.mix(a.volume[k], b.volume[k], t) for k in a.volume}
    return Shader(lobes, plus(a.emit, b.emit), plus(a.through, b.through), vol, {**a.outs, **b.outs}, plus(a.hole, b.hole), a.lines or b.lines,
                  {**a.seen, **b.seen} if a.seen and b.seen else a.seen or b.seen)


def mix(a: Shader | None, b: Shader | None, t: Value) -> Shader:
    """``a`` where ``t`` is 0, ``b`` where it is 1. A side with nothing in it is black, as in Blender."""
    t = V.f("clamp", V.to(t, 1), 0.0, 1.0)
    return add((a or Shader()).times(1.0 - t), (b or Shader()).times(t))


# -- text ------------------------------------------------------------------------------------------------------------------------
_OPS = {"num", "const", "attr", "global", "table", "image", "comp", "native", "call", "vec", "where", "neg", "not", "+", "-", "*", "/", "<", "<=", ">", ">=",
        "==", "!=", "and", "or", *PP.FUNCS}  # fmt: skip


def _stand_in(v: Value) -> Value | None:
    if v.op != "attr" or v.args[0].isidentifier():
        return None
    d = v.args[1]
    return V.to(d, v.size).as_(v.kind) if isinstance(d, Value) else V.const(d, v.kind)


def dump_values(roots: dict[str, Value]) -> dict:
    roots = dict(sorted(roots.items()))  # the same values in the same order, however the caller made them
    if not all(n.isidentifier() for n in V.attrs_of(list(roots.values()))):  # inputs of a function that nobody filled in are what they stand for
        roots = dict(zip(roots, V.rebuilt(list(roots.values()), _stand_in), strict=True))
    steps = V.order(list(roots.values()))
    at = {id(v): k for k, v in enumerate(steps)}
    rows = []
    for v in steps:
        if v.op == "host":
            raise V.ValueError_("a value in this look reads whole geometry; put it on the geometry with Store Named Attribute and read it with Attribute")
        args = [{"r": at[id(a)]} if isinstance(a, Value) else list(a) if hasattr(a, "__len__") and not isinstance(a, str) else a for a in v.args]
        rows.append([v.op, v.size, args, v.kind])
    return {"steps": rows, "roots": {k: at[id(v)] for k, v in roots.items()}}


def load_values(d: dict) -> dict[str, Value]:
    steps: list[Value] = []
    for op, size, args, kind in d["steps"]:
        if op not in _OPS or size not in (1, 2, 3, 4):
            raise V.ValueError_(f"this look has a step this version doesn't know: {op!r}")
        a = [steps[x["r"]] if isinstance(x, dict) else tuple(x) if isinstance(x, list) else x for x in args]
        name = a[0] if op in ("attr", "global", "native", "call") else None
        if (name is not None and not str(name).isidentifier() or op == "native" and name not in PP.NATIVE or op == "call" and name not in PP.DEFINED
                or op == "global" and name not in PP.GLOBALS):  # fmt: skip
            raise V.ValueError_(f"this look has a step this version doesn't know: {op} {name!r}")
        steps.append(Value(op, int(size), tuple(a), str(kind)))
    return {k: steps[i] for k, i in d["roots"].items()}


def dump(s: Shader, **more) -> str:
    """The look as text; the same look gives the same text."""
    roots: dict[str, Value] = {}
    lobes = []
    for i, x in enumerate(s.lobes):
        roots |= {f"l{i}.weight": x.weight, **{f"l{i}.{k}": v for k, v in x.has.items()}}
        lobes.append([x.mode, sorted(x.has)])
    for k in ("emit", "through", "hole"):
        if getattr(s, k) is not None:
            roots[k] = getattr(s, k)
    for k in ("volume", "outs"):
        roots |= {f"{k}.{n}": v for n, v in (getattr(s, k) or {}).items()}
    more = {**{k: getattr(s, k) for k in ("lines", "seen") if getattr(s, k)}, **more}
    text = json.dumps({"v": 1, "lobes": lobes, "volume": sorted(s.volume) if s.volume else None, "outs": sorted(s.outs), **more, **dump_values(roots)},
                      sort_keys=True, separators=(",", ":"))  # fmt: skip
    if len(text) > MOST_TEXT:
        raise V.ValueError_("this look is too large")
    return text


def load(text: str) -> tuple[Shader, dict]:
    """The look and what else its text says (:func:`dump`'s ``more``)."""
    d = json.loads(text)
    if d.get("v") != 1:
        raise V.ValueError_("this look was made by a newer version")
    r = load_values(d)
    lobes = [Lobe(r[f"l{i}.weight"], {k: r[f"l{i}.{k}"] for k in has}, mode) for i, (mode, has) in enumerate(d["lobes"])]
    s = Shader(lobes, r.get("emit"), r.get("through"), {k: r[f"volume.{k}"] for k in d["volume"]} if d["volume"] else None,
               {k: r[f"outs.{k}"] for k in d["outs"]}, r.get("hole"), d.get("lines"), d.get("seen"))  # fmt: skip
    return s, {k: v for k, v in d.items() if k not in ("v", "lobes", "volume", "outs", "steps", "roots", "lines", "seen")}


def name_of(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def seen_colour(s: Shader) -> Value:
    """About what colour the look has in plain light: what the Solid view and the live view show."""
    out = V.const((0.0, 0.0, 0.0), "colour")
    for x in s.lobes:
        base = x.has.get("base", V.const((0.8, 0.8, 0.8), "colour"))
        out = out + x.weight * base
    if s.emit is not None:
        out = out + s.emit
    return V.f("clamp", out, 0.0, 1.0).as_("colour")
