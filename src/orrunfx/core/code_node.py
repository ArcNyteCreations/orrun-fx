# SPDX-License-Identifier: GPL-3.0-or-later
"""Code as a value (docs/VALUES.md "Code"): the language of Point Code, for materials and any other value input.

The text is followed step by step and becomes an ordinary formula, so it runs wherever values run (the film renderer, the point
kernels, NumPy), and moving one of its sliders compiles nothing. Blender's Script node runs OSL on the processor only.
"""

from __future__ import annotations

from dataclasses import replace

from . import pointprog as PP
from . import values as V
from .params import ParamSpec
from .value_nodes import In, num, value_node
from .values import Matrix, Value

OUTS = ("out", "out2", "out3")
# what an attribute holds when the code reads it; any other is one number
KNOWN = {"P": 3, "N": 3, "v": 3, "Cd": 3, "glow": 3, "uv": 3, "orient": 4}


def values_of(text: str, given: dict[str, Value], names=OUTS) -> tuple[Value | None, ...]:
    """What the code leaves in ``names``. ``given``: the values it reads as $name."""
    try:
        p = PP.parse(text)
        if p.writes:
            raise PP.ProgramError(f"a value can't change @{p.writes[0]}; set {names[0]} = ... and wire it to Store Named Attribute")
        t = PP.lower(p, {k: KNOWN.get(k, 1) for k in p.reads}, {k: v.size for k, v in given.items()})
    except PP.ProgramError as e:
        raise V.ValueError_(str(e)) from None
    if names[0] not in t.locals:
        raise V.ValueError_(f"the code has to set {names[0]}, like {names[0]} = noise(@P * 5)")

    def ex(ir, now: dict) -> Value:
        op, size, *a = ir
        if op == "num":
            return V.lit(a[0])
        if op == "param":
            return given[a[0]]
        if op == "local":
            return now[a[0]]
        if op == "attr":
            n = a[0]
            return V.attr(n, size, "colour" if n == "Cd" else "", 1.0 if n == "Cd" else (0.0, 0.0, 1.0) if n == "N" else 0.0)
        if op == "global":
            if a[0] not in ("index", "count"):
                raise V.ValueError_(f"wire the Time node into A and read it as $a; code in a value has no {a[0]!r} of its own")
            return V.glob(a[0])
        if op == "comp":
            return ex(a[0], now)[a[1]]
        if op == "powi":
            x = ex(a[0], now)
            out = x
            for _ in range(a[1] - 1):
                out = out * x
            return out
        return Value(op, size, tuple(ex(x, now) for x in a), "yes/no" if op in V._CMP or op == "not" else "")

    def run(body, now: dict) -> dict:
        for s in body:
            if s[0] == "if":
                c = ex(s[1], now)
                yes, no = run(s[2], dict(now)), run(s[3], dict(now))
                now = {k: yes[k] if yes[k] is no[k] else V.where(c, yes[k], no[k]) for k in now}
            else:
                _set, _where, name, part, ir = s
                v = ex(ir, now)
                now[name] = v if part is None else V.vec(*(v if k == part else x for k, x in enumerate(now[name])))
        return now

    end = run(t.body, {})
    return tuple(end.get(k) for k in names)


def _any(k: str, d: float) -> In:
    """A slider for one number; a wire may bring a vector or colour."""
    return replace(num(k.upper(), d, soft=(-10.0, 10.0), help=f"The code reads it as ${k}"), kind="any")


@value_node("value_code", "Expression", {k: _any(k, d) for k, d in
                                   (("a", 5.0), ("b", 0.0), ("c", 0.0), ("d", 0.0))},
            {"code": (ParamSpec("Code", text=True, max_len=PP.MAX_TEXT, help="Sets out, and out2 and out3 if you like. One statement a line. @P, @N, @Cd, "
                                "@uv or any attribute; $a to $d are the inputs. Functions: noise, fbm, curl, rand, mix, fit, smoothstep, length, rotate…"),
                      "out = noise(@P * $a) * 0.5 + 0.5")},
            outs=("value", "second", "third"), texts=("code",), summary="Runs {code}")  # fmt: skip
def _code(S, p, ctx):
    """Your own small code as a value, for a material, a shape or a volume: maths, noise, conditions, up to three results. It runs
    on the graphics card with everything else."""
    if any(isinstance(v, Matrix) for v in S.values()):
        raise V.ValueError_("take a matrix apart before the code reads it")
    out = values_of(str(p["code"]), S)
    zero = V.lit(0.0)
    return tuple(zero if v is None else v.as_("vector") if v.size == 3 and not v.kind else v for v in out)

