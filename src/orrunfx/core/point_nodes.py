# SPDX-License-Identifier: GPL-3.0-or-later
"""Point nodes that run as point code (docs/EFFECTS.md): Point Code, Point Noise, Point Math, Point Remap, Turbulence,
Particle Streaks, and version 2 of Step Particles, Particle Source, Particle Kill, Point Force, Vortex and Drag. A chain of
them becomes one GPU kernel (``core/gpupoints.py``); without a graphics card the same code runs in NumPy."""

from __future__ import annotations

import math

import numpy as np

from . import gas_nodes as GN
from . import gpupoints as GP
from . import particle_nodes as PN
from .geometry import Geometry, GeometryError
from .nodegraph import NODE_VERSIONS, GraphError, Socket, node
from .params import ParamSpec
from .pointprog import MAX_TEXT, ProgramError

GEO_IN = Socket("geometry", "geometry")
GEO_OUT = Socket("geometry", "geometry")
_GROUP = PN._GROUP
_SEED = ParamSpec("Seed", "", 0, 1_000_000, 0, 100, 1, 0, integer=True, help="Another random set")


def _need(ctx, inputs) -> Geometry:
    g = inputs.get("geometry")
    if g is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into 'geometry'")
    return g


def _mask(g: Geometry, group: str):
    """The group field as :func:`gpupoints.apply` takes it: None for all, a group's name, or a mask."""
    group = group.strip()
    if GN.has_gas(g):
        return PN.targets(g, group)
    if not group:
        return None
    if group in g.groups["point"]:
        return group
    try:
        return g.select("point", group)
    except KeyError:
        raise GeometryError(f"no point group {group!r}") from None


def run(ctx, g: Geometry, code: str, group: str = "", **params) -> Geometry:
    try:
        return GP.apply(g, code, ctx, _mask(g, group), **params)
    except ProgramError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


def _name(ctx, text: str, what: str) -> str:
    n = text.strip().removeprefix("@")
    if not n.isidentifier() or len(n) > 64:
        raise GraphError(f"node {ctx.node_id!r}: {what} must be an attribute's name, like Cd or pscale; got {text!r}")
    return n


@node("point_code", "Point Code", "attribute", "attribute", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"code": ParamSpec("Code", text=True, max_len=MAX_TEXT,
                                help="One statement a line. @P, @v, @Cd, @pscale… are the point's attributes; a new @name makes "
                                     "one. time, frame, dt, index, count. Functions: noise, fbm, curl, rand, mix, fit, "
                                     "smoothstep, length, normalize, rotate, temperature…"),
              **{k: ParamSpec(k.upper(), "", -1e9, 1e9, -10.0, 10.0, 0.01, 4, help=f"A slider the code reads as ${k}")
                 for k in "abcd"},
              "group": _GROUP},
      defaults={"code": "@P.z += $a * sin(@P.x * 6 + time * 2)", "a": 0.1, "b": 0.0, "c": 0.0, "d": 0.0, "group": ""},
      time_dependent=True, summary="Runs {code}")  # fmt: skip
def _point_code(ctx, inputs, p):
    """Runs your own small code on every point, on the graphics card: change positions, colours, speeds or any attribute
    with maths, noise and conditions. Chains of point nodes run as one program."""
    g = _need(ctx, inputs)
    return {"geometry": run(ctx, g, str(p["code"]), p["group"], **{k: p[k] for k in "abcd" if f"${k}" in str(p["code"])})}


_NOISES = ("value", "vector", "swirl")
_HOW = ("add", "multiply", "set")


@node("point_noise", "Point Noise", "attribute", "attribute", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"attribute": ParamSpec("Attribute", text=True, max_len=64, help="What it changes: P, v, Cd, pscale, or a new name"),
              "kind": ParamSpec("Noise", choices=_NOISES, help="value: one number, vector: three, swirl: flowing whirls that "
                                                               "never pile up"),
              "how": ParamSpec("How", choices=_HOW, help="Added to the attribute, times it (1 + noise), or in its place"),
              "strength": ParamSpec("Strength", "", -1e6, 1e6, -2.0, 2.0, 0.01, 3, help="How much"),
              "size": ParamSpec("Size", "m", 1e-6, 1e6, 0.01, 5.0, 0.01, 3, help="Size of the largest bumps"),
              "speed": ParamSpec("Change speed", "", 0.0, 1000.0, 0.0, 5.0, 0.05, 2, help="How fast it turns into another pattern"),
              "octaves": ParamSpec("Detail", "", 1, 8, 1, 8, 1, 0, integer=True, help="Finer and finer bumps on top"),
              "seed": _SEED, "group": _GROUP},
      defaults={"attribute": "P", "kind": "vector", "how": "add", "strength": 0.1, "size": 0.5, "speed": 0.0, "octaves": 2,
                "seed": 0, "group": ""},
      time_dependent=True, summary="{how} {kind} noise, {size} wide, on {attribute}")  # fmt: skip
def _point_noise(ctx, inputs, p):
    """Smooth random variation over space and time for any attribute: ripples on positions, uneven colours and sizes,
    wandering speeds."""
    g = _need(ctx, inputs)
    a = _name(ctx, p["attribute"], "Attribute")
    at = "q = @P / $size\nt = time * $speed\n"
    if p["kind"] == "swirl":
        val = "curl(q, t, $octaves, $seed)"
    elif p["kind"] == "vector":
        val = "vec(fbm(q, t, $octaves, $seed), fbm(q, t, $octaves, $seed + 101), fbm(q, t, $octaves, $seed + 202))"
    else:
        val = "fbm(q, t, $octaves, $seed)"
    there = g.has_attrib("point", a)
    if not there and p["how"] != "set" and a not in ("v", "glow", "Cd"):
        raise GraphError(f"node {ctx.node_id!r}: the points have no {a} to change; choose 'set' to make it")
    code = {"add": f"@{a} += $strength * {val}", "multiply": f"@{a} *= 1 + $strength * {val}", "set": f"@{a} = $strength * {val}"}
    return {"geometry": run(ctx, g, at + code[p["how"]], p["group"], **{k: p[k] for k in ("size", "speed", "octaves", "seed", "strength")})}


_OPS = {"add": "x + y", "subtract": "x - y", "multiply": "x * y", "divide": "x / y", "power": "pow(x, y)", "minimum": "min(x, y)",
        "maximum": "max(x, y)", "wrap": "mod(x, y)", "set": "y", "length": "length(x)", "normalize": "normalize(x)",
        "absolute": "abs(x)", "sine": "sin(x * y)", "floor": "floor(x)", "random": "rand(x, y)"}  # fmt: skip


@node("point_math", "Point Math", "attribute", "attribute", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"attribute": ParamSpec("Attribute", text=True, max_len=64, help="What goes in: P, v, Cd, pscale, age…"),
              "operation": ParamSpec("Operation", choices=tuple(_OPS), help="What is done with it"),
              "value": ParamSpec("Value", "", -1e9, 1e9, -10.0, 10.0, 0.01, 4, help="The other number"),
              "other": ParamSpec("Or attribute", text=True, max_len=64, help="Use this attribute instead of the number"),
              "result": ParamSpec("Result", text=True, max_len=64, help="Where it goes (empty: back into the attribute)"),
              "group": _GROUP},
      defaults={"attribute": "pscale", "operation": "multiply", "value": 1.0, "other": "", "result": "", "group": ""},
      summary="{attribute} {operation} {value}")  # fmt: skip
def _point_math(ctx, inputs, p):
    """One sum on an attribute of every point: its value and a number, or its value and another attribute."""
    a = _name(ctx, p["attribute"], "Attribute")
    y = f"@{_name(ctx, p['other'], 'Or attribute')}" if p["other"].strip() else "$value"
    to = _name(ctx, p["result"], "Result") if p["result"].strip() else a
    code = f"x = @{a}\ny = {y}\n@{to} = {_OPS[p['operation']]}"
    return {"geometry": run(ctx, _need(ctx, inputs), code, p["group"], **({"value": p["value"]} if y == "$value" else {}))}


@node("point_remap", "Point Remap", "attribute", "attribute", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"source": ParamSpec("From", text=True, max_len=64, help="Attribute that decides: age, u, a noise… (a vector: its length)"),
              "low": ParamSpec("Low", "", -1e9, 1e9, -10.0, 10.0, 0.01, 4, help="This value gives the first result"),
              "high": ParamSpec("High", "", -1e9, 1e9, -10.0, 10.0, 0.01, 4, help="This value gives the last"),
              "result": ParamSpec("To", text=True, max_len=64, help="Attribute that is written: Cd, glow, pscale…"),
              "first": ParamSpec("At low", "", -1e9, 1e9, 0.0, 1.0, 0.01, 4, vector=True, help="Result at Low"),
              "middle": ParamSpec("Halfway", "", -1e9, 1e9, 0.0, 1.0, 0.01, 4, vector=True, help="Result in the middle"),
              "last": ParamSpec("At high", "", -1e9, 1e9, 0.0, 1.0, 0.01, 4, vector=True, help="Result at High"),
              "strength": ParamSpec("Times", "", -1e9, 1e9, 0.0, 100.0, 0.1, 3, help="The result is multiplied by this (glow: how bright)"),
              "group": _GROUP},
      defaults={"source": "age", "low": 0.0, "high": 1.0, "result": "Cd", "first": (1.0, 0.9, 0.6), "middle": (1.0, 0.35, 0.05),
                "last": (0.2, 0.02, 0.0), "strength": 1.0, "group": ""},
      summary="{result} from {source}, {low} to {high}")  # fmt: skip
def _point_remap(ctx, inputs, p):
    """Turns one attribute into another along a ramp of three values: colour by age, size by distance, glow by noise. For
    an attribute with one number the first of each three is used."""
    g = _need(ctx, inputs)
    s, to = _name(ctx, p["source"], "From"), _name(ctx, p["result"], "To")
    if not g.has_attrib("point", s) and s not in ("age", "v"):
        raise GraphError(f"node {ctx.node_id!r}: the points have no attribute {s}")
    x = f"length(@{s})" if g.has_attrib("point", s) and GP.size_of(GP.raw(g, s)) > 1 else f"@{s}"
    one = GP.size_of(GP.raw(g, to)) == 1 if g.has_attrib("point", to) else to in ("pscale", "energy", "life", "age", "mass")
    c = ".x" if one else ""
    code = (f"t = fit({x}, $low, $high, 0, 2)\n"
            f"r = mix(mix($first, $middle, min(t, 1)), $last, max(t - 1, 0)) * $strength\n@{to} = r{c}")  # fmt: skip
    return {"geometry": run(ctx, g, code, p["group"], **{k: p[k] for k in ("low", "high", "first", "middle", "last", "strength")})}


@node("force_turbulence", "Turbulence", "particles", "geometry", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"strength": ParamSpec("Strength", "m/s", 0.0, 1e6, 0.0, 10.0, 0.05, 2, help="Speed of the swirls"),
              "size": ParamSpec("Size", "m", 1e-6, 1e6, 0.05, 5.0, 0.01, 3, help="Size of the largest swirls"),
              "grip": ParamSpec("Grip", "1/s", 0.0, 1e4, 0.0, 30.0, 0.1, 2, help="How fast particles take the swirls' speed"),
              "octaves": ParamSpec("Detail", "", 1, 8, 1, 6, 1, 0, integer=True, help="Finer swirls on top"),
              "speed": ParamSpec("Change speed", "", 0.0, 1000.0, 0.0, 5.0, 0.05, 2, help="How fast the swirls turn into others"),
              "drift": ParamSpec("Drift", "m/s", -1e5, 1e5, -5.0, 5.0, 0.05, 2, vector=True, help="The whole pattern moves"),
              "seed": _SEED, "group": _GROUP},
      defaults={"strength": 1.5, "size": 0.6, "grip": 3.0, "octaves": 3, "speed": 0.5, "drift": (0.0, 0.0, 0.0), "seed": 0,
                "group": ""},
      time_dependent=True, summary="Swirls of {size} at {strength}")  # fmt: skip
def _force_turbulence(ctx, inputs, p):
    """Swirling air with detail at every size, the look of sparks, embers and magic dust. The swirls never squeeze particles
    together."""
    code = ("air = $strength * curl((@P - $drift * time) / $size, time * $speed, $octaves, $seed)\n"
            "@v += (air - @v) * (1 - exp(-$grip * dt))")  # fmt: skip
    return {"geometry": run(ctx, _need(ctx, inputs), code, p["group"],
                            **{k: p[k] for k in ("strength", "size", "grip", "octaves", "speed", "drift", "seed")})}


# -- version 2 of shipped nodes: the same, as point code ---------------------------------------------------------
def _again(name: str):
    """Register the next version of ``name`` with the same sockets, settings and help."""
    v = max(NODE_VERSIONS[name])
    t = NODE_VERSIONS[name][v]
    return node(name, t.label, t.category, t.cls, inputs=t.inputs, outputs=t.outputs, params=t.params, defaults=t.defaults, help=t.help,
                time_dependent=t.time_dependent, version=v + 1, upgrade=dict)


@_again("particle_step")
def _particle_step(ctx, inputs, p):
    g = _need(ctx, inputs)
    if GN.has_gas(g):
        return NODE_VERSIONS["particle_step"][1].cook(ctx, inputs, p)
    age = "\n@age += dt" if g.has_attrib("point", "age") else ""
    return {"geometry": run(ctx, g, "@v = (@v + $gravity * dt) * exp(-$drag * dt)\n@P += @v * dt" + age, gravity=p["gravity"], drag=p["drag"])}


@_again("force_drag")
def _force_drag(ctx, inputs, p):
    g = _need(ctx, inputs)
    if GN.has_gas(g):
        return PN._force_drag(ctx, inputs, p)
    return {"geometry": run(ctx, g, "@v = $air + (@v - $air) * exp(-$rate * dt)", p["group"], air=p["air"], rate=p["rate"])}


_FALL = "f = where($radius > 0, (1 - min(d / $radius, 1) ** 2) ** 2, 1)\n"


@_again("force_point")
def _force_point(ctx, inputs, p):
    g = _need(ctx, inputs)
    if GN.has_gas(g):
        return PN._force_point(ctx, inputs, p)
    code = "r = $position - @P\nd = length(r)\n" + _FALL + "@v += normalize(r) * (f * $strength * dt)"
    return {"geometry": run(ctx, g, code, p["group"], **{k: p[k] for k in ("position", "strength", "radius")})}


@_again("force_vortex")
def _force_vortex(ctx, inputs, p):
    g = _need(ctx, inputs)
    if GN.has_gas(g):
        return PN._force_vortex(ctx, inputs, p)
    ax = np.asarray(p["axis"], float)
    if np.linalg.norm(ax) < 1e-9:
        raise GeometryError("the vortex needs an axis")
    code = ("r = @P - $position\nr = r - dot(r, $axis) * $axis\nd = length(r)\nout = normalize(r)\nround_ = cross($axis, out)\n" + _FALL +
            "spin = dot($drag * ($swirl * round_ - @v), round_) * round_\n@v += f * (spin - $pull * out + $lift * $axis) * dt")  # fmt: skip
    return {"geometry": run(ctx, g, code, p["group"], axis=ax / np.linalg.norm(ax),
                            **{k: p[k] for k in ("position", "swirl", "pull", "lift", "radius", "drag")})}


MANY = 2_000  # new particles in a step from which they are made by point code (whatever the machine: another random set)
_BALL = """a = rand3(index, $s)
z = 2 * a.x - 1
q = sqrt(max(0, 1 - z * z))
n = vec(q * cos(tau * a.y), q * sin(tau * a.y), z)
@P = $center + n * ($radius * a.z ** (1 / 3))
b = rand3(index, $s + 1)
w = 2 * b.x - 1
q = sqrt(max(0, 1 - w * w))
@v = $velocity + $normal_speed * n + vec(q * cos(tau * b.y), q * sin(tau * b.y), w) * ($spread * b.z)
@life = max(0, $life + $life_spread * (2 * rand(index, $s + 2) - 1))
@age = 0
@pscale = $size"""


def _many(ctx, g: Geometry, n: int, p) -> Geometry:
    """``n`` new particles in a ball, made where the others are."""
    first = int(g.detail("next_id")) if "next_id" in g.attribs["detail"] else 0
    new = Geometry.from_points(np.zeros((n, 3)))
    s = int(PN._seed("source", int(p["seed"]), ctx.node_id, round(float(ctx.time) * 1e6)).integers(1 << 22))
    new = run(ctx, new, _BALL, s=s, **{k: p[k] for k in ("center", "radius", "velocity", "normal_speed", "spread", "life", "life_spread", "size")})
    new.set_attrib("point", "id", np.arange(first, first + n, dtype=np.int64), type="int")  # (past what 32-bit numbers count)
    new.set_group("point", "particles", np.ones(n, dtype=bool))
    new.set_attrib("detail", "next_id", [first + n], type="int")
    return new


@_again("particle_source")
def _particle_source(ctx, inputs, p):
    g = inputs.get("geometry")
    em = inputs.get("emitter")
    n = PN._emit_count(float(p["rate"]), float(ctx.time), float(ctx.step))
    many = MANY <= n <= PN.MAX_EMIT and (em is None or not em.count("point"))
    if many and (g is None or not (g.count("point") or g.count("prim"))):
        g = g or Geometry()
        return {"geometry": PN._keep_detail(g, _many(ctx, g, n, p))}
    if g is None or not g.count("point") or g.count("prim"):
        return PN._particle_source(ctx, inputs, p)
    # the new ones alone, made as before, then added to the others where those are
    first = int(g.detail("next_id")) if "next_id" in g.attribs["detail"] else 0
    seen = Geometry()
    seen.set_attrib("detail", "next_id", [first], type="int")
    new = _many(ctx, seen, n, p) if many else PN._particle_source(ctx, {**inputs, "geometry": seen}, p)["geometry"]
    if not new.count("point"):
        return {"geometry": g}
    if g.count("point") + new.count("point") > PN.MAX_PARTICLES:
        raise GeometryError(f"more than {PN.MAX_PARTICLES:,} points; kill old particles (Particle Kill) or lower the rate")
    out = GP.join(g, new)
    if out is None:
        out = Geometry.merge([g, new])
    out.set_attrib("detail", "next_id", [int(new.detail("next_id"))], type="int")
    return {"geometry": out}


@_again("particle_kill")
def _particle_kill(ctx, inputs, p):
    g = _need(ctx, inputs)
    if not g.count("point"):
        return {"geometry": g}
    if GN.has_gas(g):
        return PN._particle_kill(ctx, inputs, p)
    has = g.attribs["point"]
    why = ["@dead_ = 0"]
    kw = {}
    if p["old"] and "age" in has and "life" in has:
        # ages add up in 32 bits, so a hundredth of a step early counts as reached
        why.append("if @life > 0 and @age + 0.01 * dt >= @life: @dead_ = 1")
    if p["on_hit"] and "hit" in has:
        why.append("if @hit != 0: @dead_ = 1")
    if p["outside"]:
        why.append("o = abs(@P - $center) - $size / 2\nif max(o.x, max(o.y, o.z)) > 0: @dead_ = 1")
        kw.update(center=p["center"], size=p["size"])
    if float(p["chance"]) > 0:
        who = "@id" if "id" in has else "index"
        why.append(f"if rand(vec({who}, time), $seed) < $odds: @dead_ = 1")
        kw.update(seed=p["seed"], odds=1.0 - math.exp(-float(p["chance"]) * float(ctx.step)))
    if len(why) == 1:
        return {"geometry": g}
    try:
        return {"geometry": GP.kill(g, "\n".join(why), ctx, _mask(g, p["group"]), **kw)}
    except ProgramError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


@node("particle_streaks", "Particle Streaks", "particles", "geometry", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"length": ParamSpec("Length", "s", 0.0, 1e4, 0.0, 0.5, 0.005, 3, help="Each streak covers this much of its flight"),
              "points": ParamSpec("Points", "", 2, 64, 2, 16, 1, 0, integer=True, help="Points along each streak"),
              "bend": ParamSpec("Fall", "m/s²", -1e3, 1e3, -20.0, 20.0, 0.1, 2, vector=True,
                                help="The pull that bends their paths (gravity: 0 0 -9.81), so the streaks bend with them"),
              "taper": ParamSpec("Taper", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2, help="How thin and dim the tail gets"),
              "group": _GROUP},
      defaults={"length": 0.05, "points": 4, "bend": (0.0, 0.0, 0.0), "taper": 1.0, "group": ""},
      summary="Streaks {length} long")  # fmt: skip
def _particle_streaks(ctx, inputs, p):
    """Turns flying particles into streaks of light behind them: a curve each, from where it is back along its path. Their
    colour, glow and size come along and fade to the tail."""
    g = _need(ctx, inputs)
    m = PN.targets(g, p["group"])
    n, k = int(m.sum()), int(p["points"])
    if n * k > PN.MAX_PARTICLES:
        raise GeometryError(f"{n:,} streaks of {k} points are too many")
    if not n:
        return {"geometry": Geometry()}
    v = PN._velocity(g)[m]
    s = np.linspace(0.0, 1.0, k)
    t = float(p["length"]) * s
    if g.has_attrib("point", "age"):  # never from before it was made
        t = np.minimum(t[None], np.maximum(np.asarray(g.read("point", "age"))[m], 1e-4)[:, None])
    else:
        t = np.broadcast_to(t, (n, k))
    P = np.asarray(g.P)[m][:, None] - v[:, None] * t[..., None] + 0.5 * np.asarray(p["bend"], float) * (t**2)[..., None]
    out = Geometry.from_polys(P.reshape(-1, 3), np.arange(n * k).reshape(n, k), closed=False)
    fade = 1.0 - float(p["taper"]) * s
    for name in g.attribs["point"]:
        if name in ("P", "voxel", "vel"):
            continue
        a = np.repeat(np.asarray(g.read("point", name))[m], k, axis=0)
        if name in ("pscale", "glow"):
            f = np.tile(np.maximum(fade, 0.02 if name == "pscale" else 0.0), n)
            a = a * (f if a.ndim == 1 else f[:, None])
        out.attribs["point"][name] = a
    out.set_attrib("point", "u", np.tile(s, n))
    return {"geometry": out}


def _register_parallel() -> None:
    from .evaluator import parallel_safe

    for k in ("point_code", "point_noise", "point_math", "point_remap", "force_turbulence", "particle_streaks", "particle_step"):
        parallel_safe(k)  # (the GPU is behind one lock: gpupoints._LOCK)


_register_parallel()
