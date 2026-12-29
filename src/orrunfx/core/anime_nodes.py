# SPDX-License-Identifier: GPL-3.0-or-later
"""Drawn looks from the 3D scene (docs/CAMERAS.md "The anime look"): two-tone shading, normals fixed for it, drawn lines and held
frames. The method is the one Arc System Works described for Guilty Gear Xrd (Motomura, GDC 2015): hard steps between a lit and a
shadow colour, shading normals set by hand where a real shape shades badly, lines round and inside the shape, and poses that hold
for two or three frames while the camera stays smooth."""

from __future__ import annotations

import math

import numpy as np

from . import nodegraph as _G  # noqa: F401 - first: it loads the node modules in the order they need
from . import looks as L
from . import value_ops as O
from . import value_use as U
from . import values as V
from .geometry import Geometry
from .look_nodes import P, _normal, _unit, look_node, seen, view
from .nodegraph import KEY_EXTRA, RUN_COOKS, RUN_DEPS, GraphError, Socket, node
from .params import ParamSpec
from .value_nodes import choice, colour, free, num, whole
from .values import f, to, vec


def _rgb(label: str, help: str = "") -> ParamSpec:
    return ParamSpec(label, "", 0.0, 1000.0, 0.0, 1.0, 0.01, 3, vector=True, help=help or "Red, green, blue")


def _number(label, unit="", lo=0.0, hi=1e6, soft=(0.0, 1.0), step=0.01, dec=3, help="") -> ParamSpec:
    return ParamSpec(label, unit, lo, hi, soft[0], soft[1], step, dec, help=help)


_STEADY = ParamSpec("Ignore Exposure", toggle=True, help="The picture shows the colors you picked in sunshine and at night; off, the scene's exposure changes them")


# -- two-tone shading -----------------------------------------------------------------------------------------------------------
@look_node("look_cel", "Cel Shading", {
    "colour": colour("Lit Color", (0.9, 0.7, 0.6)), "shade": colour("Shadow Color", (0.55, 0.32, 0.38), "Its own color, not a darker lit one: that is what keeps drawn skin alive"),
    "deep": colour("Deep Shadow", (0.35, 0.2, 0.3)),
    "edge": _unit("Shadow Threshold", 0.5, "Where light turns to shadow: 0.5 is where the surface stands side on to the light, less leaves more of it lit"),
    "soft": num("Edge Softness", 0.01, 0.0, 1.0, (0.0, 0.2), help="0 is a cut, as with ink"),
    "bias": num("Shadow Offset", 0.0, -1.0, 1.0, (-0.5, 0.5), help="Moves the edge place by place: wire a painted mask in, -1 is always in shadow, 1 always lit"),
    "deep_edge": _unit("Deep Shadow Threshold", 0.0, "Where shadow turns to deep shadow; 0 leaves deep shadow out"),
    "normal": _normal(),
    "cast": _unit("Cast Shadows", 1.0, "How much of the shadows other things throw is drawn"),
    "shine": colour("Specular Color", (1.0, 1.0, 1.0)), "shine_size": _unit("Specular Size", 0.0, "0 leaves the shine out"),
    "rim": colour("Rim Color", (1.0, 1.0, 1.0)), "rim_width": _unit("Rim Width", 0.0, "A bright band along the edge; 0 leaves it out"),
    "lamp": whole("Light", 0, 0, 1000, (0, 10), "The light it is drawn for: 0 is the scene's first lamp"),
    "direction": free("vector"),
    "middle": num("Midtone Level", 0.5, 1e-6, soft=(0.05, 5.0), help="How bright counts as half lit, when all lamps count together")},
    {"light": (choice("Light Source", ("one lamp", "a direction", "all lamps"), "One lamp keeps the shape of the shadow steady; a direction is this character's own light"), "one lamp"),
     "way": (ParamSpec("Light Direction", "", -1.0, 1.0, -1.0, 1.0, 0.01, 3, vector=True, help="Towards the light"), (0.4, -0.6, 0.7)),
     "strength": (_number("Strength", soft=(0.0, 2.0), help="Times the colors"), 1.0),
     "steady": (_STEADY, True)}, summary="Two tones, edge at {edge}")  # fmt: skip
def _cel(I, S, p, ctx):
    """Light and shadow as flat colours with a hard edge between them, as in drawn film. The camera sees exactly the colours you
    pick (use the Standard view in Render Settings); to mirrors it looks the same, and to its surroundings it is a matt surface."""
    n = f("normalize", S["normal"])
    if p["light"] == "all lamps":
        r = V.native("look_lamp", 4, (0,), V.const(-1.0), n, V.const(0.5), V.const(0.0))
        b = to(vec(r[0], r[1], r[2]).as_("colour"), 1)
        h, shadow, way = b / (b + S["middle"]), V.const(1.0), n
    else:
        if p["light"] == "a direction":
            way = S["direction"] if S["direction"] is not None else V.const(tuple(map(float, p["way"])), "vector")
            way = f("normalize", way)
            hit = V.native("look_ray", 4, (), P() + n * 1e-3, way, V.const(1.0e4))
            shadow = V.where(hit[3] >= 0.0, 0.0, 1.0)
        else:
            i = S["lamp"]
            if i.op != "const":
                raise V.ValueError_("choose the lamp with the setting; a wire can't change it from place to place")
            k = int(i.args[0][0])
            at = seen(f"lamp{k}_place", 3, (0.0, 0.0, 1.0), "vector")
            way = f("normalize", V.where(seen(f"lamp{k}_sun", 1, 0.0) > 0.5, at, at - P()))
            shadow = V.native("look_lamp", 4, (0,), V.const(float(k)), n, V.const(0.5), V.const(0.0))[3]
        h = f("dot", n, way) * 0.5 + 0.5
        shadow = V.where(shadow > 0.5, 1.0, 1.0 - S["cast"])
    h = h + S["bias"]

    def step(at):
        k = f("max", S["soft"], 1e-5)
        t = O.clamp((h - at + k) / (2.0 * k))
        return t * t * (3.0 - 2.0 * t)

    lit = step(S["edge"]) * shadow
    c = S["shade"]
    if not (S["deep_edge"].op == "const" and not np.any(S["deep_edge"].args[0])):
        c = V.mix(S["deep"], c, V.where(S["deep_edge"] > 0.0, step(S["deep_edge"]), 1.0))
    c = V.mix(c, S["colour"], lit)
    e = view()
    if not (S["shine_size"].op == "const" and not np.any(S["shine_size"].args[0])):
        half = f("dot", n, f("normalize", way + e))
        c = V.mix(c, S["shine"], V.where(half > 1.0 - S["shine_size"] * S["shine_size"] * 0.5, 1.0, 0.0) * lit * V.where(S["shine_size"] > 0.0, 1.0, 0.0))
    if not (S["rim_width"].op == "const" and not np.any(S["rim_width"].args[0])):
        c = V.mix(c, S["rim"], V.where(f("abs", f("dot", n, e)) < S["rim_width"], 1.0, 0.0) * lit)
    drawn = V.where(seen("sh_diffuse", 1, 0.0, "yes/no") > 0.5, 0.0, 1.0)  # what a matt neighbour gets is real light from a matt surface
    return L.Shader([L.Lobe(to(1.0 - drawn, 3), {"base": S["colour"], "roughness": V.const(1.0), "spec_level": V.const(0.0), "n": n})],
                    emit=(c * (drawn * float(p["strength"]) * (seen("film_gain", 1, 1.0) if p["steady"] else 1.0))).as_("colour"))


# -- drawn lines ---------------------------------------------------------------------------------------------------------------
TOGETHER = ("each object", "each look", "same number")


@look_node("look_lines", "Outlines", {}, {
    "colour": (_rgb("Color"), (0.05, 0.02, 0.03)),
    "width": (_number("Width", "px", hi=200.0, soft=(0.0, 8.0), step=0.1, dec=2, help="At a picture 1080 lines high; other sizes scale with it"), 2.5),
    "outline": (ParamSpec("Outline", toggle=True, help="Where it ends against other things"), True),
    "inner": (_number("Min Depth Difference", "m", soft=(0.0, 0.5), help="Where one part stands this far in front of another, as an arm over a body; 0 draws none"), 0.05),
    "crease": (_number("Crease Angle", "°", hi=180.0, soft=(0.0, 180.0), step=1.0, dec=1, help="The angle between two faces that draws a line; 180 draws none"), 60.0),
    "together": (choice("Outline By", TOGETHER, "What counts as one thing: lines are drawn where it ends"), "each object"),
    "number": (ParamSpec("Number", "", 0, 100_000, 0, 20, 1, 0, integer=True, help="For Same Number: everything with it counts as one thing"), 0),
    "steady": (_STEADY, True)},
    shaders=("shader",), summary="{width} px[, round {together}|together]")  # fmt: skip
def _lines(I, S, p, ctx):
    """Ink lines on whatever has this look: round it, along its folds and its sharp edges. They stay the same width near and far,
    and blur with the focus and with movement like everything else."""
    from dataclasses import replace

    return replace(I["shader"] or L.Shader(), lines={k: list(map(float, p[k])) if k == "colour" else p[k] for k in ("colour", "width", "outline", "inner", "crease", "together", "number", "steady")})


# -- which rays see it ---------------------------------------------------------------------------------------------------------------
_RAYS = {"ray_camera": ("Camera", "Seen straight by the camera"), "ray_diffuse": ("Diffuse", "Its color and light on the matt things round it"),
         "ray_glossy": ("Glossy", "Seen in mirrors and shine"), "ray_transmission": ("Transmission", "Seen through glass"),
         "ray_volume": ("Volume Scatter", "Lights the smoke and fog round it"), "ray_shadow": ("Shadow", "Throws a shadow")}


@look_node("look_seen", "Ray Visibility", {}, {
    **{k: (ParamSpec(label, toggle=True, help=help), True) for k, (label, help) in _RAYS.items()},
    "holdout": (ParamSpec("Holdout", toggle=True, help="A hole in the picture where it is, for putting it over another picture"), False),
    "shadow_catcher": (ParamSpec("Shadow Catcher", toggle=True, help="Only the shadow on it shows, for putting the picture over film"), False),
    "lit_by": (ParamSpec("Light Linking", text=True, help="Names of lamps, with commas; empty is all of them, 'not rim' all but that one"), ""),
    "shadows_from": (ParamSpec("Shadow Linking", text=True, help="The lamps it throws a shadow from, written the same way"), "")},
    shaders=("shader",), summary="[Holdout |holdout][Shadow Catcher |shadow_catcher][Light Linking {lit_by}|lit_by]")  # fmt: skip
def _seen_by(I, S, p, ctx):
    """Which rays see whatever has this look. A simulated object has the same settings in the Lens, under Visibility."""
    from dataclasses import replace

    keep = {k: bool(p[k]) for k in _RAYS if not p[k]} | {k: True for k in ("holdout", "shadow_catcher") if p[k]} | {k: str(p[k]) for k in ("lit_by", "shadows_from") if p[k]}
    return replace(I["shader"] or L.Shader(), seen=keep or None)


# -- normals for drawn shading ---------------------------------------------------------------------------------------------------
@node("shading_normals", "Set Mesh Normal", "attribute", "attribute",
      inputs=[Socket("geometry", "geometry"), Socket("from", "geometry"), Socket("where", "value")], outputs=[Socket("geometry", "geometry")],
      params={"how": choice("Mode", ("round", "smooth", "copy", "flat"), "Round: as if it were a ball or an egg. Smooth: evens out small shapes. Copy: from the nearest place on "
                                                                        "the other geometry. Flat: one direction"),
              "amount": ParamSpec("Amount", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2),
              "centre": ParamSpec("Center", "m", -1e6, 1e6, -2.0, 2.0, 0.01, 3, vector=True, help="Moved from the middle of the shape"),
              "passes": ParamSpec("Iterations", "", 1, 500, 1, 50, 1, 0, integer=True, help="Smooth: how far it reaches"),
              "way": ParamSpec("Direction", "", -1.0, 1.0, -1.0, 1.0, 0.01, 3, vector=True, help="Flat: which way it faces")},
      defaults={"how": "round", "amount": 1.0, "centre": (0.0, 0.0, 0.0), "passes": 10, "way": (0.0, -1.0, 0.0)}, summary="{how}, {amount}")  # fmt: skip
def _normals(ctx, inputs, p):
    """Changes how a shape takes light without changing the shape. A face lit as if it were an egg has one clean shadow edge
    in place of a patchy one."""
    g = inputs.get("geometry")
    if g is None or not g.count("point"):
        return {"geometry": g if g is not None else Geometry()}
    x = np.asarray(g.P, float)
    was = np.asarray(U.normals(g, "point"), float)
    if p["how"] == "round":
        lo, hi = x.min(0), x.max(0)
        d = x - 0.5 * (lo + hi) - np.asarray(p["centre"], float)
        new = d / np.maximum(0.5 * (hi - lo), 1e-9) ** 2  # an ellipsoid's own normal
    elif p["how"] == "flat":
        new = np.broadcast_to(np.asarray(p["way"], float), x.shape)
    elif p["how"] == "copy":
        other = inputs.get("from")
        if other is None or not other.count("point"):
            raise GraphError(f"node {ctx.node_id!r}: wire the geometry to copy from into 'from'")
        new = _nearest_normals(other, x)
    else:
        new = _even(g, was, int(p["passes"]))
    k = np.full(len(x), float(p["amount"]))
    if inputs.get("where") is not None:
        k = k * np.clip(np.asarray(U.Here(g, "point", ctx).read(to(inputs["where"], 1))[0], float).reshape(-1), 0.0, 1.0)
    out = (1.0 - k[:, None]) * was + k[:, None] * _unit_rows(new, was)
    g = g.copy()
    for cls in ("vertex", "prim"):
        if g.has_attrib(cls, "N"):
            del g.attribs[cls]["N"]
    g.set_attrib("point", "N", _unit_rows(out, was).astype(np.float32), type="vector")
    return {"geometry": g}


def _unit_rows(v, instead) -> np.ndarray:
    d = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(d > 1e-12, v / np.maximum(d, 1e-12), instead)


def _nearest_normals(g, x: np.ndarray) -> np.ndarray:
    from scipy.spatial import KDTree

    n = np.asarray(U.normals(g, "point"), float)
    near = min(4, g.count("point"))
    d, i = KDTree(np.asarray(g.P, float)).query(x, near)
    d, i = d.reshape(len(x), near), i.reshape(len(x), near)
    w = 1.0 / np.maximum(d, 1e-9) ** 2
    return (n[i] * w[..., None]).sum(1)


def _even(g, n: np.ndarray, passes: int) -> np.ndarray:
    from scipy.sparse import coo_matrix, diags

    start, vp = np.asarray(g.prim_start), np.asarray(g.vertex_point)
    nxt = np.arange(len(vp)) + 1
    last = start[1:][np.diff(start) > 0] - 1
    nxt[last] = start[:-1][np.diff(start) > 0]
    a, b = vp, vp[nxt] if len(vp) else vp
    m = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(len(n), len(n))).tocsr()
    m.data[:] = 1.0
    m = m + diags(np.ones(len(n)))
    m = diags(1.0 / np.asarray(m.sum(1)).reshape(-1)) @ m
    for _ in range(passes):
        n = _unit_rows(m @ n, n)
    return n


# -- held frames ----------------------------------------------------------------------------------------------------------------
def held(frame: float, step: float, start: float = 0.0) -> float:
    """The frame a drawing made every ``step`` frames shows at ``frame``."""
    return start + math.floor((frame - start) / step + 1e-9) * step if step > 0 else frame


@node("hold_frames", "Stepped Animation", "modify", "modify", inputs=[Socket("geometry", "geometry")], outputs=[Socket("geometry", "geometry")],
      params={"step": ParamSpec("Step", "frames", 0.0, 1000.0, 1.0, 6.0, 1.0, 2, help="2 is 'on twos', as most drawn film; 3 on threes; 1 changes nothing"),
              "start": ParamSpec("Offset", "", -1e6, 1e6, 0.0, 100.0, 1.0, 1)},
      defaults={"step": 2.0, "start": 0.0}, time_dependent=True, summary="A new drawing every {step} frames")  # fmt: skip
def _hold(ctx, inputs, p):
    """Shows what comes in as it was at the last drawn frame, so movement goes in steps as in drawn film while the camera stays
    smooth. Key the step to change the rhythm. Simulated things and characters have the same setting in the Lens (Stepped Animation)."""
    return {"geometry": inputs.get("geometry")}  # (at the frame it is asked for: _hold_cook asks at the held one)


def _held_run(run, node_id: str):
    p = run.params_of(node_id)
    return run.fork(frame=held(float(run.frame), float(p["step"]), float(p["start"])))


def _hold_cook(run, node_id: str, value_of):
    links = run.incoming(node_id, "geometry")
    if not links:
        return {"geometry": Geometry()}
    from .instances import real

    r = _held_run(run, node_id)
    out = real(r.value(links[0]["from"])[links[0]["out"]])
    run.res.cooked.extend(k for k in r.res.cooked if k not in run.res.cooked)
    return {"geometry": out}


RUN_COOKS["hold_frames"] = _hold_cook
RUN_DEPS["hold_frames"] = lambda run, node_id: []


def _hold_key(run, node_id: str) -> str:
    links = run.incoming(node_id, "geometry")
    return _held_run(run, node_id).key(links[0]["from"]) if links else ""


KEY_EXTRA["hold_frames"] = _hold_key

__all__ = ["TOGETHER", "held"]
