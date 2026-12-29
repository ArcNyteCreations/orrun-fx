# SPDX-License-Identifier: GPL-3.0-or-later
"""Material nodes (docs/VALUES.md "Materials"): lobes, mixing, what a surface knows about the ray that met it, and the node
that puts a look on geometry.

What only a renderer can know (where the ray came from, how open a corner is) is read as attributes named ``sh_...``,
``cam_...`` and ``obj_...``, or asked for with the ``look_...`` natives; render/look_code.py says where each comes from. In
NumPy they have the plain answer: seen straight on, from the front, with nothing near."""

from __future__ import annotations

import numpy as np

from . import instances
from . import looks as L
from . import pointprog as PP
from . import value_nodes as VN
from . import value_ops as O
from . import value_use as U
from . import values as V
from .nodegraph import GraphError, Socket, node
from .params import ParamSpec
from .value_nodes import choice, colour, free, num, place, value_node, whole
from .values import Value, f, to, vec

F = np.float32
N = lambda: V.attr("N", 3, "vector", (0.0, 0.0, 1.0))  # noqa: E731
P = lambda: V.attr("P", 3, "vector")  # noqa: E731
_normal = lambda: free("vector", N)  # noqa: E731


def seen(name: str, size: int = 1, default=0.0, kind: str = "") -> Value:
    return V.attr(name, size, kind, default)


def view() -> Value:
    """The way to the eye, or to wherever the ray came from."""
    return seen("sh_view", 3, N(), "vector")


PP.NATIVE["look_ao"] = PP.Native(lambda i, n, far: np.ones(len(n), F), lambda i, *a: f"mg_ao(s, {i[0]}, {i[1]}, {', '.join(a)})")
PP.NATIVE["look_bevel"] = PP.Native(lambda i, n, r: n, lambda i, *a: f"mg_bevel(s, {i[0]}, {', '.join(a)})")
PP.NATIVE["look_ray"] = PP.Native(lambda i, p, d, far: np.tile(np.array([0, 0, 0, -1], F), (len(p), 1)), lambda i, *a: f"mg_ray4(s, {', '.join(a)})")
PP.NATIVE["look_lamp"] = PP.Native(
    lambda i, which, n, rough, soft: np.ones((len(n), 4), F),
    lambda i, which, n, rough, soft: f"mg_lamp(s, MG_LAMPS + 1, int(R.g_mg_u[MG_LAMPS]), int({which}), {i[0]}, {n}, {rough}, {soft})")  # fmt: skip
RAYS = ("look_ao", "look_bevel", "look_ray", "look_lamp")


def look_node(name: str, label: str, sockets: dict | None = None, options: dict | None = None, shaders=(), summary="", **kw):
    """Register a node that gives a ``shader``: ``fn(I, S, p, ctx)`` with ``I`` the shaders wired in."""
    sockets, options = sockets or {}, options or {}
    params = {k: s for k, (s, _d) in options.items()} | {k: s.spec for k, s in sockets.items() if s.spec is not None}
    defaults = {k: d for k, (_s, d) in options.items()} | {k: s.default for k, s in sockets.items() if s.spec is not None}

    def register(fn):
        def cook(ctx, inputs, p):
            try:
                return {"shader": fn({k: inputs.get(k) for k in shaders}, VN.read_inputs(ctx, sockets, inputs, p), p, ctx)}
            except V.ValueError_ as e:
                raise GraphError(f"node {ctx.node_id!r}: {e}") from None

        cook.__doc__ = fn.__doc__
        node(name, label, "material", "attribute", inputs=[*(Socket(k, "shader") for k in shaders), *(Socket(k, "value") for k in sockets)],
             outputs=[Socket("shader", "shader")], params=params, defaults=defaults, summary=summary, **kw)(cook)  # fmt: skip
        NAMES.append(name)
        return fn

    return register


NAMES: list[str] = []
WHITE = lambda: V.const((1.0, 1.0, 1.0), "colour")  # noqa: E731
_unit = lambda label, d=0.0, help="": num(label, d, 0.0, 1.0, help=help)  # noqa: E731
_ior = lambda d=1.5, name="IOR": num(name, d, 1.0, 1000.0, (1.0, 2.5), help="How strongly it bends light: water 1.33, glass 1.5, diamond 2.4")  # noqa: E731


def _through_thin(s: dict, base: Value, ior: Value, share: Value) -> Value:
    c = f("abs", f("dot", s["normal"], view()))
    return base * (share * (1.0 - O.fresnel_dielectric(c, ior)))


# -- lobes ------------------------------------------------------------------------------------------------------------------------
@look_node("look_surface", "Principled BSDF", {
    "colour": colour("Base Color"), "metallic": _unit("Metallic"), "roughness": _unit("Roughness", 0.5), "ior": _ior(),
    "opacity": _unit("Alpha", 1.0), "normal": _normal(),
    "diffuse_roughness": _unit("Diffuse Roughness", help="Chalk and clay: flatter shading"),
    "subsurface": _unit("Subsurface Weight", help="How much light goes under the surface and out again"),
    "subsurface_radius": colour("Subsurface Radius", (1.0, 0.2, 0.1), help="How far red, green and blue light go, times the scale"),
    "subsurface_scale": num("Subsurface Scale", 0.05, 0.0, soft=(0.0, 0.2), unit="m"),
    "specular": _unit("Specular IOR Level", 0.5), "specular_tint": colour("Specular Tint", (1.0, 1.0, 1.0)),
    "anisotropy": _unit("Anisotropic", help="Brushed metal: the highlight stretches across the grain"), "tangent": free("vector"),
    "transmission": _unit("Transmission Weight", help="1 is glass"),
    "coat": _unit("Coat Weight"), "coat_roughness": _unit("Coat Roughness", 0.03), "coat_ior": _ior(name="Coat IOR"), "coat_tint": colour("Coat Tint", (1.0, 1.0, 1.0)),
    "sheen": _unit("Sheen Weight", help="Dust and velvet"), "sheen_roughness": _unit("Sheen Roughness", 0.5), "sheen_tint": colour("Sheen Tint", (1.0, 1.0, 1.0)),
    "glow_colour": colour("Emission Color", (1.0, 1.0, 1.0)), "glow": num("Emission Strength", 0.0, 0.0, soft=(0.0, 10.0)),
    "film_thickness": num("Thin Film Thickness", 0.0, 0.0, 1e5, (0.0, 1000.0), 1.0, 1, "nm", help="A thin film on it, as on a soap bubble"),
    "film_ior": num("Thin Film IOR", 1.33, 1.0, 1000.0, (1.0, 2.5))},
    {"thin": (ParamSpec("Thin Wall", toggle=True, help="A pane or a bubble: light goes straight through it"), False)}, summary="{colour}, roughness {roughness}")  # fmt: skip
def _surface(I, S, p, ctx):
    """One surface that can be matt, metal, glass, skin, lacquer or cloth. Every setting takes a wire."""
    film = S["film_thickness"]
    one = V.const(1.0)
    has = {"base": S["colour"], "metallic": S["metallic"], "roughness": S["roughness"], "ior": S["ior"], "n": S["normal"], "diff_rough": S["diffuse_roughness"],
           "spec_level": S["specular"], "spec": S["specular_tint"], "transmission": S["transmission"], "coat_w": S["coat"], "coat_rough": S["coat_roughness"],
           "coat_ior": S["coat_ior"], "coat": S["coat_tint"], "sheen_w": S["sheen"], "sheen_rough": S["sheen_roughness"], "sheen": S["sheen_tint"],
           "sss": S["subsurface"], "radius": S["subsurface_radius"] * S["subsurface_scale"], "aniso": S["anisotropy"],
           "axis": S["tangent"] if S["tangent"] is not None else tangent(S["normal"]),
           "tf_w": V.where(film > 0.1, 1.0, 0.0), "tf_thick": film * 0.001, "tf_ior": S["film_ior"]}  # fmt: skip
    for k, off in (("subsurface", ("sss", "radius")), ("coat", ("coat_w", "coat_rough", "coat_ior", "coat")), ("anisotropy", ("aniso", "axis")),
                   ("sheen", ("sheen_w", "sheen_rough", "sheen")), ("film_thickness", ("tf_w", "tf_thick", "tf_ior")), ("metallic", ("metallic",)),
                   ("transmission", ("transmission",)), ("diffuse_roughness", ("diff_rough",))):  # fmt: skip
        if is_zero(S[k]):  # not used: its code stays out of the program
            for name in off:
                del has[name]
    op = O.clamp(S["opacity"])
    s = L.Shader([L.Lobe(to(op, 3), has)])
    if p["thin"] and "transmission" in has:
        has["thin"] = one
        s.through = to(op * _through_thin(S, S["colour"], S["ior"], S["transmission"] * (1.0 - S["metallic"])), 3)
    if not is_one(S["opacity"]):
        clear = to(1.0 - op, 3)
        s.through = clear if s.through is None else s.through + clear
    if not is_zero(S["glow"]):
        s.emit = S["glow_colour"] * (S["glow"] * op)
    return s


def is_zero(v: Value) -> bool:
    return v.op in ("const", "num") and not np.any(v.args[0])


def is_one(v: Value) -> bool:
    return v.op in ("const", "num") and bool(np.all(np.asarray(v.args[0]) == 1.0))


def tangent(n: Value, uv: bool = False) -> Value:
    """A way along the surface: round the z axis, as Blender's radial tangent."""
    q = P() - (seen("obj_low", 3) + seen("obj_size", 3, 0.0) * 0.5)
    round_z = vec(-q.y, q.x, 0.0).as_("vector")
    if uv:
        round_z = seen("sh_tangent", 3, round_z, "vector")
    return f("normalize", f("cross", n, f("normalize", f("cross", round_z, n))))


LOBES = ("matt", "glossy", "glass", "refraction", "metal", "translucent", "transparent", "sheen", "subsurface", "toon", "toon_glossy", "glow", "holdout")


@look_node("look_lobe", "BSDF", {
    "colour": colour("Color"), "roughness": _unit("Roughness", 0.5, help="Of matt, glossy, glass, metal and sheen"), "ior": _ior(),
    "anisotropy": _unit("Anisotropy"), "tangent": free("vector"), "normal": _normal(),
    "edge": colour("Edge Tint", (1.0, 1.0, 1.0), help="Metal: its color near the edge"),
    "strength": num("Strength", 1.0, 0.0, soft=(0.0, 20.0), help="Of the glow"),
    "radius": colour("Radius", (1.0, 0.2, 0.1), help="Subsurface: how far red, green and blue go, times the scale"),
    "scale": num("Scale", 0.05, 0.0, soft=(0.0, 0.2), unit="m"),
    "size": _unit("Size", 0.5, help="Toon: how wide the lit part is"), "smooth": _unit("Smooth", 0.0, help="Toon: how soft its rim is")},
    {"kind": (choice("Type", LOBES), "matt")}, summary="{kind}")  # fmt: skip
def _lobe(I, S, p, ctx):
    """One plain way to answer light: matt, a mirror, glass, light through a leaf, cloth, a cartoon step, glow, or a hole in the
    picture. Mix them into a surface of your own."""
    k, c, n = p["kind"], S["colour"], S["normal"]
    w = to(c, 3)
    off = {"spec_level": V.lit(0.0), "ior": V.const(1.0)}
    black = V.const((0.0, 0.0, 0.0), "colour")
    if k == "holdout":
        return L.Shader(hole=V.const(1.0))
    if k == "transparent":
        return L.Shader(through=w)
    if k == "glow":
        return L.Shader(emit=w * S["strength"])
    an = {} if is_zero(S["anisotropy"]) else {"aniso": S["anisotropy"], "axis": S["tangent"] if S["tangent"] is not None else tangent(n)}
    if k == "matt":
        rough = {} if is_zero(S["roughness"]) else {"diff_rough": S["roughness"]}
        return L.Shader([L.Lobe(WHITE(), {"base": c, "n": n, **off, **rough})])
    if k == "glossy":
        return L.Shader([L.Lobe(w, {"base": WHITE(), "metallic": V.const(1.0), "roughness": S["roughness"], "n": n, **an})])
    if k == "metal":
        return L.Shader([L.Lobe(WHITE(), {"base": c, "spec": S["edge"], "metallic": V.const(1.0), "roughness": S["roughness"], "n": n, **an})])
    if k in ("glass", "refraction"):
        has = {"base": WHITE(), "transmission": V.const(1.0), "roughness": S["roughness"], "ior": S["ior"], "n": n}
        return L.Shader([L.Lobe(w, has, "refraction" if k == "refraction" else "")])
    if k == "translucent":
        return L.Shader([L.Lobe(WHITE(), {"base": c, "n": n, **off}, "translucent")])
    if k == "sheen":
        return L.Shader([L.Lobe(WHITE(), {"base": black, "sheen": c, "sheen_w": V.const(1.0), "sheen_rough": S["roughness"], "n": n, **off})])
    if k == "subsurface":
        return L.Shader([L.Lobe(WHITE(), {"base": c, "sss": V.const(1.0), "radius": S["radius"] * S["scale"], "n": n, "spec_level": V.lit(0.0), "ior": S["ior"]})])
    return L.Shader([L.Lobe(w, {"base": WHITE(), "roughness": S["size"], "coat_rough": S["smooth"], "n": n}, k)])


@look_node("look_mix", "Mix Shader", {"factor": num("Factor", 0.5, 0.0, 1.0, help="0 is A, 1 is B")},
           {"mode": (choice("Mode", ("mix", "add"), help="add: all the light of both"), "mix")}, shaders=("a", "b"), summary="{mode} {factor}")  # fmt: skip
def _mix(I, S, p, ctx):
    """Two looks in one, by a factor that can be a texture, an edge or an angle; or both added."""
    return L.add(I["a"], I["b"]) if p["mode"] == "add" else L.mix(I["a"], I["b"], S["factor"])


@look_node("look_volume", "Principled Volume", {
    "density": num("Density", 1.0, 0.0, soft=(0.0, 20.0), unit="1/m"), "colour": colour("Color", (0.5, 0.5, 0.5), help="How much of the light it scatters"),
    "absorb": colour("Absorption Color", (0.0, 0.0, 0.0), help="The color of the light that is left when it only absorbs"),
    "anisotropy": num("Anisotropy", 0.0, -0.99, 0.99, (-0.9, 0.9), help="Above 0 light keeps its way, as in smoke; below 0 it turns back"),
    "glow_colour": colour("Emission Color", (1.0, 1.0, 1.0)), "glow": num("Emission Strength", 0.0, 0.0, soft=(0.0, 10.0))}, summary="Density {density}")  # fmt: skip
def _volume(I, S, p, ctx):
    """What fills gas or a closed shape: smoke, murky water, glowing mist. Alone it shows no surface; mix it with a glass surface
    for a jar of it. Every input takes a wire, worked out at each voxel."""
    return L.Shader(volume={"density": S["density"], "colour": S["colour"], "absorb": S["absorb"], "anisotropy": S["anisotropy"],
                            "glow": S["glow_colour"] * S["glow"]})  # fmt: skip


@look_node("look_pass", "AOV Output", {"value": free("any")}, {"name": (ParamSpec("Name", text=True, max_len=40, help="The layer's name in the EXR"), "mask")},
           shaders=("shader",), summary="{name}")  # fmt: skip
def _pass(I, S, p, ctx):
    """Writes a value into a layer of its own in the final EXR: a mask, a height, an id. The look itself stays as it is."""
    name = p["name"].strip()
    if not name.isidentifier():
        raise V.ValueError_("a pass's name is one word")
    s = I["shader"] or L.Shader()
    return L.add(s, L.Shader(outs={name: to(S["value"] if S["value"] is not None else V.const(1.0), 3)}))


# -- slopes ----------------------------------------------------------------------------------------------------------------------
def _stepped(h: Value, side: int) -> Value:
    """``h`` a small step along the surface: everything it reads is read there."""
    n, d = N(), seen("sh_step", 1, 1e-3)
    tag = "du" if side == 0 else "dv"

    def change(v: Value):
        if v.op != "attr" or v.args[0].startswith(("sh_", "cam_", "obj_")) or v.args[0].endswith(("__du", "__dv")):
            return None
        name = v.args[0]
        if name == "P":
            t = f("normalize", f("cross", V.where(f("abs", n.z) < 0.9, vec(0.0, 0.0, 1.0), vec(1.0, 0.0, 0.0)), n))
            return P() + (t if side == 0 else f("cross", n, t)) * d
        return V.attr(f"{name}__{tag}", v.size, v.kind, v)

    return V.rebuilt([h], change)[0]


def bumped(h: Value, strength: Value, distance: Value, n: Value) -> Value:
    """Blender's bump: the normal of the surface with ``h`` (times ``distance``, metres) on it."""
    d, g = seen("sh_step", 1, 1e-3), N()
    t = f("normalize", f("cross", V.where(f("abs", g.z) < 0.9, vec(0.0, 0.0, 1.0), vec(1.0, 0.0, 0.0)), g))
    b = f("cross", g, t)
    slope = t * ((_stepped(h, 0) - h) / d) + b * ((_stepped(h, 1) - h) / d)
    s = f("max", strength, 0.0)
    return f("normalize", f("normalize", n - slope * distance) * s + n * (1.0 - s)).as_("vector")


@value_node("look_bump", "Bump", {
    "height": free("number"), "strength": num("Strength", 1.0, 0.0, soft=(0.0, 1.0)), "distance": num("Distance", 0.01, soft=(0.0, 0.1), unit="m"),
    "normal_map": free("colour"), "normal": _normal()},
    {"map_space": (choice("Map Space", ("tangent", "object", "world")), "tangent")}, outs=("normal",), category="material", summary="Strength {strength}")  # fmt: skip
def _bump(S, p, ctx):
    """Small relief without geometry: a normal bent by a height, or by a normal map's colours."""
    n = S["normal"]
    if S["normal_map"] is not None:
        c = S["normal_map"] * 2.0 - 1.0
        if p["map_space"] == "tangent":
            t = tangent(n, uv=True)
            m = t * c.x + f("cross", n, t) * (c.y * seen("sh_tangent_sign", 1, 1.0)) + n * c.z
        else:
            m = _from_object(c, "normal") if p["map_space"] == "object" else c
        n = f("normalize", n + (f("normalize", m) - n) * f("max", S["strength"], 0.0)).as_("vector")
    return n if S["height"] is None else bumped(S["height"], S["strength"], S["distance"], n)


@value_node("look_displace", "Displacement", {
    "height": num("Height", 0.0), "vector": free("vector"), "middle": num("Midlevel", 0.5, help="The height that stays where it is"),
    "scale": num("Scale", 0.1, soft=(0.0, 1.0), unit="m"), "normal": _normal()},
    {"space": (choice("Space", ("tangent", "object", "world"), help="tangent: along the surface, out of it, and across"), "tangent")},
    outs=("move",), category="material", summary="Scale {scale}")  # fmt: skip
def _displace(S, p, ctx):
    """How far a surface moves: out along its normal by a height, or by a vector. Wire it into Material Output."""
    n = S["normal"]
    if S["vector"] is None:
        return n * ((S["height"] - S["middle"]) * S["scale"])
    v = (S["vector"] - S["middle"]) * S["scale"]
    if p["space"] == "tangent":
        t = tangent(n, uv=True)
        return t * v.x + n * v.y + f("cross", n, t) * v.z
    return _from_object(v, "vector") if p["space"] == "object" else v


# -- what a surface knows ------------------------------------------------------------------------------------------------------------
def _axes(what: str) -> list[Value]:
    e = np.eye(3)
    return [seen(f"{what}_{c}", 3, e[k], "vector") for k, c in enumerate("xyz")]


def _to_object(v: Value, kind: str) -> Value:
    """From the world into the object's own space (rows of the inverse turn and scale)."""
    a = _axes("obj")
    if kind == "point":
        v = v - seen("obj_place", 3)
    if kind == "normal":
        b = _axes("obj_back")
        return f("normalize", b[0] * v.x + b[1] * v.y + b[2] * v.z)
    return vec(*(f("dot", r, v) for r in a)).as_("vector")


def _from_object(v: Value, kind: str) -> Value:
    if kind == "normal":
        a = _axes("obj")
        return f("normalize", a[0] * v.x + a[1] * v.y + a[2] * v.z)
    b = _axes("obj_back")
    out = vec(*(f("dot", r, v) for r in b)).as_("vector")
    return out + seen("obj_place", 3) if kind == "point" else out


def _camera(v: Value, kind: str) -> Value:
    r, u, w = seen("cam_right", 3, (1.0, 0.0, 0.0)), seen("cam_up", 3, (0.0, 0.0, 1.0)), seen("cam_forward", 3, (0.0, 1.0, 0.0))
    if kind == "point":
        v = v - seen("cam_place", 3, (0.0, -1.0, 0.0))
    return vec(f("dot", r, v), f("dot", u, v), f("dot", w, v)).as_("vector")


def _from_camera(v: Value, kind: str) -> Value:
    r, u, w = seen("cam_right", 3, (1.0, 0.0, 0.0)), seen("cam_up", 3, (0.0, 0.0, 1.0)), seen("cam_forward", 3, (0.0, 1.0, 0.0))
    out = r * v.x + u * v.y + w * v.z
    return (out + seen("cam_place", 3, (0.0, -1.0, 0.0)) if kind == "point" else out).as_("vector")


@value_node("look_place", "Texture Coordinate", outs=("generated", "object", "uv", "normal", "camera", "window", "reflection"), category="material",
            summary="Places to read textures at")  # fmt: skip
def _place(S, p, ctx):
    """Where a texture can be read: 0 to 1 across the object, in its own space, by its UVs, by the camera, by the picture, or in the
    mirrored direction."""
    c = _camera(P(), "point")
    t = seen("cam_window", 2, (1.0, 1.0))
    w = f("max", f("abs", c.z), 1e-9)
    v, n = view(), N()
    size = seen("obj_size", 3, (1.0, 1.0, 1.0))
    return (((P() - seen("obj_low", 3)) / size).as_("vector"), _to_object(P(), "point"),
            V.attr("uv", 3, "vector"), _to_object(n, "normal"), c, vec(c.x / (w * t[0]) * 0.5 + 0.5, c.y / (w * t[1]) * 0.5 + 0.5, 0.0).as_("vector"),
            (n * (2.0 * f("dot", n, v)) - v).as_("vector"))  # fmt: skip


@value_node("look_space", "Vector Transform", {"vector": place()}, {
    "kind": (choice("Type", ("point", "vector", "normal")), "vector"), "from": (choice("From", ("world", "object", "camera")), "world"),
    "to": (choice("To", ("world", "object", "camera")), "object")}, category="material", summary="{from} to {to}")  # fmt: skip
def _space(S, p, ctx):
    """A place or a direction in another space: the world's, the object's or the camera's."""
    v, k = S["vector"], p["kind"]
    if p["from"] == p["to"]:
        return v
    v = _from_object(v, k) if p["from"] == "object" else _from_camera(v, k) if p["from"] == "camera" else v
    v = _to_object(v, k) if p["to"] == "object" else _camera(v, k) if p["to"] == "camera" else v
    return f("normalize", v) if k == "normal" else v


@value_node("look_camera", "Camera Data", outs=("vector", "depth", "distance"), category="material", summary="How far from the camera")
def _camera_view(S, p, ctx):
    """How far the surface is from the camera, straight and along its axis, and which way it lies. For fog, focus and distance fades."""
    c = _camera(P(), "point")
    return f("normalize", c), c.z, f("length", c)


@value_node("look_face", "Geometry", outs=("view", "true_normal", "tangent", "parametric", "back", "pointiness", "island"), category="material",
            summary="View, back, pointiness, island")  # fmt: skip
def _face(S, p, ctx):
    """What the surface knows where a ray meets it: the way to the eye, its flat normal, whether this is its back, how pointed it is
    (above 0.5 on edges, below in dents), and a random number for each loose part."""
    return (view(), seen("sh_ng", 3, N(), "vector"), tangent(N(), uv=True), seen("sh_bary", 3, 0.0, "vector"), seen("sh_back"), seen("sh_pointiness", 1, 0.5),
            seen("sh_island", 1, 0.0))  # fmt: skip


@value_node("look_object", "Object Info", outs=("place", "colour", "index", "random"), category="material", summary="The object's place, color, random number")
def _object(S, p, ctx):
    """About the object as a whole: where it stands, its colour, its number, and a random number so that no two look the same."""
    return seen("obj_place", 3, 0.0, "vector"), seen("obj_colour", 3, 1.0, "colour"), seen("obj_index", 1, 0.0, "integer"), seen("obj_random", 1, 0.5)


@value_node("look_path", "Light Path", outs=("camera", "shadow", "diffuse", "glossy", "sharp", "transmission", "volume", "length", "depth", "diffuse_depth",
                                           "glossy_depth", "transmission_depth", "passed"), category="material", summary="What kind of ray sees it")  # fmt: skip
def _path(S, p, ctx):
    """What kind of ray meets the surface: the camera's, a shadow's, one from a matt or shiny surface. For tricks such as a light
    that mirrors don't show."""
    return (seen("sh_camera", 1, 1.0, "yes/no"), *(seen(f"sh_{k}", 1, 0.0, "yes/no") for k in ("shadow", "diffuse", "glossy", "sharp", "transmission", "volume")),
            seen("sh_dist", 1, 1.0), *(seen(f"sh_{k}", 1, 0.0, "integer") for k in ("depth", "diffuse_depth", "glossy_depth", "transmission_depth", "passed")))  # fmt: skip


@value_node("look_edge", "Wireframe", {"size": num("Width", 0.01, 0.0, soft=(0.0, 0.05), unit="m", help="In pixels when that is on")},
            {"pixels": (ParamSpec("Pixel Size", toggle=True), False)}, category="material", summary="Width {size}")  # fmt: skip
def _edge(S, p, ctx):
    """1 near the edges of the triangles, 0 inside them."""
    d = seen("sh_edge", 1, 1e30)
    w = S["size"] * 0.5
    return V.where(d < (w * seen("sh_step", 1, 1e-3) if p["pixels"] else w), 1.0, 0.0)


@value_node("look_fresnel", "Fresnel", {"ior": num("IOR", 1.45, 1.0, 1000.0, (1.0, 2.5)), "blend": _unit("Blend", 0.5), "normal": _normal()},
            outs=("fresnel", "layer", "facing"), category="material", summary="Stronger at the edge")  # fmt: skip
def _fresnel(S, p, ctx):
    """More at the edge than straight on: by the real law of reflection for an IOR, or by a simple blend."""
    c, back = f("dot", S["normal"], view()), seen("sh_back")
    layer, facing = O.layer_weight(c, S["blend"], back)
    return O.fresnel(c, S["ior"], back), layer, facing


@value_node("look_ao", "Ambient Occlusion", {"distance": num("Distance", 1.0, 0.0, soft=(0.0, 2.0), unit="m"), "normal": _normal(), "colour": colour("Color", (1.0, 1.0, 1.0))},
            {"samples": (ParamSpec("Samples", "", 1, 64, 1, 32, 1, 0, integer=True), 8), "inside": (ParamSpec("Inside", toggle=True, help="How thin it is"), False)},
            outs=("open", "colour"), category="material", summary="Within {distance}")  # fmt: skip
def _ao(S, p, ctx):
    """How open a place is: 1 in the open, 0 deep in a corner. For dirt in crevices; Inside finds thin parts."""
    a = V.native("look_ao", 1, (int(p["samples"]), int(p["inside"])), S["normal"], S["distance"])
    return a, S["colour"] * a


@value_node("look_bevel", "Bevel", {"radius": num("Radius", 0.01, 0.0, soft=(0.0, 0.1), unit="m"), "normal": _normal()},
            {"samples": (ParamSpec("Samples", "", 2, 16, 2, 16, 1, 0, integer=True), 4)}, outs=("normal", "edge"), category="material",
            summary="Radius {radius}")  # fmt: skip
def _bevel(S, p, ctx):
    """A normal that rounds off sharp edges without geometry, and how near an edge is: worn paint, soft corners."""
    n = V.native("look_bevel", 3, (int(p["samples"]),), S["normal"], S["radius"], kind="vector")
    return n, O.clamp(1.0 - f("dot", n, S["normal"])) * 4.0


@value_node("look_ray", "Raycast in Material", {"from": place(), "direction": free("vector", N), "length": num("Length", 1.0, 0.0, soft=(0.0, 10.0), unit="m")},
            outs=("hit", "distance", "position", "normal"), category="material", summary="Up to {length}")  # fmt: skip
def _ray(S, p, ctx):
    """Sends a ray from the surface and says what it meets: whether, how far, where, and which way that faces."""
    r = V.native("look_ray", 4, (), S["from"], S["direction"], S["length"])
    hit = r[3] >= 0.0
    d = V.where(hit, r[3], S["length"])
    return hit.as_("yes/no"), d, (S["from"] + f("normalize", S["direction"]) * d).as_("vector"), vec(r[0], r[1], r[2]).as_("vector")


@value_node("look_light", "Shader to RGB", {
    "normal": _normal(), "roughness": _unit("Roughness", 0.5), "light": whole("Light", -1, -1, 1000, (-1, 10), help="-1 is all lamps together, 0 the first"),
    "softness": _unit("Softness", 0.0, help="0: hard shadows, 1: as soft as the lamp's size makes them")},
    {"kind": (choice("Type", ("matt", "glossy")), "matt")}, outs=("light", "shadow", "brightness"), category="material", summary="{kind} light as a color")  # fmt: skip
def _light(S, p, ctx):
    """The light of the scene's lamps on this surface as a colour you can change: put it through a ramp and into a glow for cartoon
    and drawn looks. It is clean of noise, and sees lamps and the sun, not light from other surfaces."""
    r = V.native("look_lamp", 4, (int(p["kind"] == "glossy"),), S["light"], S["normal"], S["roughness"], S["softness"])
    c = vec(r[0], r[1], r[2]).as_("colour")
    return c, r[3], to(c, 1)


@value_node("look_lamp", "Light Info", {"light": whole("Light", 0, 0, 1000, (0, 10))}, outs=("colour", "place", "direction", "distance"), category="material",
            summary="Lamp {light}")  # fmt: skip
def _lamp(S, p, ctx):
    """One lamp of the scene: its colour, where it is, which way it lies from here and how far."""
    i = S["light"]
    if i.op != "const":
        raise V.ValueError_("choose the lamp with the setting; a wire can't change it from place to place")
    k = int(i.args[0][0])
    at = seen(f"lamp{k}_place", 3, (0.0, 0.0, 1.0), "vector")
    way = at - P()
    sun = seen(f"lamp{k}_sun", 1, 0.0) > 0.5
    return seen(f"lamp{k}_colour", 3, 0.0, "colour"), at, V.where(sun, at, f("normalize", way)).as_("vector"), V.where(sun, 1e10, f("length", way))


@value_node("look_falloff", "Light Falloff", {"strength": num("Strength", 1.0, 0.0, soft=(0.0, 100.0)), "smooth": num("Smooth", 0.0, 0.0, soft=(0.0, 10.0))},
            outs=("quadratic", "linear", "constant"), category="material", summary="{strength}")  # fmt: skip
def _falloff(S, p, ctx):
    """How a glow weakens with distance, against nature: quadratic is real light, linear reaches further, constant is the same
    everywhere."""
    d, s = seen("sh_dist", 1, 1.0), S["smooth"]
    k = S["strength"] * V.where(s > 0.0, d * d / (s + d * d), 1.0)
    return k, k * d, k * d * d


@value_node("look_gas", "Volume Info", outs=("colour", "density", "flame", "temperature"), category="material", summary="Smoke, flame, heat")
def _gas(S, p, ctx):
    """What gas holds at each place: its colour, smoke, flame and heat. For Filling on a Material Output."""
    return V.attr("Cd", 3, "colour", 1.0), V.attr("density", 1), V.attr("flame", 1), V.attr("temperature", 1, "", 293.15)


# -- onto geometry ------------------------------------------------------------------------------------------------------------------
@node("look_output", "Material Output", "material", "attribute", inputs=[Socket("geometry", "geometry"), Socket("shader", "shader"), Socket("move", "value"), Socket("where", "value")],
      outputs=[Socket("geometry", "geometry")], params={
          "name": ParamSpec("Name", text=True, max_len=60, help="A name for the look. Objects and simulations whose material has this name take it too")},
      defaults={"name": ""}, summary="Puts a look on the surface[, for everything made of {?name}{name}]")  # fmt: skip
def _output(ctx, inputs, p):
    """Puts a look on geometry: on all of it, or on the faces where a value is yes. A displacement moves its points. With a name,
    everything in the scene that uses the material of that name gets the look, simulated objects too."""
    s, g = inputs.get("shader"), inputs.get("geometry")
    if s is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into 'shader'")
    try:
        text = L.dump(s, name=p["name"].strip())
        if g is None:
            from .geometry import Geometry

            g = Geometry()
        move, where = inputs.get("move"), inputs.get("where")
        if g.refs and move is None and where is None:
            return {"geometry": instances.each(g, lambda x: put(x.copy(), text, held=x.refs and not x.count("prim")))}
        g = instances.real(g)
        g = U.store(g, "point", {"P": P() + to(move, 3)}, None, ctx) if move is not None and g.count("point") else g.copy()
        return {"geometry": put(g, text, where, ctx)}
    except V.ValueError_ as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


def put(g, text: str, where=None, ctx=None, held=False):
    """``g`` (changed in place) with a look on its faces, or on its points where it has no faces. ``held``: it only holds copies."""
    key = L.name_of(text)
    cls = "prim" if g.count("prim") else "point"
    n = 0 if held else g.count(cls)
    if n:
        old = np.asarray(g.read(cls, L.ATTR), object) if g.has_attrib(cls, L.ATTR) else np.full(n, "", object)
        new = np.full(n, key, object)
        if where is not None:
            m = U.Here(g, cls, ctx).mask(VN.as_kind(where, "yes/no"))
            new = np.where(m, new, old)
        g.set_attrib(cls, L.ATTR, new, type="string")
    g.set_attrib("detail", f"{L.ATTR}_{key}", np.array([text], object), type="string")
    return g


def looks_on(g) -> dict[str, str]:
    """{key: text} of the looks a geometry carries."""
    pre = L.ATTR + "_"
    return {k[len(pre):]: str(np.asarray(g.read("detail", k), object)[0]) for k in list(g.attribs["detail"]) if k.startswith(pre)}


def _register_parallel() -> None:
    from .evaluator import parallel_safe

    for k in (*NAMES, "look_output"):
        parallel_safe(k)


_register_parallel()
