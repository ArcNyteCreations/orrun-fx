# SPDX-License-Identifier: GPL-3.0-or-later
"""How the test house's parts take light. One look serves every copy of a material. What differs from copy to copy is five
attributes of four numbers: ``dims`` (its real size, so grain is never stretched, and where it starts on the picture), ``tone``
(its colour, and how much moss it carries) and ``c0`` to ``c2`` (which way it faces, for smooth shading). Weather that depends on where a piece sits
(damp and moss near the ground, soot by the hearth) is read from its place in the world and needs no attribute at all."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import numpy as np

from orrunfx.core import looks as L
from orrunfx.core import nodegraph  # noqa: F401  (first: the nodes import each other)
from orrunfx.core import values as V
from orrunfx.core.look_nodes import N, bumped, put, seen
from orrunfx.core.pictures import source
from orrunfx.core.values import attr, f, vec

CACHE = Path(os.environ.get("VILLAGE_CACHE", Path.home() / ".cache" / "village_test"))
HAVEN = {"rock": ("rock_boulder_dry", 1024), "wood": ("rough_wood", 2048), "thatch": ("thatch_roof_angled", 1024), "plaster": ("beige_wall_001", 1024),
         "slate": ("slate_floor_02", 1024), "soil": ("brown_mud_leaves_01", 1024), "bark": ("tree_bark_03", 1024), "grain": ("rock_surface", 1024)}  # Poly Haven, all CC0
GREY = 0.4  # every picture is brought to this mean, so ``tone`` alone sets the colour


def fetch(name: str) -> Path:
    """A Poly Haven scan as one picture: its colour, brought to an even grey, and its height as alpha."""
    from PIL import Image

    asset, size = HAVEN[name]
    out = CACHE / f"{name}_{asset}_{size}.png"
    if out.exists():
        return out
    CACHE.mkdir(parents=True, exist_ok=True)
    get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "asset-fetch/1.0"}), timeout=120)  # noqa: E731
    files = json.load(get(f"https://api.polyhaven.com/files/{asset}"))
    im = []
    for k in ("Diffuse", "Displacement"):
        p = CACHE / f"{asset}_{k}.jpg"
        if not p.exists():
            p.write_bytes(get(files[k]["2k"]["jpg"]["url"]).read())
        im.append(Image.open(p).resize((size, size), Image.LANCZOS))
    c = (np.asarray(im[0].convert("RGB"), np.float32) / 255) ** 2.2
    c = c * (GREY / c.mean((0, 1)))
    h = np.asarray(im[1].convert("F"), np.float32)
    lo, hi = np.percentile(h, (0.5, 99.5))
    rgba = np.concatenate([np.clip(c, 0, 1) ** (1 / 2.2), np.clip((h - lo) / (hi - lo), 0, 1)[..., None]], -1)
    Image.fromarray((rgba * 255 + 0.5).astype(np.uint8), "RGBA").save(out)
    return out


def _pic(name, uv, wrap=0):
    return V.image(source("image", str(fetch(name)), "colour"), uv, wrap)


smooth = lambda a, b, x: f("smoothstep", a, b, x)  # noqa: E731
P = lambda: attr("P", 3, "vector")  # noqa: E731
C3 = lambda v: V.to(v, 3)  # noqa: E731
at = lambda: attr("at", 3)  # noqa: E731
dims = lambda: attr("dims", 4, default=(1.0, 1.0, 1.0, 0.0))  # noqa: E731
tone = lambda: attr("tone", 4, default=(0.4, 0.4, 0.4, 0.0))  # noqa: E731
rgb = lambda v: vec(v[0], v[1], v[2])  # noqa: E731


def noise(p, detail=3.0, rough=0.5):
    return V.noise(vec(p.x, p.y, p.z, 0.0), 3, detail=detail, rough=rough)


def facing():
    """Which way the smooth surface faces in the world, each copy with its own turn."""
    r, n = attr("nr", 3, "vector"), N()
    c = [rgb(attr(f"c{k}", 4, default=(*np.eye(3)[k], 0.0))) for k in range(3)]
    m = f("normalize", c[0] * r.x + c[1] * r.y + c[2] * r.z)
    m = V.where(f("dot", m, n) < 0.0, m * -1.0, m)
    return V.where(f("dot", r, r) > 0.25, m, n).as_("vector")


def around(name, q, scale):
    """A picture laid on from three sides, by which way the part faces in its own space."""
    r = attr("nr", 3, "vector")
    w = [f("pow", f("abs", r[k]), 6.0) for k in range(3)]
    s = w[0] + w[1] + w[2] + 1e-6
    a = _pic(name, vec(q.y / scale, q.z / scale)) * (w[0] / s)
    b = _pic(name, vec(q.x / scale + 0.37, q.z / scale + 0.21)) * (w[1] / s)
    c = _pic(name, vec(q.x / scale + 0.71, q.y / scale + 0.53)) * (w[2] / s)
    return a + b + c


def surface(name, base, rough, normal, spec=0.35, emit=None, **more):
    s = L.Shader([L.Lobe(V.const((1.0, 1.0, 1.0)), {"base": C3(base), "roughness": V.to(rough, 1), "ior": V.const(1.45), "spec_level": V.const(spec), "n": normal, **more})])
    if emit is not None:
        s.emit = C3(emit)
    return L.dump(s, name=name)


def own(k=1.0):
    """Where on the picture this copy is, metres: its own place plus a jump of its own."""
    d = dims()
    j = d.w * 61.0
    return at() * rgb(d) * k + vec(j, j * 1.7, j * 2.9)


def grown(c, much, up, p, scale=1.0, lichen=0.65):
    """Moss and lichen: moss where it is damp or faces up, pale and ochre lichen in rings on open faces."""
    n = noise(p * (9.0 * scale), 5.0, 0.62)
    m = smooth(0.62, 0.80, n + much * 0.42 + f("max", up, 0.0) * 0.10 * much)
    green = vec(0.055, 0.066, 0.018) * (0.55 + 1.0 * noise(p * 140.0, 2.0))
    spots = V.native("voronoi", 4, (3, 0, 0, 0, 0), vec(p.x * 17.0, p.y * 17.0, p.z * 17.0, 0.0), V.const(1.0), V.const(0.0), V.const(0.5), V.const(2.0), V.const(0.0), V.const(0.5), V.const(1.0)).x
    ring = (1.0 - smooth(0.16, 0.27, spots + 0.16 * (noise(p * 60.0, 3.0) - 0.5))) * smooth(0.50, 0.60, noise(p * 2.3 + 7.0, 2.0) + 0.12 * much)
    pale = V.mix(vec(0.36, 0.35, 0.29), vec(0.38, 0.24, 0.06), smooth(0.60, 0.66, noise(p * 3.1 + 31.0, 1.0)))
    return V.mix(V.mix(c, pale, ring * lichen), green, m), m


def stone(kind="wall"):
    p, n, t = P(), facing(), tone()
    q = own()
    tex = around("rock", q, 0.42)
    fine = around("grain", q, 0.23)
    c = rgb(t) * f("pow", rgb(tex) / GREY, 0.75) * (0.55 + 0.45 * rgb(fine) / GREY)
    c = c * V.mix(vec(1.16, 0.99, 0.78), vec(1.02, 1.0, 0.94), smooth(0.35, 0.65, noise(q * 9.0, 2.0)))  # iron staining in some of it
    h = tex.w * 0.7 + fine.w * 0.3
    if kind == "wall":
        low = 1.0 - smooth(0.0, 0.75, p.z + 0.35 * (noise(p * 1.7, 3.0) - 0.5))
        c, m = grown(c, t.w + low * 0.5, n.z, p)
        c = c * (1.0 - 0.28 * low) * (0.80 + 0.40 * noise(p * 0.9, 3.0))
        c = V.mix(vec(0.40, 0.36, 0.28), c, 0.55 + 0.45 * smooth(0.36, 0.56, noise(p * 26.0, 4.0, 0.6)))  # lime left on the faces
        h = h + m * 0.4 * noise(p * 190.0, 2.0)
        return surface("walling stone", c, 0.93, bumped(h, V.const(0.8), V.const(0.0045), n), 0.25)
    worn = smooth(0.35, 0.7, noise(vec(p.x, p.y, 0.0) * 1.4, 3.0))
    c = c * (0.75 + 0.35 * worn)
    return surface("flagstone", c, V.mix(V.const(0.78), V.const(0.42), worn), bumped(h, V.const(0.7), V.const(0.0028), n), 0.45)


def mortar(inside=False):
    p, n = P(), facing()
    g = noise(p * 260.0, 3.0, 0.6)
    lumps = noise(p * 38.0, 4.0, 0.6)
    c = vec(0.50, 0.435, 0.32) * (0.62 + 0.45 * lumps + 0.30 * g)
    low = 1.0 - smooth(0.0, 0.7, p.z + 0.35 * (noise(p * 1.7, 3.0) - 0.5))
    c, _ = grown(c * (1.0 - 0.42 * low), low * 0.7, n.z, p)
    return surface("lime mortar", c, 0.95, bumped(lumps * 0.7 + g * 0.3, V.const(0.9), V.const(0.0028), n), 0.2)


def limewash(where="inside"):
    """Lime on clay: brushed on in coats, hairline cracks, grubby low down; smoke-brown inside, black above the hearth."""
    p, n = P(), facing()
    big, brush = noise(p * 1.3, 4.0, 0.55), noise(vec(p.x * 9.0, p.y * 9.0, p.z * 55.0), 4.0)
    tex = _pic("plaster", vec((p.x + p.y) / 1.1, p.z / 1.1))
    c = vec(0.60, 0.53, 0.40) * (0.76 + 0.34 * big + 0.12 * (brush - 0.5))
    crack = V.native("voedge", 1, (3, 0), vec(p.x * 3.1 + 0.5 * big, p.y * 3.1, p.z * 3.1 + 0.4 * brush, 0.0), V.const(0.0), V.const(0.5), V.const(2.0), V.const(1.0))
    crack = (1.0 - smooth(0.0, 0.010, crack)) * smooth(0.50, 0.62, noise(p * 0.8 + 3.0, 2.0))
    c = c * (1.0 - 0.45 * crack) * (0.85 + 0.15 * rgb(tex) / GREY)
    h = big * 0.5 + brush * 0.10 + tex.w * 0.12 + noise(p * 70.0, 3.0) * 0.10 - crack * 0.25
    low = 1.0 - smooth(0.05, 0.60, p.z + 0.30 * (noise(p * 3.0, 3.0) - 0.5))
    if where == "inside":
        c = V.mix(c, vec(0.17, 0.125, 0.08) * (0.7 + 0.6 * noise(p * 21.0, 3.0)), low * 0.55)
        # soot: a tongue up the wall behind the fire, wider and fainter as it climbs, and a brown haze high up
        y = p.y / (0.22 + 0.22 * f("max", p.z, 0.0))
        tongue = f("exp", y * y * -1.0) * smooth(2.95, 3.05, p.x) * smooth(3.4, 0.5, p.z)
        ragged = noise(vec(p.x * 4.0, p.y * 11.0, p.z * 2.6), 5.0, 0.6)
        soot = f("clamp", smooth(0.30, 0.95, tongue * 1.05 + (ragged - 0.5) * 0.85) * 0.93, 0.0, 1.0)
        c = V.mix(c, vec(0.012, 0.011, 0.010), soot)
        c = c * V.mix(V.const((1.0, 1.0, 1.0)), vec(0.62, 0.50, 0.36), smooth(1.6, 4.6, p.z))
        return surface("limewash inside", c, 0.90, bumped(h, V.const(0.8), V.const(0.005), n), 0.25)
    # outside: rain streaks and dirt creeping in from the timbers
    streak = noise(vec(p.x * 8.0, p.y * 14.0, p.z * 0.9), 4.0, 0.6)
    c = c * vec(1.05, 1.03, 0.99) * V.mix(vec(0.52, 0.50, 0.43), V.const((1.0, 1.0, 1.0)), smooth(0.30, 0.62, streak))
    return surface("limewash outside", c, 0.92, bumped(h, V.const(0.8), V.const(0.005), n), 0.25)


def wood(kind="beam"):
    """Oak: ``at`` is (along, round, end grain?) on beams and (along, across, side) on boards."""
    p, n, t, d, a = P(), facing(), tone(), dims(), at()
    j = d.w
    along = a.x * d.x
    if kind == "beam":
        across = a.y * d.y * 0.8  # metres round it
    else:
        across = a.y * d.y + a.z * 0.31
    tex = _pic("wood", vec(across / 0.85 + j * 7.13, along / 0.85 + j * 3.77))
    fib = noise(vec(along * 5.0, across * 210.0, j * 90.0), 3.0, 0.6)
    c = rgb(t) * f("pow", rgb(tex) / GREY, 1.0) * (0.72 + 0.5 * fib)
    h = tex.w * 0.75 + fib * 0.25
    if kind == "beam":
        r = a.x  # on the ends: how far out, 0 at the heart
        ringed = 0.5 + 0.5 * f("sin", r * 150.0 + 9.0 * noise(vec(r * 3.0, f("cos", a.y * 6.2832) * 2.0, f("sin", a.y * 6.2832) * 2.0), 2.0))
        end = smooth(0.5, 0.6, a.z)
        c = V.mix(c, rgb(t) * (0.45 + 0.45 * ringed), end)
        h = V.mix(h, ringed * 0.4 + fib * 0.1, end)
    low = 1.0 - smooth(0.0, 0.45, p.z + 0.2 * (noise(p * 4.0, 2.0) - 0.5))
    out = smooth(0.0, 0.01, t.w)
    c, _ = grown(c, (t.w - 0.05) * 1.2 + low * 0.5 * out, n.z, p, 1.4, 0.0)
    c = c * (1.0 - 0.35 * low)
    return surface(f"oak {kind}", c, 0.80 - 0.12 * fib, bumped(h, V.const(0.85), V.const(0.0035), n), 0.35)


def straw(kind="roof"):
    """One stalk of thousands: ``at`` is (along it, a number of its own, another)."""
    p, a, t = P(), at(), tone()
    n = facing()
    k = a.y
    c = rgb(t) * (0.70 + 0.95 * k)
    c = V.mix(c, vec(0.30, 0.225, 0.115), smooth(0.88, 0.99, a.z) * 0.55)  # a few still gold
    if kind == "roof":
        wet = noise(vec(p.x * 1.6, p.y * 0.7, p.z * 0.7), 4.0, 0.55)
        c = c * (0.75 + 0.55 * wet)
        m = smooth(0.60, 0.80, noise(p * 2.2, 5.0, 0.62) + t.w * 0.3)
        c = V.mix(c, vec(0.060, 0.070, 0.022) * (0.4 + 1.1 * k), m * 0.8)
        c = c * (0.55 + 0.45 * smooth(0.0, 0.7, a.x))  # the tucked-in end is dirty
    return surface(f"straw {kind}", c, 0.72, n, 0.35)


def mass():
    """What the straw lies on, and the roof seen from inside."""
    p, n = P(), facing()
    tex = _pic("thatch", vec(p.x / 0.9, (p.z + f("abs", p.y) * 0.4) / 0.9))
    c = vec(0.215, 0.165, 0.105) * rgb(tex) / GREY * (0.6 + 0.7 * noise(p * 2.0, 3.0))
    return surface("straw bed", c, 0.9, bumped(tex.w, V.const(1.0), V.const(0.014), n), 0.2)


def slate():
    p, n, t = P(), facing(), tone()
    q = own()
    tex, fine = _pic("slate", vec(q.x / 0.6, q.y / 0.6)), around("grain", q, 0.3)
    c = rgb(t) * f("pow", C3(V.to(rgb(fine), 1)) / GREY, 1.3) * (0.75 + 0.5 * noise(q * 22.0, 4.0))
    c, m = grown(c, 0.22 + 0.22 * t.w, 0.6, p, 0.8)
    return surface("slate", c, V.mix(V.const(0.52), V.const(0.9), m), bumped(fine.w * 0.5 + tex.w * 0.2 + noise(q * 60.0, 3.0) * 0.4 + m * 0.5, V.const(0.8), V.const(0.0022), n), 0.5)


def iron():
    p, n = P(), facing()
    r = noise(p * 60.0, 4.0, 0.6)
    c = V.mix(vec(0.030, 0.029, 0.030), vec(0.115, 0.048, 0.020), smooth(0.48, 0.66, r))
    return surface("wrought iron", c, 0.45 + 0.4 * r, bumped(noise(p * 90.0, 2.0), V.const(0.8), V.const(0.0015), n), 0.6, metallic=V.const(0.55))


def pottery():
    p, n, t = P(), facing(), tone()
    c = rgb(t) * (0.75 + 0.5 * noise(p * 25.0, 4.0))
    return surface("earthenware", c, 0.48, bumped(noise(vec(p.x * 8.0, p.y * 8.0, p.z * 260.0), 2.0), V.const(0.5), V.const(0.0012), n), 0.5)


def bark():
    p, n, t, a, d = P(), facing(), tone(), at(), dims()
    tex = _pic("bark", vec(a.y * 0.5 + d.w * 3.3, a.x / 0.8 + d.w * 7.7))
    split = _pic("wood", vec(a.y * 0.4 + d.w * 5.1, a.x / 0.8 + d.w))
    r = a.x
    rings = 0.5 + 0.5 * f("sin", r * 34.0 + 5.0 * noise(p * 14.0, 2.0))
    side = V.mix(vec(0.15, 0.115, 0.08) * rgb(tex) / GREY, rgb(t) * rgb(split) / GREY, smooth(0.4, 0.6, a.z))
    c = V.mix(side, rgb(t) * (0.75 + 0.25 * rings), smooth(1.4, 1.6, a.z))
    return surface("firewood", c, 0.88, bumped(V.mix(tex.w, split.w, smooth(0.4, 0.6, a.z)), V.const(1.0), V.const(0.006), n), 0.25)


def embers():
    p, n = P(), facing()
    k = smooth(0.42, 0.68, noise(p * 34.0, 4.0, 0.6))
    hot = V.mix(vec(1.0, 0.12, 0.01), vec(1.0, 0.36, 0.06), k)
    return surface("embers", vec(0.05, 0.047, 0.045), 0.95, n, 0.2, emit=hot * k * 6.0)


def ground():
    p, n = P(), facing()
    tex = _pic("soil", vec(p.x / 1.9, p.y / 1.9))
    d = noise(p * 0.8, 4.0)
    c = V.mix(vec(0.085, 0.068, 0.042), vec(0.055, 0.062, 0.022), smooth(0.35, 0.6, d)) * (0.5 + 0.5 * rgb(tex) / GREY)
    far = smooth(9.0, 15.0, f("sqrt", p.x * p.x + p.y * p.y)) * smooth(0.30, 0.50, d + 0.2)  # past the real grass: its colour alone
    c = V.mix(c, vec(0.062, 0.100, 0.026) * (0.65 + 0.7 * noise(p * 0.35, 4.0)) * (0.8 + 0.4 * noise(p * 9.0, 3.0)), far)
    return surface("ground", c, 0.95, bumped(tex.w, V.const(1.0), V.const(0.02), n), 0.2)


def flame():
    a = at()
    return L.dump(L.Shader([L.Lobe(V.const((0.0, 0.0, 0.0)), {"base": V.const((0.0, 0.0, 0.0))})], emit=C3(V.mix(vec(1.0, 0.42, 0.10), vec(1.0, 0.72, 0.34), a.x) * 14.0), through=V.const((0.6, 0.6, 0.6))), name="flame")


def printed(name: str, picture: Path, rough: float = 0.7, metal: float = 0.0):
    """A prop's own baked colour (UVs), each copy with its own shade, wear and dust."""
    p, n, t = P(), facing(), tone()
    uv = attr("uv", 3)
    tex = _pic_path(picture, vec(uv.x, uv.y))
    c = rgb(tex) * rgb(t) * (0.75 + 0.5 * noise(own() * 6.0, 4.0))
    dust = smooth(0.5, 1.0, n.z) * smooth(0.40, 0.62, noise(p * 13.0, 3.0))
    c = V.mix(c, vec(0.20, 0.17, 0.125), dust * 0.35)
    lum = V.to(rgb(tex), 1)
    return surface(name, c, rough, bumped(lum, V.const(0.5), V.const(0.002), n), 0.4, **({"metallic": V.const(metal)} if metal else {}))


def _pic_path(path, uv):
    return V.image(source("image", str(path), "colour"), uv, 0)


__all__ = ["put", "seen"]
