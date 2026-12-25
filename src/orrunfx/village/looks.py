# SPDX-License-Identifier: GPL-3.0-or-later
"""How building parts take light. One look serves every copy of a material. What differs from copy to copy is five attributes of four
numbers: ``dims`` (its real size, so grain is never stretched, and where it starts on the picture), ``tone`` (its colour, and how much
moss it carries) and ``c0`` to ``c2`` (which way it faces, for smooth shading, and in the fourth numbers where its building stands).
Weather that depends on where a piece sits (damp and moss near the ground) is read from its place in its building."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from ..core import looks as L
from ..core import values as V
from ..core.pictures import source
from ..core.values import attr, f, vec

PICTURES = Path(__file__).with_name("pictures")  # made by scripts/village_pictures.py from Poly Haven's CC0 scans
GREY = 0.4  # every picture is brought to this mean, so ``tone`` alone sets the colour


def _pic(name, uv, wrap=0):
    return V.image(source("image", str(PICTURES / f"{name}.webp"), "colour"), uv, wrap)


smooth = lambda a, b, x: f("smoothstep", a, b, x)  # noqa: E731
C3 = lambda v: V.to(v, 3)  # noqa: E731
at = lambda: attr("at", 3)  # noqa: E731
dims = lambda: attr("dims", 4, default=(1.0, 1.0, 1.0, 0.0))  # noqa: E731
tone = lambda: attr("tone", 4, default=(0.4, 0.4, 0.4, 0.0))  # noqa: E731
rgb = lambda v: vec(v[0], v[1], v[2])  # noqa: E731


def N():
    from ..core.look_nodes import N as normal

    return normal()


def bumped(*a):
    from ..core.look_nodes import bumped as bump

    return bump(*a)


def P():
    """Where this is in its building: metres from the middle of its ground floor."""
    p = attr("P", 3, "vector")
    return p - vec(*(attr(f"c{k}", 4, default=(*np.eye(3)[k], 0.0)).w for k in range(3)))


def noise(p, detail=3.0, rough=0.5):
    return V.noise(vec(p.x, p.y, p.z, 0.0), 3, detail=detail, rough=rough)


def facing():
    """Which way the smooth surface faces in the world, each copy with its own turn."""
    r, n = attr("nr", 3, "vector"), N()
    c = [rgb(attr(f"c{k}", 4, default=(*np.eye(3)[k], 0.0))) for k in range(3)]
    m = f("normalize", c[0] * r.x + c[1] * r.y + c[2] * r.z)
    m = V.where(f("dot", m, n) < 0.0, m * -1.0, m)
    m = V.where(f("dot", m, n) < 0.6, n, m)  # the copies were turned after they were made: the face itself knows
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


def mortar():
    p, n = P(), facing()
    g = noise(p * 260.0, 3.0, 0.6)
    lumps = noise(p * 38.0, 4.0, 0.6)
    c = rgb(tone()) * (0.62 + 0.45 * lumps + 0.30 * g)
    low = 1.0 - smooth(0.0, 0.7, p.z + 0.35 * (noise(p * 1.7, 3.0) - 0.5))
    c, _ = grown(c * (1.0 - 0.42 * low), low * 0.7, n.z, p)
    return surface("lime mortar", c, 0.95, bumped(lumps * 0.7 + g * 0.3, V.const(0.9), V.const(0.0028), n), 0.2)


def limewash(where="inside"):
    """Lime on clay: brushed on in coats, a few hairline cracks, grubby low down; smoke-brown inside, black where ``soot`` says."""
    p, n, t = P(), facing(), tone()
    big, brush = noise(p * 1.1, 4.0, 0.5), noise(vec(p.x * 7.0, p.y * 7.0, p.z * 30.0), 4.0)
    tex = around("plaster", p, 1.1)
    c = rgb(t) * (0.90 + 0.14 * big + 0.06 * (brush - 0.5)) * (0.90 + 0.10 * rgb(tex) / GREY)
    crack = V.native("voedge", 1, (3, 0), vec(p.x * 1.9 + 0.5 * big, p.y * 1.9, p.z * 1.9 + 0.4 * brush, 0.0), V.const(0.0), V.const(0.5), V.const(2.0), V.const(1.0))
    crack = (1.0 - smooth(0.0, 0.006, crack)) * smooth(0.56, 0.70, noise(p * 0.8 + 3.0, 2.0))
    c = c * (1.0 - 0.30 * crack)
    h = big * 0.5 + brush * 0.08 + tex.w * 0.10 + noise(p * 70.0, 3.0) * 0.05 - crack * 0.15
    low = 1.0 - smooth(0.02, 0.55, p.z + 0.30 * (noise(p * 3.0, 3.0) - 0.5))
    if where == "inside":
        c = V.mix(c, c * vec(0.42, 0.35, 0.27), low * 0.55)
        # soot: a tongue up the wall behind the fire, ragged at its edge
        ragged = noise(vec(p.x * 7.0, p.y * 7.0, p.z * 2.6), 5.0, 0.6)
        black = f("clamp", smooth(0.30, 0.95, attr("soot", 1) * 1.05 + (ragged - 0.5) * 0.85) * 0.93, 0.0, 1.0)
        return surface("limewash inside", V.mix(c, vec(0.012, 0.011, 0.010), black), 0.90, bumped(h, V.const(0.7), V.const(0.004), n), 0.25)
    streak = noise(vec(p.x * 5.0, p.y * 5.0, p.z * 0.6), 4.0, 0.55)  # rain
    c = c * V.mix(vec(0.80, 0.78, 0.72), V.const((1.0, 1.0, 1.0)), smooth(0.28, 0.55, streak))
    c = V.mix(c, c * vec(0.55, 0.50, 0.40), low * 0.7)
    c, _ = grown(c, t.w * 0.7 + low * 0.35, n.z, p, 1.0, 0.0)
    return surface("limewash outside", c, 0.92, bumped(h, V.const(0.7), V.const(0.004), n), 0.25)


def earth():
    """Mud plaster over mud brick: straw in it, rain-washed, patched by hand."""
    p, n, t = P(), facing(), tone()
    big, mid = noise(p * 0.9, 4.0, 0.55), noise(p * 6.0, 4.0, 0.6)
    tex = around("plaster", p, 1.4)
    chaff = smooth(0.70, 0.78, noise(vec(p.x * 46.0, p.y * 46.0, p.z * 210.0), 2.0))
    c = rgb(t) * (0.72 + 0.34 * big + 0.22 * mid) * (0.85 + 0.15 * rgb(tex) / GREY)
    c = V.mix(c, rgb(t) * 1.55, chaff * 0.5)
    c = c * V.mix(vec(0.74, 0.70, 0.66), V.const((1.0, 1.0, 1.0)), smooth(0.0, 0.6, p.z + 0.4 * (mid - 0.5)))
    return surface("mud plaster", c, 0.95, bumped(big * 0.4 + mid * 0.45 + tex.w * 0.15, V.const(0.9), V.const(0.010), n), 0.2)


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
    c = rgb(tone()) * rgb(tex) / GREY * (0.6 + 0.7 * noise(p * 2.0, 3.0))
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
    """Trodden earth inside a house."""
    p, n, t = P(), facing(), tone()
    tex = _pic("soil", vec(p.x / 1.9, p.y / 1.9))
    c = rgb(t) * (0.65 + 0.7 * noise(p * 0.8, 4.0)) * (0.5 + 0.5 * rgb(tex) / GREY)
    return surface("trodden earth", c, 0.95, bumped(tex.w, V.const(1.0), V.const(0.012), n), 0.2)


def street(paved=""):
    """The ground of a village: ``worn`` (0 grass, 1 bare trodden earth), ``wet`` (ruts and hollows) and, where the streets are laid
    with cobbles or slabs, ``laid`` (1 on them), each a point's own."""
    p, n = attr("P", 3, "vector") - vec(*(attr(f"c{k}", 4, default=(*np.eye(3)[k], 0.0)).w for k in range(3))), facing()
    tex, grain = _pic("soil", vec(p.x / 1.9, p.y / 1.9)), _pic("grain", vec(p.x / 0.8, p.y / 0.8))
    d = noise(p * 0.8, 4.0)
    worn = smooth(0.30, 0.62, attr("worn", 1) + 0.45 * (noise(p * 2.4, 5.0, 0.6) - 0.5))
    mud = vec(0.118, 0.088, 0.056) * (0.70 + 0.55 * d) * (0.45 + 0.55 * rgb(grain) / GREY)
    turf = V.mix(vec(0.085, 0.068, 0.042), vec(0.055, 0.062, 0.022), smooth(0.35, 0.6, d)) * (0.5 + 0.5 * rgb(tex) / GREY)
    wet = attr("wet", 1) * smooth(0.45, 0.60, noise(p * 0.9 + 9.0, 3.0))
    c = V.mix(turf, mud, worn) * (1.0 - 0.45 * wet)
    h = V.mix(tex.w, grain.w * 0.5 + 0.3 * noise(p * 9.0, 4.0), worn)
    if paved:
        size, joint, round_ = (0.105, 0.12, 0.42) if paved == "cobbles" else (0.62, 0.028, 0.07)
        q = p * (1.0 / size)
        gap = V.native("voedge", 1, (3, 0), vec(q.x, q.y, 0.5, 0.0), V.const(0.0), V.const(0.5), V.const(2.0), V.const(0.8))
        own_ = V.native("voronoi", 4, (3, 0, 0, 0, 1), vec(q.x, q.y, 0.5, 0.0), V.const(1.0), V.const(0.0), V.const(0.5), V.const(2.0), V.const(0.0), V.const(0.5), V.const(0.8)).x
        laid = smooth(0.35, 0.60, attr("laid", 1) + 0.5 * (noise(p * 1.3, 4.0, 0.6) - 0.5))
        body = smooth(joint * 0.4, joint, gap) * laid
        rock = _pic("rock", vec(p.x / 0.7 + own_ * 5.0, p.y / 0.7 + own_ * 3.0))
        stone_ = vec(0.165, 0.152, 0.132) * (0.65 + 0.6 * own_) * (0.55 + 0.45 * rgb(rock) / GREY)
        c = V.mix(c, stone_ * (1.0 - 0.35 * wet), body)
        h = h * (1.0 - body) * 0.3 + body * (0.5 + 0.35 * smooth(0.0, round_, gap) + 0.12 * rock.w + 0.10 * own_)
        return surface(f"village ground, {paved}", c, V.mix(V.const(0.95), V.const(0.40), f("max", wet, body * 0.55)), bumped(h, V.const(1.0), V.const(0.030 if paved == "cobbles" else 0.020), n), 0.3)
    return surface("village ground", c, V.mix(V.const(0.95), V.const(0.45), wet), bumped(h, V.const(1.0), V.const(0.018), n), 0.25)


def brick():
    p, n, t = P(), facing(), tone()
    q = own()
    fine = around("grain", q, 0.21)
    c = rgb(t) * (0.55 + 0.45 * rgb(fine) / GREY) * (0.75 + 0.5 * noise(q * 26.0, 4.0))
    low = 1.0 - smooth(0.0, 0.75, p.z + 0.35 * (noise(p * 1.7, 3.0) - 0.5))
    c, m = grown(c, t.w + low * 0.4, n.z, p, 1.0, 0.4)
    return surface("brick", c * (1.0 - 0.25 * low), 0.9, bumped(fine.w * 0.7 + noise(q * 60.0, 3.0) * 0.3 + m * 0.4, V.const(0.8), V.const(0.0025), n), 0.25)


def clay_tile():
    p, n, t = P(), facing(), tone()
    q = own()
    c = rgb(t) * (0.70 + 0.55 * noise(q * 14.0, 4.0)) * (0.6 + 0.4 * rgb(around("grain", q, 0.35)) / GREY)
    c, m = grown(c, 0.10 + 0.35 * t.w, 0.6, p, 0.9)
    return surface("clay tile", c, 0.82, bumped(noise(q * 40.0, 4.0) + m * 0.5, V.const(0.7), V.const(0.0018), n), 0.35)


def cloth():
    """Wool and linen: a plain weave seen from near."""
    p, n, t, a = P(), facing(), tone(), at()
    weave = f("sin", a.x * 2600.0) * f("sin", a.y * 2600.0)
    c = rgb(t) * (0.80 + 0.35 * noise(p * 5.0, 3.0) + 0.08 * weave)
    return surface("cloth", c, 0.95, bumped(weave * 0.3 + noise(p * 240.0, 2.0), V.const(0.5), V.const(0.0010), n), 0.15)


def straw_filled():
    p, n = P(), facing()
    k = noise(vec(p.x * 30.0, p.y * 190.0, p.z * 90.0), 3.0)
    return surface("straw heap", rgb(tone()) * (0.5 + 1.0 * k), 0.85, bumped(k, V.const(1.0), V.const(0.006), n), 0.25)


def painted():
    """Painted metal panels: scuffed at the foot, streaked under the seams, dusty on top."""
    p, n, t = P(), facing(), tone()
    streak = noise(vec(p.x * 9.0, p.y * 9.0, p.z * 0.7), 4.0, 0.6)
    low = 1.0 - smooth(0.0, 0.8, p.z + 0.5 * (noise(p * 2.0, 4.0) - 0.5))
    chip = smooth(0.70, 0.73, noise(p * 7.0, 6.0, 0.65) + 0.10 * low)
    c = rgb(t) * (0.86 + 0.18 * streak)
    c = V.mix(c, vec(0.24, 0.17, 0.115), low * 0.45 + smooth(0.6, 1.0, n.z) * 0.35)
    c = V.mix(c, vec(0.16, 0.155, 0.15), chip * 0.8)
    return surface("painted panel", c, 0.48 + 0.3 * low, bumped(noise(p * 3.0, 2.0) - chip * 0.4, V.const(0.5), V.const(0.0015), n), 0.5, metallic=chip * 0.8)


def glass():
    """Small old panes: they darken what is behind them and catch the sky."""
    p, n = P(), facing()
    s = L.Shader([L.Lobe(V.const((0.10, 0.10, 0.10)), {"base": V.const((0.02, 0.025, 0.022)), "roughness": V.const(0.08), "ior": V.const(1.5), "spec_level": V.const(0.5),
                                                       "n": bumped(noise(p * 9.0, 2.0), V.const(0.6), V.const(0.0015), n)})])  # fmt: skip
    s.through = V.const((0.80, 0.86, 0.80))
    return L.dump(s, name="window glass")


def flame():
    a = at()
    return L.dump(L.Shader([L.Lobe(V.const((0.0, 0.0, 0.0)), {"base": V.const((0.0, 0.0, 0.0))})], emit=C3(V.mix(vec(1.0, 0.42, 0.10), vec(1.0, 0.72, 0.34), a.x) * 14.0), through=V.const((0.6, 0.6, 0.6))), name="flame")


def tree_bark():
    """The silver bark of the great trees, split and flaking (the fourth number of its tone is 1 more there: trees.BARKED), and wood that
    was led into its shape and never sawn, which is smooth."""
    p, n, t = P(), facing(), tone()
    old = smooth(0.4, 0.6, t.w)
    moss = t.w - old
    streak = noise(vec(p.x * 13.0, p.y * 13.0, p.z * 1.6), 5.0, 0.6)
    fine = noise(vec(p.x * 70.0, p.y * 70.0, p.z * 9.0), 3.0)
    c = rgb(t) * (0.62 + 0.55 * streak + 0.22 * fine) * V.mix(vec(1.06, 1.0, 0.90), vec(0.92, 1.0, 1.02), smooth(0.4, 0.6, noise(p * 0.9, 2.0)))
    # split bark: a scan, bent out of line so that it doesn't repeat, darker in the cracks, with paler plates where it has flaked
    bend = vec(noise(p * 0.7, 2.0), noise(p * 0.7 + 9.0, 2.0), noise(p * 0.5 + 17.0, 2.0)) * 0.5
    scan = around("bark", p + bend, 1.1)
    flaked = smooth(0.52, 0.60, noise(vec(p.x * 2.6, p.y * 2.6, p.z * 1.1) + 5.0, 4.0, 0.6))
    rough = rgb(t) * f("pow", C3(V.to(rgb(scan), 1)) / GREY, 1.5) * V.mix(vec(0.50, 0.46, 0.40), vec(0.86, 0.85, 0.80), flaked) * (0.70 + 0.6 * noise(p * 0.45 + 3.0, 3.0))
    c = V.mix(c, rough, old)
    low = 1.0 - smooth(0.0, 1.6 + 1.4 * old, p.z + (0.8 + 1.4 * old) * (noise(p * 1.7, 3.0) - 0.5))
    c, _ = grown(c, moss + low * 0.8 + 0.30 * old, n.z * low, p, 1.0, 0.25 + 0.35 * old)
    relief = V.mix(streak * 0.7 + fine * 0.3, scan.w * 0.8 + streak * 0.2, old)
    return surface("silver bark", c, 0.72 + 0.16 * old, bumped(relief, V.const(0.9), 0.010 + 0.020 * old, n), 0.3)


def leaf():
    """Leaves with light through them."""
    p, a = P(), at()
    c = rgb(tone()) * (0.70 + 0.55 * a.z) * (0.75 + 0.5 * noise(p * 0.7, 2.0)) * (1.0 + 0.55 * (1.0 - smooth(0.0, 0.035, f("abs", a.y))))
    white = V.const((1.0, 1.0, 1.0))
    return L.dump(L.Shader([L.Lobe(white, {"base": C3(c), "roughness": V.const(0.45), "ior": V.const(1.42), "spec_level": V.const(0.5)}), L.Lobe(white, {"base": C3(c * vec(1.05, 1.0, 0.35))}, "translucent")]), name="great tree leaves")


def hide():
    """Skins sewn together: blotched, greasy, creased, with patches where the hair is still on."""
    p, n, t = P(), facing(), tone()
    blot, crease = noise(p * 1.9, 4.0, 0.6), noise(vec(p.x * 9.0, p.y * 9.0, p.z * 5.0), 5.0, 0.65)
    hair = smooth(0.52, 0.60, noise(p * 1.1 + 11.0, 3.0))
    strand = noise(vec(p.x * 160.0, p.y * 160.0, p.z * 14.0), 3.0)
    edge = V.native("voedge", 1, (3, 0), vec(p.x * 0.85 + 0.2 * crease, p.y * 0.85, p.z * 0.85, 0.0), V.const(0.0), V.const(0.5), V.const(2.0), V.const(1.0))
    seam = 1.0 - smooth(0.0, 0.035, edge)
    c = rgb(t) * (0.45 + 0.95 * blot) * (0.80 + 0.35 * crease)
    c = V.mix(c, rgb(t) * vec(0.42, 0.38, 0.36) * (0.45 + 1.1 * strand), hair * 0.85) * (1.0 - 0.45 * seam)
    low = 1.0 - smooth(0.0, 0.6, p.z + 0.3 * (noise(p * 2.7, 3.0) - 0.5))
    c = V.mix(c, vec(0.085, 0.065, 0.042), low * 0.6)
    return surface("hide", c, V.mix(V.const(0.62), V.const(0.92), hair), bumped(V.mix(crease, strand, hair) - seam * 0.5, V.const(0.9), V.const(0.010), n), 0.35)


def bone():
    p, n, t = P(), facing(), tone()
    k, g = noise(p * 9.0, 5.0, 0.62), noise(vec(p.x * 60.0, p.y * 60.0, p.z * 12.0), 4.0)
    crack = 1.0 - smooth(0.0, 0.05, f("abs", g - 0.5))
    c = rgb(t) * V.mix(vec(0.42, 0.34, 0.24), vec(1.08, 1.04, 0.96), smooth(0.30, 0.62, k)) * (1.0 - 0.45 * crack)
    return surface("old bone", c, 0.62, bumped(g - crack * 0.5, V.const(0.6), V.const(0.0025), n), 0.45)


def crag():
    """Bare rock and broken stone: beds, cracks, rust where water runs, moss where it is flat. With 1 for the fourth number of
    its tone it is dressed stone, swept clean."""
    p, n, t = P(), facing(), tone()
    big, small = noise(p * 0.9, 6.0, 0.62), noise(p * 11.0, 6.0, 0.65)
    bed = noise(vec(p.x * 0.5, p.y * 0.5, p.z * 7.0 + 1.6 * big), 4.0, 0.6)
    crack = 1.0 - smooth(0.0, 0.028, f("abs", noise(p * 2.6 + 5.0, 5.0, 0.6) - 0.5))
    c = rgb(t) * (0.45 + 0.60 * big + 0.35 * bed + 0.25 * small) * (1.0 - 0.55 * crack * (1.0 - t.w))
    c = V.mix(c, vec(0.20, 0.095, 0.040), smooth(0.58, 0.72, noise(vec(p.x * 2.2, p.y * 2.2, p.z * 0.35) + 3.0, 4.0)) * 0.5 * (1.0 - t.w))
    c = V.mix(grown(c, smooth(0.45, 0.95, n.z) * 0.9, n.z, p, 0.6, 0.7)[0], c, t.w)
    return surface("bare rock", c, 0.92, bumped(big * 0.25 + bed * 0.3 + small * 0.45 - crack * 0.35 * (1.0 - t.w), V.const(1.0), 0.055 - 0.049 * t.w, n), 0.3)


def turf():
    """Short grass over earth, as on a mound."""
    p, n, t = P(), facing(), tone()
    big, blade = noise(p * 1.4, 4.0), noise(vec(p.x * 95.0, p.y * 95.0, p.z * 40.0), 4.0, 0.65)
    c = rgb(t) * V.mix(vec(0.70, 0.85, 0.7), vec(1.7, 1.35, 1.0), smooth(0.35, 0.65, big)) * (0.35 + 1.25 * blade)
    return surface("turf", c, 0.95, bumped(blade * 0.6 + noise(p * 14.0, 4.0) * 0.4, V.const(1.0), V.const(0.050), n), 0.2)


def glow():
    """A lamp behind horn or thin crystal: ``tone`` is its colour."""
    c = rgb(tone())
    return surface("lamp", c * 0.4, 0.35, facing(), 0.5, emit=c * (5.0 + 5.0 * noise(P() * 30.0, 2.0)))


MADE = {"treebark": tree_bark, "leaf": leaf, "hide": hide, "bone": bone, "crag": crag, "turf": turf, "glow": glow,
        "walling": lambda: stone("wall"), "flag": lambda: stone("floor"), "mortar": mortar, "lime_in": lambda: limewash("inside"), "lime_out": lambda: limewash("outside"),
        "earth": earth, "beam": lambda: wood("beam"), "board": lambda: wood("board"), "rod": lambda: wood("rod"), "straw": straw, "bed": mass, "slate": slate, "iron": iron,
        "pottery": pottery, "bark": bark, "embers": embers, "ground": ground, "street": street, "cobbles": lambda: street("cobbles"), "slabs": lambda: street("slabs"), "brick": brick, "tile": clay_tile, "cloth": cloth, "heap": straw_filled,
        "paint": painted, "glass": glass, "flame": flame}  # fmt: skip


# What the usual buildings are made of, with the attributes their pieces carry (kit.assemble). The renderer compiles these together,
# so that a second building doesn't wait minutes for a program of its own (render/look_scene.bring_beside).
_TURN = {"c0": 4, "c1": 4, "c2": 4, "nr": 3}
_TONED = {**_TURN, "tone": 4}
_CUT = {**_TONED, "at": 3, "dims": 4}
USUAL = {
    **dict.fromkeys(("bark", "beam", "board", "brick", "flag", "rod", "slate", "tile", "walling"), _CUT),
    **dict.fromkeys(("bed", "earth", "ground", "heap", "lime_out", "mortar", "pottery"), _TONED),
    **dict.fromkeys(("cloth", "straw"), {**_TONED, "at": 3}),
    "lime_in": {**_TONED, "soot": 1},
    "iron": _TURN,
    "glass": _TURN,
    "street": {**_TURN, "wet": 1, "worn": 1},
    **dict.fromkeys(("cobbles", "slabs"), {**_TURN, "laid": 1, "wet": 1, "worn": 1}),
}
# And what else other peoples and miners build of (folk.py): brought in only where one of these is there, a fire aside, since any house has one
FOLK = {
    **dict.fromkeys(("treebark", "hide", "bone", "crag", "turf", "glow"), _TONED),
    "leaf": {"c0": 4, "c1": 4, "c2": 4, "tone": 4, "at": 3},
    "embers": _TURN,
    "flame": {"at": 3},
}


@lru_cache(None)
def look(name: str) -> str:
    """The text of one of the looks above, for :func:`~orrunfx.core.look_nodes.put`."""
    return MADE[name]()
