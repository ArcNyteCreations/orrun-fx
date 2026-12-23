# SPDX-License-Identifier: GPL-3.0-or-later
"""How plants take light, as looks made of nodes (core/looks.py), so an artist can open and change them like any other.

A leaf reflects some light and lets some through, both coloured by its pigments; the colours stand on the mesh (``reflect``
and ``through``) so that a million leaves of many shades share one look."""

from __future__ import annotations

from ..core import looks
from ..core import values as V
from ..core.values import attr, f, vec
from .leaf import FAN
from .species import Species

_smooth = lambda a, b, x: f("smoothstep", a, b, x)  # noqa: E731


def _facing(back):
    return V.where(back > 0.5, 1.0, 0.0)


def veins(s: Species) -> V.Value | None:
    """1 on a leaf's veins, 0 between them."""
    L = s.leaf
    if L.outline in ("needle", "scale", "strap") or L.veins <= 0.0 and L.glow_strength <= 0.0:
        return None
    at = attr("at", 3)
    if L.outline in FAN:
        n = max(3.0, 2.0 * L.lobes + 1.0) if L.outline == "hand" else 7.0
        turn = at.y * 3.14159265 / 2.35 * n
        off = f("abs", turn - f("floor", turn + 0.5)) * at.x  # how far from the nearest main nerve
        main = 1.0 - _smooth(0.02, 0.10, off)
        side = f("fract", at.x * float(L.vein_pairs) - off * 3.0)
        return f("max", main, (1.0 - _smooth(0.0, 0.14, f("min", side, 1.0 - side))) * 0.55)
    across = f("abs", at.y)
    main = 1.0 - _smooth(0.02, 0.09, across)
    side = f("fract", at.x * float(L.vein_pairs) - across * 0.9)
    return f("max", main, (1.0 - _smooth(0.0, 0.13, f("min", side, 1.0 - side))) * (0.75 - 0.4 * across))


def leaf_look(s: Species, name: str = "leaf") -> str:
    L = s.leaf
    refl, thr = attr("reflect", 3, "colour"), attr("through", 3, "colour")
    v = veins(s)
    if v is not None and L.veins > 0:
        part = 1.0 - f("min", attr("part", 1), 1.0)
        m = v * part * float(L.veins)
        refl = refl * (1.0 + m * 0.7)
        thr = thr * (1.0 - m * 0.55)
    under = _facing(attr("sh_back", 1))
    pale = 0.35 + 0.65 * float(L.hair)
    refl = V.mix(refl, refl * 0.8 + vec(0.075, 0.085, 0.065) * pale, under)
    rough = V.mix(V.const(0.62 - 0.35 * float(L.gloss)), 0.75, under)
    has = {"base": refl, "roughness": V.to(rough, 1), "ior": V.const(1.42), "spec_level": V.const(0.5)}
    if L.hair > 0:
        has |= {"sheen_w": V.const(0.5 * float(L.hair)), "sheen_rough": V.const(0.4)}
    out = looks.Shader([looks.Lobe(V.const((1.0, 1.0, 1.0)), has), looks.Lobe(V.const((1.0, 1.0, 1.0)), {"base": thr}, "translucent")])
    if L.glow_strength > 0:
        k = v if v is not None else V.const(1.0)
        out.emit = V.to(V.const(tuple(map(float, L.glow))) * float(L.glow_strength) * (0.04 + 0.96 * k), 3)
    return looks.dump(out, name=f"{s.name} {name}")


def flower_look(s: Species, name: str = "flower") -> str:
    F = s.flower
    refl, thr = attr("reflect", 3, "colour"), attr("through", 3, "colour")
    white = V.const((1.0, 1.0, 1.0))
    out = looks.Shader([looks.Lobe(white, {"base": refl, "roughness": V.const(0.6), "ior": V.const(1.4)}), looks.Lobe(thr, {"base": white}, "translucent")])
    if F.glow_strength > 0:
        out.emit = V.to(refl * float(F.glow_strength), 3)
    return looks.dump(out, name=f"{s.name} {name}")


def bark_look(s: Species, name: str = "bark") -> str:
    """Bark on tubes: ``wood`` is (metres along, turns round, radius). Bricks carry their own bark (wood.py)."""
    W = s.wood
    w = attr("wood", 3)
    r = w.z
    old = _smooth(0.006, 0.09, r)
    a = w.y * 6.2831853
    size = f("clamp", r * 0.9, 0.004, float(max(W.bark_size, 1e-3)))
    p = vec(f("cos", a) * r / size, f("sin", a) * r / size, w.x / (size * float(max(W.bark_long, 0.05))), attr("obj_random", 1) * 40.0)
    n = V.noise(p, 4, detail=4.0, rough=0.6)
    crack = _smooth(0.42, 0.60, n)
    base = V.mix(V.const(tuple(map(float, W.young))), V.const(tuple(map(float, W.old))), old)
    grime = 0.75 + 0.5 * V.noise(p * 0.21, 4, detail=2.0)
    base = V.mix(V.mix(base, V.const(tuple(map(float, W.crack))), old * 0.85), base, crack) * grime
    if W.moss > 0:
        up = _smooth(0.0, 0.8, attr("N", 3).z * 0.6 + V.noise(p * 0.12, 4, detail=2.0) * 1.6 - 1.3 + float(W.moss))
        base = V.mix(base, V.const((0.045, 0.085, 0.018)), up)
    out = looks.Shader([looks.Lobe(V.const((1.0, 1.0, 1.0)), {"base": V.to(base, 3), "roughness": V.const(float(W.rough)), "ior": V.const(1.45), "spec_level": V.const(0.3)})])
    if W.glow_strength > 0:
        out.emit = V.to(V.const(tuple(map(float, W.glow))) * float(W.glow_strength) * (1.0 - crack) ** 2 * old, 3)
    return looks.dump(out, name=f"{s.name} {name}")
