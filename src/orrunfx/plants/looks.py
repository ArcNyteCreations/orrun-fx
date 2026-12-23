# SPDX-License-Identifier: GPL-3.0-or-later
"""How plants take light, as looks made of nodes (core/looks.py), so an artist can open and change them like any other.

A leaf reflects some light and lets some through, both coloured by its pigments; the colours stand on the mesh (``reflect``
and ``through``) so that a million leaves of many shades share one look."""

from __future__ import annotations

from ..core import looks
from ..core import values as V
from ..core.values import attr, f, vec
from . import bark
from .leaf import FAN
from .species import Species

ROUND = ("cap", "stem", "fruit")  # what is shaded smooth
_smooth = lambda a, b, x: f("smoothstep", a, b, x)  # noqa: E731


def _facing(back):
    return V.where(back > 0.5, 1.0, 0.0)


def rounded() -> V.Value:
    """The way a smooth surface faces, from ``round`` (mesh.py), so tubes and caps show no flat sides. Where that is 0, the face's own."""
    from ..core import nodegraph  # noqa: F401  (the nodes are registered in one order only: from here)
    from ..core.look_nodes import _from_object
    from ..core.look_nodes import N as facing

    r, n = attr("round", 3, "vector"), facing()
    m = _from_object(r, "normal")
    m = V.where(f("dot", m, n) < 0.0, m * -1.0, m)
    return V.where(f("dot", r, r) > 0.25, m, n)


def awake(part) -> V.Value | float:
    """How much of its glow a part of a plant shows: all of it, or what wakes it (someone near, or a map of yours)."""
    if part.glow_by == "always":
        return 1.0
    k = f("clamp", attr("near" if part.glow_by == "near" else "glow", 1), 0.0, 1.0)
    return float(part.glow_rest) + (1.0 - float(part.glow_rest)) * k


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
    stalk = f("clamp", attr("part", 1), 0.0, 1.0)
    refl = V.mix(refl, refl * 0.6 + vec(0.06, 0.07, 0.02), stalk)
    thr = thr * (1.0 - 0.9 * stalk)
    v = veins(s)
    if v is not None and L.veins > 0:
        m = v * (1.0 - stalk) * float(L.veins)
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
        out.emit = V.to(V.const(tuple(map(float, L.glow))) * float(L.glow_strength) * (0.04 + 0.96 * k) * awake(L), 3)
    return looks.dump(out, name=f"{s.name} {name}")


def flower_look(s: Species, name: str = "flower") -> str:
    F = s.flower
    refl, thr = attr("reflect", 3, "colour"), attr("through", 3, "colour")
    white = V.const((1.0, 1.0, 1.0))
    out = looks.Shader([looks.Lobe(white, {"base": refl, "roughness": V.const(0.6), "ior": V.const(1.4), **({"n": rounded()} if name in ROUND else {})}), looks.Lobe(thr, {"base": white}, "translucent")])
    if F.glow_strength > 0 and name != "stem":
        out.emit = V.to(refl * float(F.glow_strength) * awake(F), 3)
    return looks.dump(out, name=f"{s.name} {name}")


def bark_look(s: Species, name: str = "bark") -> str:
    """Bark on tubes, from ``wood`` (bark.py). Bricks carry theirs in shape and colour (wood.py)."""
    W = s.wood
    h = bark.height(s)
    out = looks.Shader([looks.Lobe(V.const((1.0, 1.0, 1.0)), {"n": rounded(), "base": bark.colour(s, h), "roughness": V.const(float(W.rough)), "ior": V.const(1.45), "spec_level": V.const(0.3)})])
    if W.glow_strength > 0:
        out.emit = V.to(V.const(tuple(map(float, W.glow))) * float(W.glow_strength) * (1.0 - _smooth(0.05, 0.35, h)) * _smooth(0.006, 0.09, bark.wood_here().r) * awake(W), 3)
    return looks.dump(out, name=f"{s.name} {name}")


def brick_look(s: Species, name: str = "trunk") -> str:
    """Bark that was baked onto bricks: their colour, and the glow of deep cracks where that is what the dark tone means."""
    W = s.wood
    cd = attr("Cd", 3, "colour")
    out = looks.Shader([looks.Lobe(V.const((1.0, 1.0, 1.0)), {"base": cd, "roughness": V.const(float(W.rough)), "ior": V.const(1.45), "spec_level": V.const(0.3)})])
    if W.glow_strength > 0:
        lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]  # noqa: E731
        dark, light = lum(W.crack), lum(W.old)
        out.emit = V.to(V.const(tuple(map(float, W.glow))) * float(W.glow_strength) * (1.0 - _smooth(dark, max(0.45 * light + 0.55 * dark, dark + 1e-3), lum((cd.x, cd.y, cd.z)))) * awake(W), 3)
    return looks.dump(out, name=f"{s.name} {name}")


def spore_look(colour, strength: float, name: str = "spore") -> str:
    """A mote: a pale speck that glows as much as its own ``fade`` says (motes.py)."""
    c = V.const(tuple(map(float, colour)))
    out = looks.Shader([looks.Lobe(V.const((1.0, 1.0, 1.0)), {"base": c * 0.8, "roughness": V.const(0.8)})])
    if strength > 0:
        out.emit = V.to(c * float(strength) * attr("fade", 1, default=1.0), 3)
    return looks.dump(out, name=name)
