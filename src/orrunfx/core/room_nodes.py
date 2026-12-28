# SPDX-License-Identifier: GPL-3.0-or-later
"""Interior Room: a furnished room behind a flat window, for the houses nobody goes into.

The ray that meets the pane goes on into a box: it finds the walls, a sofa, a table, a cupboard, a lamp by plain arithmetic, so
the room shifts behind the frame as a real one does when the camera moves, and costs a texture. Each window has a room of its own."""

from __future__ import annotations

import math

from . import value_ops as O
from . import values as V
from .look_nodes import N, P, is_zero, seen, view
from .params import ParamSpec
from .value_nodes import colour, free, num, value_node, vec3
from .values import Value, f, vec, where


def _box(o, d, lo, hi) -> tuple[Value, Value, Value]:
    """(where the ray goes in, whether it does, how light the side it meets is: tops most, ends least)."""
    a, b = [(lo[k] - o[k]) / d[k] for k in range(3)], [(hi[k] - o[k]) / d[k] for k in range(3)]
    near = [f("min", x, y) for x, y in zip(a, b, strict=True)]
    far = [f("max", x, y) for x, y in zip(a, b, strict=True)]
    t0, t1 = f("max", near[0], f("max", near[1], near[2])), f("min", far[0], f("min", far[1], far[2]))
    side = where(near[2] >= t0, 1.0, where(near[1] >= t0, 0.8, 0.62))
    return t0, O.both(t0 < t1, t0 > 0.0), side


def _near(x, reach: float, dark: float) -> Value:
    """Darker towards a corner ``x`` metres away."""
    return 1.0 - dark * f("exp", -f("max", x, 0.0) / reach)


@value_node("look_room", "Interior Room", {
    "at": free("vector"), "width": num("Room Width", 4.0, 0.5, 100.0, (2.0, 8.0), unit="m"),
    "height": num("Room Height", 2.8, 0.5, 100.0, (2.2, 5.0), unit="m"), "depth": num("Room Depth", 4.5, 0.2, 100.0, (1.0, 10.0), unit="m"),
    "move": vec3("Translation", unit="m"), "seed": num("Seed", 0.0, soft=(0.0, 100.0), step=1.0, help="Other rooms"),
    "walls": colour("Walls", (0.75, 0.7, 0.62)), "floor": colour("Floor", (0.32, 0.2, 0.12)),
    "variety": num("Variety", 0.6, 0.0, 1.0, help="How much the rooms' colors differ"),
    "daylight": num("Daylight", 0.3, 0.0, soft=(0.0, 5.0), help="Light that falls in through the window"),
    "lamps": num("Lights", 1.0, 0.0, soft=(0.0, 20.0), help="How bright a lit room is"),
    "lit": num("Lit Rooms", 0.4, 0.0, 1.0, help="The share of rooms with the lamp on"),
    "warmth": num("Light Color", 2800.0, 1000.0, 12000.0, (1800.0, 7000.0), 50.0, 0, "K"),
    "curtains": num("Curtains", 0.35, 0.0, 1.0, help="How far they are drawn, more or less, from room to room")},
            {"furniture": (ParamSpec("Furniture", toggle=True, help="A sofa, a table, a cupboard, a lamp and a picture"), True)},
            outs=("light", "distance", "lit", "random"), category="material", summary="Rooms {width} by {height}, {lit} lit")  # fmt: skip
def _room(S, p, ctx):
    """A room behind a flat window. Wire Light into a Surface's glow colour (glow 1, a dark colour, low roughness for the pane).
    Rooms lie side by side along the wall and one over the other: set their size to the spacing of the windows and slide them with Move.
    At: metres along the wall and up, when the wall's own place won't do."""
    n = seen("sh_ng", 3, N(), "vector")
    across = f("normalize", where(f("abs", n.z) > 0.999, vec(1.0, 0.0, 0.0), f("cross", vec(0.0, 0.0, 1.0), n)))
    up = f("cross", n, across)
    way = -view()
    small = lambda x: where(f("abs", x) < 1e-5, 1e-5, x)  # noqa: E731
    dx, dy, dz = small(f("dot", way, across)), f("max", -f("dot", way, n), 1e-4), small(f("dot", way, up))
    W, H, D = (f("max", S[k], 0.01) for k in ("width", "height", "depth"))
    at = S["at"] if S["at"] is not None else vec(f("dot", P(), across), f("dot", P(), up), 0.0)
    a, b = (at.x - S["move"].x) / W, (at.y - S["move"].z) / H
    ia, ib = f("floor", a), f("floor", b)
    # numbers of its own for each room: by its place on the wall, the way the wall looks and the object
    facing = f("floor", f("atan2", n.y, n.x) * (4.0 / math.pi) + 0.31)
    r = [O.white_noise(vec(ia, ib, facing * 7.0 + k), S["seed"] + seen("obj_random", 1, 0.5) * 61.0, 4, colour=True) for k in (0.0, 100.0, 200.0, 300.0)]
    lit = where(r[0].x < S["lit"], 1.0, 0.0)
    turn = r[0].y < 0.5  # half of them the other way round
    x = (a - ia) * W
    o = (where(turn, W - x, x), V.const(0.0), (b - ib) * H)
    d = (where(turn, -dx, dx), dy, dz)
    # the empty room: the first wall in the ray's way
    to = [where(d[k] > 0.0, end - o[k], -o[k]) / d[k] for k, end in enumerate((W, D, H))]
    t = f("min", to[0], f("min", to[1], to[2]))
    on_side, on_back = to[0] <= t, to[1] <= t
    q = [o[k] + d[k] * t for k in range(3)]
    tint = lambda c, by, much: c * V.mix(V.const((1.0, 1.0, 1.0), "colour"), 0.35 + by * 1.1, S["variety"] * much)  # noqa: E731
    walls, floor = tint(S["walls"], r[1], 0.8), tint(S["floor"], r[2].x, 0.7)
    boards = 0.88 + 0.12 * where(f("abs", f("fract", q[0] / 0.14) - 0.5) > 0.47, 0.0, 1.0)
    ground = d[2] < 0.0
    paint = where(on_side, walls * 0.85, where(on_back, walls, where(ground, floor * boards, V.const((0.8, 0.8, 0.78), "colour"))))
    shade = where(on_side, _near(D - q[1], 0.3, 0.4) * _near(q[2], 0.2, 0.4) * _near(H - q[2], 0.3, 0.3),
                  where(on_back, _near(q[0], 0.3, 0.4) * _near(W - q[0], 0.3, 0.4) * _near(q[2], 0.2, 0.4) * _near(H - q[2], 0.3, 0.3),
                        _near(q[0], 0.3, 0.4) * _near(W - q[0], 0.3, 0.4) * _near(D - q[1], 0.3, 0.4)))  # fmt: skip
    skirting = O.both(f("max", where(on_side, 1.0, 0.0), where(on_back, 1.0, 0.0)) > 0.5, q[2] < 0.1)
    paint = where(skirting, V.const((0.75, 0.73, 0.7), "colour"), paint)
    glow = V.const(0.0)
    lamp = (W - f("min", W * 0.12, 0.45), D - f("min", D * 0.12, 0.5), H * 0.55)
    if p["furniture"]:
        k = H / 2.8
        sofa_w = f("min", 1.5 + 0.8 * r[1].x, W * 0.6)
        sofa_x = 0.08 * W + r[1].y * (0.72 * W - sofa_w)
        cloth = tint(V.const((0.35, 0.33, 0.32), "colour"), r[2], 1.0)
        wood = tint(V.const((0.3, 0.17, 0.09), "colour"), r[2].z, 0.6)
        # a door in the side wall, a picture over the sofa
        door = O.both(O.both(on_side, d[0] > 0.0), O.both(f("abs", q[1] - 0.3 * D) < 0.45, q[2] < 2.05 * k))
        paint = where(door, wood * 1.6, paint)
        px, pz = f("abs", q[0] - (sofa_x + 0.5 * sofa_w)), f("abs", q[2] - 1.55 * k)
        half = 0.3 + 0.25 * r[3].x
        framed = O.both(on_back, O.both(px < half, pz < 0.3 * k))
        inner = O.both(px < half - 0.04, pz < 0.3 * k - 0.04)
        paint = where(framed, where(inner, V.mix(r[3].as_("colour"), V.const((0.8, 0.78, 0.7), "colour"), 0.4), V.const((0.04, 0.03, 0.03), "colour")), paint)
        cup_h, cup_y = (0.8 + 1.2 * r[1].z) * k, 0.3 * D
        cup = where(r[3].y < 0.7, 0.42, -1.0)  # not every room has one
        tx, ty, th = (0.38 + 0.24 * r[2].y) * W, 0.45 * D, (0.42 + 0.32 * r[3].z) * k
        tw = f("min", 0.65, W * 0.18)
        table = where(r[2].x < 0.8, 1.0, -1.0) * tw
        blocks = [
            ((sofa_x, D - 0.95, 0.0), (sofa_x + sofa_w, D - 0.05, 0.43 * k), cloth, 0.0, True),
            ((sofa_x, D - 0.3, 0.0), (sofa_x + sofa_w, D - 0.05, 0.85 * k), cloth * 0.9, 0.0, False),
            ((sofa_x, D - 0.95, 0.0), (sofa_x + 0.16, D - 0.05, 0.62 * k), cloth * 0.95, 0.0, False),
            ((sofa_x + sofa_w - 0.16, D - 0.95, 0.0), (sofa_x + sofa_w, D - 0.05, 0.62 * k), cloth * 0.95, 0.0, False),
            ((V.const(0.0), cup_y, 0.0), (cup, cup_y + 0.3 * D, cup_h), wood, 0.0, True),
            ((tx - table, ty - 0.4, th - 0.05), (tx + table, ty + 0.4, th), wood * 1.3, 0.0, False),
            ((tx - 0.1 * table, ty - 0.06, 0.0), (tx + 0.1 * table, ty + 0.06, th - 0.05), wood, 0.0, True),
            ((lamp[0] - 0.015, lamp[1] - 0.015, 0.0), (lamp[0] + 0.015, lamp[1] + 0.015, lamp[2] - 0.1), V.const((0.05, 0.05, 0.05), "colour"), 0.0, True),
            ((lamp[0] - 0.17, lamp[1] - 0.17, lamp[2] - 0.15), (lamp[0] + 0.17, lamp[1] + 0.17, lamp[2] + 0.15), V.const((0.8, 0.74, 0.62), "colour"), 1.0, False),
        ]  # fmt: skip
        # soft shadows where things stand on the floor
        stood = V.const(1.0)
        for lo, hi, _c, _g, stands in blocks:
            if stands:
                ox, oy = (f("max", f("max", lo[i] - q[i], q[i] - hi[i]), 0.0) for i in (0, 1))
                there = where(hi[0] > lo[0], 1.0, 0.0)
                stood = stood * (1.0 - 0.5 * there * f("exp", -f("sqrt", ox * ox + oy * oy) / 0.12))
        shade = where(O.both(ground, O.both(V.not_(on_side), V.not_(on_back))), shade * stood, shade)
        for lo, hi, c, g, _s in blocks:
            t0, hit, side = _box(o, d, lo, hi)
            hit = O.both(hit, t0 < t)
            t, paint, shade, glow = where(hit, t0, t), where(hit, c, paint), where(hit, side, shade), where(hit, g, glow)
        q = [o[i] + d[i] * t for i in range(3)]
        shade = shade * where(q[2] < 0.6, 0.75 + 0.25 * f("smoothstep", 0.0, 0.5, q[2]), 1.0)
    # daylight falls off into the room, the lamp's round it
    day = S["daylight"] * (0.12 + 0.88 * f("exp", -0.9 * q[1] / H))
    away = sum((q[i] - lamp[i]) * (q[i] - lamp[i]) for i in range(3))
    warm = O.blackbody(S["warmth"]).as_("colour")
    warm = warm / f("max", 0.2126 * warm.x + 0.7152 * warm.y + 0.0722 * warm.z, 1e-6)
    bulb = S["lamps"] * lit
    light = paint * (shade * day) + paint * warm * (shade * bulb * (0.22 + 1.1 / (1.0 + away)) * (1.0 - glow)) + warm * (bulb * glow * 4.0)
    if not is_zero(S["curtains"]):
        back = 0.06
        tc = back / d[1]
        cx, cz = o[0] + d[0] * tc, o[2] + d[2] * tc
        drawn = O.clamp(S["curtains"] + (r[3].z - 0.5) * 0.9 * where(S["curtains"] < 0.999, 1.0, 0.0)) * where(S["curtains"] > 0.0, 0.5, 0.0) * W
        hung = O.both(O.both(tc < t, O.both(cz > 0.0, cz < H)), O.both(f("max", where(cx < drawn, 1.0, 0.0), where(cx > W - drawn, 1.0, 0.0)) > 0.5, O.both(cx > 0.0, cx < W)))
        folds = 0.8 + 0.2 * f("sin", cx * (2.0 * math.pi / 0.13) + 1.5 * f("sin", cx * 9.0))
        stuff = tint(V.const((0.62, 0.58, 0.52), "colour"), r[3], 1.0)
        light = where(hung, stuff * (folds * S["daylight"]) + stuff * warm * (folds * bulb * 0.3), light)
        t = where(hung, tc, t)
    return light.as_("colour"), t, lit, r[0].z


__all__: list[str] = []
