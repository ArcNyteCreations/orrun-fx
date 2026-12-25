# SPDX-License-Identifier: GPL-3.0-or-later
"""Nodes that set a scene (docs/PLACING.md): a reference picture that only the view shows, a rope, cable or chain that hangs
between two points, and things hung along one."""

from __future__ import annotations

import math
from contextvars import ContextVar

import numpy as np

from . import attach as AT
from . import instances as I
from . import scene_objects as SO
from .evaluator import parallel_safe
from .geometry import Geometry, GeometryError
from .nodegraph import GraphError, Socket, node
from .params import ParamSpec
from .path_nodes import MAX_POINTS, _polylines, _tube

CABLE = "hanging_cable"
PICTURE = "reference_image"
GEO_OUT = Socket("geometry", "geometry")
ENDS = (("start", "start_on"), ("end", "end_on"))
WEIGHT = {"rope": 900.0, "cable": 3000.0, "chain": 7850.0}  # [kg/m3]
AIR, DRAG, EARTH = 1.2, 1.1, 9.81
LAY = 3.5  # a rope's strands go once round in this many of its widths
MOST_ROPE = 600_000  # points of a rope with strands; a finer one is drawn smooth
KINDS = ("rope", "cable", "chain")
HANG = ("things", "bulbs", "flags", "cloths")
FLAGS = np.array([[0.62, 0.05, 0.04], [0.85, 0.62, 0.10], [0.06, 0.20, 0.45], [0.80, 0.76, 0.66], [0.08, 0.32, 0.14]])
CLOTHS = np.array([[0.88, 0.86, 0.80], [0.80, 0.74, 0.62], [0.55, 0.63, 0.70], [0.68, 0.50, 0.42], [0.72, 0.76, 0.66]])  # undyed linen first, and washed-out dyes


def _place(label: str, help: str) -> ParamSpec:
    return ParamSpec(label, "m", soft_min=-5.0, soft_max=5.0, step=0.01, vector=True, help=help)


def _num(label, unit, lo, hi, soft, step=0.01, dec=3, help="") -> ParamSpec:
    return ParamSpec(label, unit, lo, hi, soft[0], soft[1], step, dec, help=help)


def _whole(label, lo, hi, soft, help="") -> ParamSpec:
    return ParamSpec(label, "", lo, hi, soft[0], soft[1], 1, 0, integer=True, help=help)


@node(PICTURE, "Reference Image", "geometry", "geometry", outputs=[GEO_OUT],
      params={"picture": ParamSpec("Image", text=True, max_len=4096, help="A picture, a numbered sequence (name_####.png) or a video"),
              "center": ParamSpec("Center", unit="m", soft_min=-2.0, soft_max=2.0, step=0.01, vector=True, help="Where it is"),
              "size": _num("Size", "m", 0.001, 10_000.0, (0.1, 10.0), help="Of the picture's longer side"),
              "offset_x": _num("Offset X", "", -100.0, 100.0, (-1.0, 0.0), help="Of the picture from its center, in widths: -0.5 puts its middle there"),
              "offset_y": _num("Offset Y", "", -100.0, 100.0, (-1.0, 0.0), help="In heights: -0.5 puts its middle there, 0 its lower edge"),
              "depth": ParamSpec("Depth", choices=("default", "front", "back"), help="default: things in front of it hide it. front: over everything. back: behind everything"),
              "side": ParamSpec("Side", choices=("both", "front", "back"), help="From which side it is seen"),
              "axis_aligned": ParamSpec("Only Axis Aligned", toggle=True, help="Shown only while the view looks straight at it"),
              "opacity": _num("Opacity", "", 0.0, 1.0, (0.0, 1.0), help="0: not there, 1: solid"),
              "frames": _whole("Frames", 1, 1_000_000, (1, 500), "How many pictures of a sequence or video play"),
              "start_frame": _whole("Start Frame", -1_000_000, 1_000_000, (0, 250), "The frame of the shot on which it begins"),
              "frame_offset": _whole("Offset", -1_000_000, 1_000_000, (0, 250), "Skips this many pictures at its beginning"),
              "cyclic": ParamSpec("Cyclic", toggle=True, help="Plays again and again")},
      defaults={"picture": "", "center": (0.0, 0.0, 0.0), "size": 2.0, "offset_x": -0.5, "offset_y": -0.5, "depth": "default", "side": "both",
                "axis_aligned": False, "opacity": 1.0, "frames": 1000, "start_frame": 0, "frame_offset": 0,
                "cyclic": False},
      summary="A picture to model against, seen only in the view")  # fmt: skip
def _picture(ctx, inputs, p):
    """A picture that stands in the scene to work against: a front and a side view of what is being modelled, a map on the ground. It
    is an object like an Empty: moved, turned, attached and hidden the same way, and no render shows it. It lies flat, its top
    towards +Y, until it is turned."""
    return {"geometry": Geometry()}


def picture_number(p: dict, frame: float) -> int:
    """Which picture of a sequence or a video shows at a frame of the shot."""
    n = max(1, int(p["frames"]))
    k = math.floor(frame) - int(p["start_frame"])
    k = k % n if p["cyclic"] else min(max(k, 0), n - 1)
    return k + int(p["frame_offset"])


# -- hanging -----------------------------------------------------------------------------------------------------------------
def _slack(h: float, v: float, length: float) -> float:
    """The catenary's ``a`` for a span ``h`` across and ``v`` up with ``length`` of cable: 2a sinh(h / 2a) = sqrt(length^2 - v^2)."""
    want = math.sqrt(max(length * length - v * v, 0.0)) / h
    if want <= 1.0 + 1e-12:
        return math.inf
    x = math.sqrt(6.0 * (want - 1.0)) if want < 3.0 else math.log(2.0 * want) + math.log(math.log(2.0 * want))
    for _ in range(60):  # sinh(x) = want * x
        f, d = math.sinh(x) - want * x, math.cosh(x) - want
        step = f / d
        x = max(x - step, 0.5 * x)
        if abs(step) < 1e-14 * x:
            break
    return 0.5 * h / x


def sag_of(h: float, v: float, length: float) -> float:
    """How far the cable hangs below the straight line between its ends, at the most, measured straight down."""
    if h < 1e-9 * max(length, 1e-9):
        return max(0.5 * (length - abs(v)), 0.0)
    a = _slack(h, v, length)
    if not math.isfinite(a):
        return 0.0
    x0 = 0.5 * h - a * math.asinh(v / (2.0 * a * math.sinh(0.5 * h / a)))
    x = x0 + a * math.asinh(v / h)  # where it runs as steeply as the line
    y = a * (math.cosh((x - x0) / a) - math.cosh(-x0 / a))
    return max(v * x / h - y, 0.0)


def length_for(h: float, v: float, sag: float) -> float:
    """The length of cable that hangs ``sag`` below the line between its ends."""
    d = math.hypot(h, v)
    if sag <= 0.0:
        return d
    lo, hi = d, d + 4.0 * sag + 1e-9
    while sag_of(h, v, hi) < sag:
        hi = d + 2.0 * (hi - d)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if sag_of(h, v, mid) < sag else (lo, mid)
        if hi - lo < 1e-13 * hi:
            break
    return 0.5 * (lo + hi)


def hang(A, B, length: float, share: np.ndarray, down=(0.0, 0.0, -1.0)) -> np.ndarray:
    """Points of a cable between ``A`` and ``B`` at ``share`` (0 to 1) of its length, pulled towards ``down``. Too short: a line."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    up = -np.asarray(down, float) / np.linalg.norm(down)
    way = B - A
    v = float(way @ up)
    flat = way - v * up
    h = float(np.linalg.norm(flat))
    if length <= math.hypot(h, v) * (1.0 + 1e-12):
        return A + np.asarray(share)[:, None] * way
    s = np.asarray(share, float) * length
    if h < 1e-6 * length:  # straight down and up again
        low = 0.5 * (length - v)
        y = np.where(s < low, -s, s - 2.0 * low)
        return A + y[:, None] * up + np.asarray(share)[:, None] * flat
    a = _slack(h, v, length)
    x0 = 0.5 * h - a * math.asinh(v / (2.0 * a * math.sinh(0.5 * h / a)))
    x = x0 + a * np.arcsinh(s / a + math.sinh(-x0 / a))
    y = a * (np.cosh((x - x0) / a) - math.cosh(-x0 / a))
    out = A + (x / h)[:, None] * flat + y[:, None] * up
    out[np.asarray(share) == 0.0], out[np.asarray(share) == 1.0] = A, B
    return out


def _links(A, B, length: float, n: int, down) -> tuple[np.ndarray, float]:
    """(the n + 1 points where the links of a chain meet, all as far apart, how far that is)."""
    f = np.linspace(0.0, 1.0, n + 1)
    P = hang(A, B, length, f, down)
    for _ in range(40):
        d = np.linalg.norm(np.diff(P, axis=0), axis=1)
        if np.ptp(d) < 1e-7 * d.mean():
            break
        s = np.diff(f) * d.mean() / np.maximum(d, 1e-12)
        f = np.concatenate([[0.0], np.cumsum(s) / s.sum()])
        P = hang(A, B, length, f, down)
    return P, float(np.linalg.norm(np.diff(P, axis=0), axis=1).mean())


def link_size(p: dict) -> tuple[float, float]:
    """(how far one link carries, how wide it is): its hole, along and across, comes from the thickness of its wire."""
    d = float(p["thickness"])
    return max(float(p["link_length"]) or 3.0 * d, 2.05 * d), max(float(p["link_width"]) or 3.4 * d, 3.05 * d)


def _link(p: dict) -> Geometry:
    """One link, lying along x with its flat side in xy: a wire bent into two half circles and two straights."""
    d, (pitch, width) = float(p["thickness"]), link_size(p)
    r = 0.5 * (width - d)  # of the bends, to the middle of the wire
    straight = max(pitch + d - 2.0 * r, 0.0) * 0.5
    m = max(6, int(p["sides"]))
    a = np.linspace(-0.5 * np.pi, 0.5 * np.pi, m + 1)
    # (a link shorter than it is wide has flattened ends)
    rx = min(r, 0.5 * (pitch + d))
    P = np.concatenate([np.stack([straight + rx * np.cos(a), r * np.sin(a)], 1), np.stack([-straight - rx * np.cos(a), -r * np.sin(a)], 1)])
    if straight < 1e-9:
        P = np.delete(P, [m, 2 * m + 1], axis=0)
    P = np.column_stack([P, np.zeros(len(P))])
    t = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    out = np.stack([t[:, 1], -t[:, 0], t[:, 2]], 1)
    c = 2.0 * np.pi * np.arange(m) / m
    ring = np.cos(c)[None, :, None] * out[:, None] + np.sin(c)[None, :, None] * np.array([0.0, 0.0, 1.0])
    n = len(P)
    k, j = np.arange(n)[:, None], np.arange(m)[None]
    q = np.stack([k * m + j, (k + 1) % n * m + j, (k + 1) % n * m + (j + 1) % m, k * m + (j + 1) % m], -1).reshape(-1, 4)
    g = Geometry.from_polys((P[:, None] + 0.5 * d * ring).reshape(-1, 3), q)
    g.set_attrib("point", "N", ring.reshape(-1, 3))
    return g


def pull(p: dict, time: float, length: float) -> np.ndarray:
    """Which way the cable is pulled: down, and along with the wind. Gusts swing it as a pendulum of its own sag swings."""
    speed = float(p["wind"])
    if speed <= 0.0:
        return np.array([0.0, 0.0, -1.0])
    d = float(p["thickness"]) * (2.0 if p["kind"] == "chain" else 1.0)
    heavy = float(p["weight"]) or WEIGHT[p["kind"]] * 0.25 * math.pi * float(p["thickness"]) ** 2 * (2.2 if p["kind"] == "chain" else 1.0)
    lean = 0.5 * AIR * DRAG * d * speed * speed / (heavy * EARTH)
    A, B = np.asarray(p["start"], float), np.asarray(p["end"], float)
    sag = max(sag_of(float(np.linalg.norm((B - A)[:2])), float(B[2] - A[2]), length), 0.02)
    w = math.sqrt(EARTH / sag) / (2.0 * math.pi)  # [1/s]
    seed = float(int(p["seed"])) * 1.7
    gust = 0.55 * math.sin(2 * math.pi * w * time + seed) + 0.45 * math.sin(2 * math.pi * 0.37 * w * time + 2.1 * seed + 1.0)
    side = math.atan(lean) * (1.0 + float(p["gusts"]) * gust)
    a = math.radians(float(p["wind_way"]))
    return np.array([math.sin(side) * math.cos(a), math.sin(side) * math.sin(a), -math.cos(side)])


def cable_length(p: dict) -> float:
    way = np.asarray(p["end"], float) - np.asarray(p["start"], float)
    return length_for(float(np.linalg.norm(way[:2])), float(way[2]), float(p["sag"])) if p["by"] == "sag" else float(p["length"])


@node(CABLE, "Hanging Cable", "geometry", "geometry", outputs=[GEO_OUT, Socket("curve", "geometry")],
      params={"kind": ParamSpec("Kind", choices=KINDS, help="rope: three twisted strands. cable: smooth. chain: links"),
              "start": _place("Start", "Where it is held at one end"), "end": _place("End", "And at the other"),
              "start_on": ParamSpec("Start on", text=True, max_len=256, help="An object that holds this end: it follows that object's own point"),
              "end_on": ParamSpec("End on", text=True, max_len=256, help="An object that holds the other end"),
              "by": ParamSpec("Hangs by", choices=("sag", "length"), help="sag: how far it hangs down. length: how much of it there is, which stays the same when an end moves"),
              "sag": _num("Sag", "m", 0.0, 1e5, (0.0, 3.0), help="How far it hangs below the straight line between its ends"),
              "length": _num("Length", "m", 0.001, 1e6, (0.1, 30.0), help="Shorter than the way between its ends: it is pulled straight"),
              "thickness": _num("Thickness", "m", 1e-5, 1e4, (0.002, 0.1), 0.001, 4, help="Of the rope or cable, or of a chain's wire"),
              "points": _whole("Points", 2, 100_000, (8, 256), "Along it (a rope with strands and a chain set their own)"),
              "sides": _whole("Sides", 3, 64, (6, 24), "Round it"),
              "link_length": _num("Link length", "m", 0.0, 1e4, (0.0, 0.3), 0.001, 4, help="Inside, from bend to bend. 0: three times the wire"),
              "link_width": _num("Link width", "m", 0.0, 1e4, (0.0, 0.3), 0.001, 4, help="Outside. 0: 3.4 times the wire"),
              "wind": _num("Wind", "m/s", 0.0, 100.0, (0.0, 20.0), 0.1, 1, help="Leans it and swings it"),
              "wind_way": _num("Wind Direction", "°", -36000.0, 36000.0, (0.0, 360.0), 1.0, 1, help="Where it blows to, from +X towards +Y"),
              "gusts": _num("Gusts", "", 0.0, 1.0, (0.0, 1.0), help="How much the wind comes and goes: 0 leans it and holds it there"),
              "weight": _num("Weight", "kg/m", 0.0, 1e5, (0.0, 5.0), help="Of a metre of it. 0: what its kind weighs"),
              "seed": _whole("Seed", 0, 1_000_000, (0, 100), "Another swing, so that two of them do not move as one")},
      defaults={"kind": "rope", "start": (-2.0, 0.0, 2.5), "end": (2.0, 0.0, 2.5), "start_on": "", "end_on": "", "by": "sag", "sag": 0.4, "length": 4.5,
                "thickness": 0.02, "points": 64, "sides": 10, "link_length": 0.0, "link_width": 0.0, "wind": 0.0, "wind_way": 90.0, "gusts": 0.5,
                "weight": 0.0, "seed": 0},
      timed=lambda p: float(p.get("wind") or 0.0) > 0.0 and float(p.get("gusts") or 0.0) > 0.0,
      summary="A {kind} from {start} to {end}")  # fmt: skip
def _cable(ctx, inputs, p):
    """A rope, cable or chain held at both ends, in the exact curve that its own weight gives it (a catenary). An end can be on an
    object, and then follows it. The curve output is its middle line, for Hang Along or any curve node."""
    A, B = np.asarray(p["start"], float), np.asarray(p["end"], float)
    if np.linalg.norm(B - A) < 1e-9 and p["by"] == "sag" and float(p["sag"]) <= 0.0:
        raise GeometryError("its two ends are at the same place: move one of them")
    length = cable_length(p)
    down = pull(p, float(ctx.time), length)
    whole = max(length, float(np.linalg.norm(B - A)))
    n = max(2, int(p["points"]))
    line = _line(hang(A, B, length, np.linspace(0.0, 1.0, n), down), down)
    d = float(p["thickness"])
    if p["kind"] == "chain":
        return {"geometry": _chain(A, B, length, whole, down, p), "curve": line}
    if p["kind"] == "rope":
        turns = whole / (LAY * d)
        m = max(n, int(math.ceil(10 * turns)) + 1)
        if 3 * m * max(5, int(p["sides"]) - 2) <= MOST_ROPE:
            return {"geometry": _plain(_rope(ctx, _line(hang(A, B, length, np.linspace(0.0, 1.0, m), down), down), d, turns, max(5, int(p["sides"]) - 2))), "curve": line}
    return {"geometry": _plain(_tube(ctx, {"geometry": line}, {"radius": 0.5 * d, "sides": int(p["sides"]), "twist": 0.0}, sides=True)["geometry"]), "curve": line}


def _line(P: np.ndarray, down: np.ndarray) -> Geometry:
    """The middle line with what goes along it: u, tangent, N (across, level) and down."""
    n = len(P)
    t = np.gradient(P, axis=0) if n > 2 else np.repeat(P[1:] - P[:1], 2, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    return _polylines({"P": P, "u": np.linspace(0.0, 1.0, n), "tangent": t, "N": _across(t, P, down), "down": np.broadcast_to(down, (n, 3)).copy()}, np.array([n]))


def _across(t: np.ndarray, P: np.ndarray, down: np.ndarray) -> np.ndarray:
    """The side of the plane the cable hangs in: the same all along it."""
    x = np.cross(P[-1] - P[0], down)
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(down, [1.0, 0.0, 0.0] if abs(down[0]) < 0.9 else [0.0, 1.0, 0.0])
    return np.broadcast_to(x / np.linalg.norm(x), t.shape).copy()


def _rope(ctx, line: Geometry, d: float, turns: float, sides: int) -> Geometry:
    """Three strands laid round each other."""
    P, t, X = (np.asarray(line.read("point", k), float) for k in ("P", "tangent", "N"))
    Y = np.cross(t, X)
    r = 0.5 * d / (1.0 + 2.0 / math.sqrt(3.0))  # three round strands that touch, inside a circle of the rope's width
    a = 2.0 * np.pi * turns * np.asarray(line.read("point", "u"), float)
    strands = [P + (0.5 * d - r) * (np.cos(a + k)[:, None] * X + np.sin(a + k)[:, None] * Y) for k in 2.0 * np.pi * np.arange(3) / 3.0]
    curves = _polylines({"P": np.concatenate(strands)}, np.full(3, len(P)))
    return _tube(ctx, {"geometry": curves}, {"radius": 1.06 * r, "sides": sides, "twist": 0.0})["geometry"]


def _chain(A, B, length: float, whole: float, down, p) -> Geometry:
    pitch, _w = link_size(p)
    n = max(1, round(whole / pitch))
    if n > 1_000_000:
        raise GeometryError("the chain has too many links: make them larger")
    straight = float(np.linalg.norm(B - A))
    L = max(n * pitch, straight)
    for _ in range(30):  # so much chain that each link is as long as it should be
        P, step = _links(A, B, L, n, down)
        if L <= straight or abs(step - pitch) < 1e-7 * pitch:
            break
        L = max(L * pitch / step, straight)
    t = np.diff(P, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    X = _across(t, P, down)
    X = X - (X * t).sum(1, keepdims=True) * t
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    Y = np.cross(t, X)
    odd = (np.arange(n) % 2 == 1)[:, None]
    side, flat = np.where(odd, X, Y), np.where(odd, -Y, X)  # each turned a quarter from the one before
    stretch = np.linalg.norm(np.diff(P, axis=0), axis=1) / pitch  # (above 1 only when it is pulled too far)
    M = np.stack([t * np.maximum(stretch, 1.0)[:, None], side, flat], 2)  # columns: where a link's own axes go
    return I.make(Geometry.from_points(0.5 * (P[1:] + P[:-1])), [_plain(_link(p))], np.zeros(n, np.int64), M)


# -- things along it ---------------------------------------------------------------------------------------------------------
@node("hang_along", "Hang Along", "geometry", "geometry", inputs=[Socket("curve", "geometry"), Socket("things", "geometry", multi=True)], outputs=[GEO_OUT],
      params={"hang": ParamSpec("Hang", choices=HANG, help="things: what is wired in, in turn, each by the middle of its top. bulbs, flags and cloths are made here"),
              "by": ParamSpec("Count by", choices=("count", "distance"), help="A number of them, or a distance between two"),
              "count": _whole("Count", 1, 100_000, (1, 50), "How many"),
              "distance": _num("Distance", "m", 1e-4, 1e5, (0.05, 5.0), help="From one to the next"),
              "margin": _num("Free ends", "", 0.0, 0.49, (0.0, 0.3), help="How much of each end stays bare, as a share of the length"),
              "drop": _num("Hangs below", "m", 0.0, 1e4, (0.0, 1.0), help="How far under the cable a thing's top is"),
              "size": _num("Size", "", 1e-4, 1e4, (0.1, 4.0), help="1: as it is. A bulb is 8 cm high, a flag 20 cm and a cloth 60 cm"),
              "random_size": _num("Random Size", "", 0.0, 0.9, (0.0, 0.5), help="Each a little smaller or larger"),
              "random_turn": _num("Random Turn", "°", 0.0, 360.0, (0.0, 360.0), 1.0, 1, help="Each turned about its own upright by up to this"),
              "uneven": _num("Uneven", "", 0.0, 1.0, (0.0, 1.0), help="0: evenly spaced. 1: as a hand in a hurry hangs them"),
              "along": ParamSpec("Turn with the cable", toggle=True, help="Their front follows the cable's way seen from above"),
              "seed": _whole("Seed", 0, 1_000_000, (0, 100), "Another random set")},
      defaults={"hang": "things", "by": "count", "count": 8, "distance": 0.5, "margin": 0.06, "drop": 0.0, "size": 1.0, "random_size": 0.0, "random_turn": 0.0,
                "uneven": 0.0, "along": True, "seed": 0},
      summary="{hang} along a cable")  # fmt: skip
def _hang_along(ctx, inputs, p):
    """Lanterns, flags, washing or anything else hung along a cable. They hang straight down however the cable runs, and lean with
    it in the wind."""
    line = inputs.get("curve")
    if line is None or not line.count("prim"):
        raise GraphError(f"node {ctx.node_id!r}: wire a Hanging Cable's curve into 'curve'")
    P = np.asarray(line.P, float)[line.prim_points(0)]
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    down = np.asarray(line.read("point", "down"), float)[line.prim_points(0)][0] if line.has_attrib("point", "down") else np.array([0.0, 0.0, -1.0])
    lo, hi = float(p["margin"]) * s[-1], (1.0 - float(p["margin"])) * s[-1]
    n = int(p["count"]) if p["by"] == "count" else int((hi - lo) / float(p["distance"]) + 1e-9) + 1
    if n > 1_000_000:
        raise GeometryError("too many things: use a larger distance")
    if p["by"] == "count":
        at = np.linspace(lo, hi, n) if n > 1 else np.array([0.5 * (lo + hi)])
    else:
        at = 0.5 * (lo + hi) + (np.arange(n) - 0.5 * (n - 1)) * float(p["distance"])
    rng = np.random.default_rng(int(p["seed"]))
    off, size, turn = rng.uniform(-0.5, 0.5, n), rng.uniform(-1.0, 1.0, n), rng.uniform(-0.5, 0.5, n)
    gap = (hi - lo) / max(n - 1, 1) if n > 1 else 0.0
    at = np.clip(at + 0.8 * float(p["uneven"]) * off * gap, 0.0, s[-1])
    k = float(p["size"]) * (1.0 + float(p["random_size"]) * size)

    def on(x) -> np.ndarray:
        return np.stack([np.interp(x, s, P[:, i]) for i in range(3)], -1)

    if p["hang"] in ("flags", "cloths"):
        return {"geometry": _sheets(on, at, k, s[-1], down, p, rng)}
    things = [_bulb()] if p["hang"] == "bulbs" else [g for g in inputs.get("things") or () if g is not None and (g.count("point") or g.refs)]
    if not things:
        raise GraphError(f"node {ctx.node_id!r}: wire what to hang into 'things'")
    way = P[-1] - P[0]
    a = np.full(n, math.atan2(way[1], way[0]) if p["along"] and np.hypot(way[0], way[1]) > 1e-9 else 0.0) + np.radians(float(p["random_turn"])) * turn
    z = -down
    x = np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1)
    x = x - (x @ z)[:, None] * z
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    M = np.stack([x, np.cross(z, x), np.broadcast_to(z, (n, 3))], 2) * k[:, None, None]  # columns: where a thing's own axes go
    which = np.arange(n) % len(things)
    tops = np.stack([_top(g) for g in things])[which]
    Q = on(at) + down * float(p["drop"]) - np.einsum("nij,nj->ni", M, tops)
    return {"geometry": I.make(Geometry.from_points(Q), things, which, M)}


def _plain(g: Geometry) -> Geometry:
    """``g`` (changed in place), over which the view draws no wires: a rope is nothing but lines (app/geo_overlay.py)."""
    if g.count("prim"):
        g.set_attrib("prim", "ready_made", np.ones(g.count("prim"), bool))
    return g


def _dyed(g: Geometry, colours, which: np.ndarray, roughness: float) -> Geometry:
    """``g`` (changed in place) in several ``colours`` (as a screen shows them): face i in colour ``which[i]``."""
    from . import look_nodes as LN
    from . import looks as L
    from . import values as V

    for i in np.unique(which):
        on = which == i
        look = L.Shader([L.Lobe(V.to(V.const(1.0), 3), {"base": V.const(np.asarray(colours[i], float) ** 2.2, "colour"), "roughness": V.const(roughness), "n": LN.N()})])
        LN.put(g, L.dump(look), V.host(1, lambda _here, on=on: on.astype(np.float32), "yes/no"))
    return _plain(g)


def _top(g: Geometry) -> np.ndarray:
    lo, hi = (np.asarray(v, float) for v in I.box_of(g))
    return np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), hi[2]])


def _turned(rows, sides: int = 20) -> Geometry:
    """A closed body turned about z from (height, radius) rows, top first, both ends on the axis."""
    z, r = np.asarray(rows, float).T
    a = 2.0 * np.pi * np.arange(sides) / sides
    ring = np.stack([np.cos(a), np.sin(a)], 1)
    P = [np.array([[0.0, 0.0, z[0]]]), *(np.column_stack([ring * q, np.full(sides, h)]) for h, q in zip(z[1:-1], r[1:-1], strict=True)), np.array([[0.0, 0.0, z[-1]]])]
    j, m = np.arange(sides), len(z) - 2
    faces = [[0, 1 + i, 1 + (i + 1) % sides] for i in j]
    for k in range(m - 1):
        o, u = 1 + k * sides, 1 + (k + 1) * sides
        faces += [[o + i, u + i, u + (i + 1) % sides, o + (i + 1) % sides] for i in j]
    o, last = 1 + (m - 1) * sides, 1 + m * sides
    faces += [[o + i, last, o + (i + 1) % sides] for i in j]
    return Geometry.from_polys(np.concatenate(P), faces)


def _bulb() -> Geometry:
    """A light bulb with its socket, 8 cm high."""
    a = np.linspace(0.62, np.pi, 11)
    glass = _turned([(-0.024, 0.0), (-0.0241, 0.0135), *zip(-0.053 + 0.027 * np.cos(a[1:-1]), 0.027 * np.sin(a[1:-1]), strict=True), (-0.08, 0.0)])
    base = _turned([(0.0, 0.0), (0.0, 0.009), (-0.004, 0.0145), (-0.026, 0.0145), (-0.026, 0.0)])
    of = np.repeat([0, 1], [glass.count("prim"), base.count("prim")])
    return _dyed(Geometry.merge([glass, base]), ((1.0, 0.86, 0.62), (0.12, 0.12, 0.12)), of, 0.25)


def _sheets(on, at, k, length: float, down, p, rng) -> Geometry:
    """Flags (pointed) or cloths, their upper edge on the cable itself, a little wavy lower down."""
    flag = p["hang"] == "flags"
    wide, high = (0.17, 0.20) if flag else (0.45, 0.60)
    nu, nv = (7, 8) if flag else (15, 16)
    u, v = np.meshgrid(np.linspace(-0.5, 0.5, nu), np.linspace(0.0, 1.0, nv))
    i = np.arange(nv - 1)[:, None] * nu + np.arange(nu - 1)[None]
    quads = np.stack([i, i + nu, i + nu + 1, i + 1], -1).reshape(-1, 4)
    n = len(at)
    wave, phase, tall = rng.uniform(0.5, 1.0, n), rng.uniform(0.0, 2.0 * np.pi, n), rng.uniform(0.75, 1.15, n)
    parts, colour = [], []
    for j in range(n):
        w = (1.0 - v) if flag else np.ones_like(v)
        x = np.clip(at[j] + u * w * wide * k[j], 0.0, length)
        top = on(x.ravel())
        mid = on(np.clip([at[j] - 0.01, at[j] + 0.01], 0.0, length))
        side = np.cross(mid[1] - mid[0], down)
        side = side / max(float(np.linalg.norm(side)), 1e-12)
        h = high * k[j] * (1.0 if flag else tall[j])
        bend = (0.10 if flag else 0.05) * h * wave[j] * v * np.sin(2.0 * np.pi * u * w * (1.0 if flag else 1.6) + phase[j] + 1.5 * v)
        parts.append(top + ((float(p["drop"]) + h * v)[..., None] * down).reshape(-1, 3) + bend.reshape(-1, 1) * side)
        colour.append(j % len(FLAGS) if flag else int(rng.integers(len(CLOTHS))))
    if not parts:
        return Geometry()
    if n * nu * nv > MAX_POINTS:
        raise GeometryError("too many flags: use a larger distance")
    out = Geometry.from_polys(np.concatenate(parts), np.concatenate([quads + j * nu * nv for j in range(n)]))
    out.set_attrib("point", "uv", np.tile(np.stack([u.ravel() + 0.5, 1.0 - v.ravel()], 1), (n, 1)))
    return _dyed(out, FLAGS if flag else CLOTHS, np.repeat(colour, len(quads)), 0.9)


for _k in (PICTURE, CABLE, "hang_along"):
    parallel_safe(_k)


_asking: ContextVar[frozenset] = ContextVar("cables_asked", default=frozenset())


# -- ends on objects ---------------------------------------------------------------------------------------------------------
def tied(data: dict | None) -> list[str]:
    """The cables with an end on an object."""
    return [k for k, n in ((data or {}).get("nodes") or {}).items() if n.get("type") == CABLE and any(n["params"].get(on) for _p, on in ENDS)]


def held(data: dict, scene, frame: float, motion=None) -> dict:
    """The graph with every cable end that is on an object where that object is at ``frame``. The same graph when there is none."""
    ks = tied(data)
    if not ks:
        return data
    where = AT.Places(data, scene, frame, motion)
    out = data
    for k in ks:
        p, new = data["nodes"][k]["params"], {}
        key = _object_of(data, k)
        back = None if key is None else where.place(key)  # the cable may have been moved itself: its ends stay on their objects
        for end, on in ENDS:
            M = where.place(p[on]) if p.get(on) and p[on] != key else None
            if M is not None:
                x = M[:3, 3] if back is None else np.linalg.solve(back, M[:, 3])[:3]
                new[end] = [float(v) for v in x]
        if new:
            if out is data:
                out = {**data, "nodes": dict(data["nodes"])}
            n = data["nodes"][k]
            out["nodes"][k] = {**n, "params": {**p, **new}}
    return out


def _object_of(data: dict, node: str) -> str | None:
    """The object whose chain starts from ``node``."""
    return next((k for k in SO.records(data) if (end := SO.end_of(data, k)) is not None and AT.chain(data, end)[-1] == node), None)


def holder_moves(g, node: str) -> bool:
    """Whether an object that holds an end of the cable moves in the shot (``g``: a Graph)."""
    asked = _asking.get()
    if node in asked:  # (what holds it hangs on it, by hand in the file: that is no reason to move)
        return False
    was = _asking.set(asked | {node})
    try:
        p = g.nodes[node]["params"]
        for _end, on in ENDS:
            name = p.get(on)
            if not name:
                continue
            end = SO.end_of(g.data, name) or (name if name in g.nodes else None)
            if end is None or any(g.time_dependent(k) for k in AT.placing(g.data, end)) or AT._moves(g, name, set()):
                return True
        return False
    finally:
        _asking.reset(was)


def let_go(data: dict, scene, holders: set[str] | None, frame: float = 0.0, motion=None, only: str | None = None) -> dict[str, dict]:
    """{cable node: settings} with which its ends stay where they are without the objects ``holders`` (none: any) that hold them now.
    ``only``: this cable alone."""
    out = {}
    for k in tied(data):
        p = data["nodes"][k]["params"]
        free = [(end, on) for end, on in ENDS if p.get(on) and (holders is None or p[on] in holders)]
        if free and only in (None, k):
            now = held(data, scene, frame, motion)["nodes"][k]["params"]
            out[k] = {x: v for end, on in free for x, v in ((end, now[end]), (on, ""))}
    return out
