# SPDX-License-Identifier: GPL-3.0-or-later
"""The nodes for windows in the scene (docs/WINDOWS.md): Window, and what goes in it. An item shows by itself too, and carries a note
that lets a Window lay it out again at its own width. The layout is in ``windows.py``."""

from __future__ import annotations

import re

import numpy as np

from . import value_nodes as VN
from . import values as V
from . import windows as X
from .geometry import Geometry, GeometryError
from .nodegraph import Socket
from .params import ParamSpec
from .scene_nodes import stamp
from .text_nodes import FONT_HELP, filled, fine, one, typed
from .value_geo_nodes import GEO, geo_node
from .value_nodes import choice, num, vec3, whole, words
from .window_icons import ICONS

_ROLE_HELP = "A colour of the window's look, or own"
_SHOWN = (num("Visible", 1.0, 0.0, 1.0, help="How much of it is there; key it to bring this part in by itself").spec, 1.0)


def _yes(label: str, d: bool, help: str = "") -> tuple:
    return ParamSpec(label, toggle=True, help=help), d


def _role(label: str = "Colour", d: str = "text") -> dict:
    return {"colour": (choice(label, X.ROLES, help=_ROLE_HELP), d), "own_colour": (_light("Custom Color", "For own"), (1.0, 1.0, 1.0))}


def _light(label: str, help: str = "") -> ParamSpec:
    return ParamSpec(label, "", 0.0, 1.0, 0.0, 1.0, 0.01, 3, vector=True, help=help)


def _own(p: dict):
    return [float(c) for c in p["own_colour"]] if p["colour"] == "own" else None


def _said(S, p, name: str) -> str:
    return S[name] if S[name] is not p[name] else typed(p[name])


_SIZE = (num("Size", 1.0, 0.05, 50.0, (0.5, 4.0), help="Beside the window's text size").spec, 1.0)
_AS_WINDOW = "as window"


def item_node(name: str, label: str, sockets: dict, options: dict, summary: str, **kw):
    return geo_node(name, label, sockets, options, geos=(), outs=(GEO,), category="windows", cls="geometry", summary=summary, **kw)


def _values() -> dict:
    """Numbers a text can write, to key or to wire in."""
    return {k: num(k, 0.0, soft=(0.0, 100.0)) for k in "abcd"}


def _put_in(text: str, S) -> str:
    if "{" not in text and "}" not in text:
        return text
    for name in re.findall(r"(?<!\{)\{([^{}:]*)(?::[^{}]*)?\}", text):
        if name.strip() not in ("", *"abcd", *"0123"):
            raise V.ValueError_(f"{{{name}}} is not one of its values: write {{a}}, {{b}}, {{c}} or {{d}}, or {{{{ and }}}} for the signs themselves")
    return filled(text, [(k, one(S[k], k)) for k in "abcd"], [])


@item_node("window_text", "Window Text", {"text": words("Text", "Text", "{a} writes the value at a, {b:.1f} b with one decimal. [b]bold[/], [i], [u], [gold]colour[/], :heart: an icon, \\n a new line", 20_000),
                                          **_values()}, {
    "size": _SIZE, "across": (choice("Align X", ("left", "middle", "right", "justify")), "left"), **_role(), "font": (ParamSpec("Font", text=True, max_len=4096, help=FONT_HELP + "; empty: the look's"), ""),
    "spacing": (num("Character Spacing", 1.0, 0.0, 100.0, (0.5, 2.0)).spec, 1.0), "lines": (num("Line Spacing", 1.0, 0.1, 100.0, (0.5, 2.0)).spec, 1.0),
    "shown": _SHOWN, "writing": (choice("Text Animation", (_AS_WINDOW, *X.WRITING)), _AS_WINDOW)}, "Text[: {text}]")  # fmt: skip
def _w_text(G, S, p, ctx):
    """A text in a window. It breaks lines to fit, and can count: write {a:.0f} and key a."""
    text = _put_in(_said(S, p, "text"), S)
    return X.alone("text", {"text": fine(text), "size": float(p["size"]), "across": p["across"], "colour": p["colour"], "own": _own(p), "font": p["font"], "spacing": float(p["spacing"]),
                            "lines": float(p["lines"]), "shown": float(p["shown"]), "writing": "" if p["writing"] == _AS_WINDOW else p["writing"]})  # fmt: skip


@item_node("window_list", "Window List", {"rows": words("Rows", "Strength | 12\\nAgility | 9", "One a line: Name | value. # a heading, > a small line under the row before, --- a line across, 12 -> 15 counts up. {a} writes the value at a", 20_000), **_values()}, {
    "size": _SIZE, "lines": (num("Row Height", 1.0, 0.5, 20.0, (0.8, 2.0)).spec, 1.0), **_role("Name Color"), "values": (choice("Value Color", X.ROLES[:-1]), "main"),
    "bold": _yes("Bold Values", True), "stripes": _yes("Alternating Rows", False), "count": _yes("Animate Numbers", True, "As the row is written"), "shown": _SHOWN}, "Rows")  # fmt: skip
def _w_list(G, S, p, ctx):
    """Rows of names and values: stats, skills, items, a quest's steps. Columns are parted by |, and all but the first line up on the right."""
    return X.alone("list", {"rows": fine(_put_in(_said(S, p, "rows"), S)), "size": float(p["size"]), "lines": float(p["lines"]), "colour": p["colour"], "own": _own(p), "values": p["values"], "bold": p["bold"],
                            "stripes": p["stripes"], "count": p["count"], "shown": float(p["shown"])})  # fmt: skip


BARS = ("by look", "smooth", "parts", "slanted")


@item_node("window_bar", "Window Bar", {"label": words("Label", "Health"), "value": num("Value", 70.0, soft=(0.0, 100.0)), "most": num("From Max", 100.0, soft=(0.0, 100.0)), "before": num("Before", 0.0, soft=(0.0, 100.0), help="With Show before: a pale piece up to here, for what was just lost")}, {
    "least": (num("Min", 0.0, soft=(0.0, 100.0)).spec, 0.0), "trail": _yes("Show Previous Value", False), **_role(d="main"), "kind": (choice("Bar", BARS), "by look"), "parts": (whole("Parts", 20, 1, 500, (2, 40), help="For parts").spec, 20),
    "thick": (num("Thickness", 0.4, 0.02, 50.0, (0.1, 2.0), help="Beside the window's text size").spec, 0.4), "size": _SIZE, "place": (choice("Label Position", ("above", "beside", "inside")), "above"),
    "show": (choice("Number", ("value and most", "value", "percent", "nothing")), "value and most"), "decimals": (whole("Decimals", 0, 0, 6).spec, 0),
    "label_room": (num("Label Width", 0.2, 0.0, 0.9, help="For beside: share of the width kept for the label, so that bars line up").spec, 0.2), "shown": _SHOWN}, "{label} bar")  # fmt: skip
def _w_bar(G, S, p, ctx):
    """A bar that fills with a value: health, mana, experience, time left. Key the value, or wire one in."""
    v, most, before = (one(S[k], k) for k in ("value", "most", "before"))
    return X.alone("bar", {"label": fine(_said(S, p, "label")), "value": v, "least": float(p["least"]), "most": most, "before": before, "trail": p["trail"], "colour": p["colour"], "own": _own(p), "kind": p["kind"],
                           "parts": int(p["parts"]), "thick": float(p["thick"]), "size": float(p["size"]), "place": p["place"], "show": p["show"], "decimals": int(p["decimals"]), "label_room": float(p["label_room"]),
                           "shown": float(p["shown"])})  # fmt: skip


@item_node("window_icon", "Window Icon", {}, {"icon": (choice("Icon", ICONS), "star"), "size": (num("Size", 3.0, 0.1, 200.0, (0.5, 8.0), help="Beside the window's text size").spec, 3.0), "across": (choice("Align X", ("left", "middle", "right")), "middle"),
                                              **_role(d="main"), "ring": _yes("Ring", False), "shown": _SHOWN}, "{icon}")  # fmt: skip
def _w_icon(G, S, p, ctx):
    """A sign in a window. Any other shape can be wired into the window instead."""
    return X.alone("icon", {"icon": p["icon"], "size": float(p["size"]), "across": p["across"], "colour": p["colour"], "own": _own(p), "ring": p["ring"], "shown": float(p["shown"])})


@item_node("window_line", "Window Line", {}, {"kind": (choice("Line", X.RULES, help="none: only room"), "fading"), "room": (num("Spacing", 0.6, 0.0, 100.0, (0.0, 4.0), help="How high it is, beside the window's text size").spec, 0.6), **_role(d="main")}, "A {kind} line")  # fmt: skip
def _w_line(G, S, p, ctx):
    """A line across a window, or only some room."""
    return X.alone("line", {"kind": p["kind"], "room": float(p["room"]), "colour": p["colour"], "own": _own(p)})


@item_node("window_buttons", "Window Buttons", {"labels": words("Labels", "Yes | No", "Parted by |"), "picked": whole("Selected", 0, 0, 20, (0, 4), help="Which one is lit, from 1 (0: none)")}, {
    "size": _SIZE, **_role(d="main"), "share": _yes("Fill the Width", True), "wide": (num("Width", 6.0, 0.5, 200.0, (2.0, 12.0), help="Of each, beside the window's text size, when they don't fill the width").spec, 6.0)}, "{labels}")  # fmt: skip
def _w_buttons(G, S, p, ctx):
    """Buttons side by side. Key Picked for the moment one is chosen."""
    return X.alone("buttons", {"labels": fine(_said(S, p, "labels")), "picked": int(one(S["picked"], "picked")), "size": float(p["size"]), "colour": p["colour"], "own": _own(p), "share": p["share"], "wide": float(p["wide"])})


@geo_node("window_columns", "Window Columns", {}, {"widths": (ParamSpec("Widths", text=True, max_len=400, help="Shares, such as 1 2: the second twice as wide; empty: all alike"), ""),
                                                   "gap": (num("Gap", 0.8, 0.0, 100.0, (0.0, 4.0), help="Beside the window's text size").spec, 0.8), "up": (choice("Align Y", ("top", "middle", "bottom")), "top")},
          geos=(Socket("items", "geometry", multi=True),), category="windows", cls="geometry", wanted=False, summary="Side by side")  # fmt: skip
def _w_columns(G, S, p, ctx):
    """Puts a window's parts side by side: an icon beside a text, two lists."""
    items = [d for d in map(X.item, G["items"]) if d is not None]
    if any(d["kind"] == "shape" for d in items):
        raise GeometryError("columns take window parts (Window Text, List, Bar, Icon...); wire other shapes straight into the window")
    return X.alone("side", {"items": items, "widths": p["widths"], "gap": float(p["gap"]), "up": p["up"]})


OUTS = ("panel", "glow", "frame", "bars", "text", "shapes")
_LAYER = {"panel": "panel", "glow": "halo", "frame": "frame", "bars": "bars", "text": "text"}
SIZES = "Beside the text size"
BY = X.BY_LOOK


def moves(p: dict) -> bool:
    """Whether time changes a window by itself."""
    return bool(p.get("start") or p.get("close") or p.get("flicker") or p.get("hover") or (p.get("scan_lines") and p.get("scan_speed", 1.0)))


@geo_node("window", "Window", {"title": words("Title", "Window", "Empty: none"), "open": num("Open", 1.0, 0.0, 1.0, help="0: closed, 1: open"), "written": num("Written", 1.0, 0.0, 1.0, help="How much of what is in it is there"),
                               "position": vec3("Position", unit="m"), "look_at": VN.free("vector")}, {
    "look": (choice("Look", tuple(X.LOOKS), help="Colours, fonts and shapes that go together"), "modern"),
    "width": (num("Width", 0.9, 1e-3, 1e5, (0.1, 4.0), unit="m").spec, 0.9), "height": (num("Min Height", 0.0, 0.0, 1e5, (0.0, 4.0), unit="m", help="It grows with what is in it").spec, 0.0),
    "text_size": (num("Text Size", 0.045, 1e-4, 1e4, (0.01, 0.2), unit="m", step=0.001, dec=4, help="How high the letters of a line stand").spec, 0.045), "title_size": (num("Title Size", 1.4, 0.1, 50.0, (0.5, 4.0), help=SIZES).spec, 1.4),
    "font": (ParamSpec("Font", text=True, max_len=4096, help=FONT_HELP + "; empty: the look's"), ""), "title_font": (ParamSpec("Title Font", text=True, max_len=4096, help="Empty: the look's"), ""),
    "corner": (choice("Corners", (BY, *X.CORNERS)), BY), "corner_size": (num("Corner Size", 0.7, 0.0, 100.0, (0.0, 4.0), help=SIZES).spec, 0.7), "border": (choice("Border", (BY, *X.BORDERS)), BY),
    "line": (num("Border Thickness", 0.07, 0.0, 10.0, (0.0, 0.5), help=SIZES).spec, 0.07), "heading": (choice("Title Style", (BY, *X.TITLES)), BY),
    "padding": (num("Padding", 1.2, 0.0, 100.0, (0.0, 4.0), help=SIZES).spec, 1.2), "gap": (num("Item Spacing", 0.45, 0.0, 100.0, (0.0, 4.0), help=SIZES).spec, 0.45),
    "own_colours": _yes("Custom Colors", False, "Use the four below, not the look's"), "main": (_light("Accent Color", "Borders, bars, lines"), (0.07, 0.42, 1.0)), "text_colour": (_light("Text Color"), (0.72, 0.86, 1.0)),
    "title_colour": (_light("Title Color"), (0.85, 0.94, 1.0)), "panel_colour": (_light("Panel Color", "Behind it all"), (0.008, 0.03, 0.1)),
    "glow": (num("Glow", 1.0, 0.0, 100.0, (0.0, 4.0), help="How far, beside the text size").spec, 1.0), "text_glow": (num("Text Glow", 0.25, 0.0, 5.0, (0.0, 1.0), help="How far, beside the text size").spec, 0.25),
    "scan_lines": (num("Scan Lines", 0.0, 0.0, 10.0, help="How bright").spec, 0.0), "scan_speed": (num("Scan Line Speed", 1.0, -1000.0, 1000.0, (-5.0, 5.0)).spec, 1.0), "flicker": (num("Flicker", 0.0, 0.0, 1.0).spec, 0.0),
    "depth": (num("Depth", 0.2, 0.0, 100.0, (0.0, 2.0), help="How far the text floats in front of the panel, beside the text size").spec, 0.2), "curve": (num("Curve", 0.0, -300.0, 300.0, (-120.0, 120.0), unit="°", step=1.0, dec=1, help="Bends the ends towards who reads it (below 0: away)").spec, 0.0),
    "direction": (ParamSpec("Facing Direction", "", -1e6, 1e6, -1.0, 1.0, 0.01, 3, vector=True, help="Which way it looks; Look At, wired in, goes first"), (0.0, -1.0, 0.0)), "upright": _yes("Keep Upright", True, "With Look At: only turns round, doesn't lean"),
    "turn": (num("Rotation", 0.0, -1e6, 1e6, (-180.0, 180.0), unit="°", step=1.0, dec=1).spec, 0.0), "anchor": (choice("Anchor", ("middle", "top", "bottom"), help="With top it grows downwards"), "middle"),
    "hover": (num("Hover", 0.0, 0.0, 1e4, (0.0, 0.2), unit="m", help="Bobs up and down this far").spec, 0.0), "hover_time": (num("Hover Time", 4.0, 0.01, 1e5, (1.0, 10.0), unit="s", help="Up and down once").spec, 4.0),
    "opening": (choice("Open Animation", X.OPENINGS), "unfold"), "writing": (choice("Text Animation", X.WRITING, help="decode: random letters turn into the right ones"), "letters"), "together": _yes("Animate Together", False, "Not one part after another"),
    "start": (whole("Open Frame", 0, 0, 10_000_000, (0, 250), help="0: it is always there. Open and Written still work with this").spec, 0), "opens": (num("Open Duration", 0.5, 0.0, 1e5, (0.0, 3.0), unit="s").spec, 0.5),
    "writes": (num("Text Duration", 1.5, 0.0, 1e5, (0.0, 10.0), unit="s", help="Begins when it is mostly open").spec, 1.5), "close": (whole("Close Frame", 0, 0, 10_000_000, (0, 250), help="0: never").spec, 0), "closes": (num("Close Duration", 0.3, 0.0, 1e5, (0.0, 3.0), unit="s").spec, 0.3),
    "seed": (whole("Seed", 0, 0, 1_000_000, help="Another order of tiles and glitches").spec, 0)},
          geos=(Socket("items", "geometry", multi=True),), outs=tuple(Socket(k, "geometry") for k in OUTS), category="windows", cls="geometry", wanted=False, timed=moves, summary="{title}, {look}")  # fmt: skip
def _window(G, S, p, ctx):
    """A window that stands in the scene, with what is wired into Items from top to bottom. Each output is a layer: wire them into Energy
    Surfaces with Colours from points on, as the ready windows do, and it shines and lights what is near."""
    from dataclasses import replace

    look = X.LOOKS[p["look"]]
    if p["own_colours"]:
        c = {k: tuple(float(x) for x in p[k]) for k in ("main", "text_colour", "title_colour", "panel_colour")}
        text = np.asarray(c["text_colour"])
        look = replace(look, main=c["main"], text=c["text_colour"], title=c["title_colour"], panel=tuple(0.6 * x for x in c["panel_colour"]), panel_top=tuple(min(1.0, 1.4 * x) for x in c["panel_colour"]),
                       dim=tuple(0.35 * text + 0.05 * np.asarray(c["main"])))  # fmt: skip
    look = replace(look, font=p["font"].strip() or look.font, title_font=p["title_font"].strip() or p["font"].strip() or look.title_font)
    t, fps = float(p["text_size"]), max(float(ctx.fps), 1e-6)
    opened, written = timing(p, float(ctx.frame), fps)
    opened, written = opened * float(np.clip(one(S["open"], "open"), 0.0, 1.0)), written * float(np.clip(one(S["written"], "written"), 0.0, 1.0))
    st = X.Style(look, t, float(p["text_glow"]), writing=p["writing"], time=ctx.time * float(p["scan_speed"]))
    pick = lambda k, own: own if p[k] == BY else p[k]  # noqa: E731
    fr = X.Frame(float(p["width"]), float(p["height"]), t * p["padding"], t * p["gap"], pick("corner", look.corner), t * p["corner_size"], pick("border", look.border), t * p["line"], pick("heading", look.heading),
                 _said(S, p, "title").strip(), float(p["title_size"]), float(p["scan_lines"]), t * p["depth"], t * p["glow"], bool(p["together"]))  # fmt: skip
    items = [d for d in map(X.item, G["items"]) if d is not None]
    layers, names, others, high = X.build(st, fr, items, written, opened, p["opening"], int(p["seed"]))
    at = np.array(_one3(S["position"], "the position"))
    toward = np.asarray(p["direction"], float)
    if S["look_at"] is not None:
        toward = np.array(_one3(S["look_at"], "look_at")) - at
        if p["upright"]:
            toward[2] = 0.0
        if np.linalg.norm(toward) < 1e-9:  # (it stands right there: keep the direction it was given)
            toward = np.asarray(p["direction"], float)
    R = X.frame_of(toward, float(p["turn"]))
    at = at + R[:, 1] * {"middle": 0.0, "top": -0.5, "bottom": 0.5}[p["anchor"]] * high
    if p["hover"]:
        at = at + np.array([0.0, 0.0, 0.5 * p["hover"] * np.sin(2.0 * np.pi * ctx.time / float(p["hover_time"]))])
    if p["flicker"]:
        k = int(ctx.time * 24.0)
        dim = 1.0 - float(p["flicker"]) * (0.35 * X._rand(p["seed"], k) + (0.65 if X._rand(p["seed"], k, "drop") < 0.06 else 0.0))
        for m in layers.values():
            m.level = m.level * dim
    angle = np.deg2rad(float(p["curve"]))
    out = {}
    for name, layer in _LAYER.items():
        m = layers.get(layer)
        if m is None or not len(m.tri):
            out[name] = Geometry()
            continue
        flat = X.bend(m, angle, fr.width)
        g = X.as_geometry(flat, names)
        g.set_attrib("point", "rest", np.array(flat.P))
        g.attribs["point"]["P"] = flat.P @ R.T + at
        out[name] = g
    shapes = []
    for g, mid, s, to in others:
        g = g.copy()
        flat = (np.asarray(g.P) - mid) * s + to
        for cls in ("point", "vertex", "prim"):
            if g.has_attrib(cls, "N"):
                x = flat[:, 0] if cls == "point" else flat[g.vertex_point, 0]
                if cls == "prim":
                    x = np.bincount(g.vertex_prim(), x, g.count("prim")) / np.maximum(np.diff(g.prim_start), 1)
                g.set_attrib(cls, "N", X.bent_way(np.asarray(g.read(cls, "N"), float), x, angle, fr.width) @ R.T)
        g.attribs["point"]["P"] = X.bent(flat, angle, fr.width) @ R.T + at
        shapes.append(g)
    out["shapes"] = Geometry.merge(shapes) if shapes else Geometry()
    return tuple(out[k] for k in OUTS)


def timing(p: dict, frame: float, fps: float) -> tuple[float, float]:
    """How far a window is open and written by its own clock."""
    ramp = lambda t, over: 1.0 if t >= over else max(0.0, t / over)  # noqa: E731
    opened = written = 1.0
    if p["start"]:
        t = (frame - p["start"]) / fps
        if t < 0.0:
            return 0.0, 0.0
        opened = ramp(t + 0.5 / fps, float(p["opens"]))  # (its first frame shows the start of it)
        written = ramp(t - 0.7 * float(p["opens"]), float(p["writes"]))
    if p["close"] and frame >= p["close"]:
        opened *= 1.0 - ramp((frame - p["close"] + 1.0) / fps, float(p["closes"]))
    return opened, written


def _one3(v, what: str) -> tuple:
    c = V.constant(v)
    if c is None:
        raise V.ValueError_(f"{what} changes from point to point, and a window stands in one place; read one point with Value at Number")
    return tuple(float(x) for x in c)


def _register() -> None:
    from . import nodegraph

    nodegraph.KEY_EXTRA["window_text"] = stamp("font")
    nodegraph.KEY_EXTRA["window"] = stamp("font", "title_font")


_register()
