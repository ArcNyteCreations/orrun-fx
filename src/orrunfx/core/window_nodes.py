# SPDX-License-Identifier: GPL-3.0-or-later
"""The nodes for windows in the scene (docs/WINDOWS.md): Window, and what goes in it. An item shows by itself too, and carries a note
that lets a Window lay it out again at its own width. The layout is in ``windows.py``."""

from __future__ import annotations

import json
import re
from functools import lru_cache

import numpy as np

from . import value_nodes as VN
from . import values as V
from . import window_screens as SCR
from . import windows as X
from .animation import evaluate_keys
from .geometry import Geometry, GeometryError
from .nodegraph import Socket
from .params import ParamSpec
from .scene_nodes import stamp
from .text_nodes import FONT_HELP, filled, fine, one, typed
from .value_geo_nodes import GEO, geo_node
from .value_nodes import choice, num, vec3, whole, words
from .window_icons import ICONS

_ROLE_HELP = "A colour of the window's look, or own"
_SHOWN = (num("Shown", 1.0, 0.0, 1.0, help="How much of it is there; key it to bring this part in by itself").spec, 1.0)


def _yes(label: str, d: bool, help: str = "") -> tuple:
    return ParamSpec(label, toggle=True, help=help), d


def _role(label: str = "Colour", d: str = "text") -> dict:
    return {"colour": (choice(label, X.ROLES, help=_ROLE_HELP), d), "own_colour": (_light("Own colour", "For own"), (1.0, 1.0, 1.0))}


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
    "size": _SIZE, "across": (choice("Line up", ("left", "middle", "right", "justify")), "left"), **_role(), "font": (ParamSpec("Font", text=True, max_len=4096, help=FONT_HELP + "; empty: the look's"), ""),
    "spacing": (num("Letter spacing", 1.0, 0.0, 100.0, (0.5, 2.0)).spec, 1.0), "lines": (num("Line spacing", 1.0, 0.1, 100.0, (0.5, 2.0)).spec, 1.0),
    "shown": _SHOWN, "writing": (choice("Comes in by", (_AS_WINDOW, *X.WRITING)), _AS_WINDOW)}, "Text[: {text}]")  # fmt: skip
def _w_text(G, S, p, ctx):
    """A text in a window. It breaks lines to fit, and can count: write {a:.0f} and key a."""
    text = _put_in(_said(S, p, "text"), S)
    return X.alone("text", {"text": fine(text), "size": float(p["size"]), "across": p["across"], "colour": p["colour"], "own": _own(p), "font": p["font"], "spacing": float(p["spacing"]),
                            "lines": float(p["lines"]), "shown": float(p["shown"]), "writing": "" if p["writing"] == _AS_WINDOW else p["writing"]})  # fmt: skip


@item_node("window_list", "Window List", {"rows": words("Rows", "Strength | 12\\nAgility | 9", "One a line: Name | value. # a heading, > a small line under the row before, --- a line across, 12 -> 15 counts up. {a} writes the value at a", 20_000), **_values()}, {
    "size": _SIZE, "lines": (num("Row height", 1.0, 0.5, 20.0, (0.8, 2.0)).spec, 1.0), **_role("Name colour"), "values": (choice("Value colour", X.ROLES[:-1]), "main"),
    "bold": _yes("Bold values", True), "stripes": _yes("Striped rows", False), "count": _yes("Numbers count up", True, "As the row is written"), "shown": _SHOWN}, "Rows")  # fmt: skip
def _w_list(G, S, p, ctx):
    """Rows of names and values: stats, skills, items, a quest's steps. Columns are parted by |, and all but the first line up on the right."""
    return X.alone("list", {"rows": fine(_put_in(_said(S, p, "rows"), S)), "size": float(p["size"]), "lines": float(p["lines"]), "colour": p["colour"], "own": _own(p), "values": p["values"], "bold": p["bold"],
                            "stripes": p["stripes"], "count": p["count"], "shown": float(p["shown"])})  # fmt: skip


BARS = ("by look", "smooth", "parts", "slanted")


@item_node("window_bar", "Window Bar", {"label": words("Label", "Health"), "value": num("Value", 70.0, soft=(0.0, 100.0)), "most": num("Full at", 100.0, soft=(0.0, 100.0)), "before": num("Before", 0.0, soft=(0.0, 100.0), help="With Show before: a pale piece up to here, for what was just lost")}, {
    "least": (num("Empty at", 0.0, soft=(0.0, 100.0)).spec, 0.0), "trail": _yes("Show before", False), **_role(d="main"), "kind": (choice("Bar", BARS), "by look"), "parts": (whole("Parts", 20, 1, 500, (2, 40), help="For parts").spec, 20),
    "thick": (num("Thickness", 0.4, 0.02, 50.0, (0.1, 2.0), help="Beside the window's text size").spec, 0.4), "size": _SIZE, "place": (choice("Texts", ("above", "beside", "inside")), "above"),
    "show": (choice("Number", ("value and most", "value", "percent", "nothing")), "value and most"), "decimals": (whole("Decimals", 0, 0, 6).spec, 0),
    "label_room": (num("Label room", 0.2, 0.0, 0.9, help="For beside: share of the width kept for the label, so that bars line up").spec, 0.2), "shown": _SHOWN}, "{label} bar")  # fmt: skip
def _w_bar(G, S, p, ctx):
    """A bar that fills with a value: health, mana, experience, time left. Key the value, or wire one in."""
    v, most, before = (one(S[k], k) for k in ("value", "most", "before"))
    return X.alone("bar", {"label": fine(_said(S, p, "label")), "value": v, "least": float(p["least"]), "most": most, "before": before, "trail": p["trail"], "colour": p["colour"], "own": _own(p), "kind": p["kind"],
                           "parts": int(p["parts"]), "thick": float(p["thick"]), "size": float(p["size"]), "place": p["place"], "show": p["show"], "decimals": int(p["decimals"]), "label_room": float(p["label_room"]),
                           "shown": float(p["shown"])})  # fmt: skip


@item_node("window_icon", "Window Icon", {}, {"icon": (choice("Icon", ICONS), "star"), "size": (num("Size", 3.0, 0.1, 200.0, (0.5, 8.0), help="Beside the window's text size").spec, 3.0), "across": (choice("Line up", ("left", "middle", "right")), "middle"),
                                              **_role(d="main"), "ring": _yes("Ring", False), "shown": _SHOWN}, "{icon}")  # fmt: skip
def _w_icon(G, S, p, ctx):
    """A sign in a window. Any other shape can be wired into the window instead."""
    return X.alone("icon", {"icon": p["icon"], "size": float(p["size"]), "across": p["across"], "colour": p["colour"], "own": _own(p), "ring": p["ring"], "shown": float(p["shown"])})


@item_node("window_line", "Window Line", {}, {"kind": (choice("Line", X.RULES, help="none: only room"), "fading"), "room": (num("Room", 0.6, 0.0, 100.0, (0.0, 4.0), help="How high it is, beside the window's text size").spec, 0.6), **_role(d="main")}, "A {kind} line")  # fmt: skip
def _w_line(G, S, p, ctx):
    """A line across a window, or only some room."""
    return X.alone("line", {"kind": p["kind"], "room": float(p["room"]), "colour": p["colour"], "own": _own(p)})


@item_node("window_buttons", "Window Buttons", {"labels": words("Labels", "Yes | No", "Parted by |"), "picked": whole("Picked", 0, 0, 20, (0, 4), help="Which one is lit, from 1 (0: none)")}, {
    "size": _SIZE, **_role(d="main"), "share": _yes("Fill the width", True), "wide": (num("Width", 6.0, 0.5, 200.0, (2.0, 12.0), help="Of each, beside the window's text size, when they don't fill the width").spec, 6.0)}, "{labels}")  # fmt: skip
def _w_buttons(G, S, p, ctx):
    """Buttons side by side. Key Picked for the moment one is chosen."""
    return X.alone("buttons", {"labels": fine(_said(S, p, "labels")), "picked": int(one(S["picked"], "picked")), "size": float(p["size"]), "colour": p["colour"], "own": _own(p), "share": p["share"], "wide": float(p["wide"])})


@geo_node("window_columns", "Window Columns", {}, {"widths": (ParamSpec("Widths", text=True, max_len=400, help="Shares, such as 1 2: the second twice as wide; empty: all alike"), ""),
                                                   "gap": (num("Gap", 0.8, 0.0, 100.0, (0.0, 4.0), help="Beside the window's text size").spec, 0.8), "up": (choice("Line up", ("top", "middle", "bottom")), "top")},
          geos=(Socket("items", "geometry", multi=True),), category="windows", cls="geometry", wanted=False, summary="Side by side")  # fmt: skip
def _w_columns(G, S, p, ctx):
    """Puts a window's parts side by side: an icon beside a text, two lists."""
    return X.alone("side", {"items": _held(G), "widths": p["widths"], "gap": float(p["gap"]), "up": p["up"]})


# -- what is going on: graphs, logs, drawings, lamps ------------------------------------------------------------------------------------------
_NOW = {"speed": (num("Speed", 1.0, -1000.0, 1000.0, (0.0, 4.0), help="Of time in it; key it to 0 and it stops where it is").spec, 1.0)}


def _runs(p: dict) -> bool:
    return bool(p.get("speed", 1.0))


@lru_cache(maxsize=64)
def _values_of(keys: str, frames: int) -> np.ndarray:
    keys = json.loads(keys)
    return np.array([evaluate_keys(keys, 0.5 * i) for i in range(2 * frames + 1)])


def _history(ctx, now: dict) -> tuple[np.ndarray, dict]:
    """The moments [s] from frame 0 to this one, and what each setting was then: from its keys, or as it is ``now`` (also when
    a wire or an expression gives it, whose past nobody knows)."""
    keyed = {}
    for k, v in now.items():
        keys = ctx.keys.get(k)
        if keys and ctx.frame > 0 and abs(evaluate_keys(keys, ctx.frame) - v) <= 1e-6 * (1.0 + abs(v)):
            keyed[k] = _values_of(json.dumps(keys), 256 * (int(ctx.frame) // 256 + 1))
    at = np.array([0.0, float(ctx.frame)]) if not keyed else np.append(np.arange(0.0, ctx.frame - 1e-6, 0.5), float(ctx.frame))
    half = lambda a: np.interp(at, 0.5 * np.arange(len(a)), a)  # noqa: E731
    return at / ctx.fps, {k: half(keyed[k]) if k in keyed else np.full(len(at), float(v)) for k, v in now.items()}


def _added(t: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """What ``rate`` has added up to at each moment."""
    return np.r_[0.0, np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))]


def _run(ctx, p, *more: str) -> list[float]:
    """How far a part's own time has run [s], and for each of ``more`` how much it has added up to in it."""
    t, v = _history(ctx, {k: float(p[k]) for k in ("speed", *more)})
    return [float(_added(t, v["speed"] * w)[-1]) for w in (np.ones(len(t)), *(v[k] for k in more))]


def _past(ctx, p, value: float, amount: float, rate: float) -> tuple[float, dict | None]:
    """A graph's own time, and what was keyed in the part of the past it shows."""
    t, v = _history(ctx, {"speed": float(p["speed"]), "value": value, "amount": amount, "rate": rate})
    at = _added(t, v["speed"])
    if all(np.ptp(v[k]) == 0.0 for k in ("value", "amount", "rate")) or np.any(np.diff(at) < 0.0):
        return float(at[-1]), None
    turns = _added(t, v["speed"] * v["rate"] / 60.0)
    a = max(int(np.searchsorted(at, at[-1] - float(p["span"]) - 2.0)) - 1, 0)
    pick = np.unique(np.linspace(a, len(at) - 1, min(len(at) - a, 800)).astype(int))
    return float(at[-1]), {k: np.round(w[pick], 9).tolist() for k, w in (("at", at), ("turns", turns), ("value", v["value"]), ("amount", v["amount"]), ("rate", v["rate"]))}


def _held(G) -> list:
    items = [d for d in map(X.item, G["items"]) if d is not None]
    if any(d["kind"] == "shape" for d in items):
        raise GeometryError("groups and columns take window parts (Window Text, List, Bar, Graph...); wire other shapes straight into the window")
    return items


@item_node("window_graph", "Window Graph", {
    "label": words("Label", "Heart", "What it shows"), "value": num("Value", 0.0, soft=(-10.0, 100.0), help="Where the line lies, and the number that is written. Key it and the graph shows its last seconds; wired in, the whole line moves"), "amount": num("Amount", 1.0, soft=(0.0, 10.0), help="How far the signal swings about the value"),
    "rate": num("Rate", 60.0, 0.0, 1e5, (1.0, 180.0), help="Times a minute")}, {
    "signal": (choice("Signal", SCR.SIGNALS, help="typed: your own numbers, once through at each turn of Rate"), "heartbeat"), "numbers": (ParamSpec("Numbers", text=True, max_len=4000, help="For typed, such as 0 0.2 1 0.4 0"), ""),
    "drift": (num("Drift", 0.0, soft=(-10.0, 10.0), help="How much the value changes in a minute, from 0 at the start").spec, 0.0), "rough": (num("Roughness", 0.0, 0.0, 10.0, (0.0, 1.0), help="Small random movement; a heartbeat also comes unevenly").spec, 0.0),
    "span": (num("Shows", 8.0, 0.01, 1e6, (1.0, 60.0), unit="s", help="The last seconds").spec, 8.0), "least": (num("Bottom at", -0.6, soft=(-10.0, 100.0)).spec, -0.6), "most": (num("Top at", 1.3, soft=(-10.0, 100.0)).spec, 1.3),
    "marks": _yes("Show limits", False, "Outside them the line and the number turn to the bad colour"), "low": (num("Lowest good", 0.0, soft=(-10.0, 100.0)).spec, 0.0), "top": (num("Highest good", 1.0, soft=(-10.0, 100.0)).spec, 1.0),
    "show": _yes("Number", False, "The value now; for typed, where the line is"), "unit": (ParamSpec("Unit", text=True, max_len=40, help="After the number"), ""), "decimals": (whole("Decimals", 0, 0, 6).spec, 0),
    "high": (num("Height", 2.5, 0.1, 200.0, (0.5, 10.0), help="Beside the window's text size").spec, 2.5), "size": _SIZE, "thick": (num("Line", 1.0, 0.05, 50.0, (0.3, 3.0)).spec, 1.0), "grid": (whole("Grid", 0, 0, 40, (0, 8), help="Rows of squares behind it").spec, 0),
    "fill": _yes("Fill below", False), "fade": _yes("Older is darker", True), **_role(d="main"), "seed": (whole("Seed", 0, 0, 1_000_000).spec, 0), **_NOW, "shown": _SHOWN}, "{label} graph", timed=_runs)  # fmt: skip
def _w_graph(G, S, p, ctx):
    """A value that runs through a graph, now at the right: a heart, a breath, a temperature that creeps out of its limits."""
    try:
        numbers = [float(t) for t in re.split(r"[\s,;]+", p["numbers"].strip()) if t]
    except ValueError:
        raise V.ValueError_("Numbers takes numbers with spaces between them") from None
    if not np.all(np.isfinite(numbers)) or max(map(abs, numbers), default=0.0) > 1e30:
        raise V.ValueError_("Numbers takes numbers with spaces between them; one of them is too large or is none")
    f = lambda *k: {n: float(p[n]) for n in k}  # noqa: E731
    value, amount, rate = one(S["value"], "value"), one(S["amount"], "amount"), max(0.0, one(S["rate"], "rate"))
    time, past = _past(ctx, p, value, amount, rate)
    return X.alone("graph", {"label": fine(_said(S, p, "label")), "signal": p["signal"], "numbers": numbers, "value": value, "amount": amount, "rate": rate, "past": past,
                             **f("drift", "rough", "span", "least", "most", "low", "top", "high", "size", "thick", "shown"), "marks": p["marks"], "show": p["show"], "unit": p["unit"], "decimals": int(p["decimals"]),
                             "grid": int(p["grid"]), "fill": p["fill"], "fade": p["fade"], "colour": p["colour"], "own": _own(p), "seed": int(p["seed"]), "time": time})  # fmt: skip


@item_node("window_log", "Window Log", {"rows": words("Rows", "Pump 2 | on\\n+Air | good\\n!Door 4 | open", "One comes after another. In front: ! bad, + good, * gold, ~ dim. | parts a value at the right", 20_000), **_values()}, {
    "every": (num("A line every", 1.0, 0.01, 1e5, (0.1, 10.0), unit="s", help="To change it on the way, key Speed").spec, 1.0), "seen": (whole("Lines seen", 6, 1, 200, (2, 20)).spec, 6), "before": (whole("Lines at the start", 6, 0, 100_000, (0, 20), help="Already there at frame 0").spec, 6), "again": _yes("Begin again", True, "After the last line comes the first"),
    "clock": _yes("Time of each", True), "start": (num("Clock at the start", 0.0, 0.0, 1e7, (0.0, 86400.0), unit="s").spec, 0.0), "types": _yes("Types the newest", True), "size": _SIZE, "lines": (num("Row height", 1.0, 0.5, 20.0, (0.8, 2.0)).spec, 1.0), **_role(), **_NOW, "shown": _SHOWN}, "Log", timed=_runs)  # fmt: skip
def _w_log(G, S, p, ctx):
    """Messages that come in one by one and move up: what a ship, a machine or a game reports."""
    return X.alone("log", {"rows": fine(_put_in(_said(S, p, "rows"), S)), "every": float(p["every"]), "seen": int(p["seen"]), "before": int(p["before"]), "again": p["again"], "clock": p["clock"], "start": float(p["start"]), "types": p["types"],
                           "size": float(p["size"]), "lines": float(p["lines"]), "colour": p["colour"], "own": _own(p), "shown": float(p["shown"]), "time": max(0.0, _run(ctx, p)[0])})  # fmt: skip


@item_node("window_drawing", "Window Drawing", {"drawing": words("Drawing", "size 100 40\\nloop main 5 5 45 5 45 35 5 35\\nflow good 45 20 95 20\\ntext dim 55 28 1 Pump", "One thing a line: line, loop, area or flow with a colour and x y for each point; circle or dot with x y and size; text with x y, size and words; size, thick, at x y turn. main! blinks, main@0.5 is half as bright. {a} writes the value at a", 20_000), **_values()}, {
    "size": (num("Size", 1.0, 0.01, 1.0, help="Share of the width").spec, 1.0), "across": (choice("Line up", ("left", "middle", "right")), "middle"), "thick": (num("Line", 1.0, 0.05, 50.0, (0.3, 3.0)).spec, 1.0), "letters": (num("Text size", 1.0, 0.05, 50.0, (0.3, 3.0)).spec, 1.0),
    "flow": (num("Flow speed", 1.0, -1000.0, 1000.0, (-5.0, 5.0), help="Text sizes a second").spec, 1.0), "blinks": (num("Blinks", 1.0, 0.0, 100.0, (0.0, 4.0), help="A second").spec, 1.0), **_NOW, "shown": _SHOWN}, "Drawing", timed=_runs)  # fmt: skip
def _w_drawing(G, S, p, ctx):
    """A plan made of typed lines: pipes with something running in them, a body with its readings, a ship and its way. Values can move it."""
    text = fine(_put_in(_said(S, p, "drawing"), S))
    SCR.read_drawing(text)
    time, flow, blink = _run(ctx, p, "flow", "blinks")
    return X.alone("drawing", {"drawing": text, "size": float(p["size"]), "across": p["across"], "thick": float(p["thick"]), "letters": float(p["letters"]), "flow": flow, "blink": blink, "shown": float(p["shown"]), "time": time})  # fmt: skip


@item_node("window_lamps", "Window Lamps", {"rows": words("Rows", "#### ####\\n##!# #o##", SCR.CELLS, 20_000), "out": num("Gone out", 0.0, 0.0, 1.0, help="Share of the lit ones that went dark, in a random order; key it and they die one by one")}, {
    "shape": (num("Height of one", 1.0, 0.05, 50.0, (0.2, 4.0), help="Beside its width").spec, 1.0), "gap": (num("Gap", 0.2, 0.0, 0.9).spec, 0.2), "blinks": (num("Blinks", 1.0, 0.0, 100.0, (0.0, 4.0), help="A second").spec, 1.0), "seed": (whole("Seed", 0, 0, 1_000_000).spec, 0), **_role(d="main"), **_NOW, "shown": _SHOWN},
           "Lamps", timed=_runs)  # fmt: skip
def _w_lamps(G, S, p, ctx):
    """A map of lamps, one for each letter: which rooms, seats or engines are on, and which is in trouble."""
    rows = fine(_said(S, p, "rows"))
    runs = {"time": 1.0, "blink": _run(ctx, p, "blinks")[1]} if "!" in rows else {}
    return X.alone("lamps", {"rows": rows, "out": float(np.clip(one(S["out"], "out"), 0.0, 1.0)), "shape": float(p["shape"]), "gap": float(p["gap"]), "seed": int(p["seed"]), "colour": p["colour"], "own": _own(p), "shown": float(p["shown"]), **runs})  # fmt: skip


@geo_node("window_group", "Window Group", {"title": words("Title", "", "Empty: none")}, {
    "frame": (choice("Frame", SCR.FRAMES), "corners"), "size": (num("Title size", 0.9, 0.05, 50.0, (0.5, 3.0), help="Beside the window's text size").spec, 0.9), "padding": (num("Room at the edges", 0.5, 0.0, 100.0, (0.0, 3.0), help="Beside the window's text size").spec, 0.5),
    "gap": (num("Room between parts", 0.35, 0.0, 100.0, (0.0, 3.0), help="Beside the window's text size").spec, 0.35), "least": (num("Least height", 0.0, 0.0, 1000.0, (0.0, 30.0), help="Beside the window's text size; for groups that stand beside each other").spec, 0.0), **_role(d="dim")},
          geos=(Socket("items", "geometry", multi=True),), category="windows", cls="geometry", wanted=False, summary="Group[ {title}]")  # fmt: skip
def _w_group(G, S, p, ctx):
    """Puts parts under one another in a frame of their own. In columns, groups make a screen with several fields."""
    return X.alone("group", {"items": _held(G), "title": fine(_said(S, p, "title")).strip(), "frame": p["frame"], "size": float(p["size"]), "padding": float(p["padding"]), "gap": float(p["gap"]), "least": float(p["least"]), "colour": p["colour"], "own": _own(p)})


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
    "width": (num("Width", 0.9, 1e-3, 1e5, (0.1, 4.0), unit="m").spec, 0.9), "height": (num("Least height", 0.0, 0.0, 1e5, (0.0, 4.0), unit="m", help="It grows with what is in it").spec, 0.0),
    "text_size": (num("Text size", 0.045, 1e-4, 1e4, (0.01, 0.2), unit="m", step=0.001, dec=4, help="How high the letters of a line stand").spec, 0.045), "title_size": (num("Title size", 1.4, 0.1, 50.0, (0.5, 4.0), help=SIZES).spec, 1.4),
    "font": (ParamSpec("Font", text=True, max_len=4096, help=FONT_HELP + "; empty: the look's"), ""), "title_font": (ParamSpec("Title font", text=True, max_len=4096, help="Empty: the look's"), ""),
    "corner": (choice("Corners", (BY, *X.CORNERS)), BY), "corner_size": (num("Corner size", 0.7, 0.0, 100.0, (0.0, 4.0), help=SIZES).spec, 0.7), "border": (choice("Border", (BY, *X.BORDERS)), BY),
    "line": (num("Border thickness", 0.07, 0.0, 10.0, (0.0, 0.5), help=SIZES).spec, 0.07), "heading": (choice("Title style", (BY, *X.TITLES)), BY),
    "padding": (num("Room at the edges", 1.2, 0.0, 100.0, (0.0, 4.0), help=SIZES).spec, 1.2), "gap": (num("Room between parts", 0.45, 0.0, 100.0, (0.0, 4.0), help=SIZES).spec, 0.45),
    "own_colours": _yes("Own colours", False, "Use the four below, not the look's"), "main": (_light("Main colour", "Borders, bars, lines"), (0.07, 0.42, 1.0)), "text_colour": (_light("Text colour"), (0.72, 0.86, 1.0)),
    "title_colour": (_light("Title colour"), (0.85, 0.94, 1.0)), "panel_colour": (_light("Panel colour", "Behind it all"), (0.008, 0.03, 0.1)),
    "glow": (num("Glow round it", 1.0, 0.0, 100.0, (0.0, 4.0), help="How far, beside the text size").spec, 1.0), "text_glow": (num("Glow round text", 0.25, 0.0, 5.0, (0.0, 1.0), help="How far, beside the text size").spec, 0.25),
    "scan_lines": (num("Scan lines", 0.0, 0.0, 10.0, help="How bright").spec, 0.0), "scan_speed": (num("Scan line speed", 1.0, -1000.0, 1000.0, (-5.0, 5.0)).spec, 1.0), "flicker": (num("Flicker", 0.0, 0.0, 1.0).spec, 0.0),
    "depth": (num("Depth", 0.2, 0.0, 100.0, (0.0, 2.0), help="How far the text floats in front of the panel, beside the text size").spec, 0.2), "curve": (num("Curve", 0.0, -300.0, 300.0, (-120.0, 120.0), unit="°", step=1.0, dec=1, help="Bends the ends towards who reads it (below 0: away)").spec, 0.0),
    "direction": (ParamSpec("Faces", "", -1e6, 1e6, -1.0, 1.0, 0.01, 3, vector=True, help="Which way it looks; Look At, wired in, goes first"), (0.0, -1.0, 0.0)), "upright": _yes("Stay upright", True, "With Look At: only turns round, doesn't lean"),
    "turn": (num("Turn", 0.0, -1e6, 1e6, (-180.0, 180.0), unit="°", step=1.0, dec=1).spec, 0.0), "anchor": (choice("Position is", ("middle", "top", "bottom"), help="With top it grows downwards"), "middle"),
    "hover": (num("Hover", 0.0, 0.0, 1e4, (0.0, 0.2), unit="m", help="Bobs up and down this far").spec, 0.0), "hover_time": (num("Hover time", 4.0, 0.01, 1e5, (1.0, 10.0), unit="s", help="Up and down once").spec, 4.0),
    "opening": (choice("Opens by", X.OPENINGS), "unfold"), "writing": (choice("Texts come in by", X.WRITING, help="decode: random letters turn into the right ones"), "letters"), "together": _yes("Write all at once", False, "Not one part after another"),
    "start": (whole("Opens at frame", 0, 0, 10_000_000, (0, 250), help="0: it is always there. Open and Written still work with this").spec, 0), "opens": (num("Opening takes", 0.5, 0.0, 1e5, (0.0, 3.0), unit="s").spec, 0.5),
    "writes": (num("Writing takes", 1.5, 0.0, 1e5, (0.0, 10.0), unit="s", help="Begins when it is mostly open").spec, 1.5), "close": (whole("Closes at frame", 0, 0, 10_000_000, (0, 250), help="0: never").spec, 0), "closes": (num("Closing takes", 0.3, 0.0, 1e5, (0.0, 3.0), unit="s").spec, 0.3),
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
