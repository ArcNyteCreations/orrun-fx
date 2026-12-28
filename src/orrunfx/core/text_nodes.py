# SPDX-License-Identifier: GPL-3.0-or-later
"""Text nodes (docs/VALUES.md "Text"): put texts together, change them, read numbers from them, and make them shapes. A list of texts
is points with a text each, so every node that sorts, picks or counts points works on it."""

from __future__ import annotations

import re

import numpy as np

from . import file_read as F
from . import letters as L
from . import value_nodes as VN
from . import values as V
from .geometry import CLASSES, Geometry, GeometryError
from .nodegraph import GraphError, Socket, node
from .params import LinesSpec, ParamSpec
from .scene_nodes import stamp
from .value_geo_nodes import GEO, geo_node
from .value_nodes import choice, num, value_node, whole, words
from .volume_nodes import frame_file

TEXT = Socket("text", "text")
MOST = 1_000_000  # letters in one text
_TEXT = words("Text")


def one(v, what: str = "this") -> float:
    """A value that is one number for everything, as a text needs it."""
    c = V.constant(v)
    if c is None:
        raise V.ValueError_(f"{what} changes from point to point, and a text is one for all of them; read one point with Value at Number")
    return float(c[0])


def fine(text: str) -> str:
    if len(text) > MOST:
        raise V.ValueError_(f"the text would be longer than {MOST:,} letters")
    return text


def listed(texts, name: str = "text") -> Geometry:
    """Texts as points, one each, a step apart."""
    n = len(texts)
    g = Geometry.from_points(np.c_[np.arange(n, dtype=float), np.zeros((n, 2))])
    g.set_attrib("point", name, np.array(list(texts), object), type="string")
    return g


def typed(text: str) -> str:
    """A typed text with \\n and \\t as a new line and a tab. A Windows path (C:\\new\\t.csv, \\\\server\\share) stays as it is."""
    if re.match(r'\s*"?([A-Za-z]:\\|\\\\\w[^\\\n]*\\)', text):
        return text
    return re.sub(r"\\([nt\\])", lambda m: {"n": "\n", "t": "\t", "\\": "\\"}[m[1]], text)


@value_node("text_text", "String", options={"text": (LinesSpec("Text", text=True, max_len=20_000, help="\\n starts a new line, \\t is a tab"), "")},
            outs=(TEXT,), category="text", summary="A text[: {text}]")  # fmt: skip
def _text(S, p, ctx):
    """A text to use in more than one place, or to put together with others."""
    return typed(p["text"])


@node("text_join", "Join Strings", "text", "attribute", inputs=[Socket("texts", "text", multi=True), Socket("list", "geometry")], outputs=[TEXT],
      params={"between": ParamSpec("Delimiter", text=True, max_len=200, help="What goes between two texts; \\n for a new line"),
              "name": ParamSpec("Attribute", text=True, max_len=60, help="The points' text, when a list is wired in")},
      defaults={"between": "", "name": "text"}, summary="One text after another")  # fmt: skip
def _join(ctx, inputs, p):
    """Puts texts one after another, in the order they are wired, then those of a list's points."""
    got = [t for t in inputs["texts"] if t is not None]
    g = inputs["list"]
    if g is not None and p["name"].strip():
        got += [str(x) for x in g.read("point", p["name"].strip())]
    return {"text": fine(typed(p["between"]).join(got))}


_SPEC = re.compile(r"\{\{|\}\}|\{([^{}:]*)(?::([^{}]*))?\}|[{}]")
_HOW = re.compile(r"(?:(.)?[<>^=])?[-+ ]?#?0?(\d{0,3})[,_]?(?:\.(\d{1,3}))?[bcdeEfFgGnosxX%]?")


def filled(form: str, numbers: list[tuple[str, float]], texts: list[str]) -> str:
    """``form`` with its {} filled in: by order, by number ({0}) or by name (a value's letter {a}); {:.2f} says how to write it."""
    named = dict(numbers)
    things = [v for _k, v in numbers] + list(texts)
    at = 0

    def put(m) -> str:
        nonlocal at
        if m[0] in ("{{", "}}"):
            return m[0][0]
        if m[0] in ("{", "}"):
            raise V.ValueError_(f"a lone {m[0]} in the text; write {m[0] * 2} for the sign itself")
        key, how = m[1].strip(), m[2] or ""
        if key == "":
            i, at = at, at + 1
        elif key.isdigit():
            i = int(key)
        elif key in named:
            i = [k for k, _v in numbers].index(key)
        else:
            raise V.ValueError_(f"nothing is called {key!r} here; use {{}}, {{0}} or {{a}}")
        if i >= len(things):
            raise V.ValueError_(f"the text wants {i + 1} things, and {len(things)} are wired in")
        v = things[i]
        ok = _HOW.fullmatch(how)
        if ok is None or int(ok[2] or 0) > 200:
            raise V.ValueError_(f"{how!r} is not a way to write a number; .2f gives two decimals")
        plain = "." not in how and not how.endswith(tuple("eEfFgG%"))
        if isinstance(v, float) and np.isfinite(v) and (how.endswith(tuple("bcdoxX")) or (plain and v == int(v))):
            v = int(v)
        try:
            return format(v, how)
        except (ValueError, OverflowError) as e:
            raise V.ValueError_(f"can't write {v!r} as {how!r}: {e}") from None

    return _SPEC.sub(put, form)


@node("text_format", "Format String", "text", "attribute", inputs=[Socket("form", "text"), *(Socket(k, "value") for k in "abcd"), Socket("texts", "text", multi=True)],
      outputs=[TEXT], params={"form": LinesSpec("Format", text=True, max_len=20_000, help="{} takes the next thing wired in, {a} the value at a; {a:.2f} with two decimals")},
      defaults={"form": "{}"}, summary="A text with values filled in")  # fmt: skip
def _format(ctx, inputs, p):
    """Writes values and texts into a text: Frame {a:04} or {a:.1f} m. For labels, counters and file names."""
    form = inputs["form"] if inputs["form"] is not None else typed(p["form"])
    try:
        numbers = [(k, one(inputs[k], k)) for k in "abcd" if inputs[k] is not None]
        return {"text": fine(filled(form, numbers, [t for t in inputs["texts"] if t is not None]))}
    except V.ValueError_ as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


EDITS = ("upper case", "lower case", "backwards", "trim", "part", "replace")


@value_node("text_change", "Edit String", {"text": _TEXT, "find": words("Search", help="For replace: what goes out. For trim: the letters to take off, besides spaces"), "with": words("Replace With", help="For replace: what comes in")},
            {"change": (choice("Change", EDITS), "upper case"), "start": (whole("Start", 0, help="For part: the first letter, from 0").spec, 0),
             "length": (whole("Length", 10, 0, help="For part").spec, 10), "ends": (choice("Ends", ("both", "start", "end"), help="For trim"), "both"),
             "spaces": (ParamSpec("Trim Spaces", toggle=True, help="For trim: also take off spaces and new lines"), True)},
            outs=(TEXT,), category="text", summary="{change}")  # fmt: skip
def _change(S, p, ctx):
    """Changes a text: big or small letters, backwards, trimmed at its ends, a part of it, or one thing replaced by another."""
    t, how = S["text"], p["change"]
    if how == "upper case":
        return fine(t.upper())
    if how == "lower case":
        return fine(t.lower())
    if how == "backwards":
        return t[::-1]
    if how == "part":
        a = int(p["start"])
        return t[max(a, 0) : max(a + int(p["length"]), 0)]
    if how == "replace":
        if S["find"] and len(t) + t.count(S["find"]) * (len(S["with"]) - len(S["find"])) > MOST:
            raise V.ValueError_(f"the text would be longer than {MOST:,} letters")
        return t.replace(S["find"], S["with"]) if S["find"] else t
    off = set(S["find"])
    gone = lambda c: c in off or (p["spaces"] and c.isspace())  # noqa: E731
    a, b = 0, len(t)
    while p["ends"] != "end" and a < b and gone(t[a]):
        a += 1
    while p["ends"] != "start" and b > a and gone(t[b - 1]):
        b -= 1
    return t[a:b]


@value_node("text_find", "Find in String", {"text": _TEXT, "find": words("Search")}, {"from": (choice("From", ("start", "end")), "start")},
            outs=("length", "first", "count", "has", "starts", "ends", "same"), category="text", summary="How long it is and what is in it")  # fmt: skip
def _find(S, p, ctx):
    """How long a text is, where another text is in it and how often, and whether it starts with it, ends with it or is the same."""
    t, k = S["text"], S["find"]
    first = (t.find(k) if p["from"] == "start" else t.rfind(k)) if k else 0
    whole_ = lambda x: V.const(float(x), "integer")  # noqa: E731
    sure = lambda x: V.const(1.0 if x else 0.0, "yes/no")  # noqa: E731
    return (whole_(len(t)), whole_(max(first, 0)), whole_(t.count(k) if k else 0), sure(k in t), sure(t.startswith(k)), sure(t.endswith(k)), sure(t == k))


@value_node("text_tags", "Tag Filter", {"filter": words("Filter", help="Tags with commas between: any of them will do. + asks for all, ! for none: wood+wet, !broken"),
                                     "tags": words("Tags", help="The thing's own tags, with commas between")}, category="text", summary="Whether the tags fit[: {filter}]")  # fmt: skip
def _tags(S, p, ctx):
    """Whether tags fit what is wanted: any of a, b, c; all of a+b; not !a. Nothing wanted fits everything."""
    have = {t.strip() for t in S["tags"].split(",")}
    want = [w for w in (w.strip() for w in S["filter"].split(",")) if w]

    def fits(w: str) -> bool:
        return all((x[1:].strip() not in have) if x.startswith("!") else x in have for x in (x.strip() for x in w.split("+")) if x)

    return V.const(1.0 if not want or any(fits(w) for w in want) else 0.0, "yes/no")


_DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"
_NUMBER = re.compile(r"-?(?:inf(?:inity)?|nan|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", re.IGNORECASE)


@value_node("text_number", "String to Value", {"text": _TEXT}, {"whole": (ParamSpec("Whole Number", toggle=True), False), "base": (whole("Base", 10, 2, 36, help="For whole numbers: 16 reads ff as 255").spec, 10)},
            outs=("value", "length"), category="text", summary="The number at the start of a text")  # fmt: skip
def _number(S, p, ctx):
    """Reads the number a text starts with, and says how many letters it took: 0 when there is none."""
    t = S["text"]
    if p["whole"]:
        digits = _DIGITS[: int(p["base"])]
        m = re.match(rf"-?[{digits}]+", t, re.IGNORECASE)
        n = int(m[0], int(p["base"])) if m else 0
        ok = m is not None and -(2**31) <= n < 2**31
        return V.const(float(n) if ok else 0.0, "integer"), V.const(float(len(m[0])) if ok else 0.0, "integer")
    m = _NUMBER.match(t)
    x = float(m[0]) if m else 0.0
    return V.const(x if x == x else 0.0, "number"), V.const(float(len(m[0])) if m else 0.0, "integer")


@value_node("text_from_number", "Value to String", {"value": num("Value", 0.0, soft=(-100.0, 100.0))}, {
    "whole": (ParamSpec("Whole Number", toggle=True), False), "decimals": (whole("Decimals", 2, 0, 20).spec, 2), "base": (whole("Base", 10, 2, 36, help="For whole numbers").spec, 10),
    "digits": (whole("Digits", 0, 0, 64, help="For whole numbers: at least this many, with zeros in front").spec, 0)}, outs=(TEXT,), category="text", summary="A number as text")  # fmt: skip
def _from_number(S, p, ctx):
    """Writes a number, with as many decimals as you like, or whole in any base with zeros in front."""
    x = one(S["value"], "the value")
    if not p["whole"]:
        return f"{x:.{int(p['decimals'])}f}"
    if x != x or abs(x) == float("inf"):
        raise V.ValueError_("the value is not a number that can be written whole")
    n, base, out = abs(int(x)), int(p["base"]), ""
    while n or not out:
        out, n = _DIGITS[n % base] + out, n // base
    room = int(p["digits"]) - (x <= -1)
    return ("-" if x <= -1 else "") + out.rjust(room, "0")


@geo_node("text_split", "Split String", {"text": _TEXT, "at": words("Delimiter", ",", help="What stands between the parts; empty: every letter by itself; \\n for lines")}, geos=(), outs=(Socket("list", "geometry"),),
          category="text", summary="A point for each part")  # fmt: skip
def _split(G, S, p, ctx):
    """Cuts a text into parts: a list, as points that each carry their part as text."""
    at = typed(S["at"])
    parts = list(S["text"]) if not at else S["text"].split(at) if S["text"] else []
    if len(parts) > MOST:
        raise V.ValueError_("that is too many parts")
    return listed(parts)


@geo_node("text_from_points", "Sample String", {"index": whole("Index", 0, help="Which point, from 0")}, {
    "name": (ParamSpec("Attribute", text=True, max_len=60, help="The points' text"), "text"), "on": (choice("Domain", CLASSES), "point")}, outs=(TEXT, Socket("exists", "value")),
          category="text", summary="{name} of one {on}")  # fmt: skip
def _from_points(G, S, p, ctx):
    """The text of one point, face or of the whole geometry: an item of a list, a name, a file from a table."""
    g, name, i = G["geometry"], p["name"].strip(), int(one(S["index"], "the number"))
    if not g.has_attrib(p["on"], name):
        raise GeometryError(f"there is no {p['on']} attribute {name!r}")
    a = g.read(p["on"], name)
    ok = 0 <= i < len(a)
    got = a[i] if ok else ""
    return str(got), V.const(1.0 if ok else 0.0, "yes/no")


@value_node("text_file", "Import Text", options={"file": (ParamSpec("File", text=True, max_len=4096, help="A text file; #### stands for the frame's number"), "")},
            outs=(TEXT,), category="text", texts=("file",), summary="Reads a text file[, {file}]", time_dependent=True)  # fmt: skip
def _file(S, p, ctx):
    """Reads a text file as it is. Split it at \\n for its lines."""
    try:
        raw = F.load(frame_file(p["file"], ctx))
    except GeometryError as e:
        raise V.ValueError_(str(e)) from None
    return fine(raw.decode("utf-8-sig", "replace").replace("\r\n", "\n"))


# -- names --------------------------------------------------------------------------------------------------------------------------
NAMES = ("attributes", "groups", "materials", "volume channels", "pieces")


@geo_node("text_names", "Get Attribute Names", options={"of": (choice("Of", NAMES), "attributes"), "on": (choice("Domain", ("anything", *CLASSES), help="For attributes and groups"), "anything"),
                                          "type": (choice("Type", ("anything", "number", "integer", "vector", "color or four", "text"), help="For attributes"), "anything")},
          outs=(Socket("list", "geometry"), Socket("count", "value")), category="text", copies=True, summary="A list of the {of}")  # fmt: skip
def _names(G, S, p, ctx):
    """What a geometry has, by name, as a list of texts: its attributes, groups, materials, a volume's channels or its pieces."""
    from .gas_nodes import Volume, gas_mask
    from .instances import real
    from .shape_nodes import materials_of

    g, of = G["geometry"], p["of"]
    classes = CLASSES if p["on"] == "anything" else (p["on"],)
    if of == "attributes":
        size = {"number": ("float", 1), "integer": ("int", 1), "vector": ("float", 3), "color or four": ("float", 4), "text": ("string", 1)}
        got = [i.name for i in g.attrib_info() if i.cls in classes and (p["type"] == "anything" or (i.type, i.size) == size[p["type"]])]
    elif of == "groups":
        got = [k for c in classes if c != "detail" for k in g.groups.get(c, {})]
    elif of == "materials":
        got = materials_of(real(g))[0]
    elif of == "pieces":
        got = [str(x) for x in g.read("prim", "piece")] if g.has_attrib("prim", "piece") else []
    else:
        got = list(Volume.of(g, "gas").channels) if gas_mask(g).any() else []
    got = [str(x) for x in dict.fromkeys(got) if x]
    return listed(got, "name"), V.const(float(len(got)), "integer")


FONT_HELP = "A .ttf, .otf, .ttc or .woff file, or one that comes with the app: Inter, Rajdhani, Cinzel, EB Garamond; empty: Inter"


# -- text as shapes -----------------------------------------------------------------------------------------------------------------
@geo_node("text_shape", "Text to Shape", {"text": words("Text", "Text", "\\n starts a new line", 20_000), "size": num("Size", 1.0, 1e-4, 1e5, (0.05, 5.0), unit="m", help="How high a line is")}, {
    "make": (choice("Output", ("solid", "faces", "curves")), "solid"), "deep": (num("Depth", 0.1, 0.0, 1e4, (0.0, 1.0), unit="m", help="For solid").spec, 0.1),
    "font": (ParamSpec("Font", text=True, max_len=4096, help=FONT_HELP), ""),
    "across": (choice("Align X", ("left", "middle", "right", "justify", "spread")), "left"), "up": (choice("Align Y", ("first line", "top", "middle", "last line", "bottom")), "first line"),
    "spacing": (num("Character Spacing", 1.0, 0.0, 100.0, (0.5, 2.0)).spec, 1.0), "words": (num("Word Spacing", 1.0, 0.0, 100.0, (0.5, 2.0)).spec, 1.0), "lines": (num("Line Spacing", 1.0, 0.0, 100.0, (0.5, 2.0)).spec, 1.0),
    "width": (num("Box Width", 0.0, 0.0, 1e6, (0.0, 10.0), unit="m", help="Lines break to fit; 0: they don't").spec, 0.0), "height": (num("Box Height", 0.0, 0.0, 1e6, (0.0, 10.0), unit="m", help="0: as high as it needs").spec, 0.0),
    "over": (choice("Overflow", ("overflow", "shrink", "cut"), help="When the box is too low"), "overflow"), "pivot": (choice("Pivot", tuple(L.PIVOTS), help="The point of each letter to turn it about"), "middle"),
    "kerning": (ParamSpec("Kerning", toggle=True, help="Close the gaps in pairs like AV, as the font asks"), True), "smooth": (whole("Smoothness", 8, 1, 64, help="Steps in each bend").spec, 8),
    "marks": (ParamSpec("Read Markup", toggle=True, help="[b]bold[/b], [i]italic[/i], [u]underlined[/u], [sc]Small Capitals[/sc], [c1] to [c9] a number kept as the attribute style, [k=0.1] more room, [/] ends the last"), False),
    "slant": (num("Shear", 0.0, -5.0, 5.0, (-1.0, 1.0), help="Leans the letters").spec, 0.0), "thicker": (num("Offset", 0.0, -1e4, 1e4, (-0.05, 0.05), unit="m", help="Grows each letter's outline on all sides; below 0: thinner").spec, 0.0),
    "edge": (num("Bevel Depth", 0.0, 0.0, 1e4, (0.0, 0.1), unit="m", help="For solid: the sides swell out this far in a quarter circle").spec, 0.0), "edge_steps": (whole("Bevel Resolution", 4, 1, 64).spec, 4),
    "bold_font": (ParamSpec("Bold Font", text=True, max_len=4096, help="For [b]; empty: the font's own bold, or made from it"), ""),
    "italic_font": (ParamSpec("Italic Font", text=True, max_len=4096, help="For [i]; empty: made from the font"), ""),
    "both_font": (ParamSpec("Bold Italic Font", text=True, max_len=4096, help="For both; empty: made from the others"), ""),
    "small": (num("Small Caps", 0.75, 0.01, 10.0, (0.5, 1.0), help="How big beside capitals").spec, 0.75),
    "line_at": (num("Underline Position", 0.0, -10.0, 10.0, (-0.2, 0.8), help="In lines, from its usual place").spec, 0.0), "line_thick": (num("Underline Thickness", 0.05, 1e-4, 10.0, (0.01, 0.2), help="In lines").spec, 0.05)},
          geos=(), outs=(GEO, Socket("rest", "text")), category="geometry", cls="geometry", copies=True, summary="A {make} text, {size} high")  # fmt: skip
def _shape(G, S, p, ctx):
    """Makes a text a shape: solid letters, flat faces or curves. Each letter is a light copy with its number, line, word and pivot, so
    letters can fly in, turn or fall one by one. What doesn't fit the box comes out as rest."""
    size = max(one(S["size"], "the size"), 1e-6)
    f = L.face(p["font"])
    text = S["text"] if ctx_wired(S["text"], p["text"]) else typed(p["text"])
    st = None
    if p["marks"]:
        text, how = L.marked(text.replace("\r\n", "\n").replace("\r", "\n"))
        st = styles_of(p["font"], how, p["bold_font"], p["italic_font"], p["both_font"], p["small"])
    page = L.lay_out(f, text, size, p["spacing"], p["words"], p["lines"], p["across"], p["up"], (p["width"], p["height"]), p["over"], p["kerning"], st)
    cut = L.Cut(p["slant"], p["thicker"], p["edge"], int(p["edge_steps"]), p["line_at"], p["line_thick"])
    return L.text_geometry(f, page, p["make"], int(p["smooth"]), float(p["deep"]), p["pivot"], cut), L.remarked(page.rest, st.marks[len(text) - len(page.rest) :]) if st else page.rest


def styles_of(font: str, how, bold: str = "", italic: str = "", both: str = "", small: float = 0.75) -> L.Styles:
    """How marked letters look, with the font's own bold where it has one."""
    own = f"{font.strip() or 'Inter'} Bold"
    thick = L.face(bold) if bold.strip() else L.face(own) if L.own_files(own) else None
    return L.Styles(how, thick, L.face(italic) if italic.strip() else None, L.face(both) if both.strip() else None, small)


@geo_node("text_along_curve", "Text Along Curve", {"start": num("Start", 0.0, soft=(-1.0, 1.0), unit="m", help="How far along the curve the text's 0 lies"), "up": VN.vec3("Up", (0.0, 0.0, 1.0), help="Which way the letters stand")}, {
    "across": (choice("Align X", ("start", "middle", "end"), help="Where on the curve the text's 0 lies"), "start")},
          geos=(GEO, Socket("curve", "geometry")), category="geometry", cls="geometry", copies=True, summary="Letters along a curve")  # fmt: skip
def _along(G, S, p, ctx):
    """Lays a text's letters (or any copies) along a curve: how far right a letter is becomes how far along it stands, how high it
    is stays its height. Letters past an end go straight on. Bends each letter's place, not the letter."""
    from . import instances as I
    g, c = G["geometry"], G["curve"]
    if c is None:
        raise GeometryError("nothing is wired into 'curve'")
    if not I.is_copy(g).any():
        raise GeometryError("it needs copies: a Text to Shape, or Split into Copies")
    if not c.count("prim"):
        raise GeometryError("there is no curve in what is wired into 'curve'")
    Q = np.asarray(c.P[c.prim_points(0)], float)
    if c.prim_closed[0]:
        Q = np.r_[Q, Q[:1]]
    step = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    Q = Q[np.r_[True, step > 1e-12]]
    if len(Q) < 2:
        raise GeometryError("the curve has no length")
    step = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(step)]
    mid = np.asarray(g.read("point", "pivot"), float)[:, 0] if g.has_attrib("point", "pivot") else np.zeros(g.count("point"))
    x = np.asarray(g.P)[:, 0] + mid + one(S["start"], "the start") + {"start": 0.0, "middle": 0.5, "end": 1.0}[p["across"]] * s[-1]
    k = np.clip(np.searchsorted(s, x, side="right") - 1, 0, len(step) - 1)
    T = (Q[1:] - Q[:-1]) / step[:, None]
    tangents = np.r_[T[:1], T[:-1] + T[1:], T[-1:]]  # (at the curve's points, so letters turn smoothly round a bend)
    u = np.clip((x - s[k]) / step[k], 0.0, 1.0)[:, None]
    t = (1.0 - u) * tangents[k] + u * tangents[k + 1]
    t = np.where(np.linalg.norm(t, axis=1, keepdims=True) > 1e-9, t, T[k])
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    at = Q[k] + T[k] * (x - s[k])[:, None]
    want = V.constant(S["up"])
    if want is None:
        raise V.ValueError_("up is one direction for the whole text")
    want = np.broadcast_to(np.asarray(want, float), (3,))
    up = want - t * (t @ want)[:, None]
    if (np.linalg.norm(up, axis=1) < 1e-6).any():
        raise GeometryError("the curve runs along Up somewhere; choose another direction for Up")
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    out = np.cross(t, up)
    R = np.stack([t, up, out], 1)  # rows: where the letter's x, y and z go
    M4 = np.zeros((len(x), 4, 4))
    M4[:, 3, 3] = 1.0
    A = I.axes(g)
    M4[:, :3, :3] = np.einsum("nij,njk->nik", np.swapaxes(R, 1, 2), A)
    PZ = np.asarray(g.P)
    M4[:, :3, 3] = at + up * PZ[:, 1:2] + out * PZ[:, 2:3] - t * mid[:, None]
    return I.place(g, M4)


def ctx_wired(got: str, typed_in: str) -> bool:
    """Whether a text came by wire (a typed one still has its \\n written out)."""
    return got is not typed_in


# -- telling people -----------------------------------------------------------------------------------------------------------------
@geo_node("text_warning", "Warning", {"show": VN.yes("Show", False), "message": words("Message", "Check this")}, {"level": (choice("Level", ("note", "error"), help="error: what comes after doesn't cook"), "note")},
          category="text", copies=True, summary="Says so when something is off")  # fmt: skip
def _warning(G, S, p, ctx):
    """Passes the geometry on, and says something about it when show is yes: too many points, a missing file. For setups others use."""
    if one(S["show"], "show") > 0:
        if p["level"] == "error":
            raise GeometryError(S["message"])
        g = G["geometry"].copy()
        g.set_attrib("detail", "note", [S["message"]], type="string")
        return g
    return G["geometry"]


def _register() -> None:
    from . import nodegraph

    nodegraph.KEY_EXTRA["text_file"] = stamp("file")
    nodegraph.KEY_EXTRA["text_shape"] = stamp("font", "bold_font", "italic_font", "both_font")


_register()
