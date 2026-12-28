# SPDX-License-Identifier: GPL-3.0-or-later
"""Windows that live in the scene (docs/WINDOWS.md): a frame with text, lists, bars, icons and buttons laid out in it, made as flat
faces on layers that Energy Surface nodes turn into light. The nodes are in ``window_nodes.py``.

Sizes here are in metres with x to the right and y up, 0 at the window's middle; ``place`` puts it into the world. A text's size is
that of a line whose capitals are ``CAP`` of it, so all fonts look equally big."""

from __future__ import annotations

import hashlib
import json
import re
import zlib
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import cast

import numpy as np

from . import letters as L
from . import window_icons as W
from .geometry import Geometry, GeometryError

LAYERS = ("panel", "halo", "frame", "bars", "text")
NOTE = "window_item"  # the detail attribute that says what an item is
CAP = 0.7
LINE = 1.4  # from one line to the next, in text sizes
STEPS = 5  # in each bend of a letter
PUA = 0xE000  # icons stand in texts as letters from here on
SIGNS = {"→": "arrow", "▲": "up", "✓": "check", "★": "star"}  # signs the fonts lack
MOST_ROWS = 200


# -- looks -----------------------------------------------------------------------------------------------------------------------------
CORNERS = ("square", "round", "cut", "two cut", "scooped")
BORDERS = ("line", "double", "corners", "ornate", "stripes", "none")
TITLES = ("line under", "middle", "bar", "brackets")
ROLES = ("text", "title", "main", "dim", "good", "bad", "gold", "own")


@dataclass(frozen=True)
class Look:
    """What a window looks like. Colours are light (linear RGB)."""

    main: tuple  # borders, bars, lines
    text: tuple
    title: tuple
    dim: tuple
    good: tuple
    bad: tuple
    gold: tuple
    panel: tuple  # the panel at its foot
    panel_top: tuple
    corner: str
    border: str
    heading: str
    font: str
    title_font: str
    capitals: bool = True  # titles in capitals
    wide: float = 1.0  # the title's letter spacing
    lines: float = 0.0  # scan lines
    bar: str = "smooth"
    flicker: float = 0.0


_GOOD, _BAD, _GOLD = (0.1, 0.9, 0.3), (1.0, 0.09, 0.05), (1.0, 0.55, 0.08)
LOOKS = {
    "modern": Look((0.07, 0.42, 1.0), (0.72, 0.86, 1.0), (0.85, 0.94, 1.0), (0.22, 0.4, 0.62), _GOOD, _BAD, _GOLD, (0.004, 0.018, 0.06), (0.012, 0.05, 0.15),
                   "round", "line", "line under", "Inter", "Inter Bold", capitals=False),
    "system": Look((0.03, 0.3, 1.0), (0.62, 0.86, 1.0), (0.75, 0.93, 1.0), (0.14, 0.36, 0.75), _GOOD, _BAD, _GOLD, (0.002, 0.012, 0.075), (0.004, 0.035, 0.17),
                   "two cut", "double", "brackets", "Rajdhani", "Rajdhani Bold", wide=1.2),
    "fantasy": Look((1.0, 0.5, 0.1), (1.0, 0.82, 0.55), (1.0, 0.68, 0.26), (0.5, 0.31, 0.14), (0.35, 0.8, 0.2), (0.9, 0.09, 0.05), (1.0, 0.6, 0.12), (0.022, 0.009, 0.004), (0.05, 0.022, 0.009),
                    "scooped", "ornate", "middle", "EB Garamond", "Cinzel", wide=1.1),
    "sci-fi": Look((0.03, 0.85, 0.75), (0.6, 1.0, 0.93), (0.75, 1.0, 0.95), (0.08, 0.42, 0.4), (0.25, 1.0, 0.25), (1.0, 0.12, 0.06), (1.0, 0.6, 0.08), (0.001, 0.02, 0.022), (0.003, 0.05, 0.05),
                   "cut", "corners", "bar", "Rajdhani", "Rajdhani Bold", wide=1.3, lines=0.35, bar="parts", flicker=0.04),
    "amber": Look((1.0, 0.4, 0.05), (1.0, 0.68, 0.34), (1.0, 0.78, 0.45), (0.42, 0.2, 0.06), (0.75, 0.8, 0.16), (1.0, 0.085, 0.025), (1.0, 0.82, 0.5), (0.007, 0.0035, 0.0012), (0.016, 0.007, 0.002),
                  "two cut", "corners", "bar", "Rajdhani", "Rajdhani Bold", wide=1.2, lines=0.1, bar="parts"),
    "warning": Look((1.0, 0.045, 0.02), (1.0, 0.66, 0.55), (1.0, 0.3, 0.18), (0.55, 0.1, 0.06), _GOOD, (1.0, 0.09, 0.05), (1.0, 0.5, 0.05), (0.05, 0.002, 0.001), (0.12, 0.006, 0.003),
                    "cut", "stripes", "middle", "Rajdhani", "Rajdhani Bold", wide=1.4, lines=0.2, bar="slanted", flicker=0.1),
}  # fmt: skip
BY_LOOK = "by look"


# -- areas and faces ----------------------------------------------------------------------------------------------------------------------
def _M():
    import manifold3d as M

    return M


K = L.SCALE  # (areas are held in thousandths, as letters are: manifold cleans up in absolute sizes)


def rect(x0: float, y0: float, x1: float, y1: float):
    return _M().CrossSection([np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) * K])


def faces(area) -> tuple[np.ndarray, np.ndarray]:
    """An area's points (n, 2) and triangles."""
    rings = [np.asarray(r) for r in area.to_polygons()]
    if not rings:
        return np.zeros((0, 2)), np.zeros((0, 3), np.int64)
    return np.concatenate(rings) / K, np.asarray(_M().triangulate(rings), np.int64).reshape(-1, 3)


def outline(w: float, h: float, kind: str, c: float):
    """A window's or a bar's outline round (0, 0), its corners ``c`` big."""
    c = min(c, 0.5 * w, 0.5 * h) if c > 0 else 0.0
    a, b = 0.5 * w, 0.5 * h
    base = rect(-a, -b, a, b)
    if c <= 1e-9 or kind == "square":
        return base
    if kind == "round":
        return rect(-a + c, -b + c, a - c, b - c).offset(c * K, _M().JoinType.Round, quality=48) if min(a, b) - c > 1e-6 else _pill(a, b, c)
    if kind == "scooped":
        out = base
        for sx in (-1, 1):
            for sy in (-1, 1):
                t = 2 * np.pi * np.arange(48) / 48
                out = out - _M().CrossSection([np.c_[sx * a + c * np.cos(t), sy * b + c * np.sin(t)] * K])
        return out
    pts = [(-a, -b + c), (-a + c, -b), (a - c, -b), (a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c)]
    if kind == "two cut":
        pts = [(-a, -b), (a - c, -b), (a, -b + c), (a, b), (-a + c, b), (-a, b - c)]
    return _M().CrossSection([np.array(pts) * K])


def _pill(a: float, b: float, c: float):
    """A bar whose ends are half circles."""
    t = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 13)
    q = np.c_[c * np.cos(t), c * np.sin(t)]
    if a >= b:
        P = np.r_[q + (a - c, 0), -q + (-a + c, 0)]
    else:
        q = np.c_[-q[:, 1], q[:, 0]]
        P = np.r_[q + (0, b - c), -q + (0, -b + c)]
    return _M().CrossSection([P * K])


@dataclass
class Mesh:
    """Faces with a colour and a level (share of their full light) for each point."""

    P: np.ndarray  # (n, 3)
    tri: np.ndarray
    colour: np.ndarray
    level: np.ndarray
    part: np.ndarray  # a number for each triangle: Sheets.parts names it


@dataclass
class Sheets:
    """The layers being made."""

    bits: dict = field(default_factory=lambda: {k: [] for k in LAYERS})
    parts: list = field(default_factory=list)
    others: list = field(default_factory=list)  # other shapes: (geometry, its middle, how much larger, where)

    def add(self, layer: str, P, tri, colour, level=1.0, z: float = 0.0, part: str = "") -> None:
        n = len(P)
        if not n or not len(tri):
            return
        if part not in self.parts:
            self.parts.append(part)
        P = np.asarray(P, float)
        if P.shape[1] == 2:
            P = np.c_[P, np.full(n, z)]
        self.bits[layer].append(Mesh(P, np.asarray(tri, np.int64), np.broadcast_to(np.asarray(colour, float), (n, 3)),
                                     np.broadcast_to(np.asarray(level, float), (n,)), np.full(len(tri), self.parts.index(part), np.int64)))

    def area(self, layer: str, area, colour, level=1.0, at=(0.0, 0.0), z: float = 0.0, part: str = "") -> None:
        P, t = faces(area)
        self.add(layer, P + np.asarray(at, float), t, colour, level, z, part)

    def glow(self, layer: str, area, r: float, colour, level: float, at=(0.0, 0.0), z: float = 0.0, part: str = "", inwards: bool = False, soft: bool = False) -> None:
        """A soft edge round an area (or inside it): bright at its outline, gone ``r`` away. ``soft``: in more steps, for a wide one."""
        rings = [np.asarray(q) for q in area.to_polygons()]
        steps = ((0.0, 0.15, 1.0, 0.62), (0.15, 0.4, 0.62, 0.26), (0.4, 0.7, 0.26, 0.07), (0.7, 1.0, 0.07, 0.0)) if soft else ((0.0, 0.35, 1.0, 0.4), (0.35, 1.0, 0.4, 0.0))
        for reach0, reach1, l0, l1 in steps:
            P, t, near = _kept_band(tuple(q.tobytes() for q in rings), r * reach0, r * reach1, inwards, 32 if soft else 16)
            self.add(layer, P + np.asarray(at, float), t, colour, level * np.where(near, l0, l1), z, part)

    def put(self, held: Sheets, x: float, y: float) -> None:
        """What was made before, moved by (x, y)."""
        for name in held.parts:
            if name not in self.parts:
                self.parts.append(name)
        number = np.array([self.parts.index(n) for n in held.parts], np.int64)
        for k, bits in held.bits.items():
            self.bits[k] += [replace(m, P=m.P + (x, y, 0.0), part=number[m.part]) for m in bits]

    def joined(self) -> dict[str, Mesh]:
        out = {}
        for k, bits in self.bits.items():
            if not bits:
                continue
            at = np.cumsum([0] + [len(b.P) for b in bits[:-1]])
            out[k] = Mesh(np.concatenate([b.P for b in bits]), np.concatenate([b.tri + o for b, o in zip(bits, at, strict=True)]),
                          np.concatenate([b.colour for b in bits]), np.concatenate([b.level for b in bits]), np.concatenate([b.part for b in bits]))
        return out


def even(P: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """The same faces cut along other lines, as far from slivers as they can be (Lawson's flips): a level then fades straight
    across a band, with no flat patches where three points of one side made a face."""
    T = [list(t) for t in tri.tolist()]
    X = P.tolist()
    side: dict = {}
    for i, t in enumerate(T):
        for k in range(3):
            side[t[k], t[(k + 1) % 3]] = i
    area = lambda a, b, c: (X[b][0] - X[a][0]) * (X[c][1] - X[a][1]) - (X[b][1] - X[a][1]) * (X[c][0] - X[a][0])  # noqa: E731
    todo = [e for e in side if e[0] < e[1] and (e[1], e[0]) in side]
    for _ in range(40 * len(T)):
        if not todo:
            break
        a, b = todo.pop()
        i, j = side.get((a, b)), side.get((b, a))
        if i is None or j is None:
            continue
        c, d = sum(T[i]) - a - b, sum(T[j]) - a - b  # c is left of a-b, d right of it
        if area(d, c, a) * area(d, c, b) >= 0 or min(abs(area(a, d, c)), abs(area(d, b, c))) < 1e-18 or (c, d) in side or (d, c) in side:
            continue
        ax, ay, bx, by, cx, cy = (X[a][0] - X[d][0], X[a][1] - X[d][1], X[b][0] - X[d][0], X[b][1] - X[d][1], X[c][0] - X[d][0], X[c][1] - X[d][1])
        n = [ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy]
        det = ax * (by * n[2] - n[1] * cy) - ay * (bx * n[2] - n[1] * cx) + n[0] * (bx * cy - by * cx)
        if det <= 1e-9 * max(n) ** 2:
            continue
        del side[a, b], side[b, a]
        T[i], T[j] = [a, d, c], [d, b, c]
        for q, t in ((i, T[i]), (j, T[j])):
            for k in range(3):
                side[t[k], t[(k + 1) % 3]] = q
        todo += [tuple(sorted(e)) for e in ((a, d), (d, b), (b, c), (c, a))]
    return np.asarray(T, np.int64).reshape(-1, 3)


@lru_cache(maxsize=256)
def _kept_band(rings: tuple, a: float, b: float, inwards: bool, turns: int):
    """``_band`` of an area given as its rings' bytes: a window's own outline stays the same while its text is written."""
    return _band(_M().CrossSection([np.frombuffer(q).reshape(-1, 2) for q in rings]), a, b, inwards, turns)


def _band(area, a: float, b: float, inwards: bool, turns: int):
    """The faces from ``a`` to ``b`` away from an area's outline, and which points lie on the nearer side."""
    J = _M().JoinType.Round
    s = -1.0 if inwards else 1.0
    near = area if a == 0.0 else area.offset(s * a * K, J, quality=turns)
    far = area.offset(s * b * K, J, quality=turns)
    if inwards:
        if far.is_empty():
            return np.zeros((0, 2)), np.zeros((0, 3), np.int64), np.zeros(0, bool)
        P, t, inner = L.between(near, far)
        return P, even(P, t), ~inner
    P, t, inner = L.between(far, near)
    return P, even(P, t), inner


# -- letters ----------------------------------------------------------------------------------------------------------------------------
class Font(L.Face):
    """A font with the icons beside its letters."""

    def __init__(self, name: str):
        self.__dict__.update(vars(L.face(name)))  # (the same open files and outlines)
        self.name = name.strip()
        rings = self.outline("H", 4)
        self.cap = float(max(r[:, 1].max() for r in rings)) if rings else 0.7
        self._known: dict = {}

    def unit_ratio(self, other: L.Face) -> float:
        """Bold letters as high as the plain ones beside them, so rows line up (a Text to Shape sizes each font by itself, as Blender does)."""
        return 1.0 if other is self else self.unit / self.em * other.em / other.unit

    def is_icon(self, ch: str) -> bool:
        return PUA <= ord(ch) < PUA + len(W.ICONS)

    def width(self, ch: str) -> float:
        return 1.25 * self.cap if self.is_icon(ch) else super().width(ch)

    def kern(self, a: str, b: str) -> float:
        return 0.0 if self.is_icon(a) or self.is_icon(b) else super().kern(a, b)

    def area(self, ch: str, lean: bool, fat: bool):
        if self.is_icon(ch):
            s = 1.1 * self.cap
            return W.area(W.ICONS[ord(ch) - PUA]).scale((s, s)).translate((0.075 * self.cap * K, -0.05 * self.cap * K))
        return L.outlines(self, ch, STEPS, L.SLOPE * lean, L.FAT * fat)

    def glyph(self, ch: str, lean: bool, fat: bool):
        key = (ch, lean, fat)
        if key not in self._known:
            a = self.area(*key)
            self._known[key] = None if a is None else faces(a.simplify(0.8))  # (0.0008 of its size: a fifth of a pixel in a close-up that shows one line)
        return self._known[key]

    def halo(self, ch: str, lean: bool, fat: bool, r: float):
        """The soft edge ``r`` (at size 1) wide round a letter: points, triangles, levels."""
        key = (ch, lean, fat, round(r, 4))
        if key not in self._known:
            a = self.area(ch, lean, fat)
            a = None if a is None else a.simplify(3.0)  # (under the letter's own edge: 0.003 of its size doesn't show)
            if a is None or r <= 1e-5:
                self._known[key] = None
            else:
                bands = [_band(a, x * r, y * r, False, 12) for x, y in ((0.0, 0.4), (0.4, 1.0))]
                at = len(bands[0][0])
                self._known[key] = (np.concatenate([b[0] for b in bands]), np.concatenate([bands[0][1], bands[1][1] + at]),
                                    np.concatenate([np.where(bands[0][2], 0.7, 0.25), np.where(bands[1][2], 0.25, 0.0)]))
            if len(self._known) > 20_000:
                self._known.clear()
                return self.halo(ch, lean, fat, r)
        return self._known[key]


@lru_cache(maxsize=16)
def _font(name: str, _stamp) -> Font:
    return Font(name)


def font(name: str) -> Font:
    """A font by name or file; a file that changed is read again."""
    return _font(name, id(L.face(name)))


_ICON = re.compile(r":([a-z]+):")


def with_icons(text: str) -> str:
    """:heart: and the other icons' names as letters, and -> as an arrow."""
    text = text.replace("->", "→")
    for sign, name in SIGNS.items():
        text = text.replace(sign, chr(PUA + W.ICONS.index(name)))
    return _ICON.sub(lambda m: chr(PUA + W.ICONS.index(m[1])) if m[1] in W.ICONS else m[0], text)


def capitals(text: str) -> str:
    """A text in capitals, its marks and icons left as they are."""
    out, at = [], 0
    for m in re.finditer(rf"{L._TAG.pattern}|{_ICON.pattern}", text):
        tag, icon = m[2], m[4]
        if icon in W.ICONS if icon else (not tag or tag in (*L._SETS, *NAMES, "k") or re.fullmatch(r"c[1-9]", tag)):
            out += [text[at : m.start()].upper(), m[0]]
            at = m.end()
    return "".join([*out, text[at:].upper()])


@dataclass
class Style:
    """What the parts of one window share."""

    look: Look
    size: float = 0.045  # m: a line of text
    halo: float = 0.25  # the letters' soft edge, in text sizes
    own: tuple = (1.0, 1.0, 1.0)
    writing: str = "letters"
    time: float = 0.0

    def colour(self, role: str, own=None):
        return tuple(own if own is not None else self.own) if role == "own" else getattr(self.look, role)


NAMES = {name: 10 + i for i, name in enumerate(ROLES[:-1])}  # [gold]...[/] in a text


@dataclass
class Words:
    """A text laid out: 0 at its top left."""

    page: L.Page
    f: Font
    styles: L.Styles
    size: float
    high: float
    wide: float

    @property
    def count(self) -> int:
        return len(self.page.letters)


WRITING = ("letters", "words", "lines", "fade", "decode")


def words(st: Style, text: str, wide: float = 0.0, size: float = 1.0, name: str = "", across: str = "left", spacing: float = 1.0, lines: float = 1.0,
          high: float = 0.0, slant: bool = False, bold: bool = False) -> Words:
    """Lay a text out, with its marks and icons. ``size``: beside the window's text; ``wide``: break and line up in this room."""
    f = font(name or st.look.font)
    plain, how = L.marked(with_icons(text.replace("\r\n", "\n").replace("\r", "\n")), NAMES)
    if slant or bold:
        how = [replace(m, italic=m.italic or slant, bold=m.bold or bold) for m in how]
    own = f"{f.name or 'Inter'} Bold"
    styles = L.Styles(how, font(own) if L.own_files(own) else None)
    s = CAP * size * st.size / f.cap
    page = L.lay_out(f, plain, s, spacing, 1.0, LINE * lines * size * st.size / s, across, "first line", (wide, high), "cut" if high > 0 else "overflow", True, styles)
    rows = int(page.line.max()) + 1 if len(page.line) else 1
    if plain.endswith("\n"):
        rows += 1
    shown = [i for i, c in enumerate(page.letters) if not c.isspace()]
    reach = float((page.at[shown, 0] + page.wide[shown]).max()) if shown else 0.0
    return Words(page, f, styles, s, rows * LINE * lines * size * st.size, reach)


def shown_share(w: Words, how: str, u: float) -> np.ndarray:
    """How far each letter is written when ``u`` of the text is."""
    n = w.count
    if u >= 1.0:
        return np.ones(n)
    if u <= 0.0 or not n:
        return np.zeros(n)
    if how == "fade":
        return np.full(n, u)
    if how in ("words", "lines"):
        k = w.page.word if how == "words" else w.page.line
        return np.clip(u * (k.max() + 1) - k, 0.0, 1.0)
    return np.clip(u * n - np.arange(n), 0.0, 1.0)


_MIX = "ABCDEFGHKLMNPRSTUVXYZ0123456789#%&"


def _rand(*k) -> float:
    return int.from_bytes(hashlib.blake2b(repr(k).encode(), digest_size=6).digest(), "big") / 2**48


def write(out: Sheets, st: Style, w: Words, x: float, y: float, role: str = "text", own=None, u: float = 1.0, how: str = "", level: float = 1.0, part: str = "text",
          layer: str = "text", halo: float | None = None, z: float = 0.0) -> None:
    """Put a laid-out text at its top left corner (x, y), ``u`` of it written."""
    how = how or st.writing
    share = shown_share(w, how, u)
    f, page = w.f, w.page
    base = np.asarray(st.colour(role, own), float)
    named = {v: np.asarray(getattr(st.look, k), float) for k, v in NAMES.items()}
    main = np.asarray(st.look.main, float)
    near = lambda c: 0.35 * c + 0.65 * main if role in ("text", "title", "dim") and c is base else c  # noqa: E731 - (plain words glow in the window's colour)
    top = y - 0.5 * LINE * w.size * f.cap / CAP - 0.5 * f.cap * w.size  # (capitals sit in the middle of their line)
    r = (st.halo if halo is None else halo) * CAP
    front = u * w.count
    P, T, C, E = [], [], [], []
    hP, hT, hC, hE = [], [], [], []
    n = m = 0
    for i, c in enumerate(page.letters):
        s, mark = float(share[i]), w.styles.marks[i]
        guess = how == "decode" and 0.0 < u < 1.0 and s < 1.0 and i < front + 6
        if s <= 0.0 and not guess:
            continue
        col = named.get(mark.style, base)
        if mark.under and c != "\n" and page.wide[i] > 0 and s > 0:
            a, b = page.at[i, 0], page.at[i, 0] + page.under(i, w.styles.marks)
            lo, hi = page.at[i, 1] - 0.14 * w.size, page.at[i, 1] - 0.1 * w.size
            P.append(np.array([[a, lo], [b, lo], [b, hi], [a, hi]]))
            T.append(np.array([[0, 1, 2], [0, 2, 3]]) + n)
            C.append(np.tile(col, (4, 1)))
            E.append(np.full(4, s * level))
            n += 4
        if c.isspace():
            continue
        q, ch, k, lean, fat = w.styles.cut(f, i, c)
        if guess:
            ch, s = _MIX[int(_rand(i, int(front * 2.0)) * len(_MIX))], 0.45
        q = cast(Font, q)
        g = q.glyph(ch, lean, fat)
        if g is None:
            continue
        k *= f.unit_ratio(q) * w.size
        P.append(g[0] * k + page.at[i])
        T.append(g[1] + n)
        C.append(np.broadcast_to(col, (len(g[0]), 3)))
        E.append(np.full(len(g[0]), s * level))
        n += len(g[0])
        if r > 0.0:
            h = q.halo(ch, lean, fat, r)
            if h is not None:
                hP.append(np.c_[h[0] * k + page.at[i], np.full(len(h[0]), 0.5 * (i % 2))])
                hT.append(h[1] + m)
                hC.append(np.broadcast_to(near(col), (len(h[0]), 3)))
                hE.append(0.5 * h[2] * s * level)  # (more and small letters look fat)
                m += len(h[0])
    if P:
        out.add(layer, np.concatenate(P) + (x, top), np.concatenate(T), np.concatenate(C), np.concatenate(E), z, part)
    if hP:  # (every other letter's halo lies a little apart, so that two that overlap both show)
        out.add("halo", np.concatenate(hP) + (x, top, 0.0), np.concatenate(hT), np.concatenate(hC), np.concatenate(hE), 0.0, part)


# -- numbers that count ------------------------------------------------------------------------------------------------------------------
_FROM_TO = re.compile(r"^(.*?)([+-]?\d[\d,]*(?:\.\d+)?)(\s*(?:->|→)\s*)([+-]?\d[\d,]*(?:\.\d+)?)(.*)$", re.S)


_COUNTS = re.compile(r"(\[[^\]]*\]|\d+(?:[-:]\d+){2,}|\d+:\d\d)|([+-]?\d[\d,]*(?:\.\d+)?)")  # (marks, dates and times don't count)


def _parse(t: str) -> float:
    return float(t.replace(",", ""))


def _like(x: float, t: str) -> str:
    """``x`` written the way ``t`` is."""
    dec = len(t.split(".")[1]) if "." in t else 0
    body = f"{abs(x):{',' if ',' in t else ''}.{dec}f}"
    digits = t.lstrip("+-").split(".")[0]
    if digits.startswith("0") and len(digits) > 1:
        body = body.rjust(len(t.lstrip("+-")), "0")
    return ("-" if x < 0 and float(body.replace(",", "")) else "+" if t.startswith("+") else "") + body


def counted(text: str, u: float) -> str:
    """A text whose numbers have counted ``u`` of the way: from 0, or from the first to the second in 12 -> 15."""
    if u >= 1.0:
        return text
    u = max(u, 0.0)
    m = _FROM_TO.match(text)
    if m:
        a, b = _parse(m[2]), _parse(m[4])
        return m[1] + m[2] + m[3] + _like(a + (b - a) * u, m[4]) + m[5]
    return _COUNTS.sub(lambda k: _like(_parse(k[2]) * u, k[2]) if k[2] else k[0], text)


# -- parts ----------------------------------------------------------------------------------------------------------------------------------
class Part:
    """Something in a window. ``high``: the room it takes; ``weight``: how long it takes to write, in letters."""

    high = 0.0
    weight = 1.0
    done: Sheets | None = None  # its faces when it is all written, at 0, 0

    def draw(self, out: Sheets, x: float, y: float, u: float) -> None:
        """Its faces with its top left corner at (x, y), ``u`` of it written."""

    def place(self, out: Sheets, x: float, y: float, u: float) -> None:
        """:meth:`draw`, but what is all written is made once and kept."""
        if u < 1.0:
            self.draw(out, x, y, u)
            return
        if self.done is None:
            whole = Sheets()
            self.draw(whole, 0.0, 0.0, 1.0)
            self.done = Sheets({k: [m] for k, m in whole.joined().items()}, whole.parts)
        out.put(self.done, x, y)


class TextPart(Part):
    def __init__(self, st: Style, d: dict, wide: float):
        self.st, self.d = st, d
        self.w = words(st, d["text"], wide, d["size"], d["font"], d["across"], d["spacing"], d["lines"])
        self.high = self.w.high if d["text"] else 0.0
        self.weight = max(1, self.w.count)

    def draw(self, out, x, y, u):
        d = self.d
        write(out, self.st, self.w, x, y, d["colour"], d["own"], u * d["shown"], d["writing"])


class ListPart(Part):
    """Rows of columns. # starts a heading, > a small line under the row before, --- draws a line."""

    def __init__(self, st: Style, d: dict, wide: float):
        self.st, self.d, self.wide = st, d, wide
        rows = [r for r in d["rows"].split("\n") if r.strip()][:MOST_ROWS]
        self.rows: list = []
        s = d["size"]
        gap = 0.7 * st.size * s
        cells = [[c.strip() for c in r.split("|")] for r in rows if not r.lstrip().startswith(("#", ">")) and r.strip() != "---"]
        n = max((len(c) for c in cells), default=1)
        far = np.zeros(n)
        for c in cells:
            for i, t in enumerate(c):
                far[i] = max(far[i], words(st, t, 0.0, s, bold=d["bold"] and i > 0).wide)
        need = far.sum() + gap * (n - 1)
        self.fit = min(1.0, wide / need) if need > 0 else 1.0
        ends = [wide - (far[i + 1 :] * self.fit + gap * self.fit).sum() for i in range(n)]  # columns after the first end here
        for r in rows:
            r = r.strip()
            if r == "---":
                self.rows.append(("line", None, 0.6 * LINE * st.size * s, 1))
            elif r[0] == "#":
                w = words(st, r[1:].strip(), wide, 1.0 * s, st.look.title_font)
                self.rows.append(("heading", w, w.high * 1.1, max(1, w.count)))
            elif r[0] == ">":
                w = words(st, r[1:].strip(), wide, 0.8 * s)
                self.rows.append(("note", w, w.high + 0.15 * st.size * s, max(1, w.count)))
            else:
                c = [t.strip() for t in r.split("|")]
                self.rows.append(("row", (c, ends), LINE * d["lines"] * st.size * s, max(1, sum(len(t) for t in c))))
        self.high = sum(h for *_x, h, _n in self.rows)
        self.weight = max(1, sum(n for *_x, n in self.rows))

    def draw(self, out, x, y, u):
        st, d = self.st, self.d
        s, u = d["size"], u * d["shown"]
        at = 0.0
        t = max(0.02 * st.size, 1e-5)
        for i, (kind, what, high, n) in enumerate(self.rows):
            v = float(np.clip((u * self.weight - at) / n, 0.0, 1.0))
            at += n
            if v > 0.0:
                if kind == "line":
                    out.area("frame", rect(0, -t, self.wide * v, t), st.look.main, 0.5, (x, y - 0.5 * high), part="list")
                elif kind == "heading":
                    write(out, st, what, x, y - 0.05 * high, "main", None, v, part="list")
                elif kind == "note":
                    write(out, st, what, x, y, "dim", None, v, part="list")
                else:
                    cells, ends = what
                    if d["stripes"] and i % 2 == 0:
                        pad = 0.25 * st.size
                        out.area("bars", rect(-pad, -high, self.wide + pad, 0), st.look.main, 0.05 * v, (x, y), part="list")
                    for j, text in enumerate(cells):
                        now = counted(text, v) if d["count"] and j > 0 else text
                        w = words(st, now, 0.0, s * self.fit, bold=d["bold"] and j > 0)
                        left = x if j == 0 else x + ends[j] - w.wide
                        role = d["colour"] if j == 0 else d["values"]
                        write(out, st, w, left, y - 0.5 * (high - w.high), role, d["own"], v if j == 0 or not d["count"] else min(1.0, 3.0 * v), "" if j == 0 or not d["count"] else "fade", part="list")
            y -= high


class BarPart(Part):
    def __init__(self, st: Style, d: dict, wide: float):
        self.st, self.d, self.wide = st, d, wide
        self.thick = d["thick"] * st.size
        self.row = LINE * st.size * d["size"] if (d["label"] or d["show"] != "nothing") and d["place"] == "above" else 0.0
        self.high = self.row + max(self.thick, LINE * st.size * d["size"] if d["place"] == "beside" and (d["label"] or d["show"] != "nothing") else 0.0) + 0.25 * st.size
        self.weight = 12 + len(d["label"])
        # both texts get smaller when they don't fit beside each other
        self.gap = min(0.6 * st.size, 0.05 * wide)
        label = words(st, d["label"], 0.0, d["size"]).wide if d["label"] else 0.0
        self.full = max(words(st, self.number(v), 0.0, d["size"], bold=True).wide for v in (d["least"], d["value"], d["most"])) if d["show"] != "nothing" else 0.0
        room = (0.75 if d["place"] == "beside" else 1.0) * wide - self.gap * (1 if d["place"] == "above" else 2) - (0.4 * st.size if d["place"] == "inside" else 0.0)
        self.fit = min(1.0, max(room, 0.05 * wide) / max(label + self.full, 1e-9))
        self.full *= self.fit
        self.label = min(max(label * self.fit, d["label_room"] * wide), max(room - self.full, label * self.fit))

    def number(self, x: float) -> str:
        d = self.d
        n = int(d["decimals"])
        full = d["most"] - d["least"]
        if d["show"] == "percent":
            return f"{100.0 * (x - d['least']) / full:.{n}f}%" if full > 0 else "0%"
        if d["show"] == "value":
            return f"{x:,.{n}f}"
        return f"{x:,.{n}f} / {d['most']:,.{n}f}"

    def draw(self, out, x, y, u):
        st, d, look = self.st, self.d, self.st.look
        u = float(np.clip(u * d["shown"], 0.0, 1.0))
        if u <= 0.0:
            return
        come = min(1.0, 4.0 * u)
        least, most = d["least"], d["most"]
        value = least + (d["value"] - least) * u
        share = lambda v: float(np.clip((v - least) / (most - least), 0.0, 1.0)) if most > least else 0.0  # noqa: E731
        x0, x1, top = x, x + self.wide, y - self.row
        size = d["size"] * self.fit
        texts = []
        if d["label"]:
            texts.append((words(st, d["label"], 0.0, size), 0, "text"))
        if d["show"] != "nothing":
            texts.append((words(st, self.number(value), 0.0, size, bold=True), 1, d["colour"] if d["place"] != "inside" else "text"))
        if d["place"] == "beside":
            for _w, side, _role in texts:
                if side:
                    x1 -= self.full + self.gap
                else:
                    x0 += self.label + self.gap
        line_high = LINE * st.size * d["size"]
        mid_text = {"above": y - 0.5 * self.row, "beside": top - 0.5 * max(self.thick, line_high), "inside": top - 0.5 * self.thick}[d["place"]]
        yc = mid_text if d["place"] == "beside" else top - 0.5 * self.thick
        wide, h = x1 - x0, self.thick
        kind = look.bar if d["kind"] == BY_LOOK else d["kind"]
        round_ = {"round": "round", "scooped": "round", "cut": "cut", "two cut": "two cut"}.get(look.corner, "square")
        whole = outline(wide, h, round_ if kind != "slanted" else "square", (0.5 if round_ == "round" else 0.35) * h)
        lean = 0.0
        if kind == "slanted":
            lean = min(0.6 * h, 0.2 * wide)
            a, b = 0.5 * wide, 0.5 * h
            whole = _M().CrossSection([np.array([[-a, -b], [a - lean, -b], [a, b], [-a + lean, b]]) * K])
        line = min(0.05 * st.size, 0.2 * h)
        if kind == "parts":
            n = max(1, int(d["parts"]))
            step = (wide + 0.0) / n
            space = min(0.25 * step, 0.12 * st.size)
            cuts = [rect(-0.5 * wide + i * step - 0.5 * space, -h, -0.5 * wide + i * step + 0.5 * space, h) for i in range(1, n)]
            for c in cuts:
                whole = whole - c
        c = np.asarray(st.colour(d["colour"], d["own"]), float)
        out.area("frame", whole - whole.offset(-line * K, _M().JoinType.Miter), c, 0.45 * come, (0.5 * (x0 + x1), yc), part="bar")
        inside = whole.offset(-1.8 * line * K, _M().JoinType.Miter)
        if inside.is_empty():
            inside = whole
        lo, _lo, hi, _hi = (v / K for v in inside.bounds())
        slide = lean / h if h > 0 else 0.0

        def piece(a: float, b: float):
            xa, xb = lo + (hi - lo) * a, lo + (hi - lo) * b
            t = slide * h * 0.5
            shift = lean * 0.5
            q = np.array([[xa - t - shift * (a <= 0), -h], [xb - t + shift * (b >= 1), -h], [xb + t + shift * (b >= 1), h], [xa + t - shift * (a <= 0), h]]) * K
            return inside ^ _M().CrossSection([q])

        v, was = share(value), share(least + (d["before"] - least) * u) if d["trail"] else 0.0
        if v > 0.0:
            P, t = faces(piece(0.0, v))
            if len(P):
                g = np.clip((P[:, :1] - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
                out.add("bars", P + (0.5 * (x0 + x1), yc), t, c * (0.45 + 0.75 * g), come, 0.0, "bar")
                if st.halo > 0:
                    out.glow("halo", piece(0.0, v), 0.5 * h + 0.1 * st.size, c, 0.5 * come, (0.5 * (x0 + x1), yc), part="bar")
        if was > v:
            out.area("bars", piece(v, was), look.text, 0.35 * come, (0.5 * (x0 + x1), yc), part="trail")
        for w, side, role in texts:
            pad = 0.35 * st.size if d["place"] == "inside" else 0.0
            left = x + pad if not side else x + self.wide - w.wide - pad
            write(out, st, w, left, mid_text + 0.5 * w.high, role, d["own"], min(1.0, 2.0 * u), "fade" if side else "", part="bar")


class IconPart(Part):
    def __init__(self, st: Style, d: dict, wide: float):
        self.st, self.d, self.wide = st, d, wide
        self.size = min(d["size"] * st.size, wide)
        self.high = self.size + 0.2 * st.size
        self.weight = 4

    def draw(self, out, x, y, u):
        st, d, s = self.st, self.d, self.size
        u = float(np.clip(u * d["shown"], 0.0, 1.0))
        if u <= 0.0:
            return
        left = x + {"left": 0.0, "middle": 0.5, "right": 1.0}[d["across"]] * (self.wide - s)
        a = W.area(d["icon"])
        c = st.colour(d["colour"], d["own"])
        mid = np.array([left + 0.5 * s, y - 0.5 * self.high])
        grow = 1.0 - 0.3 * (1.0 - u) ** 3
        b = a.translate((-0.5 * K, -0.5 * K)).scale((s * grow, s * grow))
        if d["ring"]:
            t = 0.06 * s
            disc = outline(s, s, "round", 0.5 * s - 1e-6)
            out.area("frame", disc - disc.offset(-t * K, _M().JoinType.Round, quality=64), c, 0.8 * u, mid, part="icon")
            b = b.scale((0.62, 0.62))
        out.area("text", b, c, u, mid, part="icon")
        if st.halo > 0:
            out.glow("halo", b, 0.1 * s + 0.1 * st.size, c, 0.6 * u, mid, part="icon")


class LinePart(Part):
    def __init__(self, st: Style, d: dict, wide: float):
        self.st, self.d, self.wide = st, d, wide
        self.high = d["room"] * st.size
        self.weight = 3

    def draw(self, out, x, y, u):
        st, d = self.st, self.d
        u = float(np.clip(u, 0.0, 1.0))
        if u <= 0.0:
            return
        rule(out, st, x + 0.5 * self.wide, y - 0.5 * self.high, self.wide * u, d["kind"], st.colour(d["colour"], d["own"]))


RULES = ("plain", "fading", "diamond", "dots", "none")


def rule(out: Sheets, st: Style, x: float, y: float, wide: float, kind: str, colour, level: float = 0.8, part: str = "line") -> None:
    """A line across, its middle at (x, y)."""
    t, a = 0.025 * st.size, 0.5 * wide
    if kind == "none" or wide <= 0:
        return
    if kind == "dots":
        n = max(2, int(wide / (0.35 * st.size)))
        for k in range(n):
            out.area("frame", outline(3 * t, 3 * t, "round", 1.5 * t - 1e-7), colour, level, (x - a + (k + 0.5) * wide / n, y), part=part)
        return
    s = 0.0
    if kind == "diamond":
        s = min(0.16 * st.size, 0.25 * wide)
        out.area("frame", _M().CrossSection([np.array([[0, -s], [s, 0], [0, s], [-s, 0]]) * K]), colour, level, (x, y), part=part)
        s *= 1.8
    ends = level if kind == "plain" else 0.0
    for side in (-1.0, 1.0):
        P = np.array([[s, -t], [a, -t], [a, t], [s, t]]) * (side, 1.0)
        out.add("frame", P + (x, y), [[0, 1, 2], [0, 2, 3]] if side > 0 else [[0, 2, 1], [0, 3, 2]], colour, [level, ends, ends, level], 0.0, part)


class ButtonsPart(Part):
    def __init__(self, st: Style, d: dict, wide: float):
        self.st, self.d = st, d
        names = [t.strip() for t in d["labels"].split("|")]
        self.names = [n for n in names if n][:20]
        n = max(1, len(self.names))
        self.gap = min(0.6 * st.size, 0.25 * wide / n)
        self.each = (wide - self.gap * (n - 1)) / n if d["share"] else min((wide - self.gap * (n - 1)) / n, d["wide"] * st.size)
        self.left = 0.0 if d["share"] else 0.5 * (wide - n * self.each - (n - 1) * self.gap)
        self.box = 1.9 * st.size * d["size"]
        self.high = self.box + 0.3 * st.size
        self.weight = 4 * n

    def draw(self, out, x, y, u):
        st, d, look = self.st, self.d, self.st.look
        c = np.asarray(st.colour(d["colour"], d["own"]), float)
        for i, name in enumerate(self.names):
            v = float(np.clip(u * len(self.names) - i, 0.0, 1.0))
            if v <= 0.0:
                continue
            mid = (x + self.left + i * (self.each + self.gap) + 0.5 * self.each, y - 0.5 * self.high)
            a = outline(self.each, self.box, look.corner, 0.28 * self.box)
            t = 0.045 * st.size
            on = i + 1 == int(d["picked"])
            room = max(self.each - 0.8 * st.size, 0.6 * self.each)
            w = words(st, name, 0.0, d["size"], look.title_font)
            if w.wide > room:
                w = words(st, name, 0.0, d["size"] * room / w.wide, look.title_font)
            if on:
                out.area("bars", a, c, 0.9 * v, mid, part="button")
                if st.halo > 0:
                    out.glow("halo", a, 0.5 * st.size, c, 0.7 * v, mid, part="button")
            else:
                out.area("frame", a - a.offset(-t * K, _M().JoinType.Miter), c, 0.8 * v, mid, part="button")
                out.area("bars", a.offset(-t * K, _M().JoinType.Miter), c, 0.06 * v, mid, part="button")
            write(out, st, w, mid[0] - 0.5 * w.wide, mid[1] + 0.5 * w.high, "own" if on else "text", look.panel if on else None, v, "fade", part="button", halo=0.0 if on else None)


class SidePart(Part):
    """Parts beside one another."""

    def __init__(self, st: Style, d: dict, wide: float):
        items = d["items"]
        share = [float(t) for t in re.findall(r"\d*\.?\d+", d["widths"])][: len(items)]
        share += [1.0] * (len(items) - len(share))
        total = sum(share) or 1.0
        gap = d["gap"] * st.size
        room = max(wide - gap * (len(items) - 1), 0.05 * wide)
        self.parts, self.xs, x = [], [], 0.0
        for it, s in zip(items, share, strict=True):
            w = max(room * s / total, 1e-4)
            self.parts.append(make(st, it, w))
            self.xs.append(x)
            x += w + gap
        self.high = max((p.high for p in self.parts), default=0.0)
        self.weight = sum(p.weight for p in self.parts) or 1
        self.up = d["up"]

    def draw(self, out, x, y, u):
        for p, dx, v in zip(self.parts, self.xs, spread([p.weight for p in self.parts], u), strict=True):
            p.place(out, x + dx, y - {"top": 0.0, "middle": 0.5, "bottom": 1.0}[self.up] * (self.high - p.high), v)


class ShapePart(Part):
    """Any geometry, as large as it is unless the window is narrower."""

    def __init__(self, st: Style, d: dict, wide: float):
        g = d["geometry"]
        lo, hi = np.asarray(g.P).min(0), np.asarray(g.P).max(0)
        self.g, self.mid = g, 0.5 * (lo + hi)
        self.scale = min(1.0, wide / max(hi[0] - lo[0], 1e-9))
        self.high, self.wide = (hi[1] - lo[1]) * self.scale + 0.2 * st.size, wide
        self.weight = 6
        self.put: list = []

    def place(self, out, x, y, u):
        if u > 0.0:
            out.others.append((self.g, self.mid, self.scale * (1.0 - (1.0 - min(u, 1.0)) ** 3), np.array([x + 0.5 * self.wide, y - 0.5 * self.high])))


PARTS = {"text": TextPart, "list": ListPart, "bar": BarPart, "icon": IconPart, "line": LinePart, "buttons": ButtonsPart, "side": SidePart, "shape": ShapePart}
SCREENS = ("graph", "log", "drawing", "lamps", "group")  # (window_screens.py)


def _part(kind: str):
    if kind in SCREENS:
        from .window_screens import PARTS as more

        return more[kind]
    return PARTS[kind]


def make(st: Style, d: dict, wide: float) -> Part:
    if d["kind"] == "shape":
        return ShapePart(st, d["d"], wide)
    text = json.dumps(d)
    if '"time": ' in text:  # (it runs: this frame's is no use to the next. In a text the quotes would have a backslash)
        return _part(d["kind"])(Style(st.look, st.size, st.halo, tuple(st.own), st.writing), d["d"], wide)
    return _made(text, st.look, st.size, st.halo, tuple(st.own), st.writing, wide)


@lru_cache(maxsize=256)
def _made(d: str, look: Look, size: float, halo: float, own: tuple, writing: str, wide: float) -> Part:
    """A part, laid out. Parts that stay the same while another one moves are kept from frame to frame."""
    got = json.loads(d)
    return _part(got["kind"])(Style(look, size, halo, own, writing), got["d"], wide)


def spread(weights: list, u: float, together: bool = False) -> list[float]:
    """How far each of several things is written when ``u`` of them all is."""
    if together or u >= 1.0 or u <= 0.0:
        return [float(np.clip(u, 0.0, 1.0))] * len(weights)
    at = np.cumsum([0.0, *weights])
    return [float(np.clip((u * at[-1] - a) / w, 0.0, 1.0)) for a, w in zip(at[:-1], weights, strict=True)]


# -- items on wires ------------------------------------------------------------------------------------------------------------------------
def _sum(g: Geometry) -> int:
    return zlib.crc32(np.ascontiguousarray(np.round(np.asarray(g.P), 9)).tobytes())


def alone(kind: str, d: dict) -> Geometry:
    """An item by itself, half a metre wide, with the note that lets a window lay it out again."""
    st = Style(LOOKS["modern"])
    part = make(st, {"kind": kind, "d": d}, 0.5)
    out = Sheets()
    part.draw(out, -0.25, 0.5 * part.high, 1.0)
    layers = settle(out.joined(), 0.003)
    g = Geometry.merge([as_geometry(m, out.parts) for m in layers.values()]) if layers else Geometry()
    if g.count("point"):
        g.set_attrib("detail", NOTE, [json.dumps({"kind": kind, "d": d, "sum": _sum(g)})], type="string")
    else:  # (nothing to see, such as an empty text: it still takes its place)
        g.set_attrib("detail", NOTE, [json.dumps({"kind": kind, "d": d, "sum": 0})], type="string")
    return g


def item(g: Geometry | None) -> dict | None:
    """What a wired geometry is to a window: a part, or a shape."""
    if g is None:
        return None
    if g.has_attrib("detail", NOTE):
        try:
            d = json.loads(str(g.read("detail", NOTE)[0]))
            if d["kind"] in (*PARTS, *SCREENS) and d["sum"] == (_sum(g) if g.count("point") else 0):
                return {"kind": d["kind"], "d": d["d"]}
        except (ValueError, KeyError, TypeError, IndexError):
            pass
    if not g.count("point"):
        return None
    return {"kind": "shape", "d": {"geometry": g}}


def as_geometry(m: Mesh, names: list) -> Geometry:
    g = Geometry.from_polys(m.P, m.tri)
    g.set_attrib("point", "Cd", np.array(m.colour))
    g.set_attrib("point", "energy", np.array(m.level))
    kinds = np.empty(len(names), object)
    kinds[:] = [n or "window" for n in names]
    g.set_attrib("prim", "part", "window", type="string")
    g.attribs["prim"]["part"] = kinds[m.part]  # (set_attrib would turn each into a text again)
    return g


# -- the window ------------------------------------------------------------------------------------------------------------------------------
@dataclass
class Frame:
    """A window's own settings; lengths in m."""

    width: float = 0.9
    least: float = 0.0
    padding: float = 0.05
    gap: float = 0.02
    corner: str = "round"
    corner_size: float = 0.03
    border: str = "line"
    line: float = 0.003
    heading: str = "line under"
    title: str = ""
    title_size: float = 1.4
    lines: float = 0.0  # scan lines
    depth: float = 0.008
    glow: float = 0.05
    together: bool = False


OPENINGS = ("unfold", "roll down", "grow", "fade", "scan", "tiles", "glitch")


def build(st: Style, fr: Frame, items: list, written: float, opened: float, opening: str = "unfold", seed: int = 0) -> tuple[dict[str, Mesh], list, list, float]:
    """The window's layers in its own space, the names of their parts, the shapes in it, and its height."""
    look = st.look
    out = Sheets()
    inner = fr.width - 2.0 * fr.padding
    if inner < 0.1 * fr.width:
        raise GeometryError("the padding leaves no room in the window; make it wider or the padding smaller")
    title, head = None, 0.0
    if fr.title:
        text = capitals(fr.title) if look.capitals else fr.title
        if fr.heading == "brackets":
            text = f"[ {text} ]"
        room = inner * (0.94 if fr.heading in ("line under", "bar") else 0.86)
        title = words(st, text, 0.0, fr.title_size, look.title_font, spacing=1.0 + (look.wide - 1.0) * 0.5)
        if title.wide > room:
            title = words(st, text, 0.0, fr.title_size * room / title.wide, look.title_font, spacing=1.0 + (look.wide - 1.0) * 0.5)
        head = title.high + (0.35 if fr.heading != "brackets" else 0.15) * st.size
    parts = [make(st, d, inner) for d in items]
    stripe = 0.55 * st.size if fr.border == "stripes" else 0.0
    body = sum(p.high for p in parts) + fr.gap * max(len(parts) - 1, 0)
    high = max(2.0 * (fr.padding + stripe) + head + (fr.gap if head and parts else 0.0) + body, fr.least, 0.02 * fr.width)
    a, b = 0.5 * fr.width, 0.5 * high
    if opened <= 0.0:
        return {}, [], [], high
    shape = outline(fr.width, high, fr.corner, fr.corner_size)
    _panel(out, st, fr, shape, b)
    _border(out, st, fr, shape, a, b, stripe)
    y = b - fr.padding - stripe
    todo = ([max(4, title.count)] if title else []) + [p.weight for p in parts]
    shares = spread(todo, written, fr.together)
    if title is not None:
        u = shares.pop(0)
        _title(out, st, fr, title, y, head, inner, u)
        y -= head + fr.gap
    for p, u in zip(parts, shares, strict=True):
        if u > 0.0:
            p.place(out, -0.5 * inner, y, u)
        y -= p.high + fr.gap
    layers = settle(out.joined(), fr.depth)
    others = [(g, mid, s, np.r_[at, 3.0 * _apart(fr.depth)]) for g, mid, s, at in out.others]
    if opened < 1.0:
        layers = open_up(layers, out, st, fr, a, b, opened, opening, seed)
        others = [(g, m, s * opened, at) for g, m, s, at in others]
    return layers, out.parts, others, high


def _apart(depth: float) -> float:
    return max(depth, 0.0) / 3.0 + 4e-4


def settle(layers: dict[str, Mesh], depth: float) -> dict[str, Mesh]:
    """Each layer a little in front of the one before: ``depth`` from the panel to the text."""
    d = _apart(depth)
    at = {"panel": 0.0, "halo": 0.5, "frame": 1.0, "bars": 2.0, "text": 3.0}
    for k, m in layers.items():
        m.P = np.array(m.P)
        m.P[:, 2] = at[k] * d + m.P[:, 2] * (0.4 * d if k == "halo" else 1.0)
    return layers


def _panel(out: Sheets, st: Style, fr: Frame, shape, b: float) -> None:
    look = st.look
    P, t = faces(shape)
    g = np.clip(0.5 + 0.5 * P[:, 1:] / max(b, 1e-9), 0.0, 1.0)
    out.add("panel", P, t, np.asarray(look.panel, float) * (1 - g) + np.asarray(look.panel_top, float) * g, 1.0, 0.0, "panel")
    if fr.lines > 0.0:
        step = max(0.16 * st.size, 2.0 * b / 400)
        move = (0.02 * st.time) % step
        n = int(2.0 * b / step) + 2
        x = 0.5 * fr.width
        ys = -b - step + move + step * np.arange(n)
        ys = ys[(ys + 0.4 * step > -b) & (ys < b)]
        rows = [np.array([[-x, max(v, -b)], [x, max(v, -b)], [x, min(v + 0.4 * step, b)], [-x, min(v + 0.4 * step, b)]]) * K for v in ys]
        if rows:
            out.area("bars", _M().CrossSection(rows) ^ shape, look.main, 0.09 * fr.lines, part="scan lines")
    if fr.glow > 0.0:
        out.glow("halo", shape, 0.9 * fr.glow, look.main, 0.35, part="glow", inwards=True, soft=True)
        out.glow("halo", shape, fr.glow, look.main, 0.6, part="glow", soft=True)


def _border(out: Sheets, st: Style, fr: Frame, shape, a: float, b: float, stripe: float) -> None:
    look, t, kind = st.look, fr.line, fr.border
    J = _M().JoinType.Miter
    ring = lambda s, w: s - s.offset(-w * K, J)  # noqa: E731
    if kind == "none" or t <= 0.0:
        return
    if kind in ("line", "stripes"):
        out.area("frame", ring(shape, t), look.main, part="border")
    if kind == "stripes":  # a hazard band inside the top and the bottom
        inner = shape.offset(-2.2 * t * K, J)
        n = int(2 * a / stripe) + 3
        lean = [np.array([[x, -b], [x + 0.5 * stripe, -b], [x + 0.5 * stripe + 2 * b, b], [x + 2 * b, b]]) * K for x in -a - 2 * b - stripe + stripe * np.arange(n + int(2 * b / stripe) + 2)]
        band = inner ^ (rect(-a, b - 0.8 * stripe, a, b) + rect(-a, -b, a, -b + 0.8 * stripe))
        out.area("bars", band ^ _M().CrossSection(lean), look.main, 0.75, part="stripes")
    elif kind == "double":
        out.area("frame", ring(shape, t), look.main, part="border")
        inner = shape.offset(-3.0 * t * K, J)
        if not inner.is_empty():
            out.area("frame", ring(inner, 0.45 * t), look.main, 0.6, part="border")
        s = min(0.22 * min(a, b) * 2, 3.0 * st.size)
        ends = rect(-a, b - 2.4 * t, -a + s, b) + rect(a - s, -b, a, -b + 2.4 * t)
        out.area("bars", ends ^ shape, look.text, 0.9, part="border")
    elif kind == "corners":
        out.area("frame", ring(shape, 0.4 * t), look.main, 0.4, part="border")
        s = min(0.3 * min(a, b) * 2, 2.2 * st.size)
        at = sum((rect(x0, y0, x0 + s, y0 + s) for x0 in (-a, a - s) for y0 in (-b, b - s)), rect(0, 0, 0, 0)) if s > 0 else shape
        out.area("bars", ring(shape, 1.8 * t) ^ at, look.main, part="border")
        n = 9  # small ticks along the foot
        for k in range(n):
            x = (k - 0.5 * (n - 1)) * 0.35 * st.size
            out.area("frame", rect(x - 0.5 * t, -b + 2.2 * t, x + 0.5 * t, -b + (6.0 if k % 4 == 0 else 4.0) * t), look.main, 0.6, part="ticks")
    elif kind == "ornate":
        out.area("frame", ring(shape, t), look.main, part="border")
        inner = shape.offset(-3.2 * t * K, J)
        if not inner.is_empty():
            out.area("frame", ring(inner, 0.4 * t), look.main, 0.7, part="border")
        c = fr.corner_size if fr.corner in ("scooped", "cut") else 0.0
        r = 0.2 * st.size
        dia = lambda s: _M().CrossSection([np.array([[0, -s], [s, 0], [0, s], [-s, 0]]) * K])  # noqa: E731
        for sx in (-1, 1):
            for sy in (-1, 1):
                p = np.array([sx * (a - 0.3 * c), sy * (b - 0.3 * c)])
                out.area("bars", dia(r) - dia(0.55 * r), look.main, at=p, part="ornament")
                out.area("bars", dia(0.32 * r), look.text, at=p, part="ornament")
        for sy in (-1, 1):  # a jewel with two leaves in the middle of the top and the foot
            p = np.array([0.0, sy * (b - 0.5 * t)])
            out.area("bars", dia(1.3 * r), look.main, at=p, part="ornament")
            for sx in (-1, 1):
                leaf = np.array([[1.7, 0.0], [2.6, 0.55], [5.2, 0.0], [2.6, -0.55]]) * r * (sx, 1.0)
                out.area("bars", _M().CrossSection([(leaf if sx > 0 else leaf[::-1])[::-1] * K]), look.main, 0.85, p, part="ornament")


def _title(out: Sheets, st: Style, fr: Frame, w: Words, y: float, head: float, inner: float, u: float) -> None:
    if u <= 0.0:
        return
    look, kind = st.look, fr.heading
    middle = kind in ("middle", "brackets")
    x = -0.5 * w.wide if middle else -0.5 * inner
    foot = y - w.high - 0.12 * st.size
    if kind == "bar":
        h = w.high * 0.98
        pad = 0.35 * st.size
        lean = 0.5 * h
        q = np.array([[-0.5 * inner - pad, y - h], [-0.5 * inner + w.wide + pad, y - h], [-0.5 * inner + w.wide + pad + lean, y], [-0.5 * inner - pad, y]])
        q[:, 0] = np.minimum(q[:, 0], 0.5 * inner + pad)
        out.area("bars", _M().CrossSection([q * K]), look.main, 0.95 * min(1.0, 3 * u), part="title")
        write(out, st, w, x, y - 0.5 * h + 0.5 * w.high, "own", look.panel, u, part="title", halo=0.0)
        rule(out, st, 0.0, y - h - 0.012 * st.size, (inner + 2 * pad) * min(1.0, 2 * u), "plain", look.main, 0.8, "title")
        return
    write(out, st, w, x, y, "title", None, u, part="title")
    if kind == "line under":
        rule(out, st, 0.0, foot, inner * min(1.0, 2 * u), "plain", look.main, 0.8, "title")
    elif kind == "middle":
        rule(out, st, 0.0, foot, 0.8 * inner * min(1.0, 2 * u), "diamond", look.main, 0.9, "title")


# -- opening -------------------------------------------------------------------------------------------------------------------------------
def split(m: Mesh, axis: int, at: float) -> Mesh:
    """The same faces, with none reaching across the line where ``axis`` is ``at``."""
    d = m.P[:, axis] - at
    side = np.where(np.abs(d) < 1e-9, 0, np.sign(d)).astype(int)
    s = side[m.tri]
    hit = (s.min(1) < 0) & (s.max(1) > 0)
    if not hit.any():
        return m
    T, S = m.tri[hit], s[hit]
    # turn each so that its first corner is alone on its side, or on the line with the others apart
    lone = np.where((S == 0).any(1), np.argmax(S == 0, 1), np.argmax(S == -np.sign(S.sum(1))[:, None], 1))
    k = (lone[:, None] + np.arange(3)) % 3
    T = np.take_along_axis(T, k, 1)
    S = np.take_along_axis(S, k, 1)
    on = S[:, 0] == 0
    part = m.part[hit]
    n = len(m.P)
    pairs = np.concatenate([T[on][:, [1, 2]], T[~on][:, [0, 1]], T[~on][:, [0, 2]]])
    lo, hi = np.sort(pairs, 1).T
    f = (d[lo] / (d[lo] - d[hi]))[:, None]
    mix = lambda a: a[lo] * (1.0 - (f if a.ndim > 1 else f[:, 0])) + a[hi] * (f if a.ndim > 1 else f[:, 0])  # noqa: E731
    new = n + np.arange(len(pairs))
    i, j = int(on.sum()), int((~on).sum())
    p, q, r = new[:i], new[i : i + j], new[i + j :]
    A, B = T[on], T[~on]
    tris = [m.tri[~hit], np.c_[A[:, 0], A[:, 1], p], np.c_[A[:, 0], p, A[:, 2]], np.c_[B[:, 0], q, r], np.c_[q, B[:, 1], B[:, 2]], np.c_[q, B[:, 2], r]]
    parts = [m.part[~hit], part[on], part[on], part[~on], part[~on], part[~on]]
    P = np.concatenate([m.P, mix(m.P)])
    P[n:, axis] = at
    return Mesh(P, np.concatenate(tris), np.concatenate([m.colour, mix(m.colour)]), np.concatenate([m.level, mix(m.level)]), np.concatenate(parts))


def kept(m: Mesh, mask: np.ndarray) -> Mesh:
    """Only the triangles in ``mask``, and their points."""
    t = m.tri[mask]
    used, inv = np.unique(t, return_inverse=True)
    return Mesh(m.P[used], inv.reshape(-1, 3), m.colour[used], m.level[used], m.part[mask])


def clip(m: Mesh, axis: int, lo: float, hi: float) -> Mesh:
    m = split(split(m, axis, lo), axis, hi)
    c = m.P[m.tri, axis].mean(1)
    return kept(m, (c > lo) & (c < hi))


def _ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def open_up(layers: dict[str, Mesh], out: Sheets, st: Style, fr: Frame, a: float, b: float, o: float, how: str, seed: int) -> dict[str, Mesh]:
    """The window part way open: ``o`` between 0 and 1."""
    edge = Sheets(parts=out.parts)
    t = max(fr.line, 0.002 * fr.width)
    reach = fr.glow + 1e-6
    main, bright = st.look.main, st.look.text
    new: dict[str, Mesh] = {}
    if how == "unfold":  # a line runs out from the middle, then opens into the box
        w, h = float(_ease(o / 0.4)) * a, float(_ease((o - 0.3) / 0.7)) * b
        w, h = max(w, 1e-4), max(h, t)
        for k, m in layers.items():  # the glow round it comes in at the end
            more = reach * float(_ease((o - 0.75) / 0.25)) if k == "halo" else 0.0
            new[k] = clip(clip(m, 0, -w - more, w + more), 1, -h - more, h + more)
        dim = min(1.0, 3.0 * (1.0 - o))
        for y in (-h, h):
            edge.area("bars", rect(-w, -t, w, t), bright, dim, (0.0, y), part="opening")
            edge.glow("halo", rect(-w, -t, w, t), 6 * t, main, dim, (0.0, y), part="opening")
    elif how in ("roll down", "scan"):
        y = b + reach - (2.0 * b + 2.0 * reach) * float(_ease(o) if how == "roll down" else o)
        for k, m in layers.items():
            low = clip(m, 1, y, b + 2.0 * reach)
            if how == "scan" and k == "panel":  # the whole panel is there first, faint
                rest = clip(m, 1, -b - 2.0 * reach, y)
                rest.level = rest.level * float(_ease(5.0 * o)) * 0.4
                low = _joined(low, rest)
            new[k] = low
        if -b < y < b:
            dim = min(1.0, 8.0 * (1.0 - o))
            edge.area("bars", rect(-a, -t, a, t), bright, dim, (0.0, y), part="opening")
            if how == "scan":  # light trails above the line
                tail = min(0.25 * b, b - y)
                edge.add("halo", np.array([[-a, y], [a, y], [a, y + tail], [-a, y + tail]]), [[0, 1, 2], [0, 2, 3]], main, np.array([1.0, 1.0, 0.0, 0.0]) * dim, 0.0, "opening")
            edge.glow("halo", rect(-a, -t, a, t), 6 * t, main, dim, (0.0, y), part="opening")
    elif how == "grow":
        s = float(1.0 - (1.0 - o) ** 3)
        for k, m in layers.items():
            new[k] = replace(m, P=m.P * (s, s, 1.0), level=m.level * min(1.0, 2.0 * o))
    elif how == "fade":
        for k, m in layers.items():
            new[k] = replace(m, level=m.level * o)
    elif how == "tiles":  # squares pop in, no two at once
        step = 2.0 * b / max(3, round(2.0 * b / (2.2 * st.size)))
        step = max(step, 2.0 * a / 40)
        nx, ny = int(np.ceil((a + reach) / step)), int(np.ceil((b + reach) / step))
        for k, m in layers.items():
            for i in range(-nx, nx + 1):
                m = split(m, 0, i * step)
            for i in range(-ny, ny + 1):
                m = split(m, 1, i * step)
            c = m.P[m.tri].mean(1)
            cell = np.floor(c[:, :2] / step).astype(np.int64)
            ids, inv = np.unique(cell, axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            start = np.array([0.7 * _rand(seed, int(i), int(j)) for i, j in ids])
            now = _ease((o - start) / 0.3)[inv]
            mid = np.clip((ids[inv] + 0.5) * step, (-a, -b), (a, b))
            on = now > 0.0
            tri = m.tri[on]
            s = (0.5 + 0.5 * now[on])[:, None, None]
            P = m.P[tri]
            P = np.concatenate([mid[on][:, None] + (P[..., :2] - mid[on][:, None]) * s, P[..., 2:]], 2).reshape(-1, 3)
            new[k] = Mesh(P, np.arange(len(P)).reshape(-1, 3), m.colour[tri].reshape(-1, 3), (m.level[tri] * now[on][:, None]).reshape(-1), m.part[on])
    else:  # glitch: strips that jump aside and blink
        n = 14
        tick = int(o * 24.0)
        ys = -b - reach + (2.0 * (b + reach)) * np.sort(np.r_[0.0, [_rand(seed, tick // 3, i) for i in range(n - 1)], 1.0])
        jump = np.array([(_rand(seed, tick, i, "x") - 0.5) * (_rand(seed, tick, i, "on") < 0.75 * (1.0 - o) + 0.1) for i in range(n)]) * 0.8 * a * (1.0 - o)
        show = np.array([1.0 if _rand(seed, tick, i, "seen") < 0.25 + 1.1 * o else 0.0 for i in range(n)]) * float(np.clip(0.35 + o, 0.0, 1.0))
        for k, m in layers.items():
            for y in ys[1:-1]:
                m = split(m, 1, float(y))
            i = np.clip(np.searchsorted(ys, m.P[m.tri, 1].mean(1)) - 1, 0, n - 1)
            on = show[i] > 0.0
            tri = m.tri[on]
            P = m.P[tri] + np.c_[jump[i[on]], np.zeros((int(on.sum()), 2))][:, None]
            new[k] = Mesh(P.reshape(-1, 3), np.arange(3 * len(tri)).reshape(-1, 3), m.colour[tri].reshape(-1, 3), (m.level[tri] * show[i[on]][:, None]).reshape(-1), m.part[on])
    extra = settle(edge.joined(), fr.depth)
    for k, m in extra.items():
        m.P[:, 2] += 0.3 * _apart(fr.depth)
        new[k] = _joined(new[k], m) if k in new else m
    return {k: m for k, m in new.items() if len(m.tri)}


def _joined(a: Mesh, b: Mesh) -> Mesh:
    return Mesh(np.concatenate([a.P, b.P]), np.concatenate([a.tri, b.tri + len(a.P)]), np.concatenate([a.colour, b.colour]), np.concatenate([a.level, b.level]),
                np.concatenate([a.part, b.part]))


# -- into the world --------------------------------------------------------------------------------------------------------------------------
def bend(m: Mesh, angle: float, wide: float) -> Mesh:
    """Curved round an upright axis in front of it, so that both ends come forward (below 0: go back)."""
    if abs(angle) < 1e-6:
        return m
    n = max(2, int(np.ceil(abs(np.rad2deg(angle)) / 4.0)))
    lo, hi = float(m.P[:, 0].min()), float(m.P[:, 0].max())
    for x in np.arange(np.ceil(lo / wide * n), np.floor(hi / wide * n) + 1) * wide / n:
        m = split(m, 0, float(x))
    return replace(m, P=bent(m.P, angle, wide))


def bent(P: np.ndarray, angle: float, wide: float) -> np.ndarray:
    if abs(angle) < 1e-6:
        return P
    R = wide / angle
    q = P[:, 0] / R
    r = R - P[:, 2]
    return np.c_[r * np.sin(q), P[:, 1], R - r * np.cos(q)]


def bent_way(N: np.ndarray, x: np.ndarray, angle: float, wide: float) -> np.ndarray:
    """Directions at ``x`` across the window, turned as :func:`bent` turns what is there."""
    if abs(angle) < 1e-6:
        return N
    s, c = np.sin(x * angle / wide), np.cos(x * angle / wide)
    return np.c_[c * N[:, 0] - s * N[:, 2], N[:, 1], s * N[:, 0] + c * N[:, 2]]


def frame_of(faces_: np.ndarray, turn: float) -> np.ndarray:
    """Columns: which way the window's x, y and z go when it faces ``faces_`` and is turned ``turn`` degrees."""
    n = np.asarray(faces_, float)
    if not np.linalg.norm(n) > 1e-9:
        raise GeometryError("the direction a window faces can't be zero")
    n = n / np.linalg.norm(n)
    x = np.cross((0.0, 0.0, 1.0), n)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    a = np.deg2rad(turn)
    return np.stack([np.cos(a) * x + np.sin(a) * y, np.cos(a) * y - np.sin(a) * x, n], 1)
