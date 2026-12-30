# SPDX-License-Identifier: GPL-3.0-or-later
"""Text as shapes (docs/VALUES.md "Text"): a font's outlines and the places of its letters, laid out as Blender does it.

Sizes are in lines: at size 1 a line is 1 m high, and a font's tallest box fills it."""

from __future__ import annotations

import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .geometry import Geometry, GeometryError

FONTS = Path(__file__).parent / "data" / "fonts"
OWN = tuple(f"inter-{s}-400-normal.woff" for s in ("latin", "latin-ext", "greek", "cyrillic"))  # Inter (OFL.txt beside it)
FAMILIES = {  # the app's own fonts by name (each with its licence beside it): regular files, bold files
    "Inter": (OWN, ("inter-latin-600-normal.woff", "inter-latin-ext-600-normal.woff")),
    "Rajdhani": (("rajdhani-latin-500-normal.woff", "rajdhani-latin-ext-500-normal.woff"), ("rajdhani-latin-700-normal.woff", "rajdhani-latin-ext-700-normal.woff")),
    "Cinzel": (("cinzel-latin-600-normal.woff", "cinzel-latin-ext-600-normal.woff"), ()),
    "EB Garamond": (("eb-garamond-latin-500-normal.woff", "eb-garamond-latin-ext-500-normal.woff"), ()),
}
SLOPE, FAT = 0.2, 0.012  # what makes an italic and a bold where there is no font file for it: slant, and lines this much wider on each side
MOST = 100_000  # letters in one text
_faces: OrderedDict = OrderedDict()
_reading = threading.RLock()  # fontTools reads a font's tables when they are first asked for, and only one thread may be at it


class Face:
    """A font: outlines, widths and kerning in units of its tallest box. Several files stand in for one another's missing letters."""

    def __init__(self, paths):
        from fontTools.ttLib import TTFont

        self.fonts = [TTFont(str(p), fontNumber=0, lazy=True) for p in paths]
        self.cmaps = [f.getBestCmap() or {} for f in self.fonts]
        self.sets = [f.getGlyphSet() for f in self.fonts]
        f = self.fonts[0]
        head, hhea = f["head"], f["hhea"]
        self.unit = 1.0 / max(1, head.yMax - head.yMin)
        self.em = 1.0 / getattr(head, "unitsPerEm")  # noqa: B009
        self.up, self.down = hhea.ascent * self.unit, -hhea.descent * self.unit
        self._outlines: dict = {}
        self._pairs: list = [None] * len(self.fonts)

    def unit_ratio(self, other: Face) -> float:
        """What another font's letters are scaled by to stand beside this one's: nothing, as in Blender, which sizes every font by its own box."""
        return 1.0

    def find(self, ch: str) -> tuple[int, str]:
        for i, c in enumerate(self.cmaps):
            if ord(ch) in c:
                return i, c[ord(ch)]
        return 0, ".notdef"

    def ratio(self, i: int) -> float:
        """The first file's units to a line over file ``i``'s."""
        with _reading:
            first, own = (getattr(self.fonts[k]["head"], "unitsPerEm") for k in (0, i))  # noqa: B009  (fontTools makes it as it reads)
        return first / own

    def width(self, ch: str) -> float:
        if ch in "\n\r":
            return 0.0
        i, g = self.find(" " if ch == "\t" else ch)
        with _reading:
            wide = float(self.sets[i][g].width)
        return wide * self.unit * (4 if ch == "\t" else 1) * self.ratio(i)

    def outline(self, ch: str, steps: int) -> list[np.ndarray]:
        """The letter's closed lines, (n, 2) each, with every bend cut into ``steps``."""
        if ch.isspace():
            return []
        key = (ch, steps)
        with _reading:
            if key not in self._outlines:
                i, g = self.find(ch)
                pen = _Flat(self.sets[i], steps)
                self.sets[i][g].draw(pen)
                s = self.unit * self.ratio(i)
                self._outlines[key] = [np.asarray(c, float) * s for c in pen.done if len(c) > 2]
        return self._outlines[key]

    def kern(self, a: str, b: str) -> float:
        """How much closer or further apart two letters go."""
        if a.isspace() or b.isspace():
            return 0.0
        (i, l), (j, r) = self.find(a), self.find(b)
        if i != j:
            return 0.0
        with _reading:
            if self._pairs[i] is None:
                self._pairs[i] = _pairs(self.fonts[i])
            for look in self._pairs[i]:
                v = look(l, r)
                if v is not None:
                    return v * self.unit * self.ratio(i)
        return 0.0


def _Flat(glyphs, steps: int):
    from fontTools.pens.basePen import BasePen

    class Flat(BasePen):
        def __init__(self):
            super().__init__(glyphs)
            self.done: list = []

        def _moveTo(self, pt):
            self.done.append([pt])

        def _lineTo(self, pt):
            self.done[-1].append(pt)

        def _curveToOne(self, pt1, pt2, pt3):
            p = self.done[-1][-1]
            for k in range(1, steps + 1):
                t = k / steps
                u = 1.0 - t
                w = (u * u * u, 3 * u * u * t, 3 * u * t * t, t * t * t)
                self.done[-1].append(tuple(sum(m * q[i] for m, q in zip(w, (p, pt1, pt2, pt3), strict=True)) for i in (0, 1)))

        def _qCurveToOne(self, pt1, pt2):  # (as it is, not raised to a cubic)
            p = self.done[-1][-1]
            for k in range(1, steps + 1):
                t = k / steps
                u = 1.0 - t
                self.done[-1].append(tuple(u * u * p[i] + 2 * u * t * pt1[i] + t * t * pt2[i] for i in (0, 1)))

        def _closePath(self):
            c = self.done[-1]
            if len(c) > 1 and np.allclose(c[0], c[-1]):
                c.pop()

        _endPath = _closePath

    return Flat()


def _pairs(font) -> list:
    """The font's kerning as functions (left, right) -> units or None, the first that knows a pair wins."""
    out: list = []
    if "GPOS" in font:
        t = font["GPOS"].table
        want = {i for r in (t.FeatureList.FeatureRecord if t.FeatureList else ()) if r.FeatureTag == "kern" for i in r.Feature.LookupListIndex}
        for i in sorted(want):
            for sub in t.LookupList.Lookup[i].SubTable:
                sub = getattr(sub, "ExtSubTable", sub)
                if sub.LookupType == 2:
                    out.append(_pair_table(sub))
    if not out and "kern" in font:
        out += [lambda a, b, k=k.kernTable: k.get((a, b)) for k in font["kern"].kernTables if hasattr(k, "kernTable")]
    return out


def _pair_table(sub):
    has = {g: i for i, g in enumerate(sub.Coverage.glyphs)}
    far = lambda v: float(getattr(v, "XAdvance", 0) or 0) if v is not None else 0.0  # noqa: E731
    if sub.Format == 1:
        rows = [{r.SecondGlyph: far(r.Value1) for r in s.PairValueRecord} for s in sub.PairSet]
        return lambda a, b: rows[has[a]].get(b) if a in has else None
    left, right = sub.ClassDef1.classDefs, sub.ClassDef2.classDefs
    return lambda a, b: far(sub.Class1Record[left.get(a, 0)].Class2Record[right.get(b, 0)].Value1) if a in has else None


def own_files(path: str) -> list[Path] | None:
    """The files of one of the app's fonts, named as "Inter" or "Inter Bold", the others' letters standing in for what it lacks."""
    name, bold = (path[:-5], 1) if path.endswith(" Bold") else (path, 0)
    if path and name not in FAMILIES or (bold and not FAMILIES[name][1]):
        return None
    files = FAMILIES[name or "Inter"][bold]
    return [FONTS / f for f in (*files, *(x for x in OWN if path and x not in files))]


def face(path: str = "") -> Face:
    """The font in a .ttf, .otf, .ttc or .woff file, or one of the app's own by its name (empty: Inter)."""
    path = path.strip().strip('"')
    own = own_files(path)
    if own is not None:
        key: tuple = (path,)
    else:
        try:
            s = os.stat(os.path.expanduser(path))
        except OSError:
            raise GeometryError(f"there is no file {path!r}") from None
        key = (path, s.st_mtime_ns, s.st_size)
    with _reading:
        if key not in _faces:
            try:
                _faces[key] = Face(own if own is not None else [os.path.expanduser(path)])
            except Exception as e:  # noqa: BLE001 - the font reader has many ways to fail on a bad file
                raise GeometryError(f"can't read the font {path!r}: {e or type(e).__name__}") from None
            while len(_faces) > 8:
                _faces.popitem(last=False)
        return _faces[key]


@dataclass(frozen=True)
class Mark:
    """How one letter is written."""

    bold: bool = False
    italic: bool = False
    under: bool = False
    caps: bool = False  # small capitals
    style: int = 0  # a number of its own, for a material or a colour
    kern: float = 0.0  # further from the next letter, in lines


PLAIN = Mark()
_TAG = re.compile(r"\[(/?)([a-z]+[0-9]?|)(?:=(-?[0-9]*\.?[0-9]+))?\]")
_SETS = {"b": "bold", "i": "italic", "u": "under", "sc": "caps"}


def marked(text: str, names: dict[str, int] | None = None) -> tuple[str, list[Mark]]:
    """A text with marks in square brackets taken out, and how each letter is written: [b]bold[/b], [i], [u] underlined, [sc] small
    capitals, [c1] to [c9] a style number (or a name in ``names``), [k=0.1] room after the letter before it, [/] ends the last one.
    Other brackets stay as they are, so [Skill learned] is only text."""
    names = names or {}
    out: list[str] = []
    how: list[Mark] = []
    on: list[tuple[str, dict]] = []
    at = 0
    now = PLAIN
    for m in _TAG.finditer(text):
        ends, tag, number = m[1] == "/", m[2], m[3]
        if number is not None:
            if tag != "k" or ends:
                continue
        elif not ends:
            if tag in _SETS:
                on.append((tag, {_SETS[tag]: True}))
            elif re.fullmatch(r"c[1-9]", tag):
                on.append((tag, {"style": int(tag[1])}))
            elif tag in names:
                on.append((tag, {"style": names[tag]}))
            else:
                continue
        elif not on or (tag and tag not in [t for t, _ in on]):
            continue
        else:
            k = max(i for i, (t, _) in enumerate(on) if t == tag or not tag)
            del on[k]
        part = text[at : m.start()]
        out.append(part)
        how += [now] * len(part)
        at = m.end()
        if number is not None and how:
            how[-1] = replace(how[-1], kern=how[-1].kern + float(number))
        d: dict = {}
        for _t, s in on:
            d.update(s)
        now = Mark(**d)
    out.append(text[at:])
    how += [now] * (len(text) - at)
    return "".join(out), how


def remarked(text: str, how: list[Mark]) -> str:
    """The text with its marks written out again: the other way round from :func:`marked`."""
    out: list[str] = []
    on: list[str] = []
    for c, m in zip(text, how, strict=True):
        want = [t for t, k in _SETS.items() if getattr(m, k)] + ([f"c{m.style}"] if m.style else [])
        out += [f"[/{t}]" for t in on if t not in want] + [f"[{t}]" for t in want if t not in on]
        on = want
        out.append(c)
        if m.kern:
            out.append(f"[k={m.kern:.6f}]")
    return "".join(out + [f"[/{t}]" for t in on])


@dataclass
class Styles:
    """What the marks of a text turn into. ``bold`` and ``italic``: their fonts (None: made from the main one)."""

    marks: list[Mark]
    bold: Face | None = None
    italic: Face | None = None
    both: Face | None = None
    small: float = 0.75  # small capitals beside capitals

    def cut(self, f: Face, i: int, ch: str) -> tuple[Face, str, float, bool, bool]:
        """(font, letter, size, to be slanted, to be made bold) of letter ``i``."""
        m = self.marks[i]
        small = m.caps and ch.upper() != ch and len(ch.upper()) == 1
        ch, size = (ch.upper(), self.small) if small else (ch, 1.0)
        if m.bold and m.italic:
            if self.both is not None:
                return self.both, ch, size, False, False
            if self.italic is not None:
                return self.italic, ch, size, False, True
            return self.bold or f, ch, size, True, self.bold is None
        if m.bold:
            return self.bold or f, ch, size, False, self.bold is None
        if m.italic:
            return self.italic or f, ch, size, self.italic is None, False
        return f, ch, size, False, False


@dataclass
class Page:
    """Where the letters went: one entry for each of ``letters`` (places are of its start on the base line)."""

    letters: list[str] = field(default_factory=list)
    at: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    line: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    word: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    size: float = 1.0
    rest: str = ""  # what didn't fit
    wide: np.ndarray = field(default_factory=lambda: np.zeros(0))  # each letter's room, in m
    styles: Styles | None = None

    def under(self, i: int, marks: list[Mark]) -> float:
        """How long a letter's underline is: up to the next letter's, where that has one and a line was stretched to fit."""
        on = i + 1 < len(self.letters) and self.line[i + 1] == self.line[i] and marks[i + 1].under
        return float(self.at[i + 1, 0] - self.at[i, 0]) if on else float(self.wide[i])


def _break(text: str, w: np.ndarray, room: float) -> list[tuple[int, int, bool]]:
    """Lines as (first, one past the last, whether the text ends the line itself). ``w``: every letter's width."""
    out, start, x, gap = [], 0, 0.0, -1
    i = 0
    while i < len(text):
        c = text[i]
        if c == "\n":
            out.append((start, i + 1, True))
            start, x, gap, i = i + 1, 0.0, -1, i + 1
            continue
        if room > 0 and not c.isspace() and x + w[i] > room + 1e-6 and i > start:
            cut = gap + 1 if gap >= start else i  # after the last space, or in a word that is too long by itself
            out.append((start, cut, False))
            start, gap = cut, -1
            x = float(w[start:i].sum())
            continue
        if c.isspace():
            gap = i
        x += w[i]
        i += 1
    out.append((start, len(text), True))
    return out


def lay_out(f: Face, text: str, size=1.0, spacing=1.0, words=1.0, lines=1.0, across="left", up="first line", room=(0.0, 0.0), over="overflow", kerning=True, styles: Styles | None = None) -> Page:
    """``across``: left, middle, right, justify, spread. ``up``: what is at height 0: first line, top, middle, last line, bottom.
    ``over``: what happens when the box is too low: overflow, shrink or cut."""
    if styles is None:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > MOST:
        raise GeometryError(f"the text has {len(text):,} letters; {MOST:,} is the most")
    if not text:
        return Page(size=size)
    if styles is None:
        one = {c: f.width(c) for c in set(text)}
        each = [one[c] for c in text]
    else:
        cuts = [styles.cut(f, i, c) for i, c in enumerate(text)]
        known: dict = {}
        each = [known[q, c] * s if (q, c) in known else known.setdefault((q, c), q.width(c) * f.unit_ratio(q)) * s for q, c, s, _i, _b in cuts]
        each = [a + m.kern for a, m in zip(each, styles.marks, strict=True)]
    w = np.array([each[i] * (words if c == " " else 1.0) + (0.5 * (spacing - 1.0) if c != "\n" else 0.0) for i, c in enumerate(text)])
    if kerning and styles is not None:
        for i in range(len(text) - 1):
            (q, a, s, *_), (r, b, t, *_) = cuts[i], cuts[i + 1]
            if q is r and s == t:
                w[i] += q.kern(a, b) * s * f.unit_ratio(q)
    elif kerning:
        pairs = {p: f.kern(*p) for p in {text[i : i + 2] for i in range(len(text) - 1)}}
        w[:-1] += [pairs[text[i : i + 2]] for i in range(len(text) - 1)]
    wide, high = room
    fits = lambda s: len(_break(text, w, wide / s)) * s * lines <= high + 1e-6 and (wide <= 0 or _widest(text, w, wide / s) <= wide / s + 1e-6)  # noqa: E731
    if over == "shrink" and high > 0 and not fits(size):
        lo, hi = 0.0, size
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if mid > 0 and fits(mid) else (lo, mid)
        size = max(lo, 1e-9)
    rows = _break(text, w, wide / size)
    rest = ""
    if over == "cut" and high > 0:
        n = int(np.floor(high / (size * lines) + 1e-6)) if lines > 0 else len(rows)
        if n < len(rows):
            rest = text[rows[n][0] :]
            rows = rows[:n]
    n = rows[-1][1] if rows else 0
    at, line = np.zeros((n, 2)), np.zeros(n, np.int64)
    for k, (a, b, ends) in enumerate(rows):
        x = np.concatenate([[0.0], np.cumsum(w[a:b])]) * size
        last = b
        while last > a and text[last - 1].isspace():
            last -= 1
        wide_now = x[last - a]
        x = x[:-1]
        free = wide - wide_now if wide > 0 else -wide_now
        if across == "middle":
            x = x + 0.5 * free
        elif across == "right":
            x = x + free
        elif across == "justify" and wide > 0 and not ends:
            gaps = np.array([i < last and text[i].isspace() for i in range(a, b)], float)
            if gaps.any():
                x = x + np.cumsum(gaps) * free / gaps.sum()
        elif across == "spread" and wide > 0 and last - a > 1:
            x = x + np.arange(b - a) * free / (last - a - 1)
        at[a:b, 0], at[a:b, 1], line[a:b] = x, -k * lines * size, k
    top, low = f.up * size, (len(rows) - 1) * lines * size
    at[:, 1] += {"first line": 0.0, "top": -top, "middle": 0.5 * (low + f.down * size - top), "last line": low, "bottom": low + f.down * size}[up]
    gap = np.array([c.isspace() for c in text[:n]], bool)
    word = np.cumsum(np.concatenate([[False], gap[:-1] & ~gap[1:]])) if n else np.zeros(0, np.int64)
    return Page(list(text[:n]), at, line, word.astype(np.int64), size, rest, w[:n] * size, styles)


def _widest(text: str, w: np.ndarray, room: float) -> float:
    most = 0.0
    for a, b, _ends in _break(text, w, room):
        while b > a and text[b - 1].isspace():
            b -= 1
        most = max(most, float(w[a:b].sum()))
    return most


def outlines(f: Face, ch: str, steps: int, slant: float = 0.0, thicker: float = 0.0):
    """One letter at size 1 as a clean area (a CrossSection in thousandths), or None for one that shows nothing."""
    rings = f.outline(ch, steps)
    if not rings:
        return None
    import manifold3d as M

    k = SCALE  # (cleaned up in numbers about as big as a font's own)
    area = lambda r: float(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - r[:, 1] * np.roll(r[:, 0], -1)))  # noqa: E731
    if area(max(rings, key=lambda r: abs(area(r)))) < 0:  # TrueType goes round the other way from PostScript
        rings = [r[::-1] for r in rings]
    c = M.CrossSection([r * k for r in rings])
    if thicker:
        c = c.offset(thicker * k, M.JoinType.Round, quality=max(8, 4 * steps))
    if slant:
        c = c.transform(np.array([[1.0, slant, 0.0], [0.0, 1.0, 0.0]]))
    return None if c.is_empty() else c


SCALE = 1000.0


def between(outer, inner) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The band from one outline to another inside it, neither changed: points (n, 2), triangles, and which points are the inner's."""
    import manifold3d as M

    a, b = ([np.asarray(r) for r in c.to_polygons()] for c in (outer, inner))
    tri = np.asarray(M.triangulate([*a, *(r[::-1] for r in b)]), np.int64).reshape(-1, 3)
    n = sum(len(r) for r in a)
    P = np.concatenate([*a, *(r[::-1] for r in b)])
    return P / SCALE, tri, np.arange(len(P)) >= n


def shape(f: Face, ch: str, make: str, steps: int, deep: float, slant: float = 0.0, thicker: float = 0.0, edge: float = 0.0, edge_steps: int = 4) -> Geometry:
    """One letter at size 1: its outlines as ``curves``, filled ``faces`` (up is +z), or a ``solid`` as deep as ``deep``, with its
    ``edge`` rounded outwards by that much."""
    if make == "curves" and not thicker:
        rings = f.outline(ch, steps)
        if not rings:
            return Geometry.from_points(np.zeros((0, 3)))
        P = np.concatenate(rings)
        if slant:
            P = P + np.c_[slant * P[:, 1], np.zeros(len(P))]
        ends = np.cumsum([len(r) for r in rings])
        return Geometry.from_polys(np.c_[P, np.zeros(len(P))], [np.arange(e - len(r), e) for r, e in zip(rings, ends, strict=True)])
    c = outlines(f, ch, steps, slant, thicker)
    return Geometry.from_points(np.zeros((0, 3))) if c is None else filled(c, make, deep, edge, edge_steps)


def filled(c, make: str, deep: float, edge: float = 0.0, edge_steps: int = 4) -> Geometry:
    """An area (a CrossSection in thousandths) as curves, faces or a solid."""
    import manifold3d as M

    clean = [np.asarray(r) for r in c.to_polygons()]
    if not clean:
        return Geometry.from_points(np.zeros((0, 3)))
    P = np.concatenate(clean) / SCALE
    n = len(P)
    ends = np.cumsum([len(r) for r in clean])
    if make == "curves":
        return Geometry.from_polys(np.c_[P, np.zeros(n)], [np.arange(e - len(r), e) for r, e in zip(clean, ends, strict=True)])
    tri = np.asarray(M.triangulate(clean), np.int64)
    if make == "faces":
        return Geometry.from_polys(np.c_[P, np.zeros(n)], tri)
    h = 0.5 * deep
    if edge > 0.0:
        return _rounded(c, P, tri, h, edge, edge_steps)
    a, b = _round_trip(clean, ends, n)
    sides = np.stack([a, b, b + n, a + n], 1)
    return Geometry.from_polys(np.concatenate([np.c_[P, np.full(n, -h)], np.c_[P, np.full(n, h)]]), [*tri[:, ::-1], *(tri + n), *sides])


def _round_trip(rings, ends, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Each point and the next one on its ring."""
    a = np.arange(n)
    b = a + 1
    b[ends - 1] = ends - [len(r) for r in rings]
    return a, b


def _rounded(c, P, tri, h: float, edge: float, steps: int) -> Geometry:
    """A solid whose edges swell outwards in a quarter circle: the flat faces keep the letter's own outline, as in Blender."""
    import manifold3d as M

    turn = np.linspace(0.0, 0.5 * np.pi, max(int(steps), 1) + 1)
    rows = [(c.offset(edge * np.cos(t) * SCALE, M.JoinType.Round, quality=32) if np.cos(t) > 1e-6 else c, h + edge * np.sin(t)) for t in turn]
    pts, faces, at = [np.c_[P, np.full(len(P), -h - edge)], np.c_[P, np.full(len(P), h + edge)]], [*tri[:, ::-1], *(tri + len(P))], 2 * len(P)
    for (a, za), (b, zb) in zip(rows[:-1], rows[1:], strict=True):
        Q, t, inner = between(a, b)
        z = np.where(inner, zb, za)
        for side in (1.0, -1.0):
            pts.append(np.c_[Q, side * z])
            faces += [*((t if side > 0 else t[:, ::-1]) + at)]
            at += len(Q)
    out = [np.asarray(r) for r in rows[0][0].to_polygons()]
    if h > 0.0:
        W = np.concatenate(out) / SCALE
        n = len(W)
        a, b = _round_trip(out, np.cumsum([len(r) for r in out]), n)
        pts += [np.c_[W, np.full(n, -h)], np.c_[W, np.full(n, h)]]
        faces += [*(np.stack([a, b, b + n, a + n], 1) + at)]
    Q = np.concatenate(pts)
    _, first, same = np.unique(np.round(Q, 7), axis=0, return_index=True, return_inverse=True)
    same = same.reshape(-1)
    return Geometry.from_polys(Q[first], [same[x] for x in faces])


@dataclass
class Cut:
    """How all letters of a text are cut (lengths in m, but ``thicker``'s and ``edge``'s letters keep their places)."""

    slant: float = 0.0
    thicker: float = 0.0
    edge: float = 0.0
    edge_steps: int = 4
    line_at: float = 0.0  # underline: its height over where Blender puts it, and its thickness, both in lines
    line_thick: float = 0.05


UNDER = -0.05  # an underline's middle lies here with nothing set


def text_geometry(f: Face, page: Page, make: str, steps: int, deep: float, pivot: str = "middle", cut: Cut | None = None) -> Geometry:
    """The page as one light copy for each letter that shows, with its number, line and word and its pivot point."""
    from . import instances as I

    cut, st = cut or Cut(), page.styles
    one = 1.0 / max(page.size, 1e-9)
    kinds: dict = {}
    refs, keep, which, mid, size = [], [], [], [], []
    for i, c in enumerate(page.letters):
        if c.isspace():
            continue
        face_, ch, s, lean, fat = (f, c, 1.0, False, False) if st is None else st.cut(f, i, c)
        key = (face_, ch, s, lean, fat)
        if key not in kinds:
            r = s * f.unit_ratio(face_)
            g = shape(face_, ch, make, steps, deep * one / r, cut.slant + SLOPE * lean, (cut.thicker * one / r) + FAT * fat, cut.edge * one / r, cut.edge_steps)
            kinds[key] = (len(refs) if g.count("point") else -1, r)
            if kinds[key][0] >= 0:
                refs.append(g)
        k, r = kinds[key]
        if k >= 0:
            keep.append(i)
            which.append(k)
            size.append(r)
    box = [(np.asarray(g.P).min(0), np.asarray(g.P).max(0)) for g in refs]
    fx, fy = PIVOTS[pivot]
    for k, r in zip(which, size, strict=True):
        lo, hi = box[k]
        mid.append((r * (lo[0] + fx * (hi[0] - lo[0])), r * (lo[1] + fy * (hi[1] - lo[1])), 0.0))
    P = np.c_[page.at[keep], np.zeros(len(keep))] if keep else np.zeros((0, 3))
    A = np.asarray(size, float).reshape(-1, 1, 1) * (np.eye(3) * page.size) if st is not None else np.eye(3) * page.size
    if st is not None and any(m.under for m in st.marks[: len(page.letters)]):
        import manifold3d as M

        on = [i for i, c in enumerate(page.letters) if st.marks[i].under and c != "\n" and page.wide[i] > 0]
        y = UNDER + cut.line_at
        bar = M.CrossSection([np.array([[0.0, y - cut.line_thick], [1.0, y - cut.line_thick], [1.0, y], [0.0, y]]) * SCALE])
        refs.append(filled(bar, make, deep * one))
        which += [len(refs) - 1] * len(on)
        P = np.concatenate([P, np.c_[page.at[on], np.zeros(len(on))]])
        wide = np.zeros((len(on), 3, 3))
        run = np.array([page.under(i, st.marks) for i in on])
        wide[:, 0, 0], wide[:, 1, 1], wide[:, 2, 2] = run, page.size, page.size
        A = np.concatenate([A, wide])
        mid += [(0.5 * r / page.size, y, 0.0) for r in run]
        keep += on
    g = I.make(Geometry.from_points(P), refs, np.array(which, np.int64), A)
    named = [("letter", np.array(keep, np.int64)), ("line", page.line[keep]), ("word", page.word[keep])]
    if st is not None:
        named.append(("style", np.array([st.marks[i].style for i in keep], np.int64)))
    for name, a in named:
        g.set_attrib("point", name, a, type="int")
    g.set_attrib("point", "pivot", np.array(mid, float).reshape(-1, 3) * page.size)
    return g


PIVOTS = {"middle": (0.5, 0.5), "top left": (0.0, 1.0), "top": (0.5, 1.0), "top right": (1.0, 1.0), "bottom left": (0.0, 0.0), "bottom": (0.5, 0.0), "bottom right": (1.0, 0.0)}
