# SPDX-License-Identifier: GPL-3.0-or-later
"""Text as shapes (docs/VALUES.md "Text"): a font's outlines and the places of its letters, laid out as Blender does it.

Sizes are in lines: at size 1 a line is 1 m high, and a font's tallest box fills it."""

from __future__ import annotations

import os
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import Geometry, GeometryError

FONTS = Path(__file__).parent / "data" / "fonts"
OWN = tuple(f"inter-{s}-400-normal.woff" for s in ("latin", "latin-ext", "greek", "cyrillic"))  # Inter (OFL.txt beside it)
MOST = 100_000  # letters in one text
_faces: OrderedDict = OrderedDict()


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
        self.up, self.down = hhea.ascent * self.unit, -hhea.descent * self.unit
        self._outlines: dict = {}
        self._pairs: list = [None] * len(self.fonts)

    def find(self, ch: str) -> tuple[int, str]:
        for i, c in enumerate(self.cmaps):
            if ord(ch) in c:
                return i, c[ord(ch)]
        return 0, ".notdef"

    def ratio(self, i: int) -> float:
        """The first file's units to a line over file ``i``'s."""
        first, own = (getattr(self.fonts[k]["head"], "unitsPerEm") for k in (0, i))  # noqa: B009  (fontTools makes it as it reads)
        return first / own

    def width(self, ch: str) -> float:
        if ch in "\n\r":
            return 0.0
        i, g = self.find(" " if ch == "\t" else ch)
        return float(self.sets[i][g].width) * self.unit * (4 if ch == "\t" else 1) * self.ratio(i)

    def outline(self, ch: str, steps: int) -> list[np.ndarray]:
        """The letter's closed lines, (n, 2) each, with every bend cut into ``steps``."""
        if ch.isspace():
            return []
        key = (ch, steps)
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


def face(path: str = "") -> Face:
    """The font in a .ttf, .otf, .ttc or .woff file, or the app's own."""
    path = path.strip().strip('"')
    if not path:
        key: tuple = ("",)
    else:
        try:
            s = os.stat(os.path.expanduser(path))
        except OSError:
            raise GeometryError(f"there is no file {path!r}") from None
        key = (path, s.st_mtime_ns, s.st_size)
    if key not in _faces:
        try:
            _faces[key] = Face([FONTS / f for f in OWN] if not path else [os.path.expanduser(path)])
        except Exception as e:  # noqa: BLE001 - the font reader has many ways to fail on a bad file
            raise GeometryError(f"can't read the font {path!r}: {e or type(e).__name__}") from None
        while len(_faces) > 8:
            _faces.popitem(last=False)
    return _faces[key]


@dataclass
class Page:
    """Where the letters went: one entry for each of ``letters`` (places are of its start on the base line)."""

    letters: list[str] = field(default_factory=list)
    at: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    line: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    word: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    size: float = 1.0
    rest: str = ""  # what didn't fit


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


def lay_out(f: Face, text: str, size=1.0, spacing=1.0, words=1.0, lines=1.0, across="left", up="first line", room=(0.0, 0.0), over="overflow", kerning=True) -> Page:
    """``across``: left, middle, right, justify, spread. ``up``: what is at height 0: first line, top, middle, last line, bottom.
    ``over``: what happens when the box is too low: overflow, shrink or cut."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > MOST:
        raise GeometryError(f"the text has {len(text):,} letters; {MOST:,} is the most")
    if not text:
        return Page(size=size)
    one = {c: f.width(c) for c in set(text)}
    w = np.array([one[c] * (words if c == " " else 1.0) + (0.5 * (spacing - 1.0) if c != "\n" else 0.0) for c in text])
    if kerning:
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
    return Page(list(text[:n]), at, line, word.astype(np.int64), size, rest)


def _widest(text: str, w: np.ndarray, room: float) -> float:
    most = 0.0
    for a, b, _ends in _break(text, w, room):
        while b > a and text[b - 1].isspace():
            b -= 1
        most = max(most, float(w[a:b].sum()))
    return most


def shape(f: Face, ch: str, make: str, steps: int, deep: float) -> Geometry:
    """One letter at size 1: its outlines as ``curves``, filled ``faces`` (up is +z), or a ``solid`` as deep as ``deep``."""
    rings = f.outline(ch, steps)
    if not rings:
        return Geometry.from_points(np.zeros((0, 3)))
    if make == "curves":
        P = np.concatenate(rings)
        ends = np.cumsum([len(r) for r in rings])
        return Geometry.from_polys(np.c_[P, np.zeros(len(P))], [np.arange(e - len(r), e) for r, e in zip(rings, ends, strict=True)])
    import manifold3d as M

    k = 1000.0  # (cleaned up in numbers about as big as a font's own)
    area = lambda r: float(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - r[:, 1] * np.roll(r[:, 0], -1)))  # noqa: E731
    if area(max(rings, key=lambda r: abs(area(r)))) < 0:  # TrueType goes round the other way from PostScript
        rings = [r[::-1] for r in rings]
    clean = [np.asarray(r) for r in M.CrossSection([r * k for r in rings]).to_polygons()]
    if not clean:
        return Geometry.from_points(np.zeros((0, 3)))
    tri = np.asarray(M.triangulate(clean), np.int64)
    P = np.concatenate(clean) / k
    n = len(P)
    if make == "faces":
        return Geometry.from_polys(np.c_[P, np.zeros(n)], tri)
    h = 0.5 * deep
    ends = np.cumsum([len(r) for r in clean])
    a = np.arange(n)
    b = a + 1
    b[ends - 1] = ends - [len(r) for r in clean]
    sides = np.stack([a, b, b + n, a + n], 1)
    return Geometry.from_polys(np.concatenate([np.c_[P, np.full(n, -h)], np.c_[P, np.full(n, h)]]), [*tri[:, ::-1], *(tri + n), *sides])


def text_geometry(f: Face, page: Page, make: str, steps: int, deep: float, pivot: str = "middle") -> Geometry:
    """The page as one light copy for each letter that shows, with its number, line and word and its pivot point."""
    from . import instances as I

    kinds: dict[str, int] = {}
    refs, keep, which, mid = [], [], [], []
    for i, c in enumerate(page.letters):
        if c.isspace():
            continue
        if c not in kinds:
            g = shape(f, c, make, steps, deep / max(page.size, 1e-9))
            kinds[c] = len(refs) if g.count("point") else -1
            if kinds[c] >= 0:
                refs.append(g)
        if kinds[c] >= 0:
            keep.append(i)
            which.append(kinds[c])
    box = [(np.asarray(g.P).min(0), np.asarray(g.P).max(0)) for g in refs]
    fx, fy = PIVOTS[pivot]
    for k in which:
        lo, hi = box[k]
        mid.append((lo[0] + fx * (hi[0] - lo[0]), lo[1] + fy * (hi[1] - lo[1]), 0.0))
    P = np.c_[page.at[keep], np.zeros(len(keep))] if keep else np.zeros((0, 3))
    g = I.make(Geometry.from_points(P), refs, np.array(which, np.int64), np.eye(3) * page.size)
    for name, a in (("letter", np.array(keep, np.int64)), ("line", page.line[keep]), ("word", page.word[keep])):
        g.set_attrib("point", name, a, type="int")
    g.set_attrib("point", "pivot", np.array(mid, float).reshape(-1, 3) * page.size)
    return g


PIVOTS = {"middle": (0.5, 0.5), "top left": (0.0, 1.0), "top": (0.5, 1.0), "top right": (1.0, 1.0), "bottom left": (0.0, 0.0), "bottom": (0.5, 0.0), "bottom right": (1.0, 0.0)}
