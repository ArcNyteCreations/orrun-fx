"""Split areas: how the room inside the two Ls is divided (docs/UI_DESIGN.md "Split areas").

A layout is a tree. A ``Leaf`` is one area and shows a view or an editor; a ``Split`` cuts its room in two, side by
side ("x") or one over the other ("y"). Plain data with no Qt in it, so a layout saves as text and is easy to test.
A layout always keeps at least one view.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field

VIEW = "view"
GAP = 6  # px between two areas: the border you drag
MIN_W, MIN_H = 220, 140  # no area gets smaller than this by hand
MOST = 8  # areas in one layout
SIDES = ("left", "right", "up", "down")

Rect = tuple[int, int, int, int]


@dataclass
class Leaf:
    id: int
    kind: str = VIEW  # VIEW, or the name of an editor (a Stage drawer)
    look: dict = field(default_factory=dict)  # a view's own camera and shading, as the viewport saves them


@dataclass
class Split:
    way: str  # "x": a is left of b; "y": a is over b
    share: float  # a's part of the room
    a: Leaf | Split
    b: Leaf | Split


def _near(way: str, node: Leaf | Split) -> int:
    """The least size ``node`` needs along ``way``."""
    if isinstance(node, Leaf):
        return MIN_W if way == "x" else MIN_H
    a, b = _near(way, node.a), _near(way, node.b)
    return a + b + GAP if node.way == way else max(a, b)


class Areas:
    def __init__(self, root: Leaf | Split | None = None):
        self.root: Leaf | Split = root if root is not None else Leaf(1)

    # -- reading -------------------------------------------------------------------------------------------------
    def leaves(self) -> list[Leaf]:
        def walk(n) -> Iterator[Leaf]:
            if isinstance(n, Leaf):
                yield n
            else:
                yield from walk(n.a)
                yield from walk(n.b)

        return list(walk(self.root))

    def views(self) -> list[Leaf]:
        return [n for n in self.leaves() if n.kind == VIEW]

    def editors(self) -> list[str]:
        return [n.kind for n in self.leaves() if n.kind != VIEW]

    def leaf(self, i: int) -> Leaf | None:
        return next((n for n in self.leaves() if n.id == i), None)

    def showing(self, kind: str) -> Leaf | None:
        return next((n for n in self.leaves() if n.kind == kind), None)

    def single(self) -> bool:
        return isinstance(self.root, Leaf)

    def _parent(self, i: int) -> Split | None:
        def walk(n):
            if isinstance(n, Leaf):
                return None
            if any(isinstance(c, Leaf) and c.id == i for c in (n.a, n.b)):
                return n
            return walk(n.a) or walk(n.b)

        return walk(self.root)

    # -- where everything is ---------------------------------------------------------------------------------------
    def _walk(self, room: Rect):
        """(node, its rect, path) for every node; a path is "a"/"b" steps from the root."""
        stack = [(self.root, room, "")]
        while stack:
            n, r, path = stack.pop()
            yield n, r, path
            if isinstance(n, Split):
                a, b = self.halves(n, r)
                stack += [(n.b, b, path + "b"), (n.a, a, path + "a")]

    @staticmethod
    def halves(n: Split, r: Rect) -> tuple[Rect, Rect]:
        x, y, w, h = r
        size = (w if n.way == "x" else h) - GAP
        least_a, least_b = _near(n.way, n.a), _near(n.way, n.b)
        first = round(size * n.share)
        if least_a + least_b <= size:
            first = min(max(first, least_a), size - least_b)
        else:  # a small window: share out what there is
            first = round(size * least_a / (least_a + least_b))
        first = max(1, min(first, size - 1))
        if n.way == "x":
            return (x, y, first, h), (x + first + GAP, y, max(1, w - first - GAP), h)
        return (x, y, w, first), (x, y + first + GAP, w, max(1, h - first - GAP))

    def rects(self, room: Rect) -> dict[int, Rect]:
        return {n.id: r for n, r, _ in self._walk(room) if isinstance(n, Leaf)}

    def borders(self, room: Rect) -> dict[str, tuple[str, Rect]]:
        """{path of the split: (its way, the strip between its two sides)}."""
        out = {}
        for n, r, path in self._walk(room):
            if isinstance(n, Split):
                x, y, w, h = self.halves(n, r)[0]
                out[path] = (n.way, (x + w, y, GAP, h) if n.way == "x" else (x, y + h, w, GAP))
        return out

    def at(self, room: Rect, x: float, y: float) -> int | None:
        return next((i for i, (a, b, w, h) in self.rects(room).items() if a <= x < a + w and b <= y < b + h), None)

    # -- changing ----------------------------------------------------------------------------------------------------
    def split(self, i: int, way: str, share: float = 0.5, kind: str | None = None, before: bool = False) -> Leaf | None:
        """Cut area ``i`` in two; the new area starts as a copy of it (Blender), or shows ``kind``. ``before`` puts
        the new area left of or over the old one; ``share`` is always the part the first of the two gets."""
        old = self.leaf(i)
        if old is None or way not in ("x", "y") or len(self.leaves()) >= MOST:
            return None
        if kind is None:
            kind = VIEW  # an editor is one of a kind: beside it comes a view
        if kind != VIEW and self.showing(kind) is not None:
            return None
        look = json.loads(json.dumps(old.look)) if kind == VIEW and old.kind == VIEW else {}
        new = Leaf(max(n.id for n in self.leaves()) + 1, kind, look)
        a, b = (new, old) if before else (old, new)
        self._swap_node(old, Split(way, min(max(share, 0.05), 0.95), a, b))
        return new

    def _swap_node(self, old: Leaf | Split, new: Leaf | Split) -> None:
        def walk(n):
            if n is old:
                return new
            if isinstance(n, Split):
                n.a, n.b = walk(n.a), walk(n.b)
            return n

        self.root = walk(self.root)

    def can_close(self, i: int) -> bool:
        n = self.leaf(i)
        return n is not None and not self.single() and (n.kind != VIEW or len(self.views()) > 1)

    def close(self, i: int) -> bool:
        """Take area ``i`` away; what is beside it takes its room."""
        up = self._parent(i)
        if up is None or not self.can_close(i):
            return False
        self._swap_node(up, up.b if isinstance(up.a, Leaf) and up.a.id == i else up.a)
        return True

    def beside(self, i: int, side: str) -> int | None:
        """The area that shares the whole of ``i``'s ``side`` edge, so the two can join into one rectangle."""
        room = (0, 0, 100_000, 100_000)
        rects = self.rects(room)
        if i not in rects or side not in SIDES:
            return None
        x, y, w, h = rects[i]
        for j, (a, b, c, d) in rects.items():
            if j == i:
                continue
            if side in ("left", "right") and (b, d) == (y, h) and (a + c + GAP == x if side == "left" else x + w + GAP == a):
                return j
            if side in ("up", "down") and (a, c) == (x, w) and (b + d + GAP == y if side == "up" else y + h + GAP == b):
                return j
        return None

    def join(self, keep: int, gone: int) -> bool:
        """``keep`` takes ``gone``'s room."""
        if keep == gone or not self.can_close(gone) or self.leaf(keep) is None:
            return False
        if not any(self.beside(keep, s) == gone for s in SIDES):
            return False
        up = self._parent(gone)
        if up is None:
            return False
        if self._parent(keep) is up:
            return self.close(gone)
        # side by side on screen but not cut from the same area: the kept one moves in, and its old room closes
        k, g = self.leaf(keep), self.leaf(gone)
        k.id, g.id, k.kind, g.kind, k.look, g.look = g.id, k.id, g.kind, k.kind, g.look, k.look
        return self.close(gone)

    def swap(self, i: int, j: int) -> bool:
        """The two areas change places; each keeps its id, so a view keeps its camera."""
        a, b = self.leaf(i), self.leaf(j)
        if a is None or b is None or a is b:
            return False
        a.id, b.id, a.kind, b.kind, a.look, b.look = b.id, a.id, b.kind, a.kind, b.look, a.look
        return True

    def show(self, i: int, kind: str) -> bool:
        """Area ``i`` shows ``kind``. An editor that is open in another area changes places with this one."""
        n = self.leaf(i)
        if n is None or n.kind == kind:
            return False
        there = self.showing(kind) if kind != VIEW else None
        if there is not None:
            return self.swap(i, there.id)
        if n.kind == VIEW and len(self.views()) == 1:
            return False
        n.kind, n.look = kind, {}
        return True

    def resize(self, path: str, room: Rect, at: float) -> bool:
        """Drag the border of the split at ``path`` to ``at`` (px, along the split's way)."""
        for n, (x, y, w, h), p in self._walk(room):
            if p != path or not isinstance(n, Split):
                continue
            start, size = (x, w - GAP) if n.way == "x" else (y, h - GAP)
            least_a, least_b = _near(n.way, n.a), _near(n.way, n.b)
            if size < least_a + least_b:
                return False
            n.share = min(max(at - start, least_a), size - least_b) / size
            return True
        return False

    def fits(self, i: int, way: str, room: Rect) -> bool:
        """Whether area ``i`` is big enough to cut in two."""
        r = self.rects(room).get(i)
        return r is not None and len(self.leaves()) < MOST and \
            (r[2] >= 2 * MIN_W + GAP if way == "x" else r[3] >= 2 * MIN_H + GAP)

    # -- saving --------------------------------------------------------------------------------------------------------
    def to_json(self) -> str:
        def plain(n):
            if isinstance(n, Leaf):
                return {"id": n.id, "kind": n.kind, "look": n.look}
            return {"way": n.way, "share": round(n.share, 4), "a": plain(n.a), "b": plain(n.b)}

        return json.dumps(plain(self.root), sort_keys=True)

    @staticmethod
    def from_json(text: str, kinds: tuple[str, ...] = ()) -> Areas | None:
        """A saved layout, or None when it can't be read. ``kinds``: the editors there are."""
        seen: set = set()

        def build(d, deep=0):
            if deep > MOST:
                raise ValueError("too deep")
            if "way" in d:
                if d["way"] not in ("x", "y"):
                    raise ValueError(d["way"])
                share = float(d["share"])
                if not 0.0 < share < 1.0:
                    raise ValueError(share)
                return Split(d["way"], share, build(d["a"], deep + 1), build(d["b"], deep + 1))
            i, kind = int(d["id"]), str(d["kind"])
            if i in seen or kind != VIEW and (kind in seen or kind not in kinds):
                raise ValueError(kind)
            seen.update((i, kind) if kind != VIEW else (i,))
            return Leaf(i, kind, dict(d.get("look") or {}))

        try:
            out = Areas(build(json.loads(text)))
        except (TypeError, ValueError, KeyError, AttributeError):
            return None
        return out if out.views() and len(out.leaves()) <= MOST else None


__all__ = ["GAP", "MIN_H", "MIN_W", "MOST", "SIDES", "VIEW", "Areas", "Leaf", "Split"]
