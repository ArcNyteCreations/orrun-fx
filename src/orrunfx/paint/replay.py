# SPDX-License-Identifier: GPL-3.0-or-later
"""What each paint layer's strokes had made at the last cook, so that one more stroke costs one stroke.

A paint layer is recorded strokes, played back on every cook. ``Kept`` holds the result per layer on the whole object
(value and alpha of every channel). A layer whose strokes only grew since then starts from it; one whose last strokes
were undone takes the last changes back; anything else is played back from the start. A layer with brushes that move
paint (``paint.pickup``) also depends on all that lies under it, so its key covers that; a plain one depends on its
own strokes alone.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

BUDGET = 1_500_000_000  # bytes kept for one object; past it layers are played back every time
UNDO = 32  # strokes that can be taken back without a replay
WORTH = 4  # plain strokes under this are as quick to play back


class State:
    """One layer: ``painted`` and ``alpha`` after ``strokes``, and how to go back a few strokes."""

    def __init__(self, key: str, strokes: list, painted: dict, alpha: dict):
        self.key, self.strokes, self.painted, self.alpha = key, strokes, painted, alpha
        self.back: list = []  # (strokes before, rows, {channel: (values, alpha) there, None when it had none})

    def bytes(self) -> int:
        return sum(v.nbytes for v in (*self.painted.values(), *self.alpha.values()))


def _digest(h, v) -> None:
    h.update(json.dumps(v, sort_keys=True, separators=(",", ":"), default=str).encode())


def keys(stack: list, images) -> dict[str, tuple[str, dict]]:
    """Every paint layer's path -> (what its strokes' result depends on besides themselves, the layer)."""
    from .node import _images

    out: dict[str, tuple[str, dict]] = {}
    under = hashlib.sha256()

    def lies_under(d: dict, all_of: dict) -> None:
        _digest(under, d)
        if images:  # (an image edited on disk changes what lies on it)
            reads = set(_images([all_of]))
            if on := [x for x in images if x[0] in reads]:
                _digest(under, on)

    def walk(items, pre):
        for i, d in enumerate(items):
            at = f"{pre}{i}"
            if d.get("kind") == "folder":
                walk(d.get("layers", []), at + ".")
                lies_under({k: v for k, v in d.items() if k != "layers"}, d)  # how the folder mixes in, for what is above
                continue
            if d.get("kind") == "paint":
                moving = any(s.get("op") for s in d.get("strokes", []))
                own = under.copy() if moving else hashlib.sha256()
                _digest(own, [moving, d.get("frames", "")])
                out[at] = (own.hexdigest(), d)
            lies_under(d, d)

    walk(stack, "")
    return out


class Replay:
    """One cook of a stack: which strokes each layer still has to play, and what they made."""

    def __init__(self, whole, stack: list, images):
        self.whole, self.kept = whole, whole.kept
        self.layers = keys(stack, images)
        self.filters: set[str] = set()  # filter layers this cook ran
        self.met: set[str] = set()  # layers this cook laid down
        self.index: Any = None  # the rows of the part being cooked (numbers, or a slice of a whole cook in batches); None: all
        self.made: dict[str, State | None] = {}  # what a cook in batches has laid down so far (None: too much to keep)
        self.ahead: dict[str, tuple[dict, dict]] | None = None  # what ``play_ahead`` made (None: not doing that)
        self.rows: np.ndarray | None = None  # the samples it was made on, in order
        for at in [k for k in self.kept if k not in self.layers]:
            del self.kept[at]

    def left(self, at: str) -> tuple[State | None, int]:
        """(the state layer ``at`` can start from, how many of its strokes that has)."""
        key, d = self.layers[at]
        st = self.kept.get(at)
        now = d.get("strokes", [])
        if st is None or st.key != key:
            return None, 0
        n = len(st.strokes)
        if n <= len(now) and st.strokes == now[:n]:
            return st, n
        m = len(now)
        if any(len(b[0]) == m for b in st.back) and st.strokes[:m] == now:
            return st, m
        return None, 0

    def pending(self) -> list[tuple[dict, str]]:
        """Every stroke that moves paint and has to be played again, with its layer's frames."""
        out = []
        for at, (_k, d) in self.layers.items():
            _st, n = self.left(at)
            out += [(s, d.get("frames", "")) for s in d.get("strokes", [])[n:] if s.get("op")]
        return out

    def todo(self, at: str) -> list:
        """The strokes layer ``at`` will have to play."""
        return self.layers[at][1].get("strokes", [])[self.left(at)[1]:]

    def start(self, at: str) -> tuple[tuple[dict, dict] | None, list]:
        """(painted and alpha to start from, the strokes to play) for layer ``at`` on the samples being cooked."""
        self.met.add(at)
        st, n = self.left(at)
        strokes = self.layers[at][1].get("strokes", [])
        if st is None:
            return None, strokes
        while len(st.strokes) > n:
            self._take_back(st)
        ix = self.index
        pick = (lambda v: v.copy()) if ix is None else (lambda v: np.array(v[ix]))
        return ({c: pick(v) for c, v in st.painted.items()}, {c: pick(v) for c, v in st.alpha.items()}), strokes[n:]

    def play_ahead(self, rows: np.ndarray, cook) -> None:
        """Before a cook in batches: ``cook()`` the samples ``rows`` that hold all the strokes still to play that move
        paint. Such a stroke reads past a batch; the batches then take its layer from here (``join``)."""
        self.index, self.ahead = rows, {}
        cook()
        self.index, self.rows = None, rows

    def alone(self, at: str, strokes: list) -> list:
        """Of the strokes layer ``at`` has to play, the ones a batch can play by itself."""
        return strokes if self.rows is None or at not in (self.ahead or {}) else [s for s in strokes if not s.get("op")]

    def join(self, at: str, painted: dict, alpha: dict, n: int) -> None:
        """Lay what ``play_ahead`` made of layer ``at`` into a batch of ``n`` samples."""
        if self.rows is None or self.ahead is None or at not in self.ahead:
            return
        a, b = np.searchsorted(self.rows, [self.index.start, self.index.stop])
        if a == b:
            return
        here, (values, amount) = self.rows[a:b] - self.index.start, self.ahead[at]
        for c, v in values.items():
            if c not in painted:
                painted[c], alpha[c] = np.zeros((n, *v.shape[1:])), np.zeros(n)
            painted[c][here], alpha[c][here] = v[a:b], amount[c][a:b]

    def finish(self) -> None:
        """Forget layers this cook passed over (hidden ones): what lies under them may have changed unseen."""
        for at in [k for k in self.kept if k not in self.met]:
            del self.kept[at]
        for at in [k for k in self.whole.under if k not in self.filters]:
            del self.whole.under[at]

    def forget(self) -> None:
        """Nothing kept can be trusted (a cook stopped half way)."""
        self.made.clear()
        self.kept.clear()
        self.whole.under.clear()

    def filter(self, at: str, spec: dict, below: dict, push) -> dict:
        """What filter layer ``at`` makes of the channels under it, on the samples being cooked. It reads past them,
        so what lies under it is kept for the whole object, and a stroke's tiles are brought up to date in that."""
        from .filters import NeedsWhole
        from .stack import over_all

        self.filters.add(at)
        ix, under = self.index, self.whole.under
        if ix is None:
            under[at] = {c: np.array(v, np.float32) for c, v in below.items()}
        else:
            if at not in under:
                raise NeedsWhole
            for c, v in below.items():
                under[at][c][ix] = v
        return over_all(self.whole, spec, under[at], ix, push)

    @staticmethod
    def _take_back(st: State) -> None:
        st.strokes, rows, old = st.back.pop()
        for c, was in old.items():
            if was is None:
                del st.painted[c], st.alpha[c]
            else:
                st.painted[c][rows], st.alpha[c][rows] = was

    def _collect(self, at: str, new: State, painted: dict, alpha: dict) -> None:
        """One batch of layer ``at``."""
        if at not in self.made:
            self.made[at] = new if len(new.strokes) >= WORTH or any(s.get("op") for s in new.strokes) else None
        st = self.made[at]
        if st is None:
            return
        size = len(self.whole)
        for c in painted:
            if c not in st.painted:
                st.painted[c] = np.zeros((size, 3)) if painted[c].ndim == 2 else np.zeros(size)
                st.alpha[c] = np.zeros(size)
            st.painted[c][self.index], st.alpha[c][self.index] = painted[c], alpha[c]
        if sum(x.bytes() for x in self.made.values() if x is not None) > BUDGET:
            self.made[at] = None

    def collected(self) -> None:
        """A cook in batches got to its end: keep what it laid down."""
        for at in self.made:
            self.kept.pop(at, None)
        for at, st in self.made.items():
            if st is not None and st.bytes() + sum(x.bytes() for x in self.kept.values()) <= BUDGET:
                self.kept[at] = st
        self.made = {}

    def done(self, at: str, painted: dict, alpha: dict) -> None:
        """Keep what layer ``at`` made."""
        key, d = self.layers[at]
        strokes = list(d.get("strokes", []))
        ix = self.index
        if self.ahead is not None and self.rows is None:
            if any(s.get("op") for s in self.todo(at)):
                self.ahead[at] = painted, alpha
            return
        st, n = self.left(at)
        if isinstance(ix, slice):
            if st is None or st.strokes != strokes:
                self._collect(at, State(key, strokes, {}, {}), painted, alpha)
            return
        if ix is None:
            if st is not None and st.strokes == strokes:
                return
            self.kept.pop(at, None)
            if len(strokes) < WORTH and not any(s.get("op") for s in strokes):
                return
            new = State(key, strokes, {c: np.array(v) for c, v in painted.items()}, {c: np.array(v) for c, v in alpha.items()})
            if new.bytes() + sum(x.bytes() for x in self.kept.values()) <= BUDGET:
                self.kept[at] = new
            return
        st_any = self.kept.get(at)
        if st_any is None:
            return  # nothing for the rest of the object to join: kept from the next whole cook on
        grew = st is not None and n == len(st.strokes)
        if grew and len(strokes) == n:
            return
        old: dict = {}
        for c in painted:
            if c not in st_any.painted:
                size = len(self.whole)
                st_any.painted[c] = np.zeros((size, 3)) if painted[c].ndim == 2 else np.zeros(size)
                st_any.alpha[c] = np.zeros(size)
                old[c] = None
            else:
                old[c] = (st_any.painted[c][ix], st_any.alpha[c][ix])
            st_any.painted[c][ix], st_any.alpha[c][ix] = painted[c], alpha[c]
        for c in st_any.painted:
            if c not in painted:  # played back without it: nothing of it is left here
                st_any.alpha[c][ix] = 0.0
        if grew:
            st_any.back.append((st_any.strokes, ix, old))
            del st_any.back[:-UNDO]
        else:
            st_any.back.clear()
        st_any.key, st_any.strokes = key, strokes
