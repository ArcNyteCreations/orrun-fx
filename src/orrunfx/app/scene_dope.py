# SPDX-License-Identifier: GPL-3.0-or-later
"""The Dope Sheet (bible v3 section 5; docs/plans/animation-tools.md T6): every key of the scene, objects' and
characters' together, over the Timeline's span, with its own frame ruler (numbers, ticks, named markers).

Rows: a Summary row (every key), then one row per animated object or character with an expand arrow. An open object
shows its channels. An open character shows its limbs, each limb its joints and each joint its channels; its path over
the ground and its keyed muscles are groups of their own. A row's key stands for every key under it on that frame:
dragging a limb's key moves that limb alone, the character's own row moves the whole pose. Channel rows have a colour
bar and a key count, muscles their curve.

Keys are drawn by interpolation (smooth and linear: a diamond; ease: a round key; constant: a square with a hold bar to
the next key), selected keys amber; a breakdown is small and hollow, and rides between the keys on either side when
those are retimed. A character's keys turn amber or red when a joint is near or at what the body allows. A hold bar joins
two keys of the same value. A thin band marks frames that fill themselves in, and with the Physics ghost on a bar under
the character says, by colour and in words, where its weight moves as it could. Frames outside the scene range are
dimmed, markers run down as faint lines, and the playhead carries its frame number.

Tool row: Search (names of objects, limbs, joints, channels), Only selected, Snap (whole frames), Interpolation (for the
selected keys) and the count of selected keys. Click a key to select it (Shift adds; on a character the playhead goes
there), drag on empty space to box-select, drag a selected key (or G) to move the selection (snapped; Ctrl drags a copy), S or
Alt+drag scales the selection's timing round the playhead, Delete or X removes it, right-click for the rest. Every edit
is one undo step (set_keyframes_many, or anim_edit_keys once a character is in it).

Built for big scenes: only the rows on show and the keys inside the visible frames are drawn (bisect into each
channel's sorted frames), so 500 channels x 2,000 keys scroll at 60 fps (tests/app/test_scene_dope.py).
"""

from __future__ import annotations

import bisect
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QCursor, QFont, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QMenu, QToolButton, QToolTip, QVBoxLayout, QWidget

from ..anim import keys as _K
from ..character.anim_tools import REST
from ..character.rig_settings import limb_word
from .curve_editor import CHANNEL_NAMES
from .names import DOPE as NAMES
from .rig_controls import nice, token_for
from .stage.paint import colour
from .theme import TOKENS
from .timeline import label_step, minor_step

ROW_H = 18
RULER_H = 20  # the sheet's own frame ruler: numbers, ticks and named markers
LABEL_W = 150  # px of row names at the left (the keys area starts after it)
MAX_ROWS = 10
INTERPS = ("constant", "linear", "bezier", "smooth", "ease")
AXIS_TOKENS = {"x": "dope.axis.x", "y": "dope.axis.y", "z": "dope.axis.z"}  # Blender's axis colours, softer
INDENT = {"node": 4, "group": 14, "joint": 24, "chan": 34, "physics": 14, "summary": 4}
MUSCLE = "muscle:"
OTHERS = {"controls": ("ik:", "stretch:", "constraint:", "curve:", "bendy:"), "breathing": ("breath:",), "face": ("face:",)}  # rows of what isn't a joint's turn
DELETE_KEYS = (Qt.Key.Key_Delete, Qt.Key.Key_Backspace, Qt.Key.Key_X)
GHOST_TOKENS = {"ok": "ghost.ok", "off": "ghost.off", "open": "ghost.open", "stale": "ghost.open"}
SPRITE = 12  # px square a key's picture is drawn into
KEY_SEL = "latch.mark"  # selected keys: the amber the Stage uses for "this one"


@dataclass
class Channel:
    node: str
    chan: str
    keys: list  # [[frame, value, interp], ...] sorted by frame
    frames: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.keys = sorted((_K.make(float(_K.frame(k)), float(_K.value(k)), str(_K.interp(k)), **_K.extras(k))
                            for k in self.keys), key=lambda k: k[0])  # fmt: skip
        self.frames = [k[0] for k in self.keys]


@dataclass
class Body:
    """A character in the sheet, in scene frames (MainWindow makes it from the scene)."""

    channels: dict  # {"upperarm.L.rx" | "root.x" | "muscle:<name>": keys}
    limbs: list[dict] = field(default_factory=list)  # {"name", "joints"}: the joints any key turns
    rest: list[float] = field(default_factory=list)  # frames of keys that hold the rest pose (no channel of their own)
    room: dict[float, dict] = field(default_factory=dict)  # frame: char_rig_keys' "room", "tightest", "why", "joint_room"
    live: list[tuple[float, float]] = field(default_factory=list)
    physics: list[dict] = field(default_factory=list)  # RigControls.ghost_spans
    stands: dict[str, list] = field(default_factory=dict)  # {foot joint: [(first, last frame), ...]}
    legs: tuple[str, ...] = ()  # rig_settings.limbs: a leg is a back leg where there are front ones


# ("summary", "", "") | ("node", object or character, "") | ("chan", owner, channel)
# | ("physics", character, "") | ("group", character, limb, "path" or "muscles") | ("joint", character, joint)
Row = tuple[str, str, str]
JOINT = "joint:"  # channels of a rig's joints: a key's value here is its place in the joint's own list (rig_keys)
KeyId = tuple[str, str, float]  # (node, channel, frame)


def rig_keys(n: dict) -> dict[str, list]:
    """{joint: keys} of a Pose node."""
    import json

    if n.get("type") != "rig_pose":
        return {}
    try:
        ch = json.loads(n["params"].get("channels") or "{}")
    except (TypeError, ValueError):
        return {}
    return {j: c["keys"] for j, c in ch.items() if isinstance(c, dict) and c.get("keys")}


def chan_colour(chan: str) -> QColor:
    """A channel's colour bar: x, y, z components by axis; any other channel a steady hue from its name."""
    axis = chan.rpartition(".")[2]
    if "." in chan and axis in AXIS_TOKENS:
        return colour(str(TOKENS[AXIS_TOKENS[axis]]))
    c = QColor()
    c.setHsv(zlib.crc32(chan.encode()) % 360, 110, 215)
    return c


def limb_label(name: str) -> str:
    """A limb the way an animator says it: "Arm (left)" for "clavicle (left) to hand (left)", "index (left)" for a
    finger's joints; a chain with no everyday name keeps its top and end joints."""
    top, _, end = name.partition(" to ")
    word, _, side = top.partition(" (")
    base, last = word.rstrip("0123456789 "), end.partition(" (")[0].rstrip("0123456789 ")
    said = NAMES["limbs"].get(base) or (base if end and base == last else None)
    if said is None:
        return f"{word} to {end}" if side and end.endswith(f"({side}") else name
    return f"{said} ({side}" if side else said


class DopeModel:
    """The keys and the selection, with every edit as pure data (the widget only draws and asks)."""

    def __init__(self) -> None:
        self.channels: dict[tuple[str, str], Channel] = {}
        self.bodies: dict[str, Body] = {}
        self.open: set[str] = set()  # owners, and "owner|limb" or "owner|joint" inside a character
        self.selected: set[KeyId] = set()
        self.only: str | None = None  # Only selected: this owner's rows alone
        self.search = ""
        self.names: Callable[[str], str] = str  # what a node is called on screen
        self.crowded = False  # the last move or scale was refused: two keys would have landed on one frame
        self._cache: dict = {}  # rows, and merged keys of group rows (dropped when the keys change)

    # -- data ------------------------------------------------------------------------------------
    def set_graph(self, nodes: dict, bodies: dict[str, Body] | None = None) -> None:
        """Take every animated channel of the graph's nodes ({id: node dict with "anim"}) and of the characters."""
        old, self.bodies = self.channels, dict(bodies or {})
        want = {(nid, ch): keys for nid, n in nodes.items() for ch, keys in (n.get("anim") or {}).items() if keys}
        for nid, n in nodes.items():
            for j, keys in rig_keys(n).items():
                want[(nid, JOINT + j)] = [[_K.frame(k), i, _K.interp(k)] for i, k in enumerate(keys)]
        for name, b in self.bodies.items():
            want.update({(name, ch): (c["keys"] if isinstance(c, dict) else c) for ch, c in b.channels.items()})
            if b.rest:
                want[(name, REST)] = [[f, 0.0, "ease"] for f in b.rest]
        self.channels = {}
        for (n, ch), keys in sorted(want.items()):
            c = old.get((n, ch))
            self.channels[(n, ch)] = c if c is not None and c.keys == keys else Channel(n, ch, keys)
        self._cache = {}
        there = {k: {round(f, 6) for f in c.frames} for k, c in self.channels.items()} if self.selected else {}
        self.selected = {k for k in self.selected if round(k[2], 6) in there.get((k[0], k[1]), ())}
        self.open = {o for o in self.open if o.partition("|")[0] in self.nodes()}

    def nodes(self) -> set[str]:
        got = self._cache.get("nodes")
        if got is None:
            got = self._cache["nodes"] = {n for n, _ in self.channels} | set(self.bodies)
        return got

    def _of(self, owner: str) -> list[Channel]:
        """An owner's channels, by name."""
        by = self._cache.get("of")
        if by is None:
            by = self._cache["of"] = {}
            for (n, _), c in self.channels.items():  # already sorted
                by.setdefault(n, []).append(c)
        return by.get(owner, [])

    def _tree(self, node: str) -> list[tuple[Row, tuple[Row, ...]]]:
        """Every row an owner can show, each with the rows it sits under."""
        got = self._cache.get(("tree", node))
        if got is not None:
            return got
        top: Row = ("node", node, "")
        out: list[tuple[Row, tuple[Row, ...]]] = [(top, ())]
        b = self.bodies.get(node)
        if b is None:
            out += [(("chan", node, c.chan), (top,)) for c in self._of(node)]
        else:
            if b.physics:
                out.append((("physics", node, ""), ()))
            have = {c.chan for c in self._of(node)}

            def joint(j, under):
                row: Row = ("joint", node, j)
                out.append((row, under))
                out.extend((("chan", node, f"{j}.{x}"), (*under, row)) for x in ("rx", "ry", "rz") if f"{j}.{x}" in have)

            path = [c for c in ("root.x", "root.y", "root.z", "root.yaw") if c in have]
            muscles = sorted(c for c in have if c.startswith(MUSCLE))
            if path:
                g: Row = ("group", node, "path")
                out += [(g, (top,)), *((("chan", node, c), (top, g)) for c in path)]
            for limb in b.limbs:
                if len(limb["joints"]) == 1:
                    joint(limb["joints"][0], (top,))
                    continue
                g = ("group", node, limb["name"])
                out.append((g, (top,)))
                for j in limb["joints"]:
                    joint(j, (top, g))
            for name, heads in OTHERS.items():
                mine = sorted(c for c in have if c.startswith(heads))
                if mine:
                    g = ("group", node, name)
                    out += [(g, (top,)), *((("chan", node, c), (top, g)) for c in mine)]
            if muscles:
                g = ("group", node, "muscles")
                out += [(g, (top,)), *((("chan", node, c), (top, g)) for c in muscles)]
        self._cache[("tree", node)] = out
        return out

    @staticmethod
    def key_of(row: Row) -> str:
        """What ``open`` holds for a row."""
        return row[1] if row[0] == "node" else f"{row[1]}|{row[2]}"

    def opens(self, row: Row) -> bool:
        return row[0] in ("node", "group", "joint")

    def label(self, row: Row) -> str:
        kind, node, what = row
        if kind == "summary":
            return NAMES["summary"]
        if kind == "node":
            return self.names(node)
        if kind == "physics":
            return NAMES["physics"]
        if kind == "group":
            return NAMES["groups"].get(what) or limb_label(what)
        if kind == "joint":
            return nice(what)
        if node in self.bodies:
            if what.startswith(MUSCLE):
                return what[len(MUSCLE):].replace("_", " ")
            head, _, rest = what.partition(":")
            if head in ("ik", "stretch"):
                return f"{limb_word(rest, self.bodies[node].legs).capitalize()}, " + ("IK" if head == "ik" else "length")
            if rest:
                return rest.replace("_", " ").replace(".", ", ").capitalize() if head != "face" else rest
            return NAMES["parts"].get(what.rpartition(".")[2], what)
        return CHANNEL_NAMES.get(what, what.removeprefix(JOINT))

    def rows(self) -> list[Row]:
        key = ("rows", self.only, self.search, frozenset(self.open))
        got = self._cache.get(key)
        if got is not None:
            return got
        out: list[Row] = [("summary", "", "")]
        find = self.search.strip().lower()
        for node in sorted(self.nodes()):
            if self.only is not None and node != self.only:
                continue
            tree = self._tree(node)
            if find:  # a row that matches, what it sits under, and what is under it
                hit = {row for row, _ in tree if find in self.label(row).lower() or find in row[2].lower()}
                show = hit | {u for row, under in tree if row in hit for u in under}
                deep = {row for row, under in tree if (row[0] != "chan" or node not in self.bodies) and any(u in hit for u in under)}
                show |= deep
                out += [row for row, _ in tree if row in show]
            else:
                out += [row for row, under in tree if all(self.key_of(u) in self.open for u in under)]
        self._cache[key] = out
        return out

    def row_channels(self, row: Row) -> list[Channel]:
        got = self._cache.get(("ch", row, self.only))
        if got is None:
            got = self._cache[("ch", row, self.only)] = self._row_channels(row)
        return got

    def _row_channels(self, row: Row) -> list[Channel]:
        kind, node, what = row
        if kind == "summary":
            return [c for (n, _), c in self.channels.items() if self.only is None or n == self.only]
        if kind == "node":
            return self._of(node)
        if kind == "physics":
            return []
        if kind == "chan":
            return [self.channels[(node, what)]]
        if kind == "group" and what in OTHERS:
            return [c for c in self._of(node) if c.chan.startswith(OTHERS[what])]
        if kind == "group" and what in ("path", "muscles"):
            head = "root." if what == "path" else MUSCLE
            return [c for c in self._of(node) if c.chan.startswith(head)]
        joints = {what} if kind == "joint" else next((set(g["joints"]) for g in self.bodies[node].limbs if g["name"] == what), set())
        return [c for c in self._of(node) if ":" not in c.chan and c.chan.rpartition(".")[0] in joints]

    def breakdowns(self, row: Row) -> set[float]:
        """Frames where every key a row shows is a breakdown."""
        got = self._cache.get(("bd", row, self.only))
        if got is None:
            marked, plain = set(), set()
            for c in self.row_channels(row):
                for k in c.keys:
                    (marked if isinstance(k, dict) and k.get("k") == "breakdown" else plain).add(k[0])
            got = self._cache[("bd", row, self.only)] = marked - plain
        return got

    def room(self, row: Row, frame: float) -> float:
        """How much room a character's tightest joint in a row has left at a key (1: plenty, or not a pose)."""
        kind, node, what = row
        b = self.bodies.get(node)
        if b is None or kind not in ("node", "group", "joint"):
            return 1.0
        k = b.room.get(round(frame, 3))
        if k is None:
            return 1.0
        if kind == "node":
            return float(k["room"])
        joints = [what] if kind == "joint" else next((g["joints"] for g in b.limbs if g["name"] == what), [])
        return min((k["joint_room"].get(j, 1.0) for j in joints), default=1.0)

    def _merged(self, row: Row) -> tuple[list[float], list[str]]:
        """A group row's keys merged by frame (sorted frames, the first channel's interpolation), kept
        until the keys change: the summary of 500 channels x 2,000 keys is built once, not on every paint."""
        key = (row, self.only)
        got = self._cache.get(key)
        if got is None:
            merged: dict[float, str] = {}
            for c in reversed(self.row_channels(row)):
                merged.update(zip(c.frames, (k[2] for k in c.keys)))
            frames = sorted(merged)
            got = (frames, [merged[f] for f in frames])
            self._cache[key] = got
        return got

    def keys_in(self, row: Row, lo: float, hi: float) -> list[tuple[float, str, bool]]:
        """(frame, interp, selected) of the keys a row shows between frames lo and hi; node and summary rows merge
        keys on the same frame (selected if any of them is)."""
        if row[0] == "chan":
            c = self.channels[(row[1], row[2])]
            a, b = bisect.bisect_left(c.frames, lo), bisect.bisect_right(c.frames, hi)
            return [(k[0], k[2], (c.node, c.chan, k[0]) in self.selected) for k in c.keys[a:b]]
        frames, interps = self._merged(row)
        a, b = bisect.bisect_left(frames, lo), bisect.bisect_right(frames, hi)
        if not self.selected:
            return [(frames[i], interps[i], False) for i in range(a, b)]
        if self._cache.get("sel_of") is not self.selected or self._cache.get("sel_n") != len(self.selected):
            for k in [k for k in self._cache if isinstance(k, tuple) and k[0] == "sel"]:
                del self._cache[k]
            self._cache["sel_of"], self._cache["sel_n"] = self.selected, len(self.selected)
        sel = self._cache.get(("sel", row, self.only))
        if sel is None:
            mine = {(c.node, c.chan) for c in self.row_channels(row)}
            sel = self._cache[("sel", row, self.only)] = {f for (n, ch, f) in self.selected if (n, ch) in mine}
        return [(frames[i], interps[i], frames[i] in sel) for i in range(a, b)]

    def holds(self, c: Channel, lo: float, hi: float) -> list[tuple[float, float]]:
        """Frame spans where the value does not change: a constant key to the next, or two keys with one value."""
        a = max(0, bisect.bisect_left(c.frames, lo) - 1)
        b = min(len(c.keys), bisect.bisect_right(c.frames, hi) + 1)
        out = []
        for k0, k1 in zip(c.keys[a:b], c.keys[a + 1:b]):
            if k0[2] == "constant" or abs(k0[1] - k1[1]) < 1e-9:
                out.append((k0[0], k1[0]))
        return out

    # -- selection -------------------------------------------------------------------------------
    def keys_of(self, row: Row, frames: set[float] | None = None) -> set[KeyId]:
        return {(c.node, c.chan, f) for c in self.row_channels(row) for f in c.frames if frames is None or f in frames}

    def select(self, row: Row, frame: float, add: bool) -> None:
        ids = self.keys_of(row, {frame})
        if add:
            self.selected ^= ids if ids <= self.selected else ids - self.selected
        else:
            self.selected = ids

    def box(self, rows: list[Row], lo: float, hi: float, add: bool) -> None:
        ids = set()
        for r in rows:
            for c in self.row_channels(r):
                a, b = bisect.bisect_left(c.frames, lo), bisect.bisect_right(c.frames, hi)
                ids |= {(c.node, c.chan, f) for f in c.frames[a:b]}
        self.selected = (self.selected | ids) if add else ids

    def select_all(self) -> None:
        self.selected = {(c.node, c.chan, f) for c in self.channels.values() for f in c.frames}

    # -- edits: each returns {(node, chan): new keys} for the channels it changes --------------------
    def _riding(self, c: Channel, to: Callable[[float], float]) -> dict[float, float]:
        """{frame: new frame} of the breakdowns that ride along: each keeps its place between the keys on either side."""
        marks = [k[0] for k in c.keys if isinstance(k, dict) and k.get("k") == "breakdown"
                 and (c.node, c.chan, k[0]) not in self.selected]  # fmt: skip
        if not marks:
            return {}
        ends = {f: to(f) if (c.node, c.chan, f) in self.selected else f for f in c.frames if f not in marks}
        rest = self.channels.get((c.node, REST))
        if rest is not None and c.node in self.bodies and ":" not in c.chan:
            ends.update({f: to(f) if (c.node, REST, f) in self.selected else f for f in rest.frames})
        fs, out = sorted(ends), {}
        for f in marks:
            i = bisect.bisect_left(fs, f)
            if 0 < i < len(fs) and (ends[fs[i - 1]] != fs[i - 1] or ends[fs[i]] != fs[i]):
                a, b = fs[i - 1], fs[i]
                out[f] = ends[a] + (f - a) / (b - a) * (ends[b] - ends[a])
        return out

    def _remap(self, fn: Callable[[float], float], snap: bool, copy: bool = False) -> dict[tuple[str, str], list]:
        out = {}
        self.crowded = False

        def to(f: float) -> float:
            return float(round(fn(f))) if snap else fn(f)

        for key, c in self.channels.items():
            ride = {} if copy else self._riding(c, to)
            if not ride and not any((c.node, c.chan, f) in self.selected for f in c.frames):
                continue
            moved, taken = {}, set()
            for k in c.keys:
                if k[0] in ride:
                    f = float(round(ride[k[0]])) if snap else ride[k[0]]
                    moved.setdefault(f, _K.make(f, k[1], k[2], **_K.extras(k)))
            for k in c.keys:  # the moved keys first: one lands on (replaces) a key already on that frame
                if (c.node, c.chan, k[0]) in self.selected:
                    f = to(k[0])
                    if f in taken:  # one of the two would be lost
                        self.crowded = True
                        return {}
                    taken.add(f)
                    moved[f] = _K.make(f, k[1], k[2], **_K.extras(k))
            for k in c.keys:  # unselected keys stay unless a moved key took their frame
                stays = copy or ((c.node, c.chan, k[0]) not in self.selected and k[0] not in ride)
                if stays and k[0] not in moved:
                    moved[k[0]] = _K.copy(k)
            out[key] = [moved[f] for f in sorted(moved)]
        return out

    def move(self, df: float, snap: bool = True) -> dict:
        return self._remap(lambda f: f + df, snap)

    def copy(self, df: float, snap: bool = True) -> dict:
        return self._remap(lambda f: f + df, snap, copy=True)

    def mark(self, kind: str | None) -> dict:
        """The selected keys as breakdowns, or as ordinary keys (None)."""
        return {key: [_K.mark(k, kind) if (c.node, c.chan, k[0]) in self.selected else _K.copy(k) for k in c.keys]
                for key, c in self.channels.items() if c.chan != REST
                and any((c.node, c.chan, f) in self.selected for f in c.frames)}  # fmt: skip

    def scale(self, factor: float, pivot: float, snap: bool = True) -> dict:
        return self._remap(lambda f: pivot + (f - pivot) * factor, snap)

    def set_interp(self, interp: str) -> dict:
        if interp not in INTERPS:
            raise ValueError(f"interpolation must be one of {INTERPS}")
        out = {}
        for key, c in self.channels.items():
            if any((c.node, c.chan, f) in self.selected for f in c.frames):
                out[key] = [_K.make(k[0], k[1], interp if (c.node, c.chan, k[0]) in self.selected else k[2], **_K.extras(k))
                            for k in c.keys]  # fmt: skip
        return out

    def delete(self) -> dict:
        out = {}
        for key, c in self.channels.items():
            if any((c.node, c.chan, f) in self.selected for f in c.frames):
                out[key] = [_K.copy(k) for k in c.keys if (c.node, c.chan, k[0]) not in self.selected]
        return out

    def after(self, edits: dict, df: float = 0.0, factor: float = 1.0, pivot: float = 0.0, snap: bool = True) -> None:
        """Keep the selection on the keys an edit moved (their new frames)."""
        def to(f):
            g = pivot + (f - pivot) * factor + df
            return float(round(g)) if snap else g
        self.selected = {(n, ch, to(f)) for (n, ch, f) in self.selected if (n, ch) in edits}


# an object's channels by Blender's names
class SceneDopeSheet(QWidget):
    """The rows and keys. ``ruler`` is the TimelineWidget: its span, playhead, scene range and markers (the keys area
    maps the same frames, right of the names). ``on_keys(edits)`` sends {(node, chan): keys}; ``on_seek(frame)``."""

    def __init__(self, ruler, on_keys: Callable[[dict], None], on_seek: Callable[[int], None], parent=None):
        super().__init__(parent)
        self.setObjectName("sceneDopeSheet")
        self.ruler, self.on_keys, self.on_seek = ruler, on_keys, on_seek
        self.model = DopeModel()
        self.snap = True
        self.row_scroll = 0
        self._drag: dict | None = None
        self.on_changed: Callable[[], None] = lambda: None  # the tool row's count follows the selection
        self.on_refused: Callable[[str], None] = lambda _why: None  # the window says why an edit was not made
        self.on_typed: Callable[[str], None] = lambda _words: None  # the window shows the number typed after G
        self._sprites: dict = {}
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMouseTracking(True)
        self.fill_clean: Callable[[QMenu], None] = lambda _m: None  # the window adds the Clean Up menu
        self.on_mirror: Callable[[str, float, float], None] = lambda name, frame, to: None  # paste a pose mirrored

    # -- mapping: the Timeline's frame span over the keys area (right of the names) --------------------
    def px_per_frame(self) -> float:
        return max(1e-6, (self.width() - LABEL_W - 8) / max(1, self.ruler.maximum() - self.ruler.minimum()))

    def x_of(self, frame: float) -> float:
        return LABEL_W + (frame - self.ruler.minimum()) * self.px_per_frame()

    def frame_at(self, x: float) -> float:
        return (x - LABEL_W) / self.px_per_frame() + self.ruler.minimum()

    def visible_rows(self) -> list[Row]:
        rows = self.model.rows()
        first = max(0, min(self.row_scroll, len(rows) - self.rows_fit()))
        return rows[:1] + rows[1 + first:][: self.rows_fit() - 1]

    def rows_fit(self) -> int:
        """How many whole rows the sheet's height shows; the wheel scrolls to the others."""
        return max(2, int((self.height() - RULER_H) // ROW_H))

    def show_row(self, row: Row) -> None:
        """Scroll as little as it takes to have ``row`` in sight."""
        rows = self.model.rows()
        if row in rows[1:]:
            i, n = rows.index(row) - 1, self.rows_fit() - 1  # the summary row never scrolls
            self.row_scroll = max(0, min(max(self.row_scroll, i - n + 1), i, max(0, len(rows) - n - 1)))
            self.update()

    def wanted_height(self) -> int:
        return RULER_H + ROW_H * min(MAX_ROWS, len(self.model.rows())) + 4

    def row_at(self, y: float) -> Row | None:
        if y < RULER_H:
            return None
        i = int((y - RULER_H) // ROW_H)
        rows = self.visible_rows()
        return rows[i] if 0 <= i < len(rows) else None

    def key_at(self, x: float, y: float) -> tuple[Row, float] | None:
        row = self.row_at(y)
        if row is None or x < LABEL_W:
            return None
        f0, f1 = self.frame_at(x - 6), self.frame_at(x + 6)
        hits = self.model.keys_in(row, f0, f1)
        if not hits:
            return None
        best = min(hits, key=lambda h: abs(self.x_of(h[0]) - x))
        return row, best[0]

    # -- painting ------------------------------------------------------------------------------------
    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        w, h = self.width(), self.height()
        rows = self.visible_rows()
        lo, hi = self.frame_at(LABEL_W), self.frame_at(w)
        font = QFont(self.font())
        font.setPixelSize(12)
        p.setFont(font)
        text, dim = colour(str(TOKENS.get("text.value", TOKENS["text"]))), colour(str(TOKENS.get("text.key", TOKENS["text"])))
        # scene range: frames outside it dimmed
        shade = colour(str(TOKENS["dope.dim"]))
        xa, xb = self.x_of(self.ruler.range_in), self.x_of(self.ruler.range_out)
        if xa > LABEL_W:
            p.fillRect(QRectF(LABEL_W, 0, xa - LABEL_W, h), shade)
        if xb < w:
            p.fillRect(QRectF(xb, 0, w - xb, h), shade)
        for m in getattr(self.ruler, "markers", []):  # markers run down the rows as faint lines
            x = self.x_of(float(m["frame"]))
            if LABEL_W <= x <= w:
                p.setPen(QPen(colour(str(TOKENS["dope.marker"])), 1, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(x, 0), QPointF(x, h))
        sel_c = colour(str(TOKENS[KEY_SEL]))
        self._ruler(p, w, lo, hi, dim)
        ppf = self.px_per_frame()
        base = LABEL_W - self.ruler.minimum() * ppf  # x = base + frame * ppf (x_of, inlined for big scenes)
        for i, row in enumerate(rows):
            y = RULER_H + i * ROW_H
            if i % 2:
                p.fillRect(QRectF(0, y, w, ROW_H), colour(str(TOKENS["dope.row.alt"])))
            kind, node, chan = row
            body = self.model.bodies.get(node)
            # the name column
            x0 = INDENT[kind] if body is not None or kind != "chan" else 24
            if kind == "chan":
                p.fillRect(QRectF(x0 - 8, y + 3, 3, ROW_H - 6), chan_colour(chan.replace(".r", ".") if body is not None else chan))
                n = len(self.model.channels[(node, chan)].keys)
                p.setPen(dim)
                p.drawText(QRectF(x0, y, LABEL_W - 36 - x0, ROW_H), Qt.AlignmentFlag.AlignVCenter, self.model.label(row))
                p.drawText(QRectF(LABEL_W - 40, y, 34, ROW_H), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, str(n))
            else:
                shut = self.model.key_of(row) not in self.model.open and not self.model.search
                arrow = "" if not self.model.opens(row) else ("▸ " if shut else "▾ ")
                p.setPen(text if kind in ("summary", "node") else dim)
                p.drawText(QRectF(x0, y, LABEL_W - 4 - x0, ROW_H), Qt.AlignmentFlag.AlignVCenter, arrow + self.model.label(row))
            if kind == "physics" and body is not None:
                self._physics(p, body, y, w)
                continue
            if body is not None:
                self._bands(p, row, body, y, w)
            # hold bars (channel rows), then the keys
            if kind == "chan":
                c = self.model.channels[(node, chan)]
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(colour(str(TOKENS["dope.hold"])))
                if chan.startswith(MUSCLE):
                    self._muscle(p, c, y, w)
                else:
                    for a, b in self.model.holds(c, lo, hi):
                        xa, xb = max(LABEL_W, self.x_of(a)), min(w, self.x_of(b))
                        if xb > xa:
                            p.drawRect(QRectF(xa, y + ROW_H / 2 - 2, xb - xa, 4))
            small = kind != "chan" and body is None
            last_x = -99.0
            marks = self.model.breakdowns(row)
            for f, interp, sel in self.model.keys_in(row, lo, hi):
                x = base + f * ppf
                if x < LABEL_W or (x - last_x < 3.0 and not sel):  # keys closer than a few pixels: draw one
                    continue
                last_x = x
                room = self.model.room(row, f) if body is not None else 1.0
                look = "breakdown" if f in marks else "" if room >= 1.0 else token_for(room)
                spr = self._sprite(interp, sel, small, sel_c, "" if look == "rig.room" else look)
                p.drawPixmap(QPointF(x - SPRITE / 2, y + ROW_H / 2 - SPRITE / 2), spr)
        if self._drag and self._drag.get("kind") in ("move", "copy", "scale"):  # where the dragged keys land
            p.setPen(QPen(sel_c, 1, Qt.PenStyle.DashLine))
            for f in self._landing():
                x = self.x_of(f)
                if x >= LABEL_W:
                    p.drawLine(QPointF(x, RULER_H), QPointF(x, h))
        # the playhead and its frame number
        x = self.x_of(self.ruler.value())
        if x >= LABEL_W:
            p.setPen(QPen(colour(str(TOKENS["accent"])), 1.5))
            p.drawLine(QPointF(x, 0), QPointF(x, h))
            tag = str(self.ruler.value())
            tw = p.fontMetrics().horizontalAdvance(tag) + 8
            r = QRectF(x - tw / 2, 1, tw, 13)
            p.fillRect(r, colour(str(TOKENS["accent"])))
            p.setPen(QColor("white"))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, tag)
        if self._drag and self._drag.get("kind") == "box":
            a, b = self._drag["start"], self._drag["at"]
            p.setPen(QPen(colour(str(TOKENS["dope.box.edge"])), 1, Qt.PenStyle.DashLine))
            p.setBrush(colour(str(TOKENS["dope.box.fill"])))
            p.drawRect(QRectF(a, b).normalized())
        p.end()

    def _landing(self) -> list[float]:
        """Frames the dragged keys would land on (at most 40 of them drawn)."""
        d = self._drag or {}
        fs = sorted({f for _n, _c, f in self.model.selected})[:40]
        if abs(d["at"] - d["from"]) * self.px_per_frame() < 2:
            return []
        if d["kind"] == "scale":
            pivot = float(self.ruler.value())
            a = d["from"] - pivot
            k = (d["at"] - pivot) / a if abs(a) > 1e-6 else 1.0
            fs = [pivot + (f - pivot) * k for f in fs]
        else:
            fs = [f + d["at"] - d["from"] for f in fs]
        return [float(round(f)) for f in fs] if self.snap else fs

    def _physics(self, p: QPainter, body: Body, y: float, w: int) -> None:
        """Where the body's weight moves as it could: a bar per stretch, its state in colour and in words."""
        for x in body.physics:
            xa, xb = max(LABEL_W, self.x_of(x["start"] - 0.5)), min(w, self.x_of(x["end"] + 0.5))
            if xb <= xa:
                continue
            c = colour(str(TOKENS[GHOST_TOKENS[x["state"]]]))
            p.setPen(Qt.PenStyle.NoPen)
            fill = QColor(c)
            fill.setAlphaF(0.35)
            p.setBrush(fill)
            r = QRectF(xa + 0.5, y + 3, max(1.0, xb - xa - 1), ROW_H - 6)
            p.drawRect(r)
            p.fillRect(QRectF(r.left(), r.bottom() - 2, r.width(), 2), c)
            words = NAMES["physics_says"][x["kind"]].format(state=x["label"])
            if x["state"] == "off":
                words += f" {round(100 * x['off'])} cm"
            fm = p.fontMetrics()
            for t in (words, x["label"]):  # what fits
                if fm.horizontalAdvance(t) + 6 <= r.width():
                    p.setPen(colour(str(TOKENS.get("text.value", TOKENS["text"]))))
                    p.drawText(r, Qt.AlignmentFlag.AlignCenter, t)
                    break

    def _bands(self, p: QPainter, row: Row, body: Body, y: float, w: int) -> None:
        """Frames that fill themselves in (a character's own row), and where a foot stands (its limb's row)."""
        kind, _node, what = row
        if kind == "node":
            token, spans, dy, dh = "dope.live", body.live, 1.5, 3.0
        elif kind == "group" and body.stands:
            joints = next((g["joints"] for g in body.limbs if g["name"] == what), [])
            token, spans, dy, dh = "dope.hold", [s for j in joints for s in body.stands.get(j, [])], ROW_H / 2 - 2, 4.0
        else:
            return
        c = colour(str(TOKENS[token]))
        for a, b in spans:
            xa, xb = max(LABEL_W, self.x_of(a)), min(w, self.x_of(b))
            if xb > xa:
                p.fillRect(QRectF(xa, y + (ROW_H - dy - dh if kind == "node" else dy), xb - xa, dh), c)

    def _muscle(self, p: QPainter, c: Channel, y: float, w: int) -> None:
        """A muscle's activation as a small curve: 0 at the row's foot, 1 at its head."""
        from ..core.animation import evaluate_keys

        step = max(4.0, (w - LABEL_W) / 200)
        pts = []
        x = float(LABEL_W)
        while x <= w:
            pts.append(QPointF(x, y + ROW_H - 3 - (ROW_H - 6) * float(evaluate_keys(c.keys, self.frame_at(x)))))
            x += step
        q = colour(str(TOKENS["rig.muscle"]))
        q.setAlphaF(0.6)
        p.setPen(QPen(q, 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolyline(QPolygonF(pts))

    def _ruler(self, p: QPainter, w: int, lo: float, hi: float, dim: QColor) -> None:
        """Frame numbers and ticks (a step that keeps numbers about 60 px apart), named markers as flags."""
        p.fillRect(QRectF(0, 0, w, RULER_H), colour(str(TOKENS["dope.ruler"])))
        ppf = self.px_per_frame()
        step = label_step(ppf, getattr(self.ruler, "fps", 24.0))  # numbered like the Timeline over it
        minor = minor_step(step)
        f = int(lo) - int(lo) % minor
        p.setPen(dim)
        while f <= hi + 1:
            x = self.x_of(f)
            if x >= LABEL_W:
                big = f % step == 0
                p.drawLine(QPointF(x, RULER_H - (8 if big else 4)), QPointF(x, RULER_H))
                if big:
                    p.drawText(QRectF(x + 2, 0, 50, RULER_H - 6), Qt.AlignmentFlag.AlignVCenter, str(f))
            f += minor
        for m in getattr(self.ruler, "markers", []):
            x = self.x_of(float(m["frame"]))
            if LABEL_W <= x <= w:
                p.setBrush(colour(str(TOKENS[KEY_SEL])))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawPolygon(QPolygonF([QPointF(x, RULER_H), QPointF(x - 4, RULER_H - 6), QPointF(x + 4, RULER_H - 6)]))
                p.setPen(dim)
                p.drawText(QRectF(x + 5, RULER_H - 14, 90, 12), Qt.AlignmentFlag.AlignVCenter, str(m.get("name", "")))

    def _sprite(self, interp: str, sel: bool, small: bool, sel_c: QColor, look: str = "") -> QPixmap:
        """One key's picture, drawn once per look and blitted (thousands of keys a frame)."""
        dpr = self.devicePixelRatioF()
        k = (interp, sel, small, dpr, look)
        spr = self._sprites.get(k)
        if spr is None:
            spr = QPixmap(int(SPRITE * dpr), int(SPRITE * dpr))
            spr.setDevicePixelRatio(dpr)
            spr.fill(Qt.GlobalColor.transparent)
            q = QPainter(spr)
            q.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            self._key(q, SPRITE / 2, SPRITE / 2, interp, sel, small, sel_c, look)
            q.end()
            self._sprites[k] = spr
        return spr

    @staticmethod
    def _key(p: QPainter, x: float, y: float, interp: str, sel: bool, small: bool, sel_c: QColor, look: str = "") -> None:
        """``look``: "breakdown" (small, hollow) or a colour token (a pose near or at a limit)."""
        if look == "breakdown":
            p.setPen(QPen(sel_c if sel else colour(str(TOKENS["dope.key"])), 1.4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolygon(QPolygonF([QPointF(x, y - 3.2), QPointF(x + 3.2, y), QPointF(x, y + 3.2), QPointF(x - 3.2, y)]))
            return
        r = 3.5 if small else 5.0
        fill = sel_c if sel else colour(str(TOKENS[look or ("dope.key.small" if small else "dope.key")]))
        p.setPen(QPen(colour(str(TOKENS["dope.key.edge"])), 1))
        p.setBrush(fill)
        if interp == "constant":
            p.drawRect(QRectF(x - r + 1, y - r + 1, 2 * r - 2, 2 * r - 2))
        elif interp == "ease":
            p.drawEllipse(QPointF(x, y), r - 0.5, r - 0.5)
        else:
            p.drawPolygon(QPolygonF([QPointF(x, y - r), QPointF(x + r, y), QPointF(x, y + r), QPointF(x - r, y)]))

    # -- mouse and keys -----------------------------------------------------------------------------
    def _send(self, edits: dict, **after) -> None:
        if not edits:
            if self.model.crowded:
                self.model.crowded = False
                self.on_refused(NAMES["crowded"])
            return
        self.model.after(edits, snap=self.snap, **after)
        self.on_keys(edits)
        self.update()
        self.on_changed()

    @property
    def _following(self) -> bool:
        return bool(self._drag and self._drag.get("follow"))

    @staticmethod
    def _typed_frames(d: dict) -> float | None:
        """The frames typed after G, None while there is no whole number yet."""
        try:
            return float(d.get("typed") or "")
        except ValueError:
            return None

    def _type(self, text: str) -> None:
        """A key typed while the keys follow the mouse: they move that many frames, wherever the mouse is."""
        d = self._drag
        if d is None:
            return
        t = d.get("typed", "")
        t = t[:-1] if text == "\b" else t.removeprefix("-") if text == "-" and t.startswith("-") else f"-{t}" if text == "-" else t + text.replace(",", ".")
        if t.count(".") < 2:
            d["typed"] = t
        n = self._typed_frames(d)
        d["at"] = d["from"] + n if n is not None else self.frame_at(self.mapFromGlobal(QCursor.pos()).x())
        self.on_typed(f"Move Keys {d['typed'] or '0'} frames   ·   Return keeps it, Esc puts them back" if d["typed"] else "")
        self.update()

    def _land(self, keep: bool) -> None:
        """The keys that follow the mouse stay where they are, or go back."""
        d, self._drag = self._drag, None
        if d is None:
            return
        self.on_typed("")
        n = self._typed_frames(d)
        df = n if n is not None else d["at"] - d["from"]
        if self.snap:
            df = float(round(df))
        if keep and abs(df) > 1e-6:
            self._shift(df, False)
        self.update()

    def mousePressEvent(self, e) -> None:
        if self._drag is not None and self._following:
            if self._typed_frames(self._drag) is None:
                self._drag["at"] = self.frame_at(e.position().x())
            self._land(e.button() == Qt.MouseButton.LeftButton)
            return
        pos = e.position()
        if pos.y() < RULER_H and pos.x() >= LABEL_W:  # the ruler: go to that frame
            self.on_seek(int(round(self.frame_at(pos.x()))))
            return
        add = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        row = self.row_at(pos.y())
        if row is not None and pos.x() < LABEL_W:
            if self.model.opens(row) and e.button() == Qt.MouseButton.LeftButton:  # the arrow (anywhere on the name)
                self.toggle(row)
            return
        hit = self.key_at(pos.x(), pos.y())
        if e.button() == Qt.MouseButton.RightButton:
            if hit is not None:
                if not self.model.keys_of(hit[0], {hit[1]}) <= self.model.selected:
                    self.model.select(*hit, False)
                self.update()
                self.on_changed()
                self.menu(*hit).popup(e.globalPosition().toPoint())
            return
        if e.button() != Qt.MouseButton.LeftButton:
            return
        if hit is not None:
            row, f = hit
            ids = self.model.keys_of(row, {f})
            if not (ids <= self.model.selected) or add:
                self.model.select(row, f, add)
            mods = e.modifiers()
            mode = "scale" if mods & Qt.KeyboardModifier.AltModifier else (
                "copy" if mods & Qt.KeyboardModifier.ControlModifier else "move")
            if row[1] in self.model.bodies and not add and mode != "scale":  # a pose: go and see it
                self.on_seek(int(round(f)))
            self._drag = {"kind": mode, "from": self.frame_at(pos.x()), "at": self.frame_at(pos.x()),
                          "x0": pos.x()}
        else:
            if not add:
                self.model.selected = set()
            self._drag = {"kind": "box", "start": pos, "at": pos, "add": add}
        self.update()
        self.on_changed()

    def mouseMoveEvent(self, e) -> None:
        pos = e.position()
        if not self._drag:
            hit = self.key_at(pos.x(), pos.y())
            if hit is not None:
                QToolTip.showText(e.globalPosition().toPoint(), self.tip(*hit), self)
            elif QToolTip.isVisible():
                QToolTip.hideText()
            return
        if self._drag["kind"] == "box":
            self._drag["at"] = pos
        elif self._typed_frames(self._drag) is None:
            self._drag["at"] = self.frame_at(pos.x())
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        d, self._drag = self._drag, None
        if not d:
            return
        if d["kind"] == "box":
            r = QRectF(d["start"], d["at"]).normalized()
            if r.width() < 3 and r.height() < 3:
                self.update()
                return
            rows = [row for i, row in enumerate(self.visible_rows())
                    if r.top() < RULER_H + (i + 1) * ROW_H and r.bottom() > RULER_H + i * ROW_H]
            self.model.box(rows, self.frame_at(r.left()), self.frame_at(r.right()), d["add"])
            self.update()
            self.on_changed()
        elif d["kind"] in ("move", "copy"):
            df = d["at"] - d["from"]
            if self.snap:
                df = float(round(df))
            if abs(df) > 1e-6:
                self._shift(df, d["kind"] == "copy")
            self.update()
        else:  # scale round the playhead, by how far the drag went
            pivot = float(self.ruler.value())
            a, b = d["from"] - pivot, d["at"] - pivot
            if abs(a) > 1e-6 and abs(b - a) > 1e-6:
                self.scale(b / a)

    def scale(self, factor: float) -> None:
        pivot = float(self.ruler.value())
        self._send(self.model.scale(factor, pivot, self.snap), factor=factor, pivot=pivot)

    def move_keys(self, df: float) -> None:
        self._shift(df, False)

    def _shift(self, df: float, copy: bool) -> None:
        sel = self.model.selected
        if any(n in self.model.bodies and f + df < 0 for n, _c, f in sel):  # a character's keys start at frame 0
            df = -min(f for n, _c, f in sel if n in self.model.bodies)
            if abs(df) < 1e-6:
                return
        poses = {round(f) for n, _c, f in sel if n in self.model.bodies}
        self._send(self.model.copy(df, self.snap) if copy else self.model.move(df, self.snap), df=df)
        if len(poses) == 1:  # one pose moved: the playhead stays on it
            self.on_seek(int(round(poses.pop() + df)))

    def to_playhead(self, frame: float, copy: bool) -> None:
        """The selected keys move (or are copied) so that the one at ``frame`` lands on the playhead."""
        df = float(self.ruler.value()) - frame
        if abs(df) > 1e-6:
            self._shift(df, copy)

    def mark(self, kind: str | None) -> None:
        self._send(self.model.mark(kind))

    def toggle(self, row: Row) -> None:
        """Open or close an object, a character, a limb or a joint."""
        self.model.open ^= {self.model.key_of(row)}
        self.row_scroll = max(0, min(self.row_scroll, len(self.model.rows()) - self.rows_fit()))
        self.resized()
        rows = self.model.rows()
        if self.model.key_of(row) in self.model.open and row in rows[:-1]:
            self.show_row(rows[rows.index(row) + 1])  # what just opened is in sight
        self.update()

    def menu(self, row: Row, frame: float) -> QMenu:
        """What can be done with the selected keys, from the key right-clicked."""
        m = QMenu(self)
        n = len({f for _n, _c, f in self.model.selected})
        m.addAction(NAMES["delete"] if n <= 1 else NAMES["delete_many"].format(n=n), self.delete_selected)
        m.addAction(NAMES["move_here"], lambda: self.to_playhead(frame, False))
        m.addAction(NAMES["copy_here"], lambda: self.to_playhead(frame, True))
        if row[0] == "node" and row[1] in self.model.bodies:
            m.addAction(NAMES["mirror_here"], lambda: self.on_mirror(row[1], frame, float(self.ruler.value())))
        m.addSeparator()
        if frame in self.model.breakdowns(row):
            m.addAction(NAMES["as_key"], lambda: self.mark(None))
        else:
            m.addAction(NAMES["as_breakdown"], lambda: self.mark("breakdown"))
        sub = m.addMenu(NAMES["interp"])
        for name in INTERPS:
            sub.addAction(name.capitalize(), lambda i=name: self.set_interp(i))
        self.fill_clean(m)
        m.addSeparator()
        m.addAction(NAMES["select_all"], self.select_all)
        return m

    def select_all(self) -> None:
        self.model.select_all()
        self.update()
        self.on_changed()

    def tip(self, row: Row, frame: float) -> str:
        """What a key is, in words."""
        kind, node, what = row
        body = self.model.bodies.get(node)
        text = f"Frame {frame:g} · {self.model.label(row)}"
        if frame in self.model.breakdowns(row):
            text += f" · {NAMES['breakdown']}"
        if kind == "chan":
            v = next((k[1] for k in self.model.channels[(node, what)].keys if k[0] == frame), None)
            return text if v is None or what.startswith(JOINT) else text + (f" · {round(100 * v)}% on" if what.startswith(MUSCLE) else f" · {v:.4g}")
        room = self.model.room(row, frame)
        if body is not None and room < 1.0:
            text += f" · {max(0, round(100 * room))}% room"
            k = body.room[round(frame, 3)]
            if kind == "node" and k.get("tightest"):
                text += f" ({nice(k['tightest'])}{', ' + k['why'] if k.get('why') else ''})"
        return text

    def set_interp(self, interp: str) -> None:
        self._send(self.model.set_interp(interp))

    def delete_selected(self) -> None:
        edits = self.model.delete()
        if edits:
            self.model.selected = set()
            self.on_keys(edits)
            self.update()
            self.on_changed()

    def mouseDoubleClickEvent(self, e) -> None:
        hit = self.key_at(e.position().x(), e.position().y())
        if hit is not None:
            self.on_seek(int(round(hit[1])))

    def event(self, e) -> bool:
        # Delete, G and S on selected keys are the keys', not the selected object's (the window's shortcuts)
        if e.type() == QEvent.Type.ShortcutOverride and self._following and self._types(e):
            e.accept()
            return True
        if e.type() == QEvent.Type.ShortcutOverride and not e.modifiers() and (  # (with none selected they do nothing here)
                e.key() in (*DELETE_KEYS, Qt.Key.Key_G, Qt.Key.Key_S)
                or self._following and e.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter)):
            e.accept()
            return True
        return super().event(e)

    @staticmethod
    def _types(e) -> bool:
        return e.key() == Qt.Key.Key_Backspace or bool(e.text()) and e.text() in "0123456789.,-"

    def keyPressEvent(self, e) -> None:
        k = e.key()
        if self._following and k in (Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._land(k != Qt.Key.Key_Escape)
        elif self._following and self._types(e):
            self._type("\b" if k == Qt.Key.Key_Backspace else e.text())
        elif k == Qt.Key.Key_G and self.model.selected and not self._drag:  # they follow the mouse until a click, as in Blender
            at = self.frame_at(self.mapFromGlobal(QCursor.pos()).x())
            self._drag = {"kind": "move", "from": at, "at": at, "follow": True}
            self.update()
        elif k in DELETE_KEYS:
            self.delete_selected()
        elif k == Qt.Key.Key_A and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.select_all()
        elif k in (Qt.Key.Key_G, Qt.Key.Key_S) and not self.model.selected and not e.modifiers():
            tell = getattr(self.window(), "notice", None)
            if tell is not None:
                tell("Select keys first: click a diamond, or drag a box round several", 4000)
        elif k == Qt.Key.Key_S and self.model.selected:
            self.scale(2.0 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 0.5)
        elif k in (Qt.Key.Key_Left, Qt.Key.Key_Right) and self.model.selected:
            self.move_keys(-1.0 if k == Qt.Key.Key_Left else 1.0)
        else:
            super().keyPressEvent(e)

    def wheelEvent(self, e) -> None:
        n = len(self.model.rows())
        step = -1 if e.angleDelta().y() > 0 else 1
        self.row_scroll = max(0, min(self.row_scroll + step, max(0, n - self.rows_fit())))
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(LABEL_W * 3, self.wanted_height())

    def minimumSizeHint(self) -> QSize:
        return QSize(LABEL_W, RULER_H + ROW_H * 2)

    def resized(self) -> None:  # the window sets this: the Timeline strip follows the rows
        self.updateGeometry()


class SceneDopePanel(QWidget):
    """The tool row over the sheet: Search, Only selected, Snap, Interpolation, and the selected keys' count."""

    def __init__(self, ruler, on_keys, on_seek, parent=None):
        super().__init__(parent)
        self.setObjectName("sceneDopePanel")
        self.sheet = SceneDopeSheet(ruler, on_keys, on_seek, self)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        tools = QHBoxLayout()
        tools.setContentsMargins(4, 0, 4, 0)
        self.search = QLineEdit()
        self.search.setObjectName("dopeSearch")
        self.search.setPlaceholderText(NAMES["search"])
        self.search.setToolTip(NAMES["search_tip"])
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(LABEL_W - 8)
        self.search.textChanged.connect(self._search)
        title = QLabel("Dope Sheet")
        title.setObjectName("editorTitle")
        tools.addWidget(title)
        tools.addWidget(self.search)
        self.only_btn = QToolButton()
        self.only_btn.setText("Only Show Selected")
        self.only_btn.setCheckable(True)
        self.only_btn.setObjectName("dopeOnlySelected")
        self.only_btn.setToolTip("Show the selected node's keys alone")
        self.snap_btn = QToolButton()
        self.snap_btn.setText("Snap")
        self.snap_btn.setCheckable(True)
        self.snap_btn.setChecked(True)
        self.snap_btn.setObjectName("dopeSnap")
        self.snap_btn.setToolTip("Moved and scaled keys land on whole frames")
        self.interp_btn = QToolButton()
        self.interp_btn.setText("Interpolation")
        self.interp_btn.setObjectName("dopeInterp")
        self.interp_btn.setToolTip("How the curve leaves the selected keys")
        self.interp_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.interp_btn)
        for name in INTERPS:
            menu.addAction(name.capitalize(), lambda n=name: self.sheet.set_interp(n))
        self.interp_btn.setMenu(menu)
        self.status = QLabel("")
        self.status.setObjectName("dopeStatus")
        for wdg in (self.only_btn, self.snap_btn, self.interp_btn):
            # the Stage writes tool words in caps, wider than Qt's hint for the word as typed (real-app shot, B9)
            f = wdg.font()
            f.setBold(True)
            from PySide6.QtGui import QFontMetrics

            wdg.setMinimumWidth(QFontMetrics(f).horizontalAdvance(wdg.text()) + 40)
            tools.addWidget(wdg)
        tools.addStretch(1)
        tools.addWidget(self.status)
        lay.addLayout(tools)
        lay.addWidget(self.sheet, 1)
        self.selected_node: str | None = None
        self.only_btn.toggled.connect(self._only)
        self.snap_btn.toggled.connect(lambda on: setattr(self.sheet, "snap", on))
        self.sheet.on_changed = self._count
        self._count()

    def _only(self, on: bool) -> None:
        self.sheet.model.only = self.selected_node if on else None
        self.sheet.resized()
        self.sheet.update()

    def _search(self, text: str) -> None:
        self.sheet.model.search = text
        self.sheet.row_scroll = 0
        self.sheet.resized()
        self.sheet.update()

    def set_graph(self, nodes: dict, selected: str | None, bodies: dict[str, Body] | None = None) -> None:
        """Show the keys of ``nodes`` and of the characters; a character just selected opens."""
        bodies = bodies or {}
        if selected in bodies and selected != self.selected_node:
            self.sheet.model.open.add(selected)
        self.selected_node = selected if selected in nodes or selected in bodies else None
        self.sheet.model.set_graph(nodes, bodies)
        if self.only_btn.isChecked():
            self.sheet.model.only = self.selected_node
        self.sheet.resized()
        self.setVisible(self.has_keys() and not self.closed)
        self.sheet.update()
        self._count()

    closed = False  # by hand, from the Window menu

    def has_keys(self) -> bool:
        """Whether there is anything to show: keys, or a character to key."""
        m = self.sheet.model
        return bool(m.channels) or self.selected_node in m.bodies

    def _count(self) -> None:
        m = self.sheet.model
        n = len({(o, f) if o in m.bodies else (o, c, f) for o, c, f in m.selected})  # a pose counts once
        hint = NAMES["empty"] if self.selected_node in m.bodies and not m._of(self.selected_node) else ""
        self.status.setText(f"{n} key{'s' if n != 1 else ''} selected" if n else hint)
        self.interp_btn.setEnabled(n > 0)

    def wanted_height(self) -> int:
        return self.sheet.wanted_height() + 26 if not self.isHidden() else 0


__all__ = ["Body", "DopeModel", "SceneDopePanel", "SceneDopeSheet", "chan_colour"]
