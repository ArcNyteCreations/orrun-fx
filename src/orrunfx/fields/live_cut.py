# SPDX-License-Identifier: GPL-3.0-or-later
"""The live cutter (docs/plans/live-cutter.md): a shape drawn on a face that stays live until it is confirmed.

``LiveCut`` is the state and the keys, with no window in it: the viewport gives it rays, drags and letters, agents and
tests call the same methods. ``put`` writes it into a graph, for the preview (on a copy) and for the command alike, so
what you see while dragging is what you get."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from . import cutter as CT
from .model import FieldError

MODES = ("cut", "slice", "inset", "join", "make")
CUTS = ("cut", "slice", "inset")  # X goes round these
PAST = {"cut": "join", "slice": "join", "join": "cut"}  # what the depth makes on the other side of the face
DRIVES = ("depth", "corner", "cap", "wall", "step", "turn", "move", "top", "raise")  # what the mouse is changing
STYLE = ("turn", "corner", "corner_style", "cap", "cap_style", "wall", "copies", "count", "step", "ring_at", "mirror",
         "mirror_at")  # fmt: skip
OUTLINE = ("shape", "sides", "points")


def _v3(v) -> np.ndarray:
    return np.asarray(v, np.float64).reshape(3)


def unit_points(p: dict) -> list:
    """A cutter's outline as points in a box one wide and one high, to draw again at any size."""
    from ..core.field_nodes import outline_points

    pts = CT.base_points(p, outline_points)
    if pts is None:
        a = 2 * np.pi * np.arange(96) / 96
        pts = np.stack([np.cos(a), np.sin(a)], 1)
    lo, hi = pts.min(0), pts.max(0)
    return ((pts - 0.5 * (lo + hi)) / (hi - lo)).tolist()


class LiveCut:
    """One cutter being drawn or edited. ``at`` is the outline's centre on the face, ``R`` the face's frame (X, Y in it,
    Z out of the part)."""

    def __init__(self, node: str, at, R, params: dict, depth: float, mode: str = "cut", lift: float = 0.0,
                 inset_width: float = 0.0015, cutter: str | None = None):
        self.node, self.cutter = node, cutter
        self.at, self.R = _v3(at).copy(), np.asarray(R, np.float64)
        self.p: dict[str, Any] = {**{k: params[k] for k in OUTLINE if k in params}, "size": [float(v) for v in params["size"]],
                  "corner_radius": float(params.get("corner_radius", 0.0)),
                  **{k: params.get(k, CT.DEFAULTS[k]) for k in STYLE}}  # fmt: skip
        r = self.p["corner_radius"]
        if r > 0:  # version 1's one size for every edge: from here on it is the corners' and the floor's
            for k in ("corner", "cap"):
                if not self.p[k]:
                    self.p[k], self.p[f"{k}_style"] = r, "round"
            self.p["corner_radius"] = 0.0
        self.depth, self.mode, self.lift, self.inset_width = float(depth), mode, float(lift), float(inset_width)
        self.low = self.lift  # how far it always stands past the face, so the cut opens cleanly
        self.drive = "depth"
        self.chosen = mode  # the mode asked for; pulling past the face shows another without choosing it
        self._from: dict = {}

    # -- making one ------------------------------------------------------------------------------------------------
    @classmethod
    def drawn(cls, node: str, got: dict, style: dict | None = None, inset_width: float = 0.0015) -> LiveCut:
        """From what ``gestures.draw_cut`` answers for the drag."""
        p, face = got["params"], got["frame"]
        R = np.stack([face["x"], face["y"], face["normal"]], 1)
        cut = cls(node, got["at"], R, {**p, **(style or {}), "turn": p.get("turn", 0.0)}, got["depth"], got["mode"],
                  got["lift"], inset_width)
        cut._about(face)
        return cut

    @classmethod
    def opened(cls, graph: dict, cutter: str, extent: float = 0.0) -> LiveCut:
        """An existing cutter (a Field Outline node), live again. ``extent``: the longest side of the part it was drawn
        on, which tells how far a cutter from before version 2 stands past the face."""
        from splatchar.model import sdf

        n = graph["nodes"].get(cutter)
        if n is None or n["type"] != "field_outline":
            raise FieldError(f"{cutter!r} is not a drawn cutter (a Field Outline node)")
        if n.get("anim") or n.get("expr"):
            raise FieldError(f"{cutter!r} has keyframes or expressions: change those in the Lens")
        p: dict[str, Any] = {**CT.DEFAULTS, **n["params"]}
        user, mode = _use(graph, cutter)
        t, proud = float(p["size"][2]), float(p["proud"])
        if mode == "inset":  # its wall goes twice as deep as the line
            proud = max(t - 2.0 * float(graph["nodes"][user]["params"]["depth"]), 0.0)
        elif not proud and mode != "make":
            proud = min(0.01 * extent, 0.5 * t)
        if proud >= t:  # made thinner by hand than it stands out
            proud = 0.5 * t
        R = sdf.rotation_matrix(p["rotation"])
        out = -1.0 if mode in ("join", "make") else 1.0
        at = _v3(p["center"]) + out * (0.5 * t - proud) * R[:, 2]
        depth, width = t - proud, 0.0015
        if mode == "inset":
            gp = graph["nodes"][user]["params"]
            depth, width = float(gp["depth"]), 2.0 * float(gp["width"])
        cut = cls(user, at, R, p, depth, mode, proud, width, cutter)
        if extent > 0 and mode in CUTS:  # more than a new cutter's: its top was raised
            cut.low = min(proud, 0.01 * extent)
        return cut

    # -- what it is now --------------------------------------------------------------------------------------------
    def fitted(self, name: str) -> float:
        """``corner`` or ``cap`` as wide as there is room for now: they come back when the cut grows again."""
        w, h = self.p["size"][:2]
        if name == "cap":
            return min(self.p["cap"], self.depth, 0.49 * min(w, h))
        if self.p["corner"] <= 0:
            return 0.0
        from ..core.field_nodes import outline_points

        pts = CT.base_points(self.p, outline_points)
        return 0.0 if pts is None else min(self.p["corner"], CT.corner_limit(pts, self.p["corner_style"]))

    def params(self) -> dict:
        """The Field Outline node's parameters."""
        from splatchar.model.gesture import _euler_xyz

        lift = self.low if self.mode in ("join", "make") else self.lift  # a raised top is a pocket's, not a boss's root
        t = self.depth + lift
        lo = -lift if self.mode in ("join", "make") else -self.depth
        if self.mode == "inset":  # only its wall marks the line: it reaches well under the face
            lo, t = -2.0 * self.depth, 2.0 * self.depth + lift
        elif self.mode == "make":
            lo, t = 0.0, self.depth
        p = {**self.p, "corner": self.fitted("corner"), "cap": self.fitted("cap"),
             "size": [self.p["size"][0], self.p["size"][1], t], "proud": 0.0 if self.mode == "make" else lift,
             "cap_end": "top" if self.mode in ("join", "make") else "bottom",
             "center": [float(v) for v in self.at + (lo + 0.5 * t) * self.R[:, 2]], "rotation": _euler_xyz(self.R)}
        if self.mode == "inset":
            p["cap"] = 0.0
        return p

    def outlines(self) -> list[np.ndarray]:
        """The outline of every copy on the face, in the world, for the viewport to draw."""
        from ..core.field_nodes import outline_points

        p = self.p
        pts = CT.base_points(p, outline_points)
        if pts is None:
            a = 2 * np.pi * np.arange(64) / 64
            pts = 0.5 * p["size"][0] * np.stack([np.cos(a), np.sin(a)], 1)
        elif p["corner"] > 0 and p["corner_style"] == "flat":
            pts = CT.cut_corners(pts, p["corner"])
        elif p["corner"] > 0:
            r = min(p["corner"], CT.corner_limit(pts, "round"))
            core, n = CT.inset(pts, r), len(pts)
            ring = []
            for i in range(n):
                e0, e1 = pts[i] - pts[i - 1], pts[(i + 1) % n] - pts[i]
                a0, a1 = np.arctan2(-e0[0], e0[1]), np.arctan2(-e1[0], e1[1])
                sweep = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
                for a in a0 + sweep * np.linspace(0, 1, 2 + int(abs(sweep) / 0.2)):
                    ring.append(core[i] + r * np.array([np.cos(a), np.sin(a)]))
            pts = np.array(ring)
        out = []
        for move, turn, flip in CT.places(p):
            q = pts * [-1.0, 1.0] if flip else pts
            a = np.radians(turn)
            q = q @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + move[:2]
            out.append(self.at + q @ self.R[:, :2].T + move[2] * self.R[:, 2])
        return out

    def text(self) -> str:
        """The live tag beside the cursor."""
        p, mm = self.p, lambda v: f"{1000 * v:.1f}"
        w, h = p["size"][:2]
        shape = f"⌀ {mm(w)}" if p["shape"] in ("circle", "ngon") else f"{mm(w)} × {mm(h)}"
        rows = [f"{self.mode.title()} {p['shape']}", f"{shape} × {mm(self.depth)} mm"]
        for k, word in (("corner", "Corners"), ("cap", "Floor")):
            if p[k] > 0 or self.drive == k:
                rows.append(f"{word} {p[k + '_style']} {mm(self.fitted(k))} mm")
        if self.drive == "top" or (self.lift > 1.01 * self.low and self.mode in CUTS):
            rows.append(f"Top {mm(self.lift)} mm above the face")
        if p["wall"] > 0 or self.drive == "wall":
            rows.append(f"Wall {mm(p['wall'])} mm")
        if p["copies"] != "none":
            rows.append(f"{p['count']} in a {p['copies']}"
                        + (f", {mm(np.linalg.norm(p['step']))} mm apart" if p["copies"] == "line" else ""))
        if p["mirror"] != "none":
            rows.append(f"Mirror {p['mirror'].upper()}")
        if p["turn"]:
            rows.append(f"Turned {p['turn']:.1f}°")
        return "\n".join(rows)

    # -- the mouse -------------------------------------------------------------------------------------------------
    def grab(self, drive: str) -> None:
        """The mouse changes ``drive`` from here on, starting at what it is now."""
        if drive not in DRIVES:
            raise ValueError(f"drive must be one of {DRIVES}")
        self.drive = drive
        self._from = {"depth": self.depth, "mode": self.mode, "lift": self.lift, "at": self.at.copy(),
                      **json.loads(json.dumps(self.p))}

    def drag(self, along: float, across, fine: bool = False, snap: bool = False) -> None:
        """Since ``grab`` the mouse went ``along`` metres deeper (higher, if it was a boss then; for the top and the
        whole cutter always up, out of the part) and ``across`` (x, y) metres over the face. ``fine`` takes a tenth, ``snap`` goes in whole millimetres (5 for places, 15 degrees)."""
        if not self._from:
            self.grab(self.drive)
        f, k = self._from, 0.1 if fine else 1.0
        x, y = (float(v) * k for v in across)

        def whole(v, by):
            return round(v / by) * by if snap else v

        if self.drive == "depth":
            d = whole(f["depth"] + k * float(along), 1e-3)
            over = None if self.cutter and f["mode"] == "slice" else PAST.get(f["mode"])
            # pulled out past the face a pocket is a boss, and a boss pushed in is a pocket
            if f["mode"] == "join" and self.chosen in CUTS:  # grabbed again out there: back to the cut it was
                over = self.chosen
            self.mode = over if d < 0 and over else f["mode"]
            self.depth = float(max(abs(d) if over else d, 1e-4))
        elif self.drive == "top":
            self.lift = float(np.clip(whole(f["lift"] + k * float(along), 1e-3), self.low, 100.0))
        elif self.drive == "raise":  # the whole cutter, off the face or into the part
            self.at = f["at"] + whole(k * float(along), 1e-3) * self.R[:, 2]
        elif self.drive in ("corner", "cap", "wall"):
            w, h = self.p["size"][:2]
            top = self.depth if self.drive == "cap" else 0.5 * min(w, h)
            self.p[self.drive] = float(np.clip(whole(f[self.drive] + 0.5 * k * (x - y if abs(x) > abs(y) else x + y),
                                                     1e-3), 0.0, top))  # fmt: skip
        elif self.drive == "step":
            s = np.array(f["step"]) + [x, y, 0.0]
            s[:2] = [whole(v, 5e-3) for v in s[:2]]
            self.p["step"] = [float(v) for v in s]
        elif self.drive == "turn":
            turn = f["turn"] + 360.0 * x / max(2.0 * max(self.p["size"][:2]), 1e-6)
            self.p["turn"] = float((whole(turn, 15.0) + 180.0) % 360.0 - 180.0)
        else:
            m = np.array([whole(x, 5e-3), whole(y, 5e-3)])
            self.at = f["at"] + self.R[:, :2] @ m
            for name in ("ring_at", "mirror_at"):  # they stay where they are on the part
                self.p[name] = [float(f[name][0] - m[0]), float(f[name][1] - m[1]), float(f[name][2])]

    def wheel(self, by: int) -> bool:
        """The wheel changes the count of copies, or an n-gon's sides."""
        if self.p["copies"] != "none":
            self.p["count"] = int(np.clip(int(self.p["count"]) + by, 2, CT.MAX_COPIES))
        elif self.p["shape"] == "ngon":
            self.p["sides"] = int(np.clip(int(self.p["sides"]) + by, 3, 64))
        else:
            return False
        return True

    # -- the keys --------------------------------------------------------------------------------------------------
    KEYS = "XJABQCTVRGEOZ12"

    def key(self, k: str) -> bool:
        """One letter of the live cutter; False when it is not one of its keys."""
        p = self.p
        w, h = p["size"][:2]
        if k == "X":
            self._mode(CUTS[(CUTS.index(self.mode) + 1) % 3] if self.mode in CUTS else "cut")
        elif k in ("J", "A"):
            self._mode({"J": "join", "A": "make"}[k])
        elif k in ("B", "Q", "T"):  # on with a size you can see, or off again when the mouse already has it
            name = {"B": "corner", "Q": "cap", "T": "wall"}[k]
            if name == "corner" and p["shape"] == "circle":
                name = "cap"
            if self.drive == name:
                p[name] = 0.0
                self.grab("depth")
            else:
                p[name] = p[name] or 0.1 * min(w, h, self.depth if name == "cap" else w)
                self.grab(name)
        elif k == "C":
            both = [n for n in ("corner", "cap") if p[n] > 0]
            for n in ([self.drive] if self.drive in ("corner", "cap") else both):
                p[f"{n}_style"] = "round" if p[f"{n}_style"] == "flat" else "flat"
            if not both and self.drive not in ("corner", "cap"):
                p["corner_style"] = p["cap_style"] = "round" if p["corner_style"] == "flat" else "flat"
        elif k == "V":
            p["copies"] = {"none": "line", "line": "ring", "ring": "none"}[p["copies"]]
            if p["copies"] == "line":
                p["count"], p["step"] = max(int(p["count"]), 2), [1.5 * float(w), 0.0, 0.0]
            self.grab("step" if p["copies"] == "line" else "depth")
        elif k in ("1", "2"):
            on = set(p["mirror"].replace("none", "")) ^ {"xy"[int(k) - 1]}
            p["mirror"] = "".join(sorted(on)) or "none"
        elif k == "O" or (k == "E" and self.drive == "depth"):  # the other end: the top, off the face
            if self.mode not in CUTS:
                raise FieldError("a raised block's top is its height: E and the mouse set it")
            self.grab("top")
        elif k in ("R", "G", "E", "Z"):
            self.grab({"R": "turn", "G": "move", "E": "depth", "Z": "raise"}[k])
        else:
            return False
        return True

    def _mode(self, mode: str) -> None:
        if self.cutter is not None and mode != self.mode and not {mode, self.mode} <= {"cut", "join"}:
            raise FieldError("a reopened cutter can only switch between cut and join")
        self.mode = self.chosen = mode
        if self.drive == "top" and mode not in CUTS:  # a block's top is its height
            self.grab("depth")

    def again(self, node: str, f, face: dict) -> LiveCut:
        """The same cut as a new one, on ``node`` (its field is ``f``) with its middle where ``face``
        (``gestures.face_frame``) was hit."""
        R = np.stack([face["x"], face["y"], face["normal"]], 1)
        cut = LiveCut(node, face["point"], R, json.loads(json.dumps(self.p)), self.depth, self.mode, 0.0, self.inset_width)
        lo, hi = f.bounds()
        cut.low = 0.01 * float(np.max(np.asarray(hi) - np.asarray(lo)))  # this part's, as gestures.draw_cut has it
        cut.lift = cut.low + max(self.lift - self.low, 0.0)
        cut.chosen = self.chosen
        cut._about(face)
        return cut

    def state(self) -> tuple:
        """Everything a confirm would write, to tell whether anything was changed."""
        return self.mode, self.depth, json.dumps(self.params(), default=float, sort_keys=True)

    def _about(self, face: dict) -> None:
        """Copies in a ring and mirrors are about the middle of the part's face until told otherwise."""
        middle = self.R.T @ (_v3(face["grid_origin"]) - self.at)
        self.p["mirror_at"] = [float(middle[0]), float(middle[1]), 0.0]
        self.p["ring_at"] = [float(middle[0]), float(middle[1]), 0.0]

    def through(self, f) -> None:
        """Deep enough to leave the part on the other side."""
        lo, hi = (np.asarray(v, np.float64) for v in f.bounds())
        far = np.stack(np.meshgrid(*zip(lo, hi, strict=True), indexing="ij"), -1).reshape(-1, 3)
        self.depth = float(max(((self.at - far) @ self.R[:, 2]).max() + self.lift, 1e-4))

    # -- into the graph --------------------------------------------------------------------------------------------
    def put(self, g) -> dict:
        """Write the cutter into the graph ``g``: a new one after its part, or new values on the one it was opened
        from. Answers the nodes."""
        p = self.params()
        if self.cutter is None:
            return insert(g, self.node, p, self.mode, self.depth, self.inset_width)
        if g.nodes[self.cutter].get("version", 1) < 2:  # from an older scene: it takes the new node's settings
            g.upgrade_node(self.cutter)
        for k, v in p.items():
            g.set_param(self.cutter, k, v)
        n = g.nodes.get(self.node)
        if n is not None and n["type"] == "field_boolean" and self.mode in ("cut", "join"):
            want = "union" if self.mode == "join" else "subtract"
            if n["params"].get("mode") != want:
                rest = [lk for lk in g.links if lk["to"] == self.node and lk["in"] == "b" and lk["from"] != self.cutter]
                if rest:  # the other cutters in there stay as they are: this one moves to a boolean of its own
                    from .commands import _insert_after

                    g.disconnect(self.cutter, "field", self.node, "b")
                    b = g.add_node("field_boolean", g.unique_id(f"{self.node}_{self.mode}", numbered=True), {"mode": want})
                    _insert_after(g, self.node, b, "a")
                    g.connect(self.cutter, "field", b, "b")
                    return {"outline": self.cutter, "boolean": b}
                g.set_param(self.node, "mode", want)
        elif n is not None and n["type"] == "field_groove":
            g.set_param(self.node, "depth", self.depth)
        return {"outline": self.cutter, **({"boolean": self.node} if n is not None and n["type"] == "field_boolean" else {})}


def _use(graph: dict, cutter: str) -> tuple[str, str]:
    """(the node a cutter works in, its mode)."""
    # only where it is used as a cutter: a made part that is cut itself goes into a boolean's A
    links = [lk for lk in graph["links"] if lk["from"] == cutter and lk["in"] in ("b", "guide")]
    modes = {lk["to"]: graph["nodes"][lk["to"]] for lk in links}
    grooves = [k for k, n in modes.items() if n["type"] == "field_groove"]
    if grooves:
        return grooves[0], "inset"
    how = {n["params"].get("mode"): k for k, n in modes.items() if n["type"] == "field_boolean"}
    if "subtract" in how:
        return how["subtract"], "slice" if "intersect" in how else "cut"
    if "union" in how:
        return how["union"], "join"
    return cutter, "make"


def cutters(graph: dict, node: str | None = None) -> list[str]:
    """Every drawn cutter in what ``node`` (or the display) shows, the last one put in first."""
    out: list[str] = []
    todo, seen = [node or graph.get("display")], set()
    while todo:
        k = todo.pop(0)
        if k is None or k in seen or k not in graph["nodes"]:
            continue
        seen.add(k)
        ins = [lk for lk in graph["links"] if lk["to"] == k]
        out += [lk["from"] for lk in reversed(ins) if lk["in"] in ("b", "guide") and lk["from"] not in out
                and graph["nodes"][lk["from"]]["type"] == "field_outline"]
        todo += [lk["from"] for lk in ins if lk["in"] in ("a", "field")]
    return out


def last_cutter(graph: dict, node: str | None = None) -> str | None:
    """The drawn cutter nearest the end of what ``node`` (or the display) shows: the last one put in."""
    return next(iter(cutters(graph, node)), None)


def insert(g, node: str, params: dict, mode: str, depth: float, inset_width: float = 0.0015) -> dict:
    """A new cutter after ``node``: the Field Outline and what its mode needs. Wires and the display move along."""
    from .commands import _insert_after

    out: dict = {}
    o = g.add_node("field_outline", g.unique_id(f"{node}_{mode}", numbered=True), params)
    out["outline"] = o
    n = g.nodes[node]
    if mode == "make":
        return out
    if mode == "inset":
        gr = g.add_node("field_groove", g.unique_id(f"{node}_inset_line", numbered=True),
                        {"depth": float(depth), "width": 0.5 * float(inset_width)})
        _insert_after(g, node, gr, "field")
        g.connect(o, "field", gr, "guide")
        out["groove"] = gr
        return out
    want = "union" if mode == "join" else "subtract"
    if n["type"] == "field_boolean" and n["params"].get("mode") == want and mode != "slice":
        g.connect(o, "field", node, "b")
        out["boolean"] = node
        return out
    b = g.add_node("field_boolean", g.unique_id(f"{node}_{'join' if want == 'union' else 'cut'}", numbered=True),
                   {"mode": want})
    _insert_after(g, node, b, "a")
    g.connect(o, "field", b, "b")
    out["boolean"] = b
    if mode == "slice":  # the cut piece: what of the part lay inside the outline, as its own node
        piece = g.add_node("field_boolean", g.unique_id(f"{node}_piece", numbered=True), {"mode": "intersect"})
        g.connect(node, "field", piece, "a")
        g.connect(o, "field", piece, "b")
        out["piece"] = piece
    return out


__all__ = ["CUTS", "DRIVES", "MODES", "PAST", "STYLE", "LiveCut", "cutters", "insert", "last_cutter", "unit_points"]
