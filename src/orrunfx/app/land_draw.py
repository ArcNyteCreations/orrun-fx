# SPDX-License-Identifier: GPL-3.0-or-later
"""Drawing on the land: brush strokes, lines and spots on a map of the user's own, on a terrain's painted mask or on its
splines (docs/PLANTS.md "Your own map").

One :class:`Pen` holds what is being drawn on and with. The map card and the shot both hand it places on the ground, so a line
begun on the card can be finished in the shot. Every stroke or moved point is one ``land_draw`` command: one undo step."""

from __future__ import annotations

import copy
import hashlib
import json
import threading

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QToolButton, QVBoxLayout,
                               QWidget)

from ..render.node_look import NODE_TOKENS
from ..core.plant_commands import SCATTERS, last_of, map_picture, marks_of
from .draw_modes import DrawMode, _Box, _fit
from .sculpt_mode import col
from .stage import dialogs as DLG
from .widgets import RealSpinBox

TOOLS = (("move", "Move", "Move points and spots; pick one to change its own width and strength"), ("brush", "Brush", "Paint by hand"),
         ("line", "Line", "Click point after point; double-click or Enter ends the line"), ("spot", "Spot", "Press in the middle and drag out its size"),
         ("area", "Lasso", "Drag round an area to fill it; with Erase on, to cut it out"))  # fmt: skip
THINGS = {"move": ("Move", "Drag a scattered thing; pick one to scale it with Size, turn it with , and . , pin it with P or take it away with X"),
          "brush": ("Paint", "Paint more of these things; with Erase on, take them away"), "spot": ("Put one", "Stand one thing where you click")}  # fmt: skip
LAND = "@land"  # the target that is the ground itself: what the pen does to it is its ``hand``
LINES = {"river": ("River", "Draw it from its spring to its mouth; it winds, cuts banks and carries water by itself"),
         "range": ("Range", "Mountains rise along the line, and the rivers wear them into shape"),
         "valley": ("Valley", "A valley along the line, for the rivers to widen"),
         "coast": ("Coast", "The shoreline: the sea lies on the lower side of it, with cliffs and beaches")}  # fmt: skip
HANDS = {"raise": ("Raise", "Raise the land: Strength is how many meters"), "lower": ("Lower", "Lower the land: Strength is how many meters"),
         "smooth": ("Smooth", "Smooth out what is under the brush"), "flatten": ("Flatten", "Level the land to the height where the stroke begins"), **LINES,
         "rock": ("Rock", "Paint bare rock"), "scree": ("Scree", "Paint broken stone"), "dirt": ("Dirt", "Paint earth"), "grass": ("Grass", "Paint grass"),
         "sand": ("Sand", "Paint sand"), "snow": ("Snow", "Lay snow with real depth")}  # fmt: skip
# size as a share of how wide the land is, strength (metres for the first two and the range and valley: a share of the size), softness
FIRST = {"raise": (0.035, 0.25, 0.8), "lower": (0.035, 0.25, 0.8), "smooth": (0.03, 0.7, 0.8), "flatten": (0.03, 1.0, 0.5), "river": (0.005, 1.0, 0.5), "range": (0.05, 1.2, 0.5),
         "valley": (0.04, 0.3, 0.5), "coast": (0.005, 1.0, 0.5)}  # fmt: skip
IN_METRES = ("raise", "lower", "range", "valley")
LAND_NOTE = "Land · B brush · L line · O spot · A lasso · V move · E erase · [ ] size · X delete · Enter ends a line · Tab: Object"
PICTURE = 193  # samples across the map's picture
OUTLINE = 6000  # points drawn of all the outlines on a map
HEIGHTS = 129  # and across the ground's heights in the shot


def targets(graph: dict) -> list[tuple[str, str, str]]:
    """What can be drawn on: (node, its name, "map", "mask", "spline" or "things": what is scattered)."""
    out = [(LAND, "The land", "land")] if on_land(graph) else []
    for k, n in (graph or {}).get("nodes", {}).items():
        if n["type"] == "own_map":
            out.append((k, str(n["params"].get("name") or k), "map"))
        elif n["type"] == "terrain_mask" and n["params"].get("source") == "paint":
            out.append((k, k, "mask"))
        elif n["type"] == "terrain_spline" or n["type"] == "terrain_river" and n["params"].get("source", "drawn") == "drawn" or n["type"] == "terrain_sea" and n["params"].get("coast"):
            out.append((k, k, "spline"))
        elif n["type"] in SCATTERS:
            p = n["params"]
            out.append((k, str(p.get("kind", "broadleaf forest") if n["type"] == "plant_community" else p.get("name") or k), "things"))
    return out


def on_land(graph: dict | None) -> bool:
    from ..terrain.watch import shown_node

    return shown_node(graph or {}) is not None


def line_of(node: dict) -> str:
    """The setting that holds a node's drawn line."""
    return "coast" if node["type"] == "terrain_sea" else "points"


def spline_points(text: str) -> list[list[float]]:
    out = []
    for q in str(text or "").split(";"):
        try:
            v = [float(x) for x in q.replace(",", " ").split()]
        except ValueError:
            continue
        if len(v) >= 2:
            out.append(v[:2])
    return out


def middle(m: dict) -> np.ndarray:
    """Where an area's handle stands: the middle of its longest ring."""
    return np.asarray(max(m["rings"], key=len), float).mean(0)


class Pen(QObject):
    """``graph_of()`` gives the scene's graph, ``send(command, **args)`` queues a command."""

    changed = Signal()

    def __init__(self, graph_of, send, parent=None):
        super().__init__(parent)
        self.graph_of, self.send = graph_of, send
        self.target: str | None = None
        self.tool = "brush"
        self.erase = False
        self.size, self.strength, self.soft = 10.0, 1.0, 0.5
        self.fade = 0.0  # metres over which a lasso's edge fades inwards
        self.step = 0.1  # metres between a lasso's points
        self.hand = "raise"  # what the pen does to the land itself (HANDS)
        self.hands: dict[str, tuple[float, float, float]] = {}  # each one's own size, strength and softness
        self.others = (self.size, self.strength, self.soft)  # ... and those of what is drawn on everything else
        self.land_width = lambda: 1000.0  # metres across the land
        self.sent: list[dict] = []  # strokes on the land the picture does not show yet
        self.stroke: list | None = None  # places of a brush stroke or a spot being drawn
        self.line: list | None = None  # a line being drawn, point by point
        self.picked: tuple[int, int] | None = None  # (mark, point)
        self.moving: dict | None = None  # {"mark": index, "to": the changed mark}
        self.things_of = lambda node: None  # -> (places (n, 3), ids, layers or None) of what a scatter shows now
        self.thing: dict | None = None  # the picked thing: {"id", "layer", "at", "scale"}

    # -- what is drawn on ---------------------------------------------------------------------------------------------
    def kind(self) -> str | None:
        return next((k for n, _name, k in targets(self.graph_of()) if n == self.target), None)

    def on(self) -> bool:
        return self.kind() is not None

    def set_target(self, node: str | None) -> None:
        if node == self.target:
            return
        self.end_line()
        if LAND in (node, self.target):  # metres of land and shares of a map are no measure for each other
            self._put_away()
            self.size, self.strength, self.soft = (self.hands.get(self.hand) or self._first(self.hand)) if node == LAND else self.others
        self.target, self.picked, self.stroke, self.moving, self.thing = node, None, None, None, None
        if self.tool not in self.tools():
            self.tool = self.tools()[0]
        self.changed.emit()

    def take(self, hand: str) -> None:
        """Take up a tool for the land itself."""
        if hand not in HANDS or not on_land(self.graph_of()):
            return
        self.end_line()
        self.cancel()
        self._put_away()
        self.target, self.hand, self.tool = LAND, hand, "line" if hand in LINES else "brush"
        self.size, self.strength, self.soft = self.hands.get(hand) or self._first(hand)
        self.changed.emit()

    def _put_away(self) -> None:
        """Keep the numbers of what was drawn with until now."""
        if self.target == LAND:
            self.hands[self.hand] = (self.size, self.strength, self.soft)
        else:
            self.others = (self.size, self.strength, self.soft)

    def _first(self, hand: str) -> tuple[float, float, float]:
        share, much, soft = FIRST.get(hand, (0.015, 1.0, 0.6))
        size = float(f"{share * self.land_width():.2g}")
        return size, float(f"{much * size:.2g}") if hand in IN_METRES else much, soft

    def _on_land(self, points: list) -> None:
        """Send a stroke on the land, and keep it in sight until the ground shows it."""
        more = {} if self.hand in ("river", "coast") else {"strength": self.strength}
        self.sent.append({"kind": "line" if self.hand in LINES else "brush", "points": points, "size": self.size, "width": self.size})
        self.send("terrain_draw", tool=self.hand, points=points, size=self.size, soft=self.soft, **more,
                  **({"erase": True} if self.erase and self.hand not in FIRST else {}))

    def seen(self) -> None:
        """The ground on the screen is the newest one."""
        if self.sent:
            self.sent = []
            self.changed.emit()

    def drew(self, node: str) -> None:
        """A line is in the scene: its points can be dragged now."""
        if self.target == LAND and self.hand in LINES and self.line is None and node in (self.graph_of() or {}).get("nodes", {}) and any(k == node and kind == "spline" for k, _n, kind in targets(self.graph_of())):
            self.set_target(node)
            self.set_tool("move")

    def tools(self) -> tuple[str, ...]:
        if self.kind() == "land":
            return ("line",) if self.hand in LINES else ("brush",)
        return {"mask": ("brush", "spot"), "spline": ("line", "move"), "things": ("move", "brush", "spot")}.get(self.kind(), ("brush", "line", "spot", "area", "move"))

    def set_tool(self, tool: str) -> None:
        if tool in self.tools():
            if tool != "line":
                self.end_line()
            self.tool = tool
            if tool != "move":
                self.picked = self.thing = None
            self.changed.emit()

    def marks(self) -> list[dict]:
        """The target's marks as they show now, with what is being moved or drawn."""
        n = (self.graph_of() or {}).get("nodes", {}).get(self.target)
        if n is None:
            return []
        if n["type"] == "own_map":
            out = [m for m in marks_of(n) if isinstance(m, dict)]
        elif n["type"] in ("terrain_spline", "terrain_river", "terrain_sea"):
            P = spline_points(n["params"].get(line_of(n)))
            out = [{"kind": "line", "points": P, "width": float(n["params"].get("width", 10.0))}] if len(P) > 1 else []
        else:
            out = []
        if self.moving is not None and self.moving["mark"] < len(out):
            out = [*out]
            out[self.moving["mark"]] = self.moving["to"]
        return out

    def handles(self) -> list[tuple[int, int, float, float]]:
        """Points that can be moved: (mark, point, x, y)."""
        out = []
        for i, m in enumerate(self.marks()):
            if m.get("kind") == "line":
                out += [(i, j, float(p[0]), float(p[1])) for j, p in enumerate(m.get("points") or [])]
            elif m.get("kind") == "spot":
                out.append((i, 0, float(m["at"][0]), float(m["at"][1])))
            elif m.get("kind") == "area" and m.get("rings"):
                out.append((i, 0, *middle(m).tolist()))
        return out

    # -- numbers ------------------------------------------------------------------------------------------------------
    def numbers(self) -> tuple[float, float, float]:
        """Size, strength and soft edge: of the picked point, else of what will be drawn next. A line's size is its width; a
        lasso has none, and its soft edge is in metres."""
        if self.thing is not None:
            return self.thing["scale"], self.strength, self.soft
        m = self._picked_mark()
        if m is None:
            return self.size, self.strength, self.fade if self.tool == "area" else self.soft
        f = lambda k, d: d if isinstance(m.get(k, d), dict) else float(m.get(k, d))  # noqa: E731 - animated numbers stay
        if m["kind"] == "spot":
            return f("size", 10.0), f("strength", 1.0), f("soft", 0.5)
        if m["kind"] == "area":
            return self.size, f("strength", 1.0), f("soft", 0.0)
        p = m["points"][self.picked[1] if self.picked else 0]
        own = [v if not isinstance(v, dict) else d for v, d in zip(p[2:], (0.0, 0.0, 0.0), strict=False)]
        rest = [f("width", 8.0), f("strength", 1.0), f("soft", 0.5)]
        a, b, c = (own + rest[len(own) :])[:3]
        return float(a), float(b), float(c)

    def _picked_mark(self) -> dict | None:
        if self.picked is None:
            return None
        M = self.marks()
        i, j = self.picked
        if i >= len(M) or (M[i].get("kind") == "line" and j >= len(M[i]["points"])) or M[i].get("kind") not in ("line", "spot", "area"):
            self.picked = None
            return None
        return M[i]

    def set_numbers(self, size: float, strength: float, soft: float) -> None:
        if self.thing is not None:  # Size is how large the picked thing is, 1 as it was when picked
            k = min(max(float(size), 0.01), 100.0) / self.thing["scale"]
            if abs(k - 1) > 1e-6:
                self.thing["scale"] *= k
                self._edit_thing("change", scale=k)
            return
        m = self._picked_mark()
        if m is None or self.picked is None:
            self.size, self.strength = float(size), float(strength)
            if self.tool == "area":
                self.fade = float(soft)
            else:
                self.soft = min(float(soft), 1.0)
            self.changed.emit()
            return
        m = copy.deepcopy(m)
        if self.kind() == "spline":
            m["width"] = float(size)
        elif m["kind"] == "area":
            m |= {"strength": float(strength), "soft": float(soft)}
        elif m["kind"] == "spot":
            m |= {"size": float(size), "strength": float(strength), "soft": float(soft)}
        else:
            j = self.picked[1]
            m["points"][j] = [*m["points"][j][:2], float(size), float(strength), float(soft)]
        self._put(self.picked[0], m)

    def _put(self, i: int, m: dict) -> None:
        """Replace mark ``i``; the picture shows it before the command is through."""
        self.moving = {"mark": i, "to": m}
        self.send("land_draw", on=self.target, mark=m, **({} if self.kind() != "map" else {"at": i}))
        self.changed.emit()

    def settled(self) -> None:
        """A command came back: the scene holds what was sent."""
        if self.stroke is None and self.moving is not None and not self.moving.get("held"):
            self.moving = None
        if self.target is not None and not self.on():
            self.target, self.line, self.picked, self.thing = None, None, None, None
        self.changed.emit()

    def metres(self) -> bool:
        """The soft edge is a width in metres, not a share: a lasso is held or an area picked."""
        m = self._picked_mark()
        return self.tool == "area" if m is None else m["kind"] == "area"

    # -- scattered things ---------------------------------------------------------------------------------------------
    def nearest(self, x: float, y: float, near: float) -> dict | None:
        """The scattered thing at a place, if one stands within ``near`` metres."""
        got = self.things_of(self.target)
        if got is None or not len(got[0]):
            return None
        P, ids, layers = got
        d = np.hypot(P[:, 0] - x, P[:, 1] - y)
        i = int(np.argmin(d))
        if d[i] > near:
            return None
        return {"id": int(ids[i]), "layer": "" if layers is None else str(layers[i]), "at": [float(P[i, 0]), float(P[i, 1])], "scale": 1.0}

    def _edit_thing(self, action: str, **args) -> None:
        t = self.thing
        if t is None:
            return
        self.send("scatter_edit", node=self.target, action=action, ids=[t["id"]], **({"layer": t["layer"]} if t["layer"] else {}), **args)
        self.changed.emit()

    def turn(self, degrees: float) -> None:
        if self.thing is not None:
            self._edit_thing("change", turn=degrees)

    def pin(self) -> None:
        """The picked thing stays where it is, whatever the settings do later."""
        if self.thing is not None:
            self._edit_thing("pin")
            self.thing = None
            self.changed.emit()

    # -- the pointer --------------------------------------------------------------------------------------------------
    def press(self, x: float, y: float, near: float) -> bool:
        """``near``: how many metres off still hits a point."""
        if not self.on():
            return False
        if self.kind() == "things" and self.tool == "move":
            self.thing = self.nearest(x, y, max(near, 0.3))
            if self.thing is not None:
                self.thing["held"] = [x - self.thing["at"][0], y - self.thing["at"][1]]
            self.changed.emit()
            return self.thing is not None
        if self.tool == "move":
            H = self.handles()
            d = [np.hypot(h[2] - x, h[3] - y) for h in H]
            if not H or min(d) > near:
                self.picked = None
                self.changed.emit()
                return False
            i, j, *_ = H[int(np.argmin(d))]
            self.picked = (i, j)
            self.moving = {"mark": i, "to": copy.deepcopy(self.marks()[i]), "held": True}
        elif self.tool == "line":
            self.line = [*(self.line or []), [round(x, 3), round(y, 3)]]
        else:
            self.stroke, self.step = [[round(x, 3), round(y, 3)]], max(near * 0.3, 0.005)
        self.changed.emit()
        return True

    def drag(self, x: float, y: float) -> None:
        if self.thing is not None and "held" in self.thing:
            to = [round(x - self.thing["held"][0], 3), round(y - self.thing["held"][1], 3)]
            self.thing["went"] = self.thing.get("went") or to != [round(v, 3) for v in self.thing["at"]]
            self.thing["at"] = to
        elif self.tool == "move" and self.picked is not None and self.moving is not None and self.moving.get("held"):
            i, j = self.picked
            m = self.moving["to"]
            if m["kind"] == "spot":
                m["at"] = [round(x, 3), round(y, 3)]
            elif m["kind"] == "area":
                d = np.array([x, y]) - middle(m)
                m["rings"] = [(np.asarray(q, float) + d).round(3).tolist() for q in m["rings"]]
            else:
                m["points"][j] = [round(x, 3), round(y, 3), *m["points"][j][2:]]
            self.moving["went"] = True
        elif self.stroke is not None:
            if self.tool == "spot":
                self.stroke = [self.stroke[0], [x, y]]
            elif np.hypot(x - self.stroke[-1][0], y - self.stroke[-1][1]) > (self.step if self.tool == "area" else self.size * 0.12):
                self.stroke.append([round(x, 3), round(y, 3)])
        self.changed.emit()

    def release(self, x: float, y: float) -> None:
        if self.thing is not None and self.thing.pop("held", None) is not None:
            if self.thing.pop("went", False):
                self._edit_thing("move", points=[self.thing["at"]])
        elif self.kind() in ("things", "land"):
            line, self.stroke = self.stroke, None
            if line and self.kind() == "land":
                self._on_land(line)
            elif line and self.tool == "spot":
                self.send("scatter_edit", node=self.target, action="put", points=[line[0]])
            elif line:
                self.send("scatter_edit", node=self.target, action="erase" if self.erase else "paint", points=line, size=self.size, strength=self.strength, soft=self.soft)
        elif self.moving is not None and self.moving.get("held"):
            m, went = self.moving, self.moving.get("went")
            self.moving = None
            if went:
                self._put(m["mark"], m["to"])
        elif self.stroke is not None:
            m, self.stroke = self.drawn(), None
            if m is not None:
                self.send("land_draw", on=self.target, mark=m)
        self.changed.emit()

    def drawn(self) -> dict | None:
        """The stroke, spot or line under way, as a mark."""
        more = {"strength": self.strength, "soft": self.soft}
        if self.stroke is not None:
            if self.kind() == "things" and self.tool == "spot":
                return None
            if self.tool == "spot":
                a, b = np.asarray(self.stroke[0]), np.asarray(self.stroke[-1])
                r = float(np.linalg.norm(b - a))
                return {"kind": "spot", "at": list(self.stroke[0]), "size": round(r, 3) if r > 0.02 * self.size else self.size, **more, "erase": self.erase}
            if self.tool == "area":
                if len(self.stroke) < 3:
                    return None
                return {"kind": "area", "rings": [list(self.stroke)], "strength": self.strength, "soft": self.fade, "erase": self.erase}
            return {"kind": "brush", "points": list(self.stroke), "size": self.size, **more, "erase": self.erase}
        if self.line:
            return {"kind": "line", "points": [list(p) for p in self.line], "width": self.size, **more}
        return None

    def end_line(self) -> bool:
        """Keep the line being drawn (two points or more)."""
        line, m = self.line, self.drawn() if self.line else None
        self.line = None
        if line and len(line) > 1 and self.kind() == "land":
            self._on_land(line)
            self.changed.emit()
            return True
        if line and len(line) > 1 and self.on():
            self.send("land_draw", on=self.target, mark=m)
            self.changed.emit()
            return True
        if line:
            self.changed.emit()
        return False

    def cancel(self) -> None:
        self.stroke = self.line = self.moving = self.picked = self.thing = None
        self.changed.emit()

    def delete(self) -> None:
        """The last point of a line being drawn, else the picked point, else (with none picked) nothing."""
        if self.thing is not None:
            self._edit_thing("remove")
            self.thing = None
        elif self.line:
            self.line = self.line[:-1] or None
        elif (m := self._picked_mark()) is not None and self.picked is not None:
            i, j = self.picked
            self.picked = None
            if m["kind"] == "line" and len(m["points"]) > 2:
                m = copy.deepcopy(m)
                del m["points"][j]
                self._put(i, m)
                return
            if self.kind() == "map":
                self.send("land_draw", on=self.target, at=i)
        self.changed.emit()

    def clear(self) -> None:
        if self.kind() == "things":
            self.cancel()
            self.send("scatter_edit", node=self.target, action="reset")
        elif self.kind() in ("map", "mask"):
            self.cancel()
            self.send("land_draw", on=self.target)


def layer_names(node: dict) -> tuple[str, ...]:
    """The names of the layers a scatter lays."""
    if node["type"] == "plant_community":
        from ..plants.communities import community

        return tuple(m.name for m in community(node["params"].get("kind", "broadleaf forest")))
    return (str(node["params"].get("name") or "").strip() or ("plants" if node["type"] == "grow_plants" else "things"),)


def things_shown(meshes, node: dict, names: tuple[str, ...]) -> tuple | None:
    """What a scatter put down, from the geometry that is on the screen: (places, ids, layers or None)."""
    for m in meshes:
        g = getattr(m, "whole", None)
        if g is None or not all(g.has_attrib("point", k) for k in ("id", "layer")):
            continue
        layer = np.asarray(g.read("point", "layer"))
        on = np.isin(layer.astype(str), names)
        if on.any():
            return np.asarray(g.P, float)[on], np.asarray(g.read("point", "id"), np.int64)[on], layer[on] if node["type"] == "plant_community" else None
    return None


def surface_under(graph: dict | None, node: str | None) -> tuple[str, str] | None:
    """(node, output) of the mesh a scatter stands on; None when it stands on a terrain, along curves or inside something."""
    n = (graph or {}).get("nodes", {}).get(node)
    if graph is None or n is None or n["type"] not in SCATTERS or n["params"].get("on", "surface") != "surface":
        return None
    into = {ln["in"]: (ln["from"], ln["out"]) for ln in graph.get("links", []) if ln["to"] == node and ln["in"] in ("terrain", "surface")}
    return None if "terrain" in into else into.get("surface")


def _upstream(graph: dict, node: str) -> list[str]:
    todo, seen = [node], set()
    while todo:
        k = todo.pop()
        if k not in seen:
            seen.add(k)
            todo += [ln["from"] for ln in graph.get("links", []) if ln["to"] == k]
    return sorted(seen)


def mesh_heights(graph: dict, stands: tuple[str, str], frame: float) -> tuple[np.ndarray, tuple]:
    """The top of a mesh on a grid of ``HEIGHTS`` places each way (its lowest point where it has a hole), and the grid's box."""
    from ..core import nodegraph as G
    from ..core.scatter_nodes import ground_of
    from ..scatter.under import top

    s = ground_of({"surface": G.Graph(graph).evaluate(stands[0], frame=frame)[stands[1]]})
    lo, hi = s.P.min(0), s.P.max(0)
    x, y = np.meshgrid(np.linspace(lo[0], hi[0], HEIGHTS), np.linspace(lo[1], hi[1], HEIGHTS))
    z = top(s.P, s.T, x.ravel(), y.ravel())[0].reshape(HEIGHTS, HEIGHTS)
    return np.where(np.isfinite(z), z, lo[2]), (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))


class MapLook:
    """The picture of the map that is drawn on, and the ground's heights, made on a worker thread."""

    def __init__(self, graph_of, terrain_of, level_of=lambda node: 0.0):
        """``level_of(node)``: the height of the plane to draw on where there is no ground."""
        self.level_of, self.level = level_of, 0.0
        self.graph_of, self.terrain_of = graph_of, terrain_of
        self.picture: tuple | None = None  # (values (n, n), box)
        self.heights: tuple | None = None  # (z (n, n), box)
        self.error = ""
        self._key = self._hkey = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.version = 0

    def ask(self, node: str | None, frame: float) -> None:
        """Bring the picture up to date for ``node``; cheap when nothing changed."""
        g = self.graph_of()
        t = self.terrain_of()
        n = (g or {}).get("nodes", {}).get(node)
        key = None
        if n is not None and n["type"] in ("own_map", "terrain_mask"):
            chain = [k for k in g["nodes"] if g["nodes"][k]["type"].startswith(("own_map", "terrain_"))]
            blob = json.dumps([node, [(k, g["nodes"][k].get("params")) for k in chain], [ln for ln in g.get("links", []) if ln["to"] in chain], frame if '"keys"' in str(n["params"]) else 0], sort_keys=True, default=str)
            key = hashlib.sha1(blob.encode()).hexdigest()
        stands = surface_under(g, node)  # what is scattered stands on a mesh of its own
        if stands is not None:
            up = _upstream(g, stands[0])
            blob = json.dumps([stands, [(k, g["nodes"][k]) for k in up], [ln for ln in g.get("links", []) if ln["to"] in up]], sort_keys=True, default=str)
            t, hkey = None, hashlib.sha1((blob + (str(frame) if '"keys"' in blob else "")).encode()).hexdigest()
        else:
            hkey = None if t is None else t.key() + ("" if t.solved() else " draft")
        self.level = float(self.level_of(node)) if stands is None and t is None else 0.0
        if key is None:
            self.picture = None
        if (key == self._key and hkey == self._hkey) or (self._thread is not None and self._thread.is_alive()):
            return
        self._key = key
        do_h, self._hkey = hkey != self._hkey, hkey
        self._thread = threading.Thread(target=self._run, args=(g, node, frame, key, t, do_h, stands), name="own-map-picture", daemon=True)
        self._thread.start()

    def _run(self, g, node, frame, key, t, do_h, stands=None) -> None:
        pic, err, z = None, "", self.heights
        try:
            if key is not None:
                if g["nodes"][node]["type"] == "own_map":
                    v, box = map_picture(g, last_of(g, node), PICTURE, frame, None if t is None else t.extent())
                else:
                    from ..terrain.shapes import eval_mask

                    box = t.extent() if t is not None else (-1000.0, -1000.0, 1000.0, 1000.0)
                    x, y = np.meshgrid(np.linspace(box[0], box[2], PICTURE), np.linspace(box[1], box[3], PICTURE))
                    v = eval_mask({**g["nodes"][node]["params"], "kind": "mask"}, x, y, {}, box)
                pic = (np.asarray(v, float), tuple(box))
        except Exception as e:  # noqa: BLE001 - a half-made map: say why, draw nothing
            err = str(e)
        if do_h:
            z = None
            if stands is not None:
                try:
                    z = mesh_heights(g, stands, frame)
                except Exception as e:  # noqa: BLE001
                    err = err or str(e)
            elif t is not None:
                try:
                    from ..scatter import Land

                    box = t.extent()
                    x, y = np.meshgrid(np.linspace(box[0], box[2], HEIGHTS), np.linspace(box[1], box[3], HEIGHTS))
                    t = t.quick()
                    z = (Land(t, detail=t.cell).at(x.ravel(), y.ravel())[0][:, 2].reshape(HEIGHTS, HEIGHTS), tuple(box))
                except Exception as e:  # noqa: BLE001
                    err = err or str(e)
        with self._lock:
            self.picture, self.heights, self.error = pic, z, err
            self.version += 1

    def wait(self, timeout: float = 30.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def height(self, x, y) -> np.ndarray:
        """The ground's height at places (0 without a terrain)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self.heights is None:
            return np.full(np.broadcast(x, y).shape, self.level)
        from ..terrain.fmath import bilinear

        z, (x0, y0, x1, y1) = self.heights
        n = len(z) - 1
        return bilinear(z, np.clip((x - x0) / (x1 - x0) * n, 0, n), np.clip((y - y0) / (y1 - y0) * n, 0, n))

    def hit(self, o, d) -> np.ndarray | None:
        """Where a view ray meets the ground."""
        o, d = np.asarray(o, float), np.asarray(d, float)
        if self.heights is None:
            if abs(d[2]) < 1e-9 or (t := (self.level - o[2]) / d[2]) <= 0:
                return None
            return o + t * d
        z, (x0, y0, x1, y1) = self.heights
        far = np.hypot(x1 - x0, y1 - y0) + np.linalg.norm(o - [(x0 + x1) / 2, (y0 + y1) / 2, z.mean()])
        t = np.concatenate([[0.0], np.geomspace(max(far * 1e-5, 1e-3), far, 700)])
        P = o + t[:, None] * d
        under = (P[:, 2] <= self.height(P[:, 0], P[:, 1])) & (P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)
        if not under.any() or under[0]:
            return None
        k = int(np.argmax(under))
        a, b = t[k - 1], t[k]
        for _ in range(30):
            m = 0.5 * (a + b)
            q = o + m * d
            a, b = (a, m) if q[2] <= float(self.height(q[0], q[1])) else (m, b)
        q = o + b * d
        return q if x0 <= q[0] <= x1 and y0 <= q[1] <= y1 else None  # not the cut side of the land's block


def tint(v: np.ndarray) -> QImage:
    """A map's values as a see-through picture, north up."""
    c = QColor(NODE_TOKENS["wire.own_map"])
    a = np.clip(v / max(1.0, float(v.max())), 0.0, 1.0)[::-1]
    out = np.zeros((*a.shape, 4), np.uint8)
    strong = (a * 0.78 * 255).astype(np.uint8)
    for i, x in enumerate((c.red(), c.green(), c.blue())):
        out[..., i] = (x * (strong / 255.0)).astype(np.uint8)
    out[..., 3] = strong
    q = QImage(out.data, a.shape[1], a.shape[0], a.shape[1] * 4, QImage.Format.Format_RGBA8888_Premultiplied)
    return q.copy()


def paint_marks(p: QPainter, pen: Pen, to_screen, hover=None) -> int:
    """The target's lines, points and what is being drawn. ``to_screen(xy) -> (n, 2) pixels, visible``. Returns how many points."""
    from ..usermaps import curve

    line_c, mark_c, pick_c = QColor(NODE_TOKENS["wire.own_map"]), col("text.hi", 0.95), col("edit.select", 1.0)
    key = col("edit.keyline", 0.75)
    n = 0
    M = pen.marks()
    live = pen.drawn()
    if pen.kind() == "land":
        for m in [*pen.sent, *([live] if live is not None else [])]:
            if m["kind"] == "brush":
                _swath(p, to_screen, m["points"], float(m["size"]), col("edit.select" if pen.erase else "text.hi", 0.16))
        M = [*M, *(m for m in pen.sent if m["kind"] == "line")]
    if live is not None:
        if live["kind"] == "line" and hover is not None:
            live["points"].append([float(hover[0]), float(hover[1])])
        M = [*M, live]
    for i, m in enumerate(M):
        if m.get("kind") in ("line", "brush"):
            P = np.array([[float(q[0]), float(q[1])] for q in m["points"]], float).reshape(-1, 2)
            if m["kind"] == "brush" and m is not live:
                continue
            path = curve(P, max(float(np.ptp(P, axis=0).max()) / 160, 1e-6), bool(m.get("closed"))) if m["kind"] == "line" and len(P) > 1 else P
            xy, ok = to_screen(path)
            for pen_ in (QPen(key, 3.5), QPen(line_c, 1.8)):
                p.setPen(pen_)
                for a, b in zip(np.flatnonzero(ok[:-1] & ok[1:]), np.flatnonzero(ok[:-1] & ok[1:]) + 1, strict=True):
                    p.drawLine(QPointF(*xy[a]), QPointF(*xy[b]))
            if m["kind"] == "brush":
                continue
        elif m.get("kind") == "area":
            _outlines(p, to_screen, m["rings"], (QPen(key, 3.5), QPen(line_c, 1.8)))
            if m is live:
                continue
            P = middle(m)[None]
        elif m.get("kind") == "spot":
            P = np.array([[float(m["at"][0]), float(m["at"][1])]])
            r = m.get("size", 10.0)
            if not isinstance(r, dict):
                _ring(p, to_screen, P[0], float(r), line_c)
        else:
            continue
        xy, ok = to_screen(P)
        for j in np.flatnonzero(ok):
            on = pen.picked == (i, int(j))
            p.setPen(QPen(key, 1.2))
            p.setBrush(pick_c if on else mark_c)
            p.drawEllipse(QPointF(*xy[j]), 4.5 if on else 3.2, 4.5 if on else 3.2)
            p.setBrush(Qt.BrushStyle.NoBrush)
            n += 1
    if pen.kind() == "things" and pen.tool == "move":
        t = pen.thing or (None if hover is None else pen.nearest(float(hover[0]), float(hover[1]), 3.0))
        if t is not None:
            xy, ok = to_screen(np.array([t["at"]], float))
            if ok[0]:
                p.setPen(QPen(key, 1.2))
                p.setBrush(pick_c if t is pen.thing else mark_c)
                p.drawEllipse(QPointF(*xy[0]), 5.0, 5.0)
                p.setBrush(Qt.BrushStyle.NoBrush)
                n += 1
    elif hover is not None and pen.tool in ("brush", "spot", "line"):
        _ring(p, to_screen, hover, pen.size * (0.5 if pen.tool == "line" else 1.0), col("edit.select" if pen.erase else "text.hi", 0.8))
    return n


def _swath(p: QPainter, to_screen, points, r: float, colour) -> None:
    """The ground a brush stroke touches."""
    from PySide6.QtGui import QPainterPath

    P = np.array([q[:2] for q in points], float)
    if len(P) > 80:
        P = P[np.linspace(0, len(P) - 1, 80).astype(int)]
    a = np.linspace(0, 2 * np.pi, 33)[:-1]
    ring = r * np.stack([np.cos(a), np.sin(a)], 1)
    xy, ok = to_screen((P[:, None] + ring).reshape(-1, 2))
    path = QPainterPath()
    path.setFillRule(Qt.FillRule.WindingFill)
    for k in range(len(P)):
        s = slice(k * 32, k * 32 + 32)
        if ok[s].all():
            path.addPolygon(QPolygonF([QPointF(*q) for q in xy[s]]))
            path.closeSubpath()
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(colour)
    p.drawPath(path)
    p.setBrush(Qt.BrushStyle.NoBrush)


def _outlines(p: QPainter, to_screen, rings, pens) -> None:
    """Closed rings; of a traced picture's thousands of points only as many as can be seen."""
    k = max(1, -(-sum(map(len, rings)) // OUTLINE))
    parts = [np.asarray(q, float)[::k] for q in rings]
    parts = [np.concatenate([q, q[:1]]) for q in parts if len(q) > 2]
    if not parts:
        return
    xy, ok = to_screen(np.concatenate(parts))
    ends = np.cumsum([len(q) for q in parts])
    for pen in pens:
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for a, b in zip(ends - [len(q) for q in parts], ends, strict=True):
            if ok[a:b].all():
                p.drawPolyline(QPolygonF([QPointF(*q) for q in xy[a:b]]))


def _ring(p: QPainter, to_screen, at, r: float, colour) -> None:
    a = np.linspace(0, 2 * np.pi, 49)
    xy, ok = to_screen(np.stack([at[0] + r * np.cos(a), at[1] + r * np.sin(a)], 1))
    if ok.all():
        p.setPen(QPen(colour, 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolyline(QPolygonF([QPointF(*q) for q in xy]))


class LandBar(QWidget):
    """What is drawn on, with what, how large, how strong and how soft."""

    def __init__(self, pen: Pen, parent=None, compact: bool = False):
        super().__init__(parent)
        self.pen = pen
        self.setObjectName("landBar")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(4)
        self.target_box = QComboBox()
        self.target_box.setObjectName("landTarget")
        self.target_box.setToolTip("What to draw on: a map of your own, a terrain's painted mask or its spline")
        self.target_box.setSizePolicy(self.target_box.sizePolicy().Policy.Expanding, self.target_box.sizePolicy().verticalPolicy())
        self.target_box.setMinimumContentsLength(8)
        self.target_box.activated.connect(self._chosen)
        top.addWidget(self.target_box, 1)
        self.tool_buttons: dict[str, QToolButton] = {}
        for key, word, tip in TOOLS:
            b = QToolButton()
            b.setText(word)
            b.setToolTip(tip)
            b.setCheckable(True)
            b.setAutoRaise(True)
            b.setObjectName("landTool_" + key)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _=False, k=key: self.pen.set_tool(k))
            self.tool_buttons[key] = b
        lay.addLayout(top)
        row = QHBoxLayout()
        row.setSpacing(2)
        for b in self.tool_buttons.values():
            row.addWidget(b)
        self.erase_box = QCheckBox("Erase")
        self.erase_box.setToolTip("The brush, spots and the lasso take away in place of adding")
        self.erase_box.toggled.connect(self._erase)
        row.addWidget(self.erase_box)
        row.addStretch(1)
        lay.addLayout(row)
        nums = QHBoxLayout()
        nums.setSpacing(4)
        self.boxes: dict[str, QDoubleSpinBox] = {}
        for key, word, tip, hi, step, dec in (("size", "Size", "Radius of the brush and of spots, width of a line, meters", 1e5, 1.0, 1),
                                              ("strength", "Strength", "What it adds where it is strongest", 1000.0, 0.05, 2), ("soft", "Soft", "0 a hard edge, 1 fades from the middle", 1.0, 0.05, 2)):  # fmt: skip
            s = RealSpinBox()
            s.setRange(0.01 if key == "size" else 0.0, hi)
            s.setSingleStep(step)
            s.setDecimals(dec)
            s.setToolTip(f"{word}: {tip}")
            s.setAccessibleName(word)
            s.setKeyboardTracking(False)
            s.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            if not compact:
                nums.addWidget(QLabel(word))
            else:
                s.setPrefix(word + " ")
            s.valueChanged.connect(self._numbers)
            nums.addWidget(s, 1)
            self.boxes[key] = s
        self.soft_tip = self.boxes["soft"].toolTip()
        lay.addLayout(nums)
        ends = QHBoxLayout()
        ends.setSpacing(4)
        self.buttons: dict[str, QPushButton] = {}
        for key, word, tip, fn in (("end", "End Line", "Keep the line  (Enter, or double-click)", pen.end_line), ("delete", "Delete", "Take away the picked point, or a new line's last  (X)", pen.delete),
                                   ("pin", "Pin", "The picked thing stays where it is, whatever the settings do later  (P)", pen.pin), ("clear", "Clear All", "Take away everything drawn here, or every edit made by hand", pen.clear)):  # fmt: skip
            b = QPushButton(word)
            b.setObjectName("landBtn_" + key)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=fn: f())
            ends.addWidget(b)
            self.buttons[key] = b
        lay.addLayout(ends)
        pen.changed.connect(self.sync)
        self.sync()

    def _chosen(self, i: int) -> None:
        self.pen.set_target(self.target_box.itemData(i))

    def _erase(self, on: bool) -> None:
        self.pen.erase = bool(on)
        self.pen.changed.emit()

    def _numbers(self) -> None:
        self.pen.set_numbers(*(self.boxes[k].value() for k in ("size", "strength", "soft")))

    def sync(self) -> None:
        T = targets(self.pen.graph_of())
        want = [(None, "None")] + [(n, name if k in ("map", "land") else f"{name} ({'scattered' if k == 'things' else k})") for n, name, k in T]
        have = [(self.target_box.itemData(i), self.target_box.itemText(i)) for i in range(self.target_box.count())]
        with QSignalBlocker(self.target_box):
            if want != have:
                self.target_box.clear()
                for n, name in want:
                    self.target_box.addItem(name, n)
            self.target_box.setCurrentIndex(max(0, self.target_box.findData(self.pen.target)))
        on, can = self.pen.on(), self.pen.tools()
        for k, b in self.tool_buttons.items():
            if self.pen.kind() == "land":
                b.setText(HANDS[self.pen.hand][0])
                b.setToolTip(HANDS[self.pen.hand][1])
                b.setVisible(k in can)
                b.setChecked(True)
                b.setEnabled(True)
                continue
            word, tip = THINGS.get(k, ("", "")) if self.pen.kind() == "things" else next((w, t) for key, w, t in TOOLS if key == k)
            if word:
                b.setText(word)
                b.setToolTip(tip)
            b.setVisible(on and (k in can or self.pen.kind() != "things"))
            b.setEnabled(k in can)
            b.setChecked(on and self.pen.tool == k)
        land = self.pen.kind() == "land"
        self.erase_box.setVisible(on and not (land and self.pen.hand in FIRST))
        self.erase_box.setEnabled(self.pen.tool in ("brush", "spot", "area"))
        with QSignalBlocker(self.erase_box):
            self.erase_box.setChecked(self.pen.erase)
        for b in self.buttons.values():
            b.setVisible(on)
        things = on and self.pen.kind() == "things"
        self.buttons["pin"].setVisible(things)
        self.buttons["pin"].setEnabled(self.pen.thing is not None)
        self.buttons["end"].setVisible(on and not things)
        self.buttons["end"].setEnabled(bool(self.pen.line) and len(self.pen.line) > 1)
        self.buttons["delete"].setEnabled(bool(self.pen.line) or self.pen.picked is not None or self.pen.thing is not None)
        self.buttons["clear"].setEnabled(self.pen.kind() in ("map", "mask", "things"))
        for b in ("clear", "delete"):
            self.buttons[b].setVisible(on and not (land and self.pen.hand not in LINES) and not (land and b == "clear"))
        self.buttons["end"].setVisible(on and not things and not (land and self.pen.hand not in LINES))
        with QSignalBlocker(self.boxes["strength"]):
            self.boxes["strength"].setMaximum(1e4 if land else 1000.0)
            self.boxes["strength"].setSuffix(" m" if land and self.pen.hand in IN_METRES else "")
        self.boxes["strength"].setEnabled(not (land and self.pen.hand in ("river", "coast")))
        metres = on and self.pen.metres()
        self.boxes["size"].setEnabled(not metres)
        self.boxes["soft"].setToolTip("Soft: meters over which the edge fades inwards" if metres else self.soft_tip)
        with QSignalBlocker(self.boxes["soft"]):
            self.boxes["soft"].setMaximum(1e4 if metres else 1.0)
            self.boxes["soft"].setSuffix(" m" if metres else "")
        for s, v in zip(self.boxes.values(), self.pen.numbers(), strict=True):
            s.setVisible(on)
            if not s.hasFocus() or not s.lineEdit().isModified():
                with QSignalBlocker(s):
                    s.setValue(v)



class YourMaps(QWidget):
    """The settings for maps of your own: none until one is added; name it, say how crossings join, take it away."""

    def __init__(self, pen: Pen, send, parent=None):
        super().__init__(parent)
        self.setObjectName("yourMaps")
        self.pen, self.send = pen, send
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        head = QHBoxLayout()
        head.addWidget(QLabel("Custom Maps"), 1)
        self.add_btn = QPushButton("Add Map…")
        self.add_btn.setToolTip("A map you name and use for what you need: paint it or draw lines on it, then let plants, looks and rules read it")
        self.add_btn.clicked.connect(self.ask)
        head.addWidget(self.add_btn)
        lay.addLayout(head)
        self.none = QLabel("None yet. A map holds how strong something of yours is at every place.")
        self.none.setObjectName("faint")
        self.none.setWordWrap(True)
        lay.addWidget(self.none)
        self.rows = QVBoxLayout()
        self.rows.setSpacing(4)
        lay.addLayout(self.rows)
        self._have = None
        pen.changed.connect(self.sync)
        self.sync()

    def ask(self) -> None:
        name = DLG.ask_name(self, "Add Map", "Name", go="Add")
        if name:
            self.add(name)

    def add(self, name: str) -> None:
        self.send("own_map_add", name=name.strip())

    def sync(self) -> None:
        g = self.pen.graph_of() or {}
        have = [(k, n["params"].get("name", "My map"), n["params"].get("join", "add")) for k, n in g.get("nodes", {}).items() if n["type"] == "own_map"]
        self.none.setVisible(not have)
        if have == self._have:
            return
        self._have = have
        while self.rows.count():
            it = self.rows.takeAt(0)
            w = it.widget() if it is not None else None
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        for k, name, join in have:
            w = QWidget()
            row = QHBoxLayout(w)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(4)
            e = QLineEdit(str(name))
            e.setObjectName("mapName")
            e.setToolTip("The map's name: rules and looks find it by this")
            e.editingFinished.connect(lambda e=e, k=k, was=name: e.text().strip() and e.text().strip() != was and self.send("set_node_param", name=k, param="name", value=e.text().strip()))
            j = QComboBox()
            j.addItem("Add", "add")
            j.addItem("Maximum", "strongest")
            j.setToolTip("Where marks cross: they add up, or the strongest counts")
            j.setCurrentIndex(max(0, j.findData(join)))
            j.activated.connect(lambda _i, j=j, k=k: self.send("set_node_param", name=k, param="join", value=j.currentData()))
            d = QPushButton("Draw")
            d.setToolTip("Draw on it, on the map card and in the shot")
            d.clicked.connect(lambda _=False, k=k: self.pen.set_target(k))
            x = QToolButton()
            x.setText("✕")
            x.setToolTip("Take this map away")
            x.clicked.connect(lambda _=False, k=k: self.send("delete_node", name=k))
            for part, s in ((e, 1), (j, 0), (d, 0), (x, 0)):
                row.addWidget(part, s)
            self.rows.addWidget(w)


class CardPen:
    """The pen on the map card: ``canvas`` hands it the mouse while something is drawn on, and paints the map."""

    def __init__(self, canvas, pen: Pen, look: MapLook, frame_of):
        self.canvas, self.pen, self.look, self.frame_of = canvas, pen, look, frame_of
        self.hover = None
        self._image: tuple | None = None
        self.points = 0

    def ready(self) -> bool:
        return self.pen.on() and self.canvas.cam.view == "plan"

    def place(self, pos) -> tuple[float, float]:
        o, _d = self.canvas.cam.ray(pos.x(), pos.y(), self.canvas.width(), self.canvas.height())
        return float(o[0]), float(o[1])

    def press(self, pos) -> bool:
        return self.ready() and self.pen.press(*self.place(pos), 10.0 / self.canvas.cam.scale)

    def move(self, pos, down: bool) -> bool:
        if not self.ready():
            return False
        self.hover = self.place(pos)
        if down:
            self.pen.drag(*self.hover)
        self.canvas.update()
        return True

    def release(self, pos) -> None:
        self.pen.release(*self.place(pos))

    def paint(self, p: QPainter, w: int, h: int) -> None:
        if not self.ready():
            return
        self.look.ask(self.pen.target, self.frame_of())
        cam = self.canvas.cam

        def to_screen(xy):
            q, _z = cam.project(np.column_stack([xy, np.zeros(len(xy))]), w, h)
            return q, np.ones(len(q), bool)

        pic = self.look.picture
        if pic is not None:
            if self._image is None or self._image[0] is not pic:
                self._image = (pic, tint(pic[0]))
            q, _ = to_screen(np.array([[pic[1][0], pic[1][3]], [pic[1][2], pic[1][1]]], float))
            p.drawImage(QRectF(QPointF(*q[0]), QPointF(*q[1])), self._image[1])
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.points = paint_marks(p, self.pen, to_screen, self.hover)


class LandMode(DrawMode):
    """Land mode: the same pen in the shot, on the terrain (or on the ground plane without one)."""

    KIND = "land"
    NOTE = LAND_NOTE
    KEYS = frozenset({Qt.Key.Key_A, Qt.Key.Key_B, Qt.Key.Key_L, Qt.Key.Key_O, Qt.Key.Key_V, Qt.Key.Key_E, Qt.Key.Key_X, Qt.Key.Key_Delete, Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Escape, Qt.Key.Key_P, Qt.Key.Key_Comma, Qt.Key.Key_Period,
                      Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight})  # fmt: skip

    def __init__(self, win, pen: Pen, look: MapLook):
        super().__init__(win)
        self.pen, self.look = pen, look
        self._last_click, self._last_pos = 0.0, QPointF()
        pen.changed.connect(self._pen_changed)

    def _pen_changed(self) -> None:
        if self.active:
            self.refresh()

    def enter(self) -> bool:
        T = targets(self.engine.scene.graph)
        if not T:
            self.win.notice("Nothing to draw on yet: add a map of your own on the Terrain page, a painted Terrain Mask, a Terrain Spline, or plants and other scattered things", 7000)
            return False
        if not self.pen.on():
            chosen = [k for k in self.win.node_view.selected_nodes() if any(k == t[0] for t in T)]
            if not chosen and T[0][0] == LAND:
                self.pen.take(self.pen.hand)
            else:
                self.pen.set_target((chosen or [T[-1][0]])[0])
        return super().enter()

    def leave(self) -> None:
        self.pen.end_line()
        super().leave()

    def summary(self) -> str:
        name = next((n for k, n, _ in targets(self.engine.scene.graph) if k == self.pen.target), "nothing picked")
        return f"{name} · {self.pen.hand if self.pen.kind() == 'land' else self.pen.tool}"

    def ground(self, pos) -> np.ndarray | None:
        return self.look.hit(*self.view._ray(pos))

    def near(self, at: np.ndarray) -> float:
        """Ten pixels at that place, in metres."""
        r = np.asarray(self.view.camera.basis()[1], float)
        xy, _z = self.project([at, at + r])
        return 10.0 / max(float(np.linalg.norm(xy[1] - xy[0])), 1e-6)

    def press(self, pos) -> bool:
        import time

        at = self.ground(pos)
        if at is None or not self.pen.on():
            return False
        now = time.monotonic()
        twice = now - self._last_click < 0.3 and (QPointF(pos) - self._last_pos).manhattanLength() < 8  # quick clicks at other places are points
        self._last_click, self._last_pos = now, QPointF(pos)
        if twice and self.pen.tool == "line" and self.pen.line:
            self.pen.end_line()
            return True
        if self.pen.press(float(at[0]), float(at[1]), self.near(at)):
            self.drag = {"on": True}
            return True
        return False

    def move(self, pos) -> bool:
        at = self.ground(pos)
        if at is not None:
            self.pen.drag(float(at[0]), float(at[1]))
        return True

    def release(self, pos) -> bool:
        self.drag = None
        at = self.ground(pos)
        x, y = (float(at[0]), float(at[1])) if at is not None else (self.pen.stroke or [[0.0, 0.0]])[-1][:2]
        self.pen.release(x, y)
        return True

    def key(self, k, shift: bool) -> None:  # noqa: ARG002
        K, pen = Qt.Key, self.pen
        tool = {K.Key_B: "brush", K.Key_L: "line", K.Key_O: "spot", K.Key_A: "area", K.Key_V: "move"}.get(k)
        if tool:
            pen.set_tool(tool)
        elif k == K.Key_E:
            pen.erase = not pen.erase
            pen.changed.emit()
        elif k in (K.Key_X, K.Key_Delete):
            pen.delete()
        elif k in (K.Key_Return, K.Key_Enter):
            pen.end_line()
        elif k == K.Key_Escape:
            idle = pen.stroke is None and not pen.line and pen.moving is None and pen.picked is None
            pen.cancel()
            if idle and pen.kind() == "land":  # nothing under way: put the tool away
                pen.set_target(None)
                self.win.edit_mode.set_mode("object")
        elif k == K.Key_P:
            pen.pin()
        elif k in (K.Key_Comma, K.Key_Period):
            pen.turn(15.0 if k == K.Key_Comma else -15.0)
        elif k in (K.Key_BracketLeft, K.Key_BracketRight):
            size, a, b = pen.numbers()
            pen.set_numbers(size * (1.25 if k == K.Key_BracketRight else 0.8), a, b)

    def paint(self, p: QPainter, w: int, h: int) -> None:
        super().paint(p, w, h)
        self.look.ask(self.pen.target, float(getattr(self.win, "last_cooked", 0) or 0))

        def to_screen(xy):
            xy = np.asarray(xy, float).reshape(-1, 2)
            q, z = self.project(np.column_stack([xy, self.look.height(xy[:, 0], xy[:, 1])]))
            return q, z > 0

        pic = self.look.picture
        if pic is not None:
            v, (x0, y0, x1, y1) = pic
            n = len(v)
            j, i = np.nonzero(v > 0.02)
            if len(j) > 12_000:
                k = np.linspace(0, len(j) - 1, 12_000).astype(int)
                i, j = i[k], j[k]
            q, ok = to_screen(np.stack([x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * j / (n - 1)], 1))
            vx, vy, vw, vh = self.view.view_rect()
            ok &= (q[:, 0] > vx) & (q[:, 0] < vx + vw) & (q[:, 1] > vy) & (q[:, 1] < vy + vh)
            level = np.clip(np.ceil(v[j, i] / max(1.0, float(v.max())) * 5), 1, 5).astype(int)
            c = QColor(NODE_TOKENS["wire.own_map"])
            for lv in range(1, 6):
                c.setAlphaF(0.16 * lv)
                p.setPen(QPen(c, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawPoints(QPolygonF([QPointF(*a) for a in q[ok & (level == lv)]]))
        at = self.ground(self.hover) if self.hover is not None else None
        paint_marks(p, self.pen, to_screen, None if at is None else at[:2])
        if self.look.error:
            self.label(p, self.look.error[:160], self.view.low_corner())


class LandPanel(_Box):
    """Land mode's box beside the shot."""

    def __init__(self, viewport, mode: LandMode, stage=None):
        super().__init__(viewport, stage, "stageLandBox", 360)
        self.mode = mode
        self.title = self.text("size.md", bold=True)
        self.title.setText("Draw on the land")
        self.lay.addWidget(self.title)
        self.bar = LandBar(mode.pen)
        self.lay.addWidget(self.bar)
        self.hide()

    def sync(self) -> None:
        card = getattr(self.mode.win, "map_card", None)
        if not self.mode.active or (card is not None and card.isVisible()):  # the map card has the same row
            self.hide()
            return
        self.bar.sync()
        self.show()
        _fit(self)
