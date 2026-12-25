# SPDX-License-Identifier: GPL-3.0-or-later
"""animate_move: "move this from here to there in three seconds", for whatever it is (docs/MOVE.md).

What nodes make gets a Move node after everything that shapes it; a camera, an animated box and a character get keys of
their own. ``core/move_nodes.py`` works out the way for all of them."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import attach as AT
from . import move_nodes as M
from . import nets as N
from . import nodegraph as G
from . import scene_objects as SO
from . import validate as V

MOVE_COMMANDS = ("animate_move", "animate_objects", "stop_moving")
_FAR = 1e6


class MoveCommands:
    """Mixed into Engine (core/commands.py)."""

    scene: Any
    _edit: Any
    _checkpoint: Any
    _invalidate: Any
    _report: Any
    _undo: Any
    geometry: Any
    field: Any
    pose_key: Any
    _is_land: Any
    _places: Any
    _cooked_to: Any
    _child: Any
    _several: Any
    _tops: Any
    _name: Any
    _as_one: Any
    together: Any
    object_middle: Any

    def animate_move(self, name: str, to: list | None = None, by: list | None = None, start: list | None = None,
                     seconds: float | None = None, start_frame: float | None = None, bend: list | None = None,
                     ease: str | None = None, ease_at: str | None = None, repeat: str | None = None, turn: list | None = None,
                     face: str | None = None, front: str | None = None, bob: float | None = None,
                     bob_seconds: float | None = None) -> dict:  # fmt: skip
        """Move something from here to there, without setting keys: ``name`` is a node, a ready effect, a camera, an
        animated box or a character. Its middle (a camera's eye, a character's feet) goes ``to`` a point [x, y, z] in
        metres, or ``by`` an offset, in ``seconds`` (2) from ``start_frame`` (0). ``start`` is where it sets off (default:
        where it is). ``bend`` pulls the middle of the way aside, for an arc. ``ease``: steady, sine (default), quad, cubic,
        quart, quint, expo, circ, back, elastic or bounce, ``ease_at`` start, end or both. ``turn`` is how far it turns on
        the way [x, y, z] in degrees; ``face`` "turn" or "turn and tilt" points its ``front`` (-Y, +X, +Y, -X) the way it
        goes. ``repeat``: once, "there and back" or "again and again". ``bob`` floats it up and down by so many metres every
        ``bob_seconds``. Call it again on something nodes make to change only what you give; for a
        camera, box or character a new call takes the place of what it did from ``start_frame`` on. A camera keeps looking at its
        target; a character slides (its legs do not walk). For something attached to another object, ``to`` is still the point in the
        world where it is when it arrives; ``turn``, ``face`` and ``bob`` go by what it is attached to. Simulated bodies are moved by forces instead. One undo step."""
        from .commands import CommandError, _check

        if to is not None and by is not None:
            raise CommandError("give to (a point) or by (an offset), not both")
        for k, v in (("to", to), ("by", by), ("start", start), ("bend", bend), ("turn", turn)):
            if v is None:
                continue
            if not isinstance(v, (list, tuple)) or len(v) != 3:
                raise CommandError(f"{k} is [x, y, z]")
            for x in v:
                _check(V.check_number, x, k, -_FAR, _FAR)
        given = {"start": start, "bend": bend, "turn": turn, "start_frame": start_frame, "seconds": seconds, "ease": ease,
                 "ease_at": ease_at, "repeat": repeat, "face": face, "front": front, "bob": bob, "bob_seconds": bob_seconds}
        given = {k: ([float(x) for x in v] if isinstance(v, (list, tuple)) else v) for k, v in given.items() if v is not None}
        for k, v in given.items():
            try:
                M.PARAMS[k].check(k, v)
            except (ValueError, TypeError) as e:
                raise CommandError(str(e)) from None
        if not isinstance(name, str):
            raise CommandError("name is the name of a node, camera, animated box or character")

        g = G.Graph(self.scene.graph)
        node = SO.end_of(g.data, name) or (name if name in g.nodes else self._report["makers"].get(name))
        if node not in g.nodes and name in N.nets(self.scene.graph):
            node = _last_of(g, name, N.inside(self.scene.graph, name))
        if node in g.nodes:
            if any(s.type == "camera" for s in g.type_of(node).outputs):
                return self._move_camera(name, node, to, by, given)
            return self._move_node(name, node, to, by, given)
        for box in self.scene.animated_boxes:
            if box.name == name:
                return self._move_box(box, to, by, given)
        for c in self.scene.characters:
            if c.name == name:
                return self._move_character(c, to, by, given)
        if name in self.scene.object_names():
            raise CommandError(_SIMULATED.format(name=name))
        raise CommandError(f"nothing in the scene is called {name!r}")

    def animate_objects(self, objects: list, by: list, frame: float = 0.0, seconds: float = 2.0) -> dict:
        """animate_move for several objects as one: each goes ``by`` the same offset [x, y, z] in metres from where it is at
        ``frame``, in ``seconds``. One that has a Move already keeps its times and goes to that place instead. What hangs on
        another one of them rides along. One undo step; when one of them can't go, none does."""
        from .commands import CommandError
        from .object_commands import _vec

        keys, d = self._several(objects), _vec(by, "by")
        tops, fps = self._tops(keys), self.scene.settings.fps
        for k in tops:
            if self._child(k)[1] in ("camera", "light"):
                raise CommandError(f"{self._name(k)} is not moved with the others: move cameras and lamps by their own settings")
        if self.together(keys, tops, d, np.eye(3), np.ones(3), np.zeros(3), float(frame)):
            raise CommandError("one of them hangs on another for only a part of the shot, or follows only a part of its move, so they "
                               "can't travel as one: send them one at a time")
        new: dict[str, Any] = {"by": [float(x) for x in d], "start_frame": float(frame), "seconds": seconds}
        ways: dict[str, dict[str, Any]] = {}
        for k in tops:  # every place is read before anything moves
            g = G.Graph(self.scene.graph)
            node = SO.end_of(g.data, k)
            if node is None or g.nodes[node]["type"] not in M.TYPES.values():
                ways[k] = new
                continue
            p = g.params_at(node, float(frame), fps)  # the place is meant without what the bob adds on this frame
            bob = M.at(p, float(frame), fps)[1] - M.at({**p, "bob": 0.0}, float(frame), fps)[1]
            if bob.any() and k in AT.attached(g.data) and (F := self._carried_at(k, float(frame))) is not None:
                bob = F[:3, :3] @ bob
            ways[k] = {"to": [round(float(x), 6) for x in np.asarray(self.object_middle(k, float(frame))) + d - bob]}
        with self._as_one(f"move {self._name(keys[0]) if len(keys) == 1 else f'{len(keys)} objects'}"):
            moved = [self.animate_move(k, **way) for k, way in ways.items()]
        return {"moved": moved}

    def stop_moving(self, name: str) -> dict:
        """Take away the move that animate_move gave to something nodes make: it stands where it was made again, and what was
        done with it (a cut, a join) stays. ``name`` is the thing or its Move node. One undo step. What a camera, box or
        character does is keys: take those away instead."""
        from .commands import CommandError, _drop_props

        g = G.Graph(self.scene.graph)
        node = (SO.end_of(g.data, name) or name) if isinstance(name, str) else None
        if node not in g.nodes:
            raise CommandError(f"nothing nodes make is called {name!r}")
        out = next((s for s in g.type_of(node).outputs if s.type in M.TYPES), None)
        move, _, have = _end(g, node, out.name, out.type) if out is not None else (node, "", False)
        if not have:
            raise CommandError(f"{name!r} has no Move from Here to There to take away")
        before = next(((e["from"], e["out"]) for e in g.links if e["to"] == move), None)

        def change(g: G.Graph) -> None:
            shown = g.data.get("display") == move
            if before is not None:  # what came after the move takes what came before it
                g.data["links"] = [{**e, "from": before[0], "out": before[1]} if e["from"] == move else e for e in g.links]
                for k, r in SO.records(g.data).items():
                    if r.get("node") == move:
                        SO.put(g.data, k, node=before[0])
            g.remove_node(move)
            _drop_props(g.data, [move])
            if shown and before is not None:
                g.set_flag(before[0], "display", True)

        self._edit(f"stop moving {name}", change)
        return {"name": name, "removed": move}

    # -- what nodes make ----------------------------------------------------------------------------------------
    def _move_node(self, name: str, node: str, to, by, given: dict) -> dict:
        from .commands import CommandError

        g = G.Graph(self.scene.graph)
        out = next((s for s in g.type_of(node).outputs if s.type in M.TYPES), None)
        if out is None:
            kinds = {s.type for s in g.type_of(node).outputs}
            raise CommandError(_SIMULATED.format(name=name) if "objects" in kinds
                               else f"{name!r} makes nothing that can move (a surface, points or a field)")
        if self._is_land(node):
            raise CommandError("The land stays where it is; move the other things over it")
        last, socket, have = _end(g, node, out.name, out.type)
        key = SO.of_node(self.scene.graph, node) or node
        if have:
            p = g.params_at(last, 0.0, self.scene.settings.fps)
            to, by, given = self._from_its_parent(key, to, by, given, p)
            values = {**given, **_ends(to, by, given.get("start", p["start"]))}
            self._edit(f"move {name}", lambda g: [g.set_param(last, k, v) for k, v in values.items()])
            made = last
        else:
            if to is None and by is None:
                raise CommandError("say where it goes: to (a point) or by (an offset)")
            own = self._let_go_of(key)
            first = float(given.get("start_frame", 0.0))  # (an effect may need some frames before there is anything)
            at = next((m for f in (0, 6, 12, 24, 48) if (m := self._middle_at(last, socket, out.type, first + f, own)) is not None), None)
            if at is None:
                raise CommandError(f"{name!r} is empty around that frame, so it has no place to move from")
            to, by, given = self._from_its_parent(key, to, by, given)
            values = {"start": at, **given, "pivot": at}
            values |= _ends(to, by, values["start"])

            kind = out.type

            def change(g: G.Graph) -> str:
                new = g.add_node(M.TYPES[kind], g.unique_id(f"{name.replace('.', '_')}_move"), values)
                g.data["links"] = [{**e, "from": new, "out": kind} if (e["from"], e["out"]) == (last, socket) else e
                                   for e in g.links]
                g.connect(last, socket, new, kind)
                for k, r in SO.records(g.data).items():
                    if r.get("node") == last:  # an object goes on being the end of its chain
                        SO.put(g.data, k, node=new)
                if g.data.get("display") in (last, None):
                    g.set_flag(new, "display", True)
                net = g.nodes[last].get(N.KEY)
                if net:
                    g.edit_node(new)[N.KEY] = net
                return new

            made = self._edit(f"move {name}", change)
        p = G.Graph(self.scene.graph).params_at(made, 0.0, self.scene.settings.fps)
        return {"name": name, "node": made, **self._said_in_world(key, p)}

    # -- what hangs on something (core/attach.py): a Move works in the space of what carries it ----------------------
    def _let_go_of(self, key: str) -> dict:
        """The scene's graph with nothing carrying ``key``."""
        data = self.scene.graph
        if key not in AT.attached(data):
            return data
        return {**data, "props": {k: v for k, v in data["props"].items() if k != key}}

    def _carried_at(self, key: str, frame: float) -> np.ndarray | None:
        """What carries ``key`` at a frame, or None when that is not known yet."""
        return self._places(frame).carried(key) if all(self._cooked_to(p, frame) for p in AT.parents_of(self.scene.graph, key)) else None

    def _from_its_parent(self, key: str, to, by, given: dict, p: dict | None = None) -> tuple:
        """``to``, ``by`` and the settings with their points and directions told from what carries ``key``: where it goes as that is
        when it arrives, the rest as that is when it sets off."""
        from .commands import CommandError

        if key not in AT.attached(self.scene.graph) or all(v is None for v in (to, by, given.get("start"), given.get("bend"))):
            return to, by, given
        way = {**M.DEFAULTS, **(p or {}), **given}
        a, b = _span(way, self.scene.settings.fps)

        def back(frame: float) -> np.ndarray:
            F = self._carried_at(key, frame)
            if F is None:
                raise CommandError(f"{key!r} hangs on something the simulation moves, and where that is at frame {frame:g} is not known yet: "
                                   "play or bake up to it first")  # fmt: skip
            if abs(np.linalg.det(F[:3, :3])) < 1e-12:
                raise CommandError(f"what {key!r} hangs on is scaled to nothing at frame {frame:g}")
            return np.linalg.inv(F)

        given = dict(given)
        if to is not None:
            to = _put(back(b), to)
        if given.get("start") is not None:
            given["start"] = _put(back(a), given["start"])
        if by is not None:
            by = (back(a)[:3, :3] @ np.asarray(by, float)).tolist()
        if given.get("bend") is not None:
            given["bend"] = (back(a)[:3, :3] @ np.asarray(given["bend"], float)).tolist()
        return to, by, given

    def _said_in_world(self, key: str, p: dict) -> dict:
        """The answer of a move, its ends in the world."""
        out = _said(p, self.scene.settings.fps)
        if key in AT.attached(self.scene.graph):
            a, b = (self._carried_at(key, f) for f in out["frames"])
            if a is None or b is None:
                out["note"] = "start and end are told from what it is attached to: where that will be is not known yet"
            else:
                out["start"], out["end"] = _put(a, out["start"]), _put(b, out["end"])
        return out

    def _middle_at(self, node: str, socket: str, kind: str, frame: float, graph: dict | None = None) -> list[float] | None:
        """The middle of what a node makes at a frame, or None when it makes nothing."""
        if kind == "field":
            f = self.field(node, frame=frame, graph=graph)
            if f is None:
                return None
            lo, hi = f.bounds()
        else:
            from . import instances

            geo = self.geometry(node, socket, frame=frame, graph=graph)
            if geo is None or not geo.count("point"):
                return None
            lo, hi = instances.bounds(geo) if geo.refs else (geo.P, geo.P)
            lo, hi = np.min(lo, 0), np.max(hi, 0)
        mid = (np.asarray(lo, float) + np.asarray(hi, float)) / 2.0
        return [round(float(x), 6) for x in mid] if np.isfinite(mid).all() else None

    # -- what has keys of its own --------------------------------------------------------------------------------
    def _move_camera(self, name: str, node: str, to, by, given: dict) -> dict:
        from .camera_commands import of_type
        from .commands import CommandError

        _only(given, "a camera", ("turn", "face", "front", "bob", "bob_seconds", "repeat"))
        fps = self.scene.settings.fps
        body = of_type(self.scene.graph, node, "camera_body")
        if body is None:
            raise CommandError(f"camera {name!r} has no Camera Body node to move")
        key = node if node in AT.attached(self.scene.graph) else name
        to, by, given = self._from_its_parent(key, to, by, given)
        p = _way(to, by, given, G.Graph(self.scene.graph).params_at(body, float(given.get("start_frame", 0.0)), fps)["position"])
        frames = _frames(p, fps)
        places = [M.at(p, f, fps)[1] for f in frames]

        def change(g: G.Graph) -> None:
            from ..anim.keys import frame as frame_of

            for i, axis in enumerate("xyz"):
                old = (g.nodes[body].get("anim") or {}).get(f"position.{axis}") or []
                g.set_keys(body, f"position.{axis}", [k for k in old if frame_of(k) < frames[0]]
                           + [[f, float(q[i]), "linear"] for f, q in zip(frames, places, strict=True)])

        self._edit(f"move {name}", change)
        return {"name": name, "node": body, "keys": len(frames), **self._said_in_world(key, p)}

    def _move_box(self, box: Any, to, by, given: dict) -> dict:
        from ..scene.scene import Keyframe
        from .field_nodes import _euler

        _only(given, "an animated box", ("repeat",))
        fps = self.scene.settings.fps
        from ..solvers.animated import sample

        here, q = sample(box, float(given.get("start_frame", 0.0)) / fps) if box.keys else (np.zeros(3), (0.0, 0.0, 0.0, 1.0))
        to, by, given = self._from_its_parent(box.name, to, by, given)
        p, turned = _way(to, by, given, here), _matrix(q)
        keys = []
        for f in _frames(p, fps):
            R, at = M.at(p, f, fps)
            (x, y, z), (a, b, c) = at.tolist(), _euler(R @ turned)
            keys.append(Keyframe(f / fps, (x, y, z), (a, b, c)))
        self._checkpoint(f"move {box.name}")
        box.keys = [k for k in sorted(box.keys, key=lambda k: k.time) if k.time < keys[0].time - 1e-9] + keys
        self._invalidate()
        return {"name": box.name, "keys": len(keys), **self._said_in_world(box.name, p)}

    def _move_character(self, c: Any, to, by, given: dict) -> dict:
        from .commands import CommandError

        _only(given, "a character", ("bob", "bob_seconds", "repeat"))
        if any(given.get("turn", (0.0, 0.0, 0.0))[:2]) or given.get("face") == "turn and tilt":
            raise CommandError("a character turns about Z only")
        from ..solvers.character import root_at

        fps = self.scene.settings.fps
        base = np.asarray(c.position, float)
        r0 = np.asarray(root_at(c, float(given.get("start_frame", 0.0)) / fps) or (0.0,) * 4, float)
        p = _way(to, by, given, base + r0[:3])
        own = p["face"] == "no"
        frames, yaw = _frames(p, fps, 6.0), None
        # the poses keyed from here on stay, on the new way; those after it stand where it ends
        posed = [round(float(k.time) * fps, 4) for k in c.keys if k.time * fps > frames[0]]
        frames = sorted({*frames, *(f for f in posed if min(abs(f - x) for x in frames) > 0.01)})
        self._checkpoint(f"move {c.name}")
        self._checkpoint = lambda label: None  # one undo step for all of its keys
        try:
            for f in frames:
                R, at = M.at(p, f, fps)
                a = math.degrees(math.atan2(R[1, 0], R[0, 0])) + (r0[3] if own else 0.0)
                yaw = a if yaw is None else yaw + (a - yaw + 180.0) % 360.0 - 180.0
                self.pose_key(c.name, f, root=[*(float(x) for x in at - base), float(yaw)])
        finally:
            del self._checkpoint
        return {"name": c.name, "keys": len(frames), **_said(p, fps), "note": "it slides: its legs do not walk"}


_SIMULATED = ("{name!r} is simulated, so the simulation decides where it goes: push it with a Force (create_force), or move an "
              "animated_box or the shape it is made from")  # fmt: skip


def _matrix(q) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(np.asarray(q, float)).as_matrix()


def _only(given: dict, what: str, refused: tuple) -> None:
    from .commands import CommandError

    bad = [k for k in refused if k in given and given[k] != M.DEFAULTS[k]]
    if bad:
        raise CommandError(f"{what} can't take {', '.join(bad)}; only things made of nodes can")


def _ends(to, by, start) -> dict:
    if to is not None:
        return {"end": [float(x) for x in to]}
    return {"end": [float(a) + float(b) for a, b in zip(start, by, strict=True)]} if by is not None else {}


def _way(to, by, given: dict, here) -> dict:
    """Move settings for something keyed: it sets off from ``here`` unless ``start`` is given."""
    from .commands import CommandError

    if to is None and by is None:
        raise CommandError("say where it goes: to (a point) or by (an offset)")
    p = {**M.DEFAULTS, "start": [float(x) for x in here], **given}
    return {**p, **_ends(to, by, p["start"])}


def _frames(p: dict, fps: float, apart: float = 2.0) -> list[float]:
    """The frames to key: both ends, and between them every ``apart`` frames (at most 120 keys)."""
    n = float(p["seconds"]) * float(fps)
    k = min(max(round(n / apart), 1), 119)
    return [round(float(p["start_frame"]) + n * i / k, 4) for i in range(k + 1)]


def _span(p: dict, fps: float) -> tuple[float, float]:
    a = float(p["start_frame"])
    return a, a + float(p["seconds"]) * float(fps)


def _put(M4: np.ndarray, x) -> list[float]:
    return [round(float(v), 9) for v in M4[:3, :3] @ np.asarray(x, float) + M4[:3, 3]]


def _said(p: dict, fps: float) -> dict:
    a, b = _span(p, fps)
    return {"start": [float(x) for x in p["start"]], "end": [float(x) for x in p["end"]], "frames": [a, b]}


def _last_of(g: G.Graph, name: str, inside) -> str | None:
    """The one node of a subnet that hands on what the subnet makes: its Effect Output, or its one loose end."""
    from .commands import CommandError

    inside = sorted(inside)
    ends = [k for k in inside if g.nodes[k]["type"] == "effect_output"]
    if not ends:
        for k in inside:
            outs = {s.name for s in g.type_of(k).outputs if s.type in M.TYPES}
            if outs and not any(e["to"] in inside for e in g.links if e["from"] == k and e["out"] in outs):
                ends.append(k)
        used = [k for k in ends if g.data.get("display") == k or any(e["from"] == k for e in g.links)]
        ends = used if used else ends
    if len(ends) > 1:
        raise CommandError(f"{name!r} makes {len(ends)} separate things; move one of them: {', '.join(ends)}")
    return ends[0] if ends else None


def _end(g: G.Graph, node: str, out: str, kind: str) -> tuple[str, str, bool]:
    """(node, its output, is it a Move already): the last thing that shapes only this object, down its one wire."""
    if g.nodes[node]["type"] == "effect_output":  # what is wired into it is drawn, so the move goes before it
        up = next((e for e in g.links if e["to"] == node), None)
        if up is not None:
            node, out = up["from"], up["out"]
    seen = {node}
    while g.nodes[node]["type"] != M.TYPES[kind]:
        ways = [e for e in g.links if e["from"] == node and e["out"] == out]
        if len(ways) != 1 or ways[0]["to"] in seen:
            break
        nxt = ways[0]["to"]
        t = g.type_of(nxt)
        takes = [s for s in t.inputs if s.type == kind]
        gives = [s for s in t.outputs if s.type == kind]
        if len(takes) != 1 or takes[0].multi or len(gives) != 1 or t.category in ("solver", "output") or t.name == "effect_output" or "_begin" in t.name:
            break
        node, out = nxt, gives[0].name
        seen.add(node)
    return node, out, g.nodes[node]["type"] == M.TYPES[kind]
