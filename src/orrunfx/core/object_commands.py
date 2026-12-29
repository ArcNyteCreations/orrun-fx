# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands for whole objects, whatever makes them: add, name, show, pick, move, duplicate, key and delete
(docs/SCENE_OBJECTS.md)."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import move_nodes as M
from . import attach as AT
from . import nodegraph as G
from . import scene_objects as SO
from . import validate as V

OBJECT_COMMANDS = ("list_objects", "add_shape", "rename_object", "show_object", "object_look", "object_collides", "activate_object", "transform_object",
                   "object_place", "place_object", "duplicate_object", "combine_objects", "join_objects", "remove_object", "key_object")
OBJECT_READS = ("list_objects", "object_place")
COMBINE = {"cut": "subtract", "join": "union", "overlap": "intersect"}  # how: the Boolean's mode
# a transform node for each kind of result: (its type, the wire's name)
MOVER = {"field": ("field_transform", "field"), "geometry": ("transform_geometry", "geometry")}
# what a lone shape's own size settings are, for a stretch along one axis (a field's scale is even)
STRETCH = {"field_box": (("size", 0), ("size", 1), ("size", 2)), "field_cylinder": (None, None, ("height", None)),
           "field_cone": (None, None, ("height", None))}
ROUND = {"field_cylinder": ("radius",), "field_cone": ("bottom_radius", "top_radius")}  # grow along X and Y together
KEYED = {"location": ("translate",), "rotation": ("rotate",), "scale": ("scale",),
         "all": ("translate", "rotate", "scale")}
AXES = "xyz"


def is_place(n: dict) -> bool:
    """Whether a node says where an object is: a transform step that was not applied to the shape."""
    return n["type"] in ("field_transform", "transform_geometry") and not n["params"].get("applied")


def _vec(v, what: str) -> np.ndarray:
    from .commands import CommandError, _check

    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise CommandError(f"{what} is [x, y, z]")
    for x in v:
        _check(V.check_number, x, what, -1e6, 1e6)
    return np.array(v, float)


def _matrix(deg) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("xyz", np.asarray(deg, float), degrees=True).as_matrix()


def _near(deg, last) -> list[float]:
    """The same turn written as close to ``last`` as it can be, so a keyed turn goes the way it was dragged."""
    a = np.asarray(deg, float)
    b = np.array([a[0] + 180.0, 180.0 - a[1], a[2] + 180.0])  # the other way to say it
    last = np.asarray(last, float)
    a, b = (x - 360.0 * np.round((x - last) / 360.0) for x in (a, b))
    return [round(float(x), 9) for x in (a if np.abs(a - last).sum() <= np.abs(b - last).sum() + 1e-6 else b)]


class ObjectCommands:
    """Mixed into Engine (core/commands.py)."""

    scene: Any
    _edit: Any
    _find: Any
    _snap: Any
    _as_one: Any
    _let_go: Any
    motion: Any
    own_space: Any
    _origin_of: Any
    _cooked_to: Any
    _bake: Any
    attach_object: Any
    _constraint_keys: Any
    _holds_cables: Any
    _let_cables_go: Any
    _freed_cables: Any
    _undo: Any
    _redo: Any
    field: Any
    geometry: Any
    delete_object: Any
    get_animation: Any
    get_object_props: Any
    set_object_props: Any

    # -- reading --------------------------------------------------------------------------------------
    def list_objects(self) -> dict:
        """Every object of the scene in the order of the list: {id, name, node (the end of its chain, for a shape), kind,
        view, render, inside (the object it is a part of)}. ``active`` is the one the tools work on."""
        from ..render.object_settings import gone

        data = self.scene.graph or G.empty()
        rec, inside, owners = SO.records(data), SO.parents(data), SO.Owners(data)
        out = []
        for k, r in rec.items():
            n = SO.end_of(data, k)
            if n is not None:
                out.append({"id": k, "name": SO.shown_name(data, k, owners), "node": n, "kind": self._kind_of(data, n), "view": r.get("view", True),
                            "render": r.get("render", True), "inside": inside.get(k)})  # fmt: skip
        lone = data.get("display")
        if lone and lone in data["nodes"] and SO.of_node(data, lone) is None:
            out.append({"id": lone, "name": SO.shown_name(data, lone), "node": lone, "kind": self._kind_of(data, lone), "view": True, "render": True, "inside": None})
        hid, unrendered = gone(self.scene, view=True), gone(self.scene, view=False)
        for k in self.scene.object_names():
            if k.endswith(SO.COLLIDER):  # a shape's own Collides switch
                continue
            out.append({"id": k, "name": SO.label(data, k), "node": None, "kind": "simulated", "view": k not in hid,
                        "render": k not in unrendered, "inside": None})  # fmt: skip
        return {"objects": out, "active": SO.of_node(data, lone) or (lone if lone in data["nodes"] else None)}

    @staticmethod
    def _kind_of(data: dict, node: str) -> str:
        return next((s.type for s in G.type_for(data["nodes"][node]).outputs if s.type in SO.SHOWN), "")

    def _shape(self, name: str) -> tuple[str, str]:
        """(object, its end node) of a shape; a lone displayed node is one too."""
        from .commands import CommandError

        data = self.scene.graph or G.empty()
        node = SO.end_of(data, name)
        if node is not None:
            return name, node
        if name in data["nodes"] and name not in self.scene.object_names():
            have = SO.of_node(data, name)
            return (have, SO.end_of(data, have) or name) if have else (name, name)
        have = [o["id"] for o in self.list_objects()["objects"] if o["node"]]
        raise CommandError(f"no shape {name!r}; shapes are {have}")

    # -- the list -------------------------------------------------------------------------------------
    def add_shape(self, type: str, name: str | None = None, params: dict | None = None, pos: list | None = None) -> dict:
        """Add a shape as an object of its own, beside what is there (create_node adds a loose node instead). ``type``
        is any node that needs no input and makes a field or geometry (field_box, field_sphere, box_mesh...); it
        becomes the active object. ``name`` is what the list calls it. One undo step."""
        from .commands import CommandError

        t = G.NODE_TYPES.get(type)
        if t is None or not any(s.type in SO.SHOWN for s in t.outputs):
            raise CommandError(f"{type!r} does not make a shape")
        text = self._label(name) if name is not None else None

        def change(g: G.Graph) -> str:
            SO.adopt(g, g.data.get("display"))  # what was shown alone stays in the scene
            node = g.add_node(type, None, params, pos)
            key = SO.fresh(g.data, node)
            nice = t.label.removeprefix("Field ").removeprefix("Mesh ")
            SO.put(g.data, key, node=node, label=SO.fresh_label(g.data, text or nice, self.scene.object_names()))
            g.data["display"] = node
            return key

        key = self._edit(f"add {name or t.label}", change)
        return {"id": key, "name": SO.label(self.scene.graph, key), "node": SO.end_of(self.scene.graph, key)}

    @staticmethod
    def _label(text) -> str:
        from .commands import CommandError

        if not isinstance(text, str) or not text.strip() or len(text.strip()) > SO.MAX_LABEL:
            raise CommandError(f"an object's name is a text of 1 to {SO.MAX_LABEL} letters")
        return text.strip()

    def rename_object(self, object: str, name: str) -> dict:
        """Give an object another name in the list. Commands go on using its id, so nothing that refers to it breaks.
        A name that is taken gets a number, as in Blender (Leg.001)."""
        text = self._label(name)
        key = self._any(object)

        def change(g: G.Graph) -> None:
            if key not in self.scene.object_names():
                SO.adopt(g, key if key in g.nodes else None)
            rest = {**g.data, SO.KEY: {k: r for k, r in SO.records(g.data).items() if k != key}}
            SO.put(g.data, key, label=SO.fresh_label(rest, text, [n for n in self.scene.object_names() if n != key]))

        self._edit(f"rename {SO.label(self.scene.graph, key)}", change)
        return {"id": key, "name": SO.label(self.scene.graph, key)}

    def _any(self, name: str) -> str:
        """An object's id: a simulated one's name, or a shape's."""
        if name in self.scene.object_names():
            return name
        return self._shape(name)[0]

    def show_object(self, object: str, view: bool | None = None, render: bool | None = None) -> dict:
        """Show or hide an object in the view, and in the final render (None: as it is)."""
        from .commands import CommandError

        if any(v is not None and not isinstance(v, bool) for v in (view, render)):
            raise CommandError("view and render are true or false")
        key = self._any(object)
        now = {k: v for k, v in (("view", view), ("render", render)) if v is not None}
        if key in self.scene.object_names():  # a simulated object keeps these with its other small settings
            if now:
                self.set_object_props(key, {f"show_{'viewport' if k == 'view' else k}": v for k, v in now.items()})
            v = self.get_object_props(key)["values"]
            return {"id": key, "view": v["show_viewport"], "render": v["show_render"]}

        def change(g: G.Graph) -> None:
            SO.adopt(g, key if key in g.nodes else None)
            SO.put(g.data, key, **now)

        if now:
            self._edit(f"{'show' if all(now.values()) else 'hide'} {SO.label(self.scene.graph, key)}", change)
        r = SO.records(self.scene.graph).get(key, {})
        return {"id": key, "view": r.get("view", True), "render": r.get("render", True)}

    def object_look(self, object: str, colour: list | None = None, material: str | None = None, roughness: float | None = None,
                    metallic: float | None = None, clear: bool = False) -> dict:
        """What an object looks like, the same in the view and in every render: a base ``material``, with its ``colour`` ([red,
        green, blue], 0 to 1, sRGB), ``roughness`` and ``metallic`` in place of the material's. What is left out stays;
        ``clear`` starts from nothing. With no arguments it only answers. One undo step."""
        from .commands import CommandError

        key = self._any(object)
        was = {} if clear else dict(SO.records(self.scene.graph).get(key, {}).get("look") or {})
        now: dict[str, Any] = {**was, **{k: v for k, v in (("material", material), ("roughness", roughness), ("metallic", metallic)) if v is not None}}
        if material is not None and colour is None and material != was.get("material"):  # another material: in its own colours
            now = {"material": material, **{k: v for k, v in (("roughness", roughness), ("metallic", metallic)) if v is not None}}
        if colour is not None:
            now["colour"] = list(colour) if isinstance(colour, (list, tuple)) else colour
        try:
            SO.check_look(now)
        except ValueError as e:
            raise CommandError(str(e)) from None

        def change(g: G.Graph) -> None:
            if key not in self.scene.object_names():
                SO.adopt(g, key if key in g.nodes else None)
            SO.put(g.data, key, look=now or None)

        if clear or now != was:
            self._edit(f"material of {SO.label(self.scene.graph, key)}", change)
        return {"id": key, **now}

    def object_collides(self, object: str, on: bool = True, friction: float | None = None) -> dict:
        """Whether cloth, liquid, smoke and rigid bodies stop at a shape. It follows every later change of the shape. Rigid
        bodies meet a keyed shape where it is at the first frame; the others follow it as it moves. One undo step."""
        from .commands import CommandError, _check

        if not isinstance(on, bool):
            raise CommandError("on is true or false")
        key, node = self._shape(object)
        was = SO.records(self.scene.graph).get(key, {}).get("collides")
        mu = (0.5 if was is None else was) if friction is None else _check(V.check_number, friction, "friction", 0.0, 2.0)
        now = float(mu) if on else None
        if on:
            if not AT.known_before(self.scene, self.scene.graph, key):
                raise CommandError(f"{SO.label(self.scene.graph, key)} hangs on something the simulation moves, so nothing can stop at it")
            outs = [s.type for s in G.type_for(self.scene.graph["nodes"][node]).outputs]
            if "field" not in outs:
                raise CommandError(f"{SO.label(self.scene.graph, key)} is a mesh, and only field shapes can collide so far. Use a shape "
                                   "from Add > Shape")
            lo, hi = self.field(node, frame=0.0).bounds()
            if not np.all(np.isfinite([lo, hi])) or not np.all(hi > lo):
                raise CommandError(f"{SO.label(self.scene.graph, key)} is empty or endless, so nothing can stop at it")

        def change(g: G.Graph) -> None:
            SO.adopt(g, node)
            SO.put(g.data, SO.of_node(g.data, node) or key, collides=now)

        if now != was:
            self._edit(f"{SO.label(self.scene.graph, key)} {'collides' if on else 'lets things through'}", change)
        return {"id": SO.of_node(self.scene.graph, node) or key, "collides": on, "friction": now}

    def activate_object(self, object: str) -> dict:
        """Make a shape the active one, which the modelling tools work on. Picking is not an edit: no undo step."""
        key, node = self._shape(object)
        if self.scene.graph.get("display") != node:
            undo, redo = list(self._undo), list(self._redo)

            def change(g: G.Graph) -> None:
                SO.adopt(g, g.data.get("display"))  # what was shown alone stays in the scene
                g.set_flag(node, "display", True)

            self._edit("pick", change)
            self._undo[:], self._redo[:] = undo, redo
        return {"id": key, "node": node}

    def remove_object(self, object: str) -> dict:
        """Delete an object: a simulated one, or a shape with every step that made it and that nothing else uses. What hangs on
        it stays where it is at the first frame."""
        from .commands import _drop_props

        if object in self.scene.object_names():
            out = self.delete_object(object)
            if object in SO.records(self.scene.graph):  # its name went with it
                self.scene.graph = dict(self.scene.graph)
                SO.drop(self.scene.graph, [object])
            return out
        key, node = self._shape(object)
        if AT.children(self.scene.graph, key) or self._holds_cables({key}):
            with self._as_one(f"delete {SO.label(self.scene.graph, key)}"):
                self._let_cables_go({key})
                self._drop_children(key)
                return self.remove_object(key)
        gone = self._own_nodes(node)
        gone |= self._made_of(gone)

        def change(g: G.Graph) -> None:
            SO.drop(g.data, [key, *(k for k in gone if k in SO.records(g.data))])
            _drop_props(g.data, [key, *gone])
            shown = g.data.get("display") in gone
            for k in gone:
                g.remove_node(k)
            left = [r["node"] for r in SO.records(g.data).values() if r.get("node") in g.nodes]
            if shown and left:
                g.data["display"] = left[-1]

        self._edit(f"delete {SO.label(self.scene.graph, key)}", change)
        return {"deleted": key, "nodes": sorted(gone)}

    def _made_of(self, gone: set[str]) -> set[str]:
        """What cannot be without the shape made by ``gone``: the fire, water or grains that take their shape from it, and the
        domain and the solver that then have nothing left to work out."""
        data = self.scene.graph
        nodes, links = data["nodes"], data["links"]
        out = {k for k, n in nodes.items() if k not in gone and n["params"].get("shape") in ("model", "map") and n["params"].get("model") in gone}
        if any(nodes[k]["type"] == "gas_source" for k in out) and not any(n["type"] == "gas_source" for k, n in nodes.items() if k not in out):
            out |= {k for k, n in nodes.items() if n["type"] == "gas_domain"}
        for solver in {e["to"] for e in links if e["from"] in out and e["in"] == "objects"}:
            if solver not in out and all(e["from"] in out for e in links if e["to"] == solver and e["in"] == "objects"):
                out.add(solver)
        return out

    def _own_nodes(self, node: str) -> set[str]:
        """``node`` and the steps before it that feed nothing else."""
        data = self.scene.graph
        mine = SO.upstream(data, node) | {node}
        ends = {r["node"] for r in SO.records(data).values() if r.get("node") and r["node"] != node}
        while True:
            used = {e["from"] for e in data["links"] if e["from"] in mine and e["to"] not in mine} | (mine & ends)
            used -= {node}
            if not used:
                return mine
            mine -= used

    # -- moving ---------------------------------------------------------------------------------------
    def transform_object(self, object: str, move: list | None = None, turn: list | None = None, scale: Any = None,
                         pivot: list | None = None, frame: float | None = None) -> dict:
        """Move an object by ``move`` [m], turn it by ``turn`` (degrees about the world's X, then Y, then Z) and scale it by
        ``scale`` (a number, or [x, y, z] along its own axes), about ``pivot`` (none: its middle), all relative to
        how it is now. A shape gets one transform step that later calls go on using. On an object whose place is
        already keyed, this keys it at ``frame``. One undo step."""
        from .commands import CommandError

        d = np.zeros(3) if move is None else _vec(move, "move")
        dR = np.eye(3) if turn is None else _matrix(_vec(turn, "turn"))
        s = np.ones(3) if scale is None else _vec(scale if isinstance(scale, (list, tuple)) else [scale] * 3, "scale")
        if np.any(np.abs(s) < 1e-6):
            raise CommandError("scale is not 0")
        at = 0.0 if frame is None else float(frame)
        if object in self.scene.object_names():
            return self.move_simulated(object, d, dR, s, None if pivot is None else _vec(pivot, "pivot"), at)
        P = None if pivot is None else _vec(pivot, "pivot")
        end = self._edit(*self.transform_change(object, d, dR, s, P, at))
        key = SO.of_node(self.scene.graph, end) or end
        if self._carried(end)[0]:
            return {"id": key, "node": end, **{k: v for k, v in self.object_place(key, at).items() if k in ("location", "rotation", "scale")}}
        return {"id": key, "node": end, **self._place(end, at)}

    def transform_change(self, object: str, d, dR, s, P, at: float):
        """(the undo step's name, ``change(graph)``) of a transform of a shape: the app makes the same change on a copy
        while the mouse moves. ``dR`` is a rotation matrix, ``P`` the pivot (None: the shape's middle)."""
        from .commands import CommandError

        d, dR, s = np.asarray(d, float), np.asarray(dR, float), np.asarray(s, float)
        key, node = self._shape(object)
        carrier, node = self._carried(node)
        kind = self._kind_of(self.scene.graph, node)
        if self._is_land(node):
            raise CommandError("The land stays where it is; move the other things over it")
        if kind not in MOVER:
            raise CommandError(f"{SO.label(self.scene.graph, key)} can't be moved as a whole; move the nodes that make it")
        even = bool(np.allclose(s, s[0]) and s[0] > 0)
        if kind == "field" and not even:
            self._stretchable(node, s)  # refuses with the reason
        P = self._turns_about(key, carrier or node, at) if P is None else P
        d, dR, P = self._inward(key, d, dR, P, at)
        turned, sized = not np.allclose(dR, np.eye(3)), not np.allclose(s, 1.0)
        word = "scale" if sized else "rotate" if turned else "move"

        def change(g: G.Graph) -> str:
            if carrier:  # it is on its way from here to there: the whole way moves, and the turn and size are its own
                return self._transform_carried(g, carrier, node, kind, d, dR, s, P, at)
            if kind == "field" and not even:
                self._stretch(g, node, s, at)
                ds = np.ones(3)
            else:
                ds = s
            end = self._transform_node(g, node, kind, self._origin(node, at))
            self._apply(g, end, kind, d, dR, ds, P, at)
            return end

        return f"{word} {SO.label(self.scene.graph, key)}", change

    def _carried(self, node: str) -> tuple[str | None, str]:
        """(the Move that ends an object's chain or None, the step whose place is the object's own)."""
        data = self.scene.graph
        if data["nodes"][node]["type"] not in M.TYPES.values():
            return None, node
        before = next((e["from"] for e in data["links"] if e["to"] == node), None)
        return (node, before) if before else (None, node)

    def _on_the_way(self, g: G.Graph, carrier: str, at: float) -> tuple[np.ndarray, np.ndarray]:
        """What a Move does at a frame: (rotation (3, 3), shift (3,))."""
        fps = self.scene.settings.fps
        return M.at(g.params_at(carrier, at, fps), at, fps)

    def _shift_way(self, g: G.Graph, carrier: str, by, at: float) -> None:
        for p in ("start", "end"):
            was = self._object_channels(g, carrier, p, at)
            self._put(g, carrier, p, was, was + by, at)

    def _transform_carried(self, g: G.Graph, carrier: str, node: str, kind: str, d, dR, s, P, at: float) -> str:
        R, shift = self._on_the_way(g, carrier, at)
        c = self._object_channels(g, carrier, "pivot", at)
        here = R @ c + shift
        own = R @ (_matrix(self._object_channels(g, node, "rotate", at)) if g.nodes[node]["type"] == MOVER[kind][0] else np.eye(3))
        self._shift_way(g, carrier, P + d + dR @ (own * s) @ own.T @ (here - P) - here, at)
        if kind == "field" and not np.allclose(s, s[0]):
            self._stretch(g, node, s, at)
            s = np.ones(3)
        if not np.allclose(dR, np.eye(3)) or not np.allclose(s, 1.0):
            step = self._step_before(g, carrier, node, kind, self._origin(node, at))
            self._apply(g, step, kind, np.zeros(3), R.T @ dR @ R, s, c, at)
        return carrier

    @staticmethod
    def _step_before(g: G.Graph, carrier: str, node: str, kind: str, origin) -> str:
        """The transform step just before a Move, added when there is none."""
        type_, wire = MOVER[kind]
        if is_place(g.nodes[node]):
            return node
        x, y = g.nodes[node]["pos"]
        link = next(e for e in g.links if e["to"] == carrier)
        new = g.add_node(type_, g.unique_id(f"{node}_place"), {"pivot": [float(v) for v in origin]}, [x + 110.0, y + 60.0])
        if g.nodes[node].get("net"):
            g.edit_node(new)["net"] = g.nodes[node]["net"]
        g.connect(node, link["out"], new, wire)
        g.connect(new, g.type_of(new).outputs[0].name, carrier, link["in"])
        return new

    def _inward(self, key: str, d, dR, P, at: float):
        """A step in the world, in the space of what carries an object: (move, turn, pivot)."""
        if key not in AT.carried_names(self.scene.graph) or key in self.own_space:
            return d, dR, P
        where = AT.Places(self.scene.graph, self.scene, at, self.motion)
        F = where.hung(key)
        back = np.linalg.inv(F)
        R = AT.split(F)[1]
        seen = np.linalg.inv(where.carried(key))  # the pivot is a point of it as it is shown, with its constraints
        P2 = None if P is None else seen[:3, :3] @ np.asarray(P, float) + seen[:3, 3]
        return back[:3, :3] @ np.asarray(d, float), R.T @ np.asarray(dR, float) @ R, P2

    def move_simulated(self, name: str, d, dR, s, P, at: float = 0.0) -> dict:
        """transform_object of a simulated object, about its own middle when ``P`` is None."""
        return self._transform_simulated(name, *self._inward(name, d, dR, P, at)[:2], s, self._inward(name, d, dR, P, at)[2])

    def _drop_children(self, key: str) -> None:
        """Let go of an object that is about to be deleted, in every stage of what hangs on it."""
        from ..scene import object_props as OP

        for k in AT.children(self.scene.graph, key):
            p = (self.scene.graph.get("props") or {}).get(k, {})
            st = AT.stages(p)
            if all(s.parent in ("", key) for s in st) and len(st) == 1:
                self._let_go([k], True, 0.0)
                continue
            new = [{**{a: b for a, b in r.items() if a == "frame" or a in AT.KEYS}} for r in [{**p, "frame": 0.0}, *p.get("parent_later", ())]]
            for r in new:
                if r.get("parent") == key:
                    f = float(r["frame"])
                    F = AT.Places(self.scene.graph, self.scene, f, self.motion).hung(k)
                    for a in AT.KEYS:
                        r.pop(a, None)
                    r["parent_inverse"] = [float(v) for v in F.reshape(-1)]
                r.pop("parent_later", None)
            base = {a: new[0].get(a) for a in AT.KEYS}
            rest = {**base, "parent_later": new[1:]}
            self._edit("let go", lambda g, k=k, rest=rest: OP.apply(g.data, k, "shape", rest))

    def object_middle(self, object: str, frame: float = 0.0) -> list[float]:
        """The middle of a shape at a frame: what it turns and scales about. For the UI."""
        key, node = self._shape(object)
        return [float(x) for x in self._turns_about(key, node, frame)]

    def _turns_about(self, key: str, node: str, frame: float) -> np.ndarray:
        """The origin that was set for a shape (Set Origin, Apply), else the middle of it."""
        nodes = self.scene.graph["nodes"]
        if any(nodes[k]["params"].get("applied") for k in self._chain(node)):
            return self._origin_of(key, frame)
        return self._middle(node, frame)

    def shape_boxes(self, frame: float = 0.0) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """{object: (low corner, high corner)} of every shape that shows and has an end, at a frame."""
        g = self.scene.graph or G.empty()
        out, owners = {}, SO.Owners(g)
        for node in dict.fromkeys(([g["display"]] if g.get("display") in g["nodes"] and SO.display_shown(g) else []) + SO.shown(g)):
            try:
                f = self.field(node, frame)
                box = f.bounds() if f is not None else getattr(self.geometry(node, frame=frame), "bounds", lambda: None)()
            except Exception:  # noqa: BLE001 - a node that can't cook has no place; its own message says why
                continue
            if box is not None and np.all(np.abs(np.asarray(box, float)) < 1e5):
                out[owners.of(node) or node] = (np.asarray(box[0], float), np.asarray(box[1], float))
        return out

    def _middle(self, node: str, frame: float) -> np.ndarray:
        """The middle of what a node makes at a frame."""
        f = self.field(node, frame)
        if f is not None:
            lo, hi = f.bounds()
        else:
            geo = self.geometry(node, frame=frame)
            box = None if geo is None else geo.bounds()
            if box is None:  # an empty: where it is
                key = SO.of_node(self.scene.graph, node)
                where = AT.Places(self.scene.graph, self.scene, frame, self.motion)
                return (where.carried(key or node) @ AT.own_place(self.scene.graph, node, frame, self.scene.settings.fps))[:3, 3]
            lo, hi = box
        m = 0.5 * (np.asarray(lo, float) + np.asarray(hi, float))
        return np.where(np.isfinite(m) & (np.abs(m) < 1e5), m, 0.0)

    def _is_land(self, node: str) -> bool:
        """A built terrain: the view, water and scatters read it from its own node, so a transform step after it would hide it."""
        types = [G.type_for(self.scene.graph["nodes"][k]) for k in self._chain(node)]  # (a rock is a shape like any other)
        return any(t.category == "terrain" and any(s.type == "terrain" for s in (*t.inputs, *t.outputs)) for t in types)

    def _base(self, node: str) -> str:
        """The shape an object's chain starts from: back along each step's first input."""
        return AT.base_of(self.scene.graph, node)

    def _chain(self, node: str) -> list[str]:
        """``node`` and the steps before it, back along each step's first input to the shape it starts from."""
        return AT.chain(self.scene.graph, node)

    def _origin(self, node: str, at: float) -> np.ndarray:
        """The point an object is placed by, before its transform step: the centre of the shape it starts from."""
        way = self._chain(node)
        nodes, g = self.scene.graph["nodes"], G.Graph(self.scene.graph)
        c = self._object_channels(g, way[-1], "center", at) if "center" in nodes[way[-1]]["params"] else None
        movers = {t for t, _ in MOVER.values()}
        for k in reversed(way if nodes[node]["params"].get("applied") else way[1:]):  # moved before a later step (a hole cut in a placed crate): it is where that put it
            if nodes[k]["type"] in movers and nodes[k]["params"].get("applied"):
                c = self._object_channels(g, k, "origin", at)
            elif c is None:
                continue
            elif nodes[k]["type"] in movers:
                piv, t, r, s = (self._object_channels(g, k, p, at) for p in ("pivot", "translate", "rotate", "scale"))
                c = piv + t + (_matrix(r) * s) @ (c - piv)
            elif nodes[k]["type"] in M.TYPES.values():
                R, shift = self._on_the_way(g, k, at)
                c = R @ c + shift
        return np.zeros(3) if c is None else c

    def _placed_before(self, node: str, at: float) -> tuple[np.ndarray, float]:
        """(turn, size) that places further back in an object's chain give it: a hole cut into a turned crate comes after its place,
        and the crate is still turned. Back to where a transform was applied."""
        nodes, g = self.scene.graph["nodes"], G.Graph(self.scene.graph)
        R, size = np.eye(3), 1.0
        if nodes[node]["params"].get("applied"):
            return R, size
        for k in self._chain(node)[1:]:
            if nodes[k]["type"] not in {t for t, _ in MOVER.values()}:
                continue
            s = self._object_channels(g, k, "scale", at)
            if nodes[k]["params"].get("applied") or not np.allclose(s, s[0]):  # (a stretch then a turn is no turn and size)
                break
            R, size = R @ _matrix(self._object_channels(g, k, "rotate", at)), size * float(s[0])
        return R, size

    def object_place(self, object: str, frame: float = 0.0) -> dict:
        """Where a shape is at a frame: ``location`` [m] of the centre of the shape it starts from, ``rotation`` (degrees, XYZ)
        and ``scale``, with ``even`` when it scales by one number, ``keyed`` (which of them have keys) and ``base`` (the
        node that holds its size)."""
        from .commands import CommandError

        key, node = self._shape(object)
        data = self.scene.graph
        carrier, node = self._carried(node)
        kind = self._kind_of(data, node)
        if kind not in MOVER or self._is_land(node):
            raise CommandError(f"{SO.label(data, key)} has no place of its own")
        c = self._origin(node, frame)
        out = {"id": key, "even": kind == "field", "base": self._base(node), "location": [float(x) for x in c],
               "rotation": [0.0] * 3, "scale": [1.0] * 3, "keyed": []}
        n = data["nodes"][node]
        if is_place(n):
            now = self._place(node, frame)
            piv = self._object_channels(G.Graph(data), node, "pivot", frame)
            L = piv + np.array(now["location"]) + (_matrix(now["rotation"]) * np.array(now["scale"])) @ (c - piv)
            out.update(location=[round(float(x), 9) for x in L], rotation=now["rotation"], scale=now["scale"],
                       keyed=[w for w in ("location", "rotation", "scale") if any(a.split(".")[0] == KEYED[w][0] for a in n.get("anim", {}))])
        R0, size = self._placed_before(node, frame)
        if not np.allclose(R0, np.eye(3)):
            from .field_nodes import _euler

            out["rotation"] = [round(float(x), 9) + 0.0 for x in _near(_euler(_matrix(out["rotation"]) @ R0), out["rotation"])]
        if size != 1.0:
            out["scale"] = [round(float(x) * size, 9) for x in out["scale"]]
        if carrier:  # where it is on its way; its turn is its own, before the way turns it
            R, shift = self._on_the_way(G.Graph(data), carrier, frame)
            out["location"] = [round(float(x), 9) for x in R @ np.array(out["location"]) + shift]
        return out

    def place_object(self, object: str, location: list | None = None, rotation: list | None = None, scale: Any = None,
                     frame: float | None = None) -> dict:
        """Put a shape at a ``location`` [m], ``rotation`` (degrees, XYZ) and ``scale`` (a number, or [x, y, z]), as the sidebar's
        Transform does; what is left out stays. It turns and scales about its own centre. Keyed ones are keyed at
        ``frame``. One undo step."""
        from .commands import CommandError

        at = 0.0 if frame is None else float(frame)
        was = self.object_place(object, at)
        L = _vec(location, "location") if location is not None else np.array(was["location"])
        r = _vec(rotation, "rotation") if rotation is not None else np.array(was["rotation"])
        s = _vec(scale if isinstance(scale, (list, tuple)) else [scale] * 3, "scale") if scale is not None else np.array(was["scale"])
        if np.any(np.abs(s) < 1e-6):
            raise CommandError("scale is not 0")
        if was["even"] and (not np.allclose(s, s[0]) or s[0] < 0):
            raise CommandError("This shape scales evenly: give one number above 0, or change its size")
        key, node = self._shape(object)
        carrier, node = self._carried(node)
        kind = self._kind_of(self.scene.graph, node)
        c = self._origin(node, at)
        Rb, size = self._placed_before(node, at)
        if not np.allclose(Rb, np.eye(3)):  # what its last step adds to the turn and size it has by then
            from .field_nodes import _euler

            last = self._object_channels(G.Graph(self.scene.graph), node, "rotate", at) if is_place(self.scene.graph["nodes"][node]) else np.zeros(3)
            r_end = np.array(_near(_euler(_matrix(r) @ Rb.T), last))
        else:
            r_end = r
        s_end = s / size
        if carrier:  # its place moves the whole way; the turn and size are set on its own step, where that is now
            R0, shift = self._on_the_way(G.Graph(self.scene.graph), carrier, at)
            by, L = L - np.array(was["location"]), R0.T @ (np.array(was["location"]) - shift)

        def change(g: G.Graph) -> str:
            middle = c
            if carrier:
                self._shift_way(g, carrier, by, at)
                if np.allclose(r, was["rotation"]) and np.allclose(s, was["scale"]):
                    return carrier
                end = self._step_before(g, carrier, node, kind, c)
            else:
                own = g.nodes[node]["params"].get("center")
                end = self._transform_node(g, node, kind, self._origin(node, at))
                if own is not None and end != node:  # a plain shape went to the middle of its own space
                    middle = c + np.asarray(g.nodes[node]["params"]["center"], float) - np.asarray(own, float)
            t0, r0, s0 = (self._object_channels(g, end, p, at) for p in ("translate", "rotate", "scale"))
            piv = self._object_channels(g, end, "pivot", at)
            self._put(g, end, "translate", t0, L - piv - (_matrix(r_end) * s_end) @ (middle - piv), at)
            self._put(g, end, "rotate", r0, r_end, at)
            self._put(g, end, "scale", s0, s_end, at)
            return end

        self._edit(f"transform {SO.label(self.scene.graph, key)}", change)
        return self.object_place(key if key in SO.records(self.scene.graph) else SO.of_node(self.scene.graph, node) or key, at)

    @staticmethod
    def _transform_node(g: G.Graph, node: str, kind: str, origin) -> str:
        """The transform step at the end of a chain, added when there is none. It turns and scales about ``origin``, the
        shape's own centre, so it also stays in place between two keys of a turn."""
        type_, wire = MOVER[kind]
        if is_place(g.nodes[node]):
            return node
        x, y = g.nodes[node]["pos"]
        out = next(s.name for s in g.type_of(node).outputs if s.type == kind)
        if SO.of_node(g.data, node) is None:  # shown by an Effect Output of its own until now: that would go on showing it where it was
            for e in [e for e in g.links if e["from"] == node and g.nodes[e["to"]]["type"] == "effect_output"]:
                g.remove_node(e["to"])
        SO.adopt(g, node)
        key = SO.of_node(g.data, node)
        params = {"pivot": [float(v) for v in origin]}
        own = g.nodes[node]["params"].get("center")
        lone = not any(e["to"] == node or e["from"] == node for e in g.links)
        if type_ == "field_transform" and lone and own is not None and not g.nodes[node].get("anim") and np.allclose(own, origin):
            # a plain shape is moved to the middle of its own space, so the place it is keyed at is the Location the sidebar shows
            params = {"translate": params["pivot"]}
            g.set_param(node, "center", [0.0, 0.0, 0.0])
        new = g.add_node(type_, g.unique_id(f"{node}_place"), params, [x + 220.0, y])
        if g.nodes[node].get("net"):
            g.edit_node(new)["net"] = g.nodes[node]["net"]
        g.connect(node, out, new, wire)
        SO.put(g.data, key or node, node=new)
        if g.data.get("display") == node:
            g.data["display"] = new
        return new

    def _object_channels(self, g: G.Graph, node: str, param: str, at: float) -> np.ndarray:
        fps = self.scene.settings.fps
        v = g.nodes[node]["params"][param]
        if isinstance(v, (list, tuple)):
            return np.array([g.channel_value(node, f"{param}.{c}", at, fps) for c in AXES])
        return np.array([g.channel_value(node, param, at, fps)] * 3)

    def _apply(self, g: G.Graph, node: str, kind: str, d, dR, s, P, at: float) -> None:
        t, r, sc = (self._object_channels(g, node, p, at) for p in ("translate", "rotate", "scale"))
        piv = self._object_channels(g, node, "pivot", at)
        R = _matrix(r)
        A = R * sc  # its matrix now; p' = piv + t + A (p - piv)
        q = np.linalg.solve(A, P - t - piv)  # the point of the shape that is at the pivot
        R2, sc2 = dR @ R, sc * s
        t2 = P + d - piv - (R2 * sc2) @ q
        from .field_nodes import _euler

        r2 = _near(_euler(R2), r) if not np.allclose(dR, np.eye(3)) else list(r)
        self._put(g, node, "translate", t, t2, at)
        self._put(g, node, "rotate", r, r2, at)
        self._put(g, node, "scale", sc, sc2, at)

    def _put(self, g: G.Graph, node: str, param: str, was, now, at: float) -> None:
        """A setting's new value: keyed at the frame where it is animated, else set."""
        now = [round(float(x), 9) for x in now]
        if np.allclose(was, now, rtol=0.0, atol=1e-9):
            return
        plain = g.nodes[node]["params"][param]
        vector = isinstance(plain, (list, tuple))
        anim = g.nodes[node].get("anim", {})
        chans = [f"{param}.{c}" for c in AXES] if vector else [param]
        if any(anim.get(c) for c in chans):
            for c, v in zip(chans, now if vector else now[:1], strict=True):
                g.set_keyframe(node, c, at, v)
        else:
            g.set_param(node, param, now if vector else now[0])

    def _stretchable(self, node: str, s) -> tuple[str, np.ndarray, list[str]]:
        """(the lone shape whose own size a stretch changes, the stretch along that shape's axes, the steps applied to it,
        first to last), or why there is none."""
        from .commands import CommandError

        data, s = self.scene.graph, np.asarray(s, float)
        base, applied = node, []
        if data["nodes"][base]["type"] == "field_transform":
            while data["nodes"][base]["type"] == "field_transform" and (base == node or data["nodes"][base]["params"].get("applied")):
                if data["nodes"][base]["params"].get("applied"):
                    applied.insert(0, base)
                base = next((e["from"] for e in data["links"] if e["to"] == base), "")
                if not base:
                    raise CommandError("There is no shape to stretch")
        for k in reversed(applied):  # its axes as they were before each applied turn
            R = np.abs(_matrix(data["nodes"][k]["params"]["rotate"]))
            if not np.allclose(R, np.round(R), atol=1e-6):
                raise CommandError("Its rotation was applied, so it can't be stretched along one axis: that would slant it. Change its size in "
                                   "the sidebar instead")  # fmt: skip
            s = np.array([s[int(np.argmax(R[:, j]))] for j in range(3)])
        type_ = data["nodes"][base]["type"]
        own, wide = STRETCH.get(type_), type_ in ROUND and abs(s[0] - s[1]) < 1e-9
        if own is None or any(own[i] is None and abs(s[i] - 1.0) > 1e-9 and not (wide and i < 2) for i in range(3)) or np.any(s < 0):
            raise CommandError("This shape scales evenly: a stretch along one axis would thin its walls and edges. Change its size in "
                               "the sidebar instead")  # fmt: skip
        return base, s, applied

    def can_stretch(self, object: str, axis: int) -> bool:
        """Whether an object can grow along one of its axes alone (its shape's own size changes). For the UI."""
        return self.stretch_axes(object, axis) == [axis]

    def stretch_axes(self, object: str, axis: int) -> list[int]:
        """The axes that grow when one does: that one alone, the two across a cylinder, or all three."""
        from .commands import CommandError

        for axes in ([axis], *([axis, k] for k in range(3) if k != axis)):
            try:
                self._stretchable(self._carried(self._shape(object)[1])[1], [2.0 if k in axes else 1.0 for k in range(3)])
            except CommandError:
                continue
            return axes
        return [0, 1, 2]

    def _stretch(self, g: G.Graph, node: str, s, at: float) -> None:
        base, along, applied = self._stretchable(node, s)
        if applied:  # the shape grows from its own middle: it is put back so that its set origin stays
            c = self._object_channels(g, base, "center", at)
            for k in applied:
                piv, t, r, sc = (self._object_channels(g, k, p, at) for p in ("pivot", "translate", "rotate", "scale"))
                c = piv + t + (_matrix(r) * sc) @ (c - piv)
            o = self._object_channels(g, applied[-1], "origin", at)
            self._put(g, applied[-1], "translate", t, t + (1.0 - np.asarray(s, float)) * (o - c), at)
        s = along
        for i, own in enumerate(STRETCH[g.nodes[base]["type"]]):
            if own is None:
                continue
            param, comp = own
            was = self._object_channels(g, base, param, at)
            self._put(g, base, param, was, was * [s[i] if comp is None or k == comp else 1.0 for k in range(3)], at)
        for param in ROUND.get(g.nodes[base]["type"], ()) if abs(s[0] - 1.0) > 1e-12 else ():
            was = self._object_channels(g, base, param, at)
            self._put(g, base, param, was, was * s[0], at)

    def _place(self, node: str, at: float) -> dict:
        g = G.Graph(self.scene.graph)
        return {"location": [float(x) for x in self._object_channels(g, node, "translate", at)],
                "rotation": [float(x) for x in self._object_channels(g, node, "rotate", at)],
                "scale": [float(x) for x in self._object_channels(g, node, "scale", at)]}

    def _transform_simulated(self, name: str, d, dR, s, P) -> dict:
        """A simulated object starts from its settings: its place, its turn where it has one, its size."""
        from ..library.objects import MOVES
        from .commands import CommandError
        from .field_nodes import _euler

        data = self.scene.graph
        n = data["nodes"].get(name)
        own = MOVES.get(n["type"]) if n else None
        if not own:
            raise CommandError(f"{name} can't be moved this way; change its settings in the sidebar")
        p = n["params"]
        turns, sizes = not np.allclose(dR, np.eye(3)), not np.allclose(s, 1.0)
        if turns and "rotation" not in p:
            raise CommandError(f"{name} has no rotation setting")
        pts = {k: np.array(p[k], float) for k in own}
        mid = P if P is not None else (0.5 * (pts["lo"] + pts["hi"]) if "lo" in pts else pts[own[0]])
        if "lo" in pts:  # the corners are those of the box before its turn, which goes round its middle
            c, half = 0.5 * (pts["lo"] + pts["hi"]), 0.5 * (pts["hi"] - pts["lo"]) * np.abs(s)
            c = mid + d + dR @ ((c - mid) * s)
            now = {"lo": c - half, "hi": c + half}
        else:
            now = {k: mid + d + dR @ ((v - mid) * s) for k, v in pts.items()}
        new: dict[str, Any] = {k: [float(x) for x in v] for k, v in now.items()}
        if turns:
            new["rotation"] = _near(_euler(dR @ _matrix(p["rotation"])), p["rotation"])
        if sizes:
            if "half_extents" in p:
                new["half_extents"] = [float(a * abs(b)) for a, b in zip(p["half_extents"], s, strict=True)]
            elif "lo" not in pts:
                raise CommandError(f"{name} has no size to scale; change its settings in the sidebar")

        def change(g: G.Graph) -> None:
            for k, v in new.items():
                g.set_param(name, k, v)

        word = "scale" if sizes else "rotate" if turns else "move"
        self._edit(f"{word} {SO.label(data, name)}", change)
        return {"id": name, "node": name, **new}

    # -- copies and keys ------------------------------------------------------------------------------
    def combine_objects(self, object: str, other: str, how: str = "cut") -> dict:
        """Cut one shape with another, or join them: ``how`` is "cut" (``object`` loses what is inside ``other``), "join" (they
        become one) or "overlap" (only what is in both stays). ``object`` keeps its name, look and place; ``other`` becomes a part of
        it, listed under it, and can still be moved. One undo step."""
        from .commands import CommandError

        if how not in COMBINE:
            raise CommandError(f"how is one of {list(COMBINE)}")
        data = self.scene.graph
        (key, a), (tool, b) = self._shape(object), self._shape(other)
        for k, n in ((key, a), (tool, b)):
            if self._kind_of(data, n) != "field":
                raise CommandError(f"{SO.label(data, k)} is not a solid shape, so it can't be cut or joined")
        if a == b or b in SO.upstream(data, a) or a in SO.upstream(data, b):
            raise CommandError(f"{SO.label(data, tool)} is already a part of {SO.label(data, key)}" if a != b else
                               "Pick another shape to cut or join it with")  # fmt: skip
        out = next(s.name for s in G.type_for(data["nodes"][b]).outputs if s.type == "field")

        def change(g: G.Graph) -> str:
            SO.adopt(g, a)
            SO.adopt(g, b)
            mine, end = SO.of_node(g.data, a) or a, a
            n = g.nodes[a]
            if not (n["type"] == "field_boolean" and n["params"].get("mode") == COMBINE[how]):
                x, y = n["pos"]
                end = g.add_node("field_boolean", g.unique_id(f"{a}_{how}"), {"mode": COMBINE[how]}, [x + 220.0, y])
                if n.get("net"):
                    g.edit_node(end)["net"] = n["net"]
                g.connect(a, next(s.name for s in g.type_of(a).outputs if s.type == "field"), end, "a")
            g.connect(b, out, end, "b")
            SO.put(g.data, mine, node=end)
            g.data["display"] = end
            return end

        end = self._edit(f"{how} {SO.label(data, key)}", change)
        return {"id": SO.of_node(self.scene.graph, end), "node": end}

    def join_objects(self, objects: list, frame: float = 0.0) -> dict:
        """Make several solid shapes one object, so that joints can go between them (Rig mode) and they move as one. The first
        keeps its name, place and look, which all of it takes; the others become its parts, listed under it. A rig that the first
        has already gets them as parts too. All stay where they are at ``frame``: the parts are let go from what they were attached to,
        and what hung on them hangs on the whole. One undo step."""
        from .commands import CommandError, _check

        _check(V.check_number, frame, "frame", -1e6, 1e6)
        if not isinstance(objects, list) or len(set(map(str, objects))) < 2:
            raise CommandError("Name two shapes or more to join")
        data = self.scene.graph
        got = list(dict.fromkeys(self._shape(str(o)) for o in objects))
        if len(got) < 2:
            raise CommandError("They are one object already")
        for i, (key, n) in enumerate(got):
            if self._kind_of(data, n) != "field":
                raise CommandError(f"{SO.label(data, key)} is not a solid shape, so it can't be joined")
            if any(n in SO.upstream(data, m) for j, (_, m) in enumerate(got) if j != i):
                raise CommandError(f"{SO.label(data, key)} is already a part of another one of them")
        key, a = got[0]
        parts = [k for k, _ in got[1:]]
        steps = AT.chain(data, a)
        rig = next((i for i, n in enumerate(steps) if data["nodes"][n]["type"] in ("rig", "rig_pose")), None)
        if rig is not None and AT._movers(data, steps[:rig]) != steps[:rig]:
            rig = None  # cut or bent after its rig: the parts go beside all of it
        back = np.eye(4)
        if rig:  # moved since it was rigged: what goes into the rig is moved along with it, so it is put back by as much first
            M = AT._moved(G.Graph(data), steps[:rig], frame, float(self.scene.settings.fps))
            _x, R, k = AT.split(M)
            if not np.allclose(M[:3, :3], k * R, atol=1e-6 * max(1.0, k)):
                raise CommandError(f"{SO.label(data, key)} was stretched after it was rigged, so nothing can be added to its rig: scale it evenly first")
            back = np.linalg.inv(M)
        held = [k for k in parts if AT.stages((data.get("props") or {}).get(k))]
        if set(AT.parents_of(data, key)) & set(parts):  # it hung on what becomes a part of it
            held.append(key)
        for k in held:
            for p in AT.parents_of(data, k):
                if not self._cooked_to(p, frame):
                    raise CommandError(f"where {SO.label(data, p)} is at frame {frame:g} is not known yet: play or bake up to it first")
        hung = []  # (what hangs on a part all the time, how)
        for k, st in AT.attached(data).items():
            if len(st) == 1 and st[0].parent in parts and not st[0].part and k not in (key, *parts) and not AT.loops(data, k, key):
                hung.append(k)

        with self._as_one(f"join {len(got)} objects"):
            if held:
                self._let_go(held, True, frame)
            if not np.allclose(back, np.eye(4), atol=1e-12):
                for k in parts:
                    self._bake(k, back)
            end = self._join_parts(key, parts, rig is not None)
            for k in hung:
                self.attach_object([k], key, keep=True, frame=frame)
        return {"id": key if key in SO.records(self.scene.graph) else SO.of_node(self.scene.graph, end), "node": end}

    def _join_parts(self, key: str, parts: list[str], rigged: bool) -> str:
        """The union of the parts with an object, before its rig when it has one. Returns the object's last step."""
        from ..fields.commands import _insert_after

        a = self._shape(key)[1]
        others = [self._shape(k)[1] for k in parts]

        def out(g: G.Graph, n: str) -> str:
            return next(s.name for s in g.type_of(n).outputs if s.type == "field")

        def change(g: G.Graph) -> None:
            for n in (a, *others):
                SO.adopt(g, n)
            under = a
            if rigged:  # a rig joints the parts that go into it
                under = next(n for n in AT.chain(g.data, a)[::-1] if g.nodes[n]["type"] in ("rig", "rig_pose"))
                under = next(e["from"] for e in g.links if e["to"] == under and e["in"] == "field")
            both = under
            if not (g.nodes[under]["type"] == "field_boolean" and g.nodes[under]["params"].get("mode") == COMBINE["join"]):
                x, y = g.nodes[under]["pos"]
                both = g.add_node("field_boolean", g.unique_id(f"{under}_join"), {"mode": COMBINE["join"]}, [x + 220.0, y])
                if g.nodes[under].get("net"):
                    g.edit_node(both)["net"] = g.nodes[under]["net"]
                if under == a:
                    g.connect(under, out(g, under), both, "a")
                else:
                    _insert_after(g, under, both, "a")
            for n in others:
                g.connect(n, out(g, n), both, "b")
            end = both if under == a else a
            SO.put(g.data, SO.of_node(g.data, a) or key, node=end)
            g.data["display"] = end

        self._edit(f"join {len(parts) + 1} objects", change)
        return self.scene.graph["display"]

    def duplicate_object(self, object: str, move: list | None = None) -> dict:
        """A copy of an object, with its own steps, beside it by ``move`` [m] (none: in the same place, as in Blender,
        ready to be moved). It becomes the active one. One undo step."""
        from . import network_edit as NE
        from .commands import CommandError

        d = np.zeros(3) if move is None else _vec(move, "move")
        names = self.scene.object_names()
        if object in names:
            data = self.scene.graph
            if object not in (data or {}).get("nodes", {}):
                raise CommandError(f"{object} can't be copied: it was not made by a node")
            nodes, end = [object], object
        else:
            key, end = self._shape(object)
            nodes = sorted(SO.upstream(self.scene.graph, end) | {end})
        label = SO.label(self.scene.graph, self._any(object))
        apart = {"solver", "output"}
        if G.type_for(self.scene.graph["nodes"][end]).category in apart:
            raise CommandError(f"{label} is not an object, so it can't be duplicated here. Copy its node in the Node Editor instead")
        free = self._freed_cables(None)

        def change(g: G.Graph) -> tuple[str, str]:
            clip = NE.copy_nodes(g.data, [k for k in nodes if g.type_of(k).category not in apart])
            made = NE.paste_nodes(g, clip)
            for e in SO.looked_at(g.data, nodes):
                if not any(k["from"] == e["from"] and k["to"] == made[e["to"]] and k["in"] == e["in"] for k in g.links):
                    g.connect(e["from"], e["out"], made[e["to"]], e["in"])
            new = made[end]
            for e in list(g.links):  # what hangs on a cable: the copy hangs there too
                if e["to"] in made and e["from"] not in made and g.nodes[e["to"]]["type"] in (SO.HANG, "field_to_mesh"):
                    g.connect(e["from"], e["out"], made[e["to"]], e["in"])
            for k, v in free.items():  # a copied cable is held by nothing, so that it can be moved away
                if k in made:
                    for p, x in v.items():
                        g.set_param(made[k], p, x)
            text = SO.fresh_label(g.data, label, names)
            if object in names:
                for e in list(g.links):  # it is simulated by the same solver
                    if e["from"] == object:
                        self._wire_beside(g, new, e)
                props = (g.data.get("props") or {}).get(object)
                if props:
                    g.data["props"] = {**g.data["props"], new: dict(props)}
                SO.put(g.data, new, label=text, look=SO.records(g.data).get(object, {}).get("look"))
                return new, new
            SO.adopt(g, g.data.get("display"))
            SO.adopt(g, end)
            k = SO.fresh(g.data, new)
            SO.put(g.data, k, node=new, label=text, look=SO.look(g.data, end) or None,
                   collides=SO.records(g.data).get(SO.of_node(g.data, end) or "", {}).get("collides"))
            props = (g.data.get("props") or {}).get(SO.of_node(g.data, end))
            if props:  # it hangs on the same thing and is in the same groups
                g.data["props"] = {**g.data["props"], k: dict(props)}
            g.data["display"] = new
            return k, new

        was = object if object in names else SO.of_node(self.scene.graph, end) or ""
        key, node = self._edit(f"duplicate {label}", change)
        self._constraint_keys(was, key, copy=True)
        if np.any(d):
            undo = list(self._undo)
            self.transform_object(key, move=[float(x) for x in d])
            self._undo[:] = undo  # one step: it goes back to before the copy
        g = self.scene.graph
        return {"id": key, "name": SO.label(g, key), "node": SO.end_of(g, key) or node}

    @staticmethod
    def _wire_beside(g: G.Graph, new: str, e: dict) -> None:
        """Wire ``new`` in where the wire ``e`` goes, which stays: an input that takes one wire gets a Merge of both."""
        socket = next(s for s in g.type_of(e["to"]).inputs if s.name == e["in"])
        if not socket.multi:
            if socket.type != "objects":
                return
            both = g.add_node("merge")
            g.connect(e["from"], e["out"], both, "objects")
            g.connect(both, g.type_of(both).outputs[0].name, e["to"], e["in"])
            e = {**e, "to": both, "in": "objects"}
        g.connect(new, e["out"], e["to"], e["in"])

    def key_object(self, object: str, frame: float, what: str = "all") -> dict:
        """Key an object's place at a frame: ``what`` is location, rotation, scale or all. One undo step."""
        from .commands import CommandError, _check

        _check(V.check_choice, what, tuple(KEYED), "what")
        _check(V.check_number, frame, "frame", -1e6, 1e6)
        if object in self.scene.object_names():
            raise CommandError(f"{SO.label(self.scene.graph, object)} is moved by the simulation, so its place can't be keyed. Key a shape "
                               "instead, and turn on Collision for it to push simulated things")  # fmt: skip
        key, node = self._shape(object)
        carrier, node = self._carried(node)
        if carrier and what in ("all", "location"):
            raise CommandError(f"{SO.label(self.scene.graph, key)} is already animated to a point. Change where and when in its Animate to Point "
                               "settings, or key only its rotation or scale")  # fmt: skip
        kind = self._kind_of(self.scene.graph, node)
        if kind not in MOVER:
            raise CommandError(f"{SO.label(self.scene.graph, key)} can't be keyed as a whole; key the nodes that make it")

        def change(g: G.Graph) -> str:
            origin = self._origin(node, float(frame))
            end = self._step_before(g, carrier, node, kind, origin) if carrier else self._transform_node(g, node, kind, origin)
            for p in KEYED[what]:
                vector = isinstance(g.nodes[end]["params"][p], (list, tuple))
                v = self._object_channels(g, end, p, float(frame))
                for c, x in zip([f"{p}.{a}" for a in AXES] if vector else [p], v if vector else v[:1], strict=True):
                    g.set_keyframe(end, c, float(frame), float(x))
            return end

        end = self._edit(f"key {SO.label(self.scene.graph, key)} @ {frame:g}", change)
        return {"id": SO.of_node(self.scene.graph, end) or end, "node": end, "animation": self.get_animation(end)}


__all__ = ["OBJECT_COMMANDS", "OBJECT_READS", "ObjectCommands"]
