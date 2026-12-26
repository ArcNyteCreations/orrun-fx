# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands that set a scene with things (docs/PLACING.md): let them fall and settle, drop a pile of copies, stand reference
pictures round the work, hang ropes, cables and chains and things along them."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import attach as AT
from . import placing_nodes as PN
from . import nodegraph as G
from . import groups as GR
from . import progress
from . import scene_objects as SO
from . import validate as V

PLACING_COMMANDS = ("settle_objects", "drop_copies", "add_reference_pictures", "hang_cable", "hang_on_cable")
SHAPES = ("compound", "convex hull")
MOST = 400  # things that fall at once
VIEWS = {"front": (90.0, 0.0, 0.0), "back": (90.0, 0.0, 180.0), "right": (90.0, 0.0, 90.0), "left": (90.0, 0.0, -90.0),
         "top": (0.0, 0.0, 0.0), "bottom": (180.0, 0.0, 0.0)}  # the turn of a picture seen from that side
HOW = {"density": (1000.0, 0.001, 1e6), "friction": (0.5, 0.0, 2.0), "bounciness": (0.0, 0.0, 1.0), "damping_translation": (0.04, 0.0, 1.0),
       "damping_rotation": (0.1, 0.0, 1.0), "substeps": (8, 1, 100), "iterations": (8, 1, 200), "seconds": (10.0, 0.1, 120.0)}


def _err(msg: str) -> Exception:
    from .commands import CommandError

    return CommandError(msg)


class PlacingCommands:
    """Mixed into Engine (core/commands.py)."""

    scene: Any
    motion: Any
    _as_one: Any
    _edit: Any
    _shape: Any
    _several: Any
    _name: Any
    _is_land: Any
    _kind_of: Any
    _cooked_to: Any
    _carried: Any
    _transform_node: Any
    _origin: Any
    _object_channels: Any
    _child: Any
    transform_change: Any
    list_objects: Any
    effect_outputs: Any
    geometry: Any
    field: Any
    duplicate_object: Any
    place_object: Any
    group_objects: Any
    add_shape: Any
    add_empty: Any
    attach_object: Any
    object_look: Any
    _tops: Any
    show_object: Any

    # -- settling -------------------------------------------------------------------------------------
    def settle_objects(self, objects: list, shape: str = "compound", density: float = 1000.0, friction: float = 0.5, bounciness: float = 0.0,
                       damping_translation: float = 0.04, damping_rotation: float = 0.1, substeps: int = 8, iterations: int = 8, seconds: float = 10.0,
                       frame: float = 0.0, bake_to_keyframes: bool = False) -> dict:
        """Let ``objects`` fall from where they are until they lie still, against each other and on everything else that shows, and
        leave them there: nothing floats and nothing overlaps. Real falling, not a snap to what is below: they tip, roll, slide and
        lean. What starts inside something is raised out of it first. ``shape`` is what they collide as: "compound" (their own, with
        its hollows) or "convex hull" (faster). ``bake_to_keyframes`` keys the fall itself from ``frame`` on. One undo step.
        Returns each object's shift [m], whether all lie ``still``, and the largest gap and overlap left [m]."""
        from ..rigid import settle as S

        how = self._fall_settings(shape, density, friction, bounciness, damping_translation, damping_rotation, substeps, iterations, seconds, frame)
        if not isinstance(bake_to_keyframes, bool):
            raise _err("bake_to_keyframes is true or false")
        keys = self._several(objects)
        if len(keys) > MOST:
            raise _err(f"at most {MOST} things can fall at once")
        for k in keys:
            self._can_fall(k, frame, bake_to_keyframes)
        keys = self._tops(keys)  # what hangs on another one goes with it
        things = [S.Thing(self._name(k), self._solid(k, frame)) for k in keys]
        got = self._settled(things, keys, frame, how, bake_to_keyframes)
        starts = [t.shape.lo * 0.5 + t.shape.hi * 0.5 for t in things]
        with self._as_one(f"settle {self._name(keys[0])}" if len(keys) == 1 else f"settle {len(keys)} objects"):
            if bake_to_keyframes:
                self._key_fall(keys, got.path, frame)
            else:
                for k, M in zip(keys, got.moves, strict=True):
                    if not np.allclose(M, np.eye(4), atol=1e-9):
                        zero = np.zeros(3)  # turned about the origin, then shifted
                        self._edit(*self.transform_change(k, M[:3, 3], M[:3, :3], np.ones(3), zero, frame))
        moved = {k: [round(float(x), 5) for x in M[:3, :3] @ c + M[:3, 3] - c] for k, c, M in zip(keys, starts, got.moves, strict=True)}
        return {"objects": moved, **_told(got)}

    def drop_copies(self, objects: list, count: int = 10, on: str | None = None, at: list | None = None, spread: float = 0.0, seed: int = 0,
                    random_size: float = 0.0, shape: str = "compound", density: float = 1000.0, friction: float = 0.5, bounciness: float = 0.0,
                    damping_translation: float = 0.04, damping_rotation: float = 0.1, substeps: int = 8, iterations: int = 8,
                    seconds: float = 10.0, frame: float = 0.0) -> dict:
        """Make a pile: ``count`` copies of ``objects`` (in turn), each turned at random, dropped over an object (``on``: into a crate, onto
        a bench) or a place (``at`` [x, y, z]), and left where they come to rest, as settle_objects does. ``spread`` [m] is the radius they
        are dropped within; 0: what fits the object, or a heap. ``random_size`` 0.2 makes each up to a fifth smaller or larger. Every
        copy is an object of its own, and all of them are a group. The objects themselves stay where they are. One undo step."""
        from scipy.spatial.transform import Rotation

        from ..rigid import settle as S
        from .commands import _check

        how = self._fall_settings(shape, density, friction, bounciness, damping_translation, damping_rotation, substeps, iterations, seconds, frame)
        _check(V.check_int, count, "count", 1, MOST)
        _check(V.check_int, seed, "seed", 0, 1_000_000)
        _check(V.check_number, spread, "spread", 0.0, 1000.0)
        _check(V.check_number, random_size, "random_size", 0.0, 0.9)
        if (on is None) == (at is None):
            raise _err("say what to drop them on: an object (on) or a place (at)")
        keys = self._several(objects)
        for k in keys:
            self._can_fall(k, frame, False)
        solids = [self._solid(k, frame) for k in keys]
        rng = np.random.default_rng(seed)
        if on is not None:
            target = self._shape(on)[0]
            if target in keys:
                raise _err("drop them on something else than themselves")
            box = self._solid(target, frame)
            c = np.array([*(0.5 * (box.lo + box.hi))[:2], box.hi[2]])
            half = 0.5 * (box.hi - box.lo)[:2] - 0.5 * min(s.size for s in solids)
            half = np.maximum(half, 0.0) if spread == 0.0 else np.array([spread, spread])
        else:
            from .object_commands import _vec

            assert at is not None
            c = _vec(at, "at")
            r = spread or 0.6 * max(s.size for s in solids) * count ** (1.0 / 3.0)
            half = np.array([r, r])
        things = []
        shared: dict[int, tuple] = {}
        for i in range(count):
            j = i % len(keys)
            if j not in shared:
                hulls = _asked(S.solids, solids[j], "hull" if shape == "convex hull" else "compound")
                shared[j] = (hulls, solids[j].skin())
            hulls, skin = shared[j]
            k = 1.0 + float(rng.uniform(-random_size, random_size))
            s: Any = solids[j]
            if random_size > 0.0:
                s = S.Sized(s, k)
                hulls, skin = s.parts(hulls), skin * k
            M = np.eye(4)
            M[:3, :3] = Rotation.random(random_state=rng).as_matrix()
            things.append(S.Thing(f"{self._name(keys[j])} {i + 1}", s, hulls, skin, M))
        _stack(things, c, half, rng)
        got = self._settled(things, [], frame, how, False)
        made = []
        with self._as_one(f"drop {count} {'copies' if count > 1 else 'copy'} of {self._name(keys[0])}"):
            for i, t in enumerate(things):
                progress.report(i, count, "placing the copies")
                k = t.shape.k if isinstance(t.shape, S.Sized) else 1.0
                new = self.duplicate_object(keys[i % len(keys)])["id"]
                self._edit(*self.transform_change(new, t.M[:3, 3], t.M[:3, :3], np.full(3, k), np.zeros(3), frame))
                made.append(SO.of_node(self.scene.graph, self._shape(new)[1]) or new)
            group = self.group_objects(made, _group_name(self._name(keys[0])))["name"] if count > 1 else None
        return {"objects": made, "group": group, **_told(got)}

    # -- reference pictures -----------------------------------------------------------------------------
    def add_reference_pictures(self, pictures: dict, height: float = 2.0, at: list | None = None, distance: float | None = None,
                               opacity: float = 1.0, background: bool = False) -> dict:
        """Stand pictures round a place to model against: ``pictures`` is {view: file}, a view being front, back, left, right (or side),
        top or bottom, and a file a picture, a numbered sequence (name_####.png) or a video. They all come out ``height`` [m] tall, stand on
        the ground at ``at`` and turn to their view, each ``distance`` [m] behind the middle (none: far enough to leave room between them).
        ``background`` keeps them behind everything and seen from the front only. They are objects, seen only in the view and never
        in a render; their other settings are on the node (get_node). Several are a group, References. One undo step."""
        from .commands import _check
        from .object_commands import _vec

        if not isinstance(pictures, dict) or not pictures or not all(isinstance(v, str) and v.strip() for v in pictures.values()):
            raise _err("pictures is {view: file}, such as {'front': 'C:/refs/front.png', 'side': 'C:/refs/side.png'}")
        _check(V.check_number, height, "height", 0.001, 10_000.0)
        _check(V.check_number, opacity, "opacity", 0.0, 1.0)
        if not isinstance(background, bool):
            raise _err("background is true or false")
        views = {"right" if k == "side" else k: v for k, v in pictures.items()}
        if len(views) < len(pictures) or set(views) - set(VIEWS):
            raise _err(f"a view is one of {[*VIEWS, 'side']}, each once (side is the right one)")
        c = np.zeros(3) if at is None else _vec(at, "at")
        if at is None:
            c[2] = max(self.scene.ground_height(), -1e5)
        shape = {k: _picture_size(v) for k, v in views.items()}
        wide = {k: height * w / h for k, (w, h) in shape.items()}
        far = 0.55 * max(wide.values()) if distance is None else float(_check(V.check_number, distance, "distance", 0.0, 10_000.0))
        made = {}
        with self._as_one("add reference pictures" if len(views) > 1 else "add a reference picture"):
            for k, path in views.items():
                w, h = shape[k]
                R = _turn(VIEWS[k])
                middle = c - far * R[:, 2] + [0.0, 0.0, 0.5 * height]
                if k in ("top", "bottom"):
                    middle = c + [0.0, 0.0, 0.0 if k == "top" else height]
                new = self.add_shape(PN.PICTURE, f"Reference {k}", {
                    "picture": path.strip(), "center": [float(x) for x in middle], "size": float(height * max(1.0, w / h)), "opacity": float(opacity),
                    **({"depth": "back", "side": "front"} if background else {})})  # fmt: skip
                self.place_object(new["id"], rotation=list(VIEWS[k]))
                made[k] = SO.of_node(self.scene.graph, self._shape(new["id"])[1]) or new["id"]
            if len(made) > 1:
                self.group_objects(list(made.values()), "References")
        return {"objects": made, "height": height, "width": {k: round(v, 4) for k, v in wide.items()}}

    # -- cables ---------------------------------------------------------------------------------------
    def hang_cable(self, start: list | None = None, end: list | None = None, start_on: str | None = None, end_on: str | None = None,
                   kind: str = "rope", sag: float | None = None, length: float | None = None, thickness: float | None = None,
                   name: str | None = None, frame: float = 0.0) -> dict:
        """Hang a "rope", "cable" or "chain" between two points, in the curve its own weight gives it. ``start`` and ``end`` are [x, y, z];
        with ``start_on`` or ``end_on`` that end is held by an object and follows it (no point given: the middle of its top), through an
        empty that can be moved on its own. ``sag`` [m] is how far it hangs below the straight line, or ``length`` [m] how much of it there is
        (neither: a tenth of the way). One that is held by an object keeps its length when that moves. More settings are on its node:
        wind, link size, points. One undo step."""
        from .commands import _check
        from .object_commands import _vec

        if kind not in PN.KINDS:
            raise _err(f"kind is one of {list(PN.KINDS)}")
        if sag is not None and length is not None:
            raise _err("give the sag or the length, not both")
        _check(V.check_number, frame, "frame", -1e6, 1e6)
        ends, on = {"start": start, "end": end}, {"start": start_on, "end": end_on}
        at: dict[str, np.ndarray] = {}
        for k in ends:
            holder = on[k]
            if ends[k] is not None:
                at[k] = _vec(ends[k], k)
            elif holder is not None:
                key = self._child(holder)[0]
                body = self._solid(key, frame) if key not in self.scene.object_names() and SO.end_of(self.scene.graph or G.empty(), key) and self._faces(key, frame) else None
                if body is not None:
                    at[k] = np.array([*(0.5 * (body.lo + body.hi))[:2], body.hi[2]])
                else:
                    M = AT.Places(self.scene.graph, self.scene, frame, self.motion).place(key)
                    if M is None:
                        raise _err(f"where {self._name(key)} is at frame {frame:g} is not known: give the point too")
                    at[k] = M[:3, 3]
        if not at:
            at = {"start": np.array([-2.0, 0.0, 2.5]), "end": np.array([2.0, 0.0, 2.5])}
        if len(at) < 2:
            raise _err("a cable has two ends: give a point or an object for each")
        way = at["end"] - at["start"]
        d = float(np.linalg.norm(way))
        if d < 1e-6:
            raise _err("its two ends are at the same place")
        flat, up = float(np.linalg.norm(way[:2])), float(way[2])
        if sag is not None:
            _check(V.check_number, sag, "sag", 0.0, 1e5)
        if length is not None:
            _check(V.check_number, length, "length", d * (1.0 - 1e-9), 1e6)
        s = PN.sag_of(flat, up, max(length, d)) if length is not None else 0.1 * d if sag is None else float(sag)
        whole = float(length) if length is not None else PN.length_for(flat, up, s)
        t = float(_check(V.check_number, thickness, "thickness", 1e-5, 1e4)) if thickness is not None else {"rope": 0.02, "cable": 0.012, "chain": 0.008}[kind]
        params = {"kind": kind, "start": _list(at["start"]), "end": _list(at["end"]), "sag": round(s, 9), "length": round(max(whole, 0.001), 9), "thickness": t,
                  "by": "length" if length is not None or any(on.values()) else "sag"}  # fmt: skip
        held = {}
        label = name or kind.capitalize()
        with self._as_one(f"hang a {kind}"):
            for k, holder in on.items():
                if holder is not None:
                    e = self.add_empty(f"{label} {k}", _list(at[k]), 0.05)["id"]
                    self.attach_object([e], self._child(holder)[0], frame=frame)
                    params[f"{k}_on"] = held[k] = e
            new = self.add_shape(PN.CABLE, label, params)
            look = {"rope": ([0.42, 0.31, 0.19], None, 0.95), "cable": ([0.02, 0.02, 0.022], "rubber", 0.5), "chain": (None, "steel", 0.4)}[kind]
            self.object_look(new["id"], colour=look[0], material=look[1], roughness=look[2])
        return {**new, "ends": held, "sag": round(s, 4), "length": round(whole, 4)}

    def hang_on_cable(self, cable: str, objects: list | None = None, hang: str | None = None, count: int = 8, distance: float | None = None,
                      drop: float = 0.0, size: float = 1.0, random_turn: float = 0.0, uneven: float = 0.0, seed: int = 0, hide: bool = True) -> dict:
        """Hang things along a cable (hang_cable): ``objects``, in turn, each by the middle of its top, or ready ones: ``hang`` "bulbs", "flags" or
        "cloths" (washing). ``count`` of them, or one every ``distance`` [m]; ``drop`` [m] below it. They hang straight down, move with the cable and lean
        with it in the wind. ``hide`` takes the objects themselves out of the view and renders; they go on being what hangs there, so a
        change to one shows on all. One undo step."""
        from .commands import _check

        _check(V.check_int, count, "count", 1, 100_000)
        _check(V.check_int, seed, "seed", 0, 1_000_000)
        for k, v, lo, hi in (("distance", distance, 1e-4, 1e5), ("drop", drop, 0.0, 1e4), ("size", size, 1e-4, 1e4), ("random_turn", random_turn, 0.0, 360.0), ("uneven", uneven, 0.0, 1.0)):
            if v is not None:
                _check(V.check_number, v, k, lo, hi)
        if not isinstance(hide, bool):
            raise _err("hide is true or false")
        key, end = self._shape(cable)
        base = AT.base_of(self.scene.graph, end)
        if self.scene.graph["nodes"][base]["type"] != PN.CABLE:
            raise _err(f"{self._name(key)} is not a cable: hang_cable makes one")
        if (objects is None) == (hang is None):
            raise _err("say what to hang: objects, or ready ones with hang")
        if hang is not None and hang not in PN.HANG[1:]:
            raise _err(f"hang is one of {list(PN.HANG[1:])}")
        things = [self._shape(k) for k in self._several(objects)] if objects is not None else []
        for k, n in things:
            if k == key or base in SO.upstream(self.scene.graph, n):
                raise _err("a cable can't hang on itself")
            self._solid(k, 0.0)
        params = {"hang": hang or "things", "by": "count" if distance is None else "distance", "count": count, "drop": float(drop), "size": float(size),
                  "random_turn": float(random_turn), "uneven": float(uneven), "seed": seed, **({"distance": float(distance)} if distance is not None else {})}
        with self._as_one(f"hang {hang or 'things'} on {self._name(key)}"):
            def change(g: G.Graph) -> str:
                SO.adopt(g, g.data.get("display"))
                SO.adopt(g, end)
                x, y = g.nodes[base].get("pos") or [0.0, 0.0]
                node = g.add_node("hang_along", None, params, [x + 220.0, y + 120.0])
                g.connect(base, "curve", node, "curve")
                for _k, n in things:
                    out = next(s for s in g.type_of(n).outputs if s.type in ("field", "geometry"))
                    if out.type == "field":
                        mesh = g.add_node("field_to_mesh", None, None, [x, y + 240.0])
                        g.connect(n, out.name, mesh, g.type_of(mesh).inputs[0].name)
                        n, out = mesh, g.type_of(mesh).outputs[0]
                    g.connect(n, out.name, node, "things")
                new = SO.fresh(g.data, node)
                what = {"bulbs": "Bulbs", "flags": "Flags", "cloths": "Washing"}.get(hang or "", "Hung things")
                SO.put(g.data, new, node=node, label=SO.fresh_label(g.data, what, self.scene.object_names()), look=dict(SO.look(g.data, things[0][1])) or None if things else None)
                g.data["display"] = node
                return new

            new = self._edit("hang things", change)
            self.attach_object([new], key, keep=False)  # it takes on the whole place of the cable, whose curve it reads
            if hide:
                for k, _n in things:
                    self.show_object(k, view=False, render=False)
        return {"id": new, "name": self._name(new), "node": SO.end_of(self.scene.graph, new), "cable": key}

    def _faces(self, key: str, frame: float) -> bool:
        return self._body(self._shape(key)[1], frame) is not None

    # -- cables whose ends are let go -----------------------------------------------------------------
    def _cable_holders(self) -> set[str]:
        data = self.scene.graph or G.empty()
        return {data["nodes"][k]["params"][on] for k in PN.tied(data) for _e, on in PN.ENDS if data["nodes"][k]["params"].get(on)}

    def _holds_with(self, keys: list[str]) -> list[str]:
        """The empties that tie the cables among ``keys`` to other objects among them."""
        data = self.scene.graph or G.empty()
        on = dict.fromkeys(h for k in keys for h in AT.cable_ends(data, k))
        return [h for h in on if set(AT.parents_of(data, h)) & set(keys)]

    def _holds_cables(self, keys: set[str]) -> bool:
        return bool(keys & self._cable_holders())

    def _freed_cables(self, holders: set[str] | None) -> dict[str, dict]:
        """What to set on the cables so that their ends stay where they are without ``holders``."""
        return PN.let_go(self.scene.graph or G.empty(), self.scene, holders, 0.0, self.motion)

    def _let_cables_go(self, keys: set[str]) -> None:
        free = self._freed_cables(keys)

        def change(g: G.Graph) -> None:
            for k, v in free.items():
                for p, x in v.items():
                    g.set_param(k, p, x)

        if free:
            self._edit("let the cable go", change)

    def _cables_among(self, made: dict[str, str]):
        """Copied together ({original: copy}): the copied cables hang on the copied holders, and what hangs on a cable on its copy.
        A change for the graph; asked with None, whether there is anything to do."""
        data = self.scene.graph
        base = {k: AT.base_of(data, end) for k in (*made, *made.values()) if (end := SO.end_of(data, k)) is not None}
        ends = [(base[made[k]], on, made[data["nodes"][base[k]]["params"][on]]) for k in made if k in base and made[k] in base
                for _e, on in PN.ENDS if data["nodes"][base[k]]["type"] == PN.CABLE and data["nodes"][base[k]]["params"].get(on) in made]  # fmt: skip
        copy_of = {base[k]: base[new] for k, new in made.items() if k in base and new in base}
        wires = [(e, copy_of[e["from"]]) for e in data["links"] if e["to"] in copy_of.values() and e["in"] == "curve" and e["from"] in copy_of
                 and data["nodes"][e["to"]]["type"] == SO.HANG]  # fmt: skip

        def change(g: G.Graph | None) -> bool:
            if g is not None:
                for node, on, holder in ends:
                    g.set_param(node, on, holder)
                for e, new in wires:
                    g.disconnect(e["from"], e["out"], e["to"], e["in"])
                    g.connect(new, e["out"], e["to"], e["in"])
            return bool(ends or wires)

        return change

    # -- the fall -------------------------------------------------------------------------------------
    def _fall_settings(self, shape, density, friction, bounciness, move, turn, substeps, iterations, seconds, frame) -> dict:
        from .commands import _check

        if shape not in SHAPES:
            raise _err(f"shape is one of {list(SHAPES)}")
        given = dict(zip(HOW, (density, friction, bounciness, move, turn, substeps, iterations, seconds), strict=True))
        for k, v in given.items():
            _check(V.check_int if isinstance(HOW[k][0], int) else V.check_number, v, k, *HOW[k][1:])
        _check(V.check_number, frame, "frame", -1e6, 1e6)
        g = -float(self.scene.settings.gravity[2])
        if g < 0.01:
            raise _err("the scene has no gravity, so nothing falls")
        return {"shape": "hull" if shape == "convex hull" else "compound", "gravity": g, "density": density, "friction": friction, "bounce": bounciness,
                "damping": (move, turn), "substeps": substeps, "iterations": iterations, "seconds": seconds}

    def _can_fall(self, key: str, frame: float, bake: bool) -> None:
        data, name = self.scene.graph or G.empty(), self._name(key)
        if key in self.scene.object_names():
            raise _err(f"{name} is simulated: it falls by itself when the shot plays")
        if key.startswith(AT.LIGHT) or AT.is_camera(data, key):
            raise _err(f"{name} has no body that could fall")
        key, node = self._shape(key)
        if self._is_land(node):
            raise _err("The land stays where it is; let the other things fall on it")
        carrier, own = self._carried(node)
        g = G.Graph(data)
        if carrier or any(data["nodes"][k].get("anim") or data["nodes"][k].get("expr") for k in AT.placing(data, own)):
            raise _err(f"{name} is animated: remove its keys or expressions first, or let it fall without it")
        for p in AT.parents_of(data, key):
            if not self._cooked_to(p, frame):
                raise _err(f"where {self._name(p)} is at frame {frame:g} is not known yet: play or bake up to it first")
        if bake and AT.stages((g.data.get("props") or {}).get(key)):
            raise _err(f"{name} is attached to something, so its fall can't be keyed: clear its parent first")

    def _solid(self, key: str, frame: float):
        """The shape of an object where it is at a frame, to fall or to be fallen on."""
        node = self._shape(key)[1]
        s = self._body(node, frame)
        if s is None:
            raise _err(f"{self._name(key)} has no body that could fall or hold anything")
        return s

    def _body(self, node: str, frame: float):
        """The solid shape of what a node makes, or None: nothing there, or no faces."""
        from ..rigid import settle as S
        from . import instances as I

        try:
            f = self.field(node, frame)
            if f is not None:
                return S.FieldShape(f)
            geo = I.real(self.geometry(node, frame=frame))
            tris, _ = geo.triangles()
            return S.mesh_shape(np.asarray(geo.P, float), tris) if len(tris) else None
        except S.SettleError:
            return None

    def _still(self, keys: list[str], frame: float, lo, hi) -> list:
        """Everything else that shows and is near enough to be met, as shapes."""
        from ..rigid import settle as S
        from . import instances as I
        from .commands import CommandError

        data = self.scene.graph or G.empty()
        apart = {*keys, *(c for k in keys for c in AT.children(data, k, deep=True))}
        apart |= {c for c in SO.records(data) if set(AT.cable_ends(data, c)) & apart}  # a rope tied to it comes along
        apart |= {c for k in list(apart) for c in AT.children(data, k, deep=True)}
        mine = {self._shape(k)[1] for k in keys}
        rows = self.list_objects()["objects"]
        hid = GR.off(data, "view")
        nodes = [o["node"] for o in rows if o["node"] and o["view"] and o["id"] not in apart | hid and o["inside"] is None]
        for out in self.effect_outputs():  # a ready-made model shown beside the object on display
            nodes += [e["from"] for e in data["links"] if e["to"] == out]
        shapes: list = []
        for node in dict.fromkeys(n for n in nodes if n not in mine):
            try:
                if self._kind_of(data, node) == "geometry":
                    geo = self.geometry(node, frame=frame)
                    if not geo.count("point"):
                        continue
                    a, b = I.box_of(geo)
                    if np.any(np.asarray(a)[:2] > hi[:2]) or np.any(np.asarray(b)[:2] < lo[:2]):
                        continue
                s = self._body(node, frame)
            except CommandError:  # a node that can't cook is not there to be met; its own message says why
                continue
            if s is not None:
                shapes.append(s)
        away = {o["id"] for o in rows if not o["node"] and not o["view"]}
        where = AT.Places(data, self.scene, frame, self.motion)
        for b in (*self.scene.rigid_boxes, *self.scene.animated_boxes):
            M = None if b.name in away else where.place(b.name)
            if M is not None:
                shapes.append(S.BoxShape(M[:3, 3], M[:3, :3], b.half_extents))
        for m in self.scene.mesh_colliders:
            if m.name not in away and len(m.points):
                shapes.append(S.mesh_shape(np.asarray(m.points, float) + np.asarray(m.position, float), np.asarray(m.triangles, int)))
        return shapes

    def _settled(self, things: list, keys: list[str], frame: float, how: dict, path: bool):
        """The fall itself: ``things`` end where they come to rest."""
        from ..rigid import settle as S

        words = {"shapes": "reading the shapes", "ground": "reading what they fall on", "fall": "falling", "touch": "settling"}
        at = [t.M[:3, 3] + 0.5 * (t.shape.lo + t.shape.hi) for t in things]
        reach = 16.0 * max(t.shape.size for t in things) + 5.0
        still = self._still(keys, frame, np.min(at, 0) - reach, np.max(at, 0) + reach)
        ground: float | None = self.scene.ground_height()
        a, b = np.min(at, 0), np.max(at, 0)
        if any(s.land and s.lo[2] < ground and (s.lo[:2] <= a[:2]).all() and (s.hi[:2] >= b[:2]).all() for s in still):
            ground = None  # land with valleys below the floor is the ground there; a rug or a sheet is not
        if self.scene.tank is not None:
            ground = float(self.scene.tank.lo[2])
        return _asked(S.settle, things, still, plane=ground, keep_path=path,
                      tell=lambda what, i, n: progress.report(i, n, words[what]), **how)

    def _key_fall(self, keys: list[str], path: list, frame: float) -> None:
        """The fall as keys of each object's own place, one a frame."""
        from ..rigid.settle import STEP
        from .field_nodes import _euler
        from .object_commands import AXES, _matrix, _near

        fps = float(self.scene.settings.fps)
        n = int(np.ceil((len(path) - 1) * STEP * fps))

        def change(g: G.Graph) -> None:
            for j, k in enumerate(keys):
                node = self._shape(k)[1]
                kind = self._kind_of(self.scene.graph, node)
                end = self._transform_node(g, node, kind, self._origin(node, frame))
                t, r, piv = (self._object_channels(g, end, p, frame) for p in ("translate", "rotate", "pivot"))
                R, rows, last = _matrix(r), [], r
                for i in range(n + 1):
                    M = path[min(round(i / fps / STEP), len(path) - 1) if i < n else -1][j]
                    last = np.array(_near(_euler(M[:3, :3] @ R), last))
                    rows.append((frame + i, M[:3, :3] @ (piv + t) + M[:3, 3] - piv, last))
                for a, c in enumerate(AXES):
                    g.set_keys(end, f"translate.{c}", [[f, round(float(x[a]), 9), "linear"] for f, x, _ in rows])
                    g.set_keys(end, f"rotate.{c}", [[f, round(float(q[a]), 9), "linear"] for f, _, q in rows])

        self._edit("key the fall", change)


def _list(v) -> list[float]:
    return [float(x) for x in v]


def _turn(deg) -> np.ndarray:
    from .object_commands import _matrix

    return _matrix(deg)


def _picture_size(path: str) -> tuple[int, int]:
    """(width, height) of a picture, of a video, or of the first picture of a sequence that is there."""
    import glob
    import os

    import av

    path = path.strip()
    if "#" in path and not os.path.exists(path):
        n = path.count("#")
        there = sorted(glob.glob(glob.escape(path).replace("#" * n, "[0-9]" * n)))
        path = there[0] if there else path
    if not os.path.isfile(path):
        raise _err(f"there is no picture at {path}")
    try:
        with av.open(path) as box:
            c = box.streams.video[0].codec_context
            w, h = int(c.width), int(c.height)
    except Exception:  # noqa: BLE001 - whatever is in the file, it is not a picture
        w = h = 0
    if w < 1 or h < 1:
        raise _err(f"{os.path.basename(path)} is not a picture or video this app can read")
    return w, h


def _group_name(first: str) -> str:
    """A name a group can have, from an object's."""
    return f"{first.replace(',', ' ')[: GR.MAX_NAME - 5].strip() or 'Dropped'} pile"


def _asked(do, *args, **kw):
    """Runs a step of the fall; why it can't be done reaches the user in its own words."""
    from ..rigid.settle import SettleError

    try:
        return do(*args, **kw)
    except SettleError as e:
        raise _err(str(e)[:1].upper() + str(e)[1:]) from None


def _told(got) -> dict:
    return {"still": got.still, "seconds": round(got.seconds, 2), "gap": round(max(got.gap), 5), "overlap": round(max(got.overlap), 5)}


def _stack(things: list, c, half, rng) -> None:
    """Puts things over ``c`` in layers, close but apart, so that they fall as if tipped out of a basket."""
    wide = 1.02 * max(float(np.linalg.norm(t.shape.hi - t.shape.lo)) for t in things)
    n = np.maximum(np.floor(2.0 * np.asarray(half) / wide).astype(int) + 1, 1)
    room = [(i, j) for i in range(n[0]) for j in range(n[1])]
    free = np.maximum(np.asarray(half) - 0.5 * (n - 1) * wide, 0.0)
    z, k = float(c[2]) + 0.05 * wide, 0
    while k < len(things):
        shift = rng.uniform(-free, free)
        for i, j in rng.permutation(room)[: len(things) - k]:
            t = things[k]
            mid = t.M[:3, :3] @ (0.5 * (t.shape.lo + t.shape.hi))
            t.M[:3, 3] = np.array([c[0] + (i - 0.5 * (n[0] - 1)) * wide + shift[0], c[1] + (j - 0.5 * (n[1] - 1)) * wide + shift[1], z + 0.5 * wide]) - mid
            k += 1
        z += wide


__all__ = ["PLACING_COMMANDS", "PlacingCommands"]
