# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands for a character's drivers and the shapes added to its skin (docs/POSING.md, "Shapes and drivers")."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from . import drivers as DR
from . import skin_shapes as SS

DRIVER_COMMANDS = ("list_drivers", "add_driver", "set_driver", "remove_driver", "skin_shapes", "add_skin_shape", "key_skin_shape", "remove_skin_shape", "save_body_mesh")
DRIVER_READS = ("list_drivers", "skin_shapes")
SNAP = 1e-3  # frames


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _num(what: str, v, lo: float, hi: float) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        x = float("nan")
    if not lo <= x <= hi:
        raise _err(f"{what}: {lo:g} to {hi:g}, got {v!r}")
    return x


class DriverCommands:
    """Mixed into Engine with ControlCommands."""

    if TYPE_CHECKING:
        scene: Any

        def _tools_on(self, name: str) -> Any: ...
        def _tools_write(self, label: str, c, **fields) -> None: ...
        def _shape(self, name: str) -> tuple[str, str]: ...
        def geometry(self, node: str, output: str | None = None, frame: float = 0.0, graph: dict | None = None) -> Any: ...

    @staticmethod
    def _curve_point(c, what: str) -> bool:
        id, point, axis = (*what.rsplit(".", 2), "", "")[:3]
        one = c.rig.get("curves", {}).get(id)
        return one is not None and axis in ("x", "y", "z") and point.isdigit() and 1 <= int(point) <= one["points"]

    # -- drivers ------------------------------------------------------------------------------------------------------
    def list_drivers(self, name: str, frame: float = 0.0) -> dict[str, Any]:
        """The drivers of character ``name``, in the order they work: each as ``add_driver`` takes it, with what it ``reads_now`` and
        ``gives`` at ``frame`` and its ``problem`` ("" when it works)."""
        c, lim, s = self._tools_on(name)
        t = _num("frame", frame, 0.0, 1e6) * s / float(c.fps)
        seen = DR._Seen(DR._plain(c), lim, t)
        given, out = DR.given(c, t), []
        for d in DR.rows(c.rig):
            row = {**d, "mute": bool(d.get("mute")), "reads_now": round(DR.number(d, seen)[0], 5), "problem": self._driver_problem(c, lim, d)}
            seen.given[d["to"]] = given.get(d["to"], 0.0)
            out.append(row | {"gives": None if d.get("mute") else round(given.get(d["to"], 0.0), 5)})
        return {"name": name, "frame": float(frame), "drivers": out}

    def add_driver(self, name: str, to: str, reads: list, map: list | None = None, how: str = "sum", expression: str = "",
                   mix: str = "replace") -> dict[str, Any]:  # fmt: skip
        """Let one thing move another on character ``name``, on every frame. ``to``, what it moves: "shape:<skin shape>", "face:jawOpen",
        "breath:effort", "ik:l_arm", "stretch:l_arm", "constraint:<id>.influence", "muscle:<name>", "curve:<curve>.<point>.<x, y or z>",
        "bendy:<joint>.<setting>", "turn:<joint>.<degree of freedom>" (list_controls names them), or a setting of a shape in the scene,
        "object:box1.size.z". ``reads`` is a list of what it goes by:
        {"kind": "turn", "joint", "dof"} (degrees); {"kind": "place", "of", "axis": x, y or z, "space": "world" or "body"} (metres);
        {"kind": "distance" or "angle", "of", "to"}; {"kind": "channel", "channel": "face:jawOpen"}; {"kind": "frame"}. ``of`` and ``to`` are
        joints, "object:<name>" or "object:<character>|<joint>". ``how`` several become one number: sum, average, min, max, or "expression" with
        ``expression`` over their "name"s (a, b, ... when not given), such as "a * 0.5 + sin(b)". ``map`` turns that number into what is given,
        [[0, 0], [90, 1]]: at 0 degrees 0, at 90 degrees 1, held outside. ``mix``: replace what is keyed there, add to it or multiply it.
        One undo step."""
        c, lim, _s = self._tools_on(name)
        d = {"id": DR.fresh_id(c.rig), "to": to, "reads": reads, "how": how, "mix": mix, "map": map or []} | ({"expression": expression} if expression else {})
        return self._driver_keep(c, lim, d, f"driver on {name}")

    def set_driver(self, name: str, driver: str, to: str | None = None, reads: list | None = None, map: list | None = None, how: str | None = None,
                   expression: str | None = None, mix: str | None = None, mute: bool | None = None) -> dict[str, Any]:  # fmt: skip
        """Change driver ``driver`` (its id, from list_drivers) of character ``name``; what is left out stays. ``mute`` switches it off
        without losing it. One undo step."""
        c, lim, _s = self._tools_on(name)
        d = self._driver(c, driver)
        new = {k: v for k, v in (("to", to), ("reads", reads), ("map", map), ("how", how), ("expression", expression), ("mix", mix), ("mute", mute))
               if v is not None}  # fmt: skip
        return self._driver_keep(c, lim, {**d, **new}, f"driver on {name}")

    def remove_driver(self, name: str, driver: str) -> dict[str, Any]:
        """Take a driver off character ``name``: what it moved goes back to its own keys and settings. One undo step."""
        c, _lim, _s = self._tools_on(name)
        d = self._driver(c, driver)
        rest = [x for x in DR.rows(c.rig) if x is not d]
        self._tools_write(f"remove a driver from {name}", c, rig={**c.rig, DR.KEY: rest})
        self._driver_lets_go(d, rest)
        return {"name": name, "removed": driver}

    def _driver_keep(self, c, lim, d: dict, label: str) -> dict[str, Any]:
        try:
            d = DR.checked_one(d)
        except (TypeError, ValueError, KeyError) as e:
            raise _err(str(e)) from None
        if why := self._driver_problem(c, lim, d):
            raise _err(why)
        rows = list(DR.rows(c.rig))
        old = next((x for x in rows if x["id"] == d["id"]), None)
        if len(rows) >= DR.MOST and old is None:
            raise _err(f"a character has at most {DR.MOST} drivers")
        rows = [d if x is old else x for x in rows] if old is not None else [*rows, d]
        self._tools_write(label, c, rig={**c.rig, DR.KEY: rows})
        if old is not None and (old["to"] != d["to"] or d.get("mute")):
            self._driver_lets_go(old, rows)
        return next(x for x in self.list_drivers(c.name)["drivers"] if x["id"] == d["id"])

    def _driver_lets_go(self, d: dict, rows: list) -> None:
        """The keys that a driver put on a setting of an object go with it."""
        from ..core import nodegraph as G

        if not d["to"].startswith(DR.OBJECT) or any(x["to"] == d["to"] and not x.get("mute") for x in rows):
            return
        g = G.Graph.fork(self.scene.graph)
        try:
            node, chan = DR.setting(d["to"][len(DR.OBJECT) :], g)
        except G.GraphError:
            return
        g._store_keys(g._mut(node), chan, [])
        self._publish_graph(g)  # ty: ignore[missing-attribute]
        self._invalidate()  # ty: ignore[missing-attribute]

    @staticmethod
    def _driver(c, id: str) -> dict:
        got = next((d for d in DR.rows(c.rig) if d["id"] == id), None)
        if got is None:
            raise _err(f"{c.name} has no driver {id!r}; it has {', '.join(d['id'] for d in DR.rows(c.rig)) or 'none'}")
        return got

    def _driver_problem(self, c, lim, d: dict) -> str:
        """Why a driver does nothing, or ""."""
        from ..rig import bone_constraints as BC
        from . import constraints as CO
        from .bone_settings import BB, bendy
        from .breath import DIALS
        from .face import find
        from .rig_settings import limbs

        kind, _, what = d["to"].partition(":")
        if kind == "turn":
            if tuple(what.rsplit(".", 1)) not in lim._index:
                return f"no joint turn {what!r} (list_controls names them)"
        elif kind == "face":
            face = find(c.package)
            if face is None or what not in face.index:
                return f"{c.name}'s face has no shape {what!r}" if face is not None else f"{c.name} has no face shapes"
        elif kind == "shape" and what not in c.rig.get(SS.KEY, {}):
            return f"{c.name} has no skin shape {what!r} (add_skin_shape)"
        elif kind == "breath" and what not in DIALS:
            return f"breath:{what}: it is one of {', '.join(DIALS)}"
        elif kind in ("ik", "stretch") and what not in limbs(lim):
            return f"{kind}:{what}: it is one of {', '.join(limbs(lim))}"
        elif kind == "constraint":
            own, _, setting = what.rpartition(".")
            if setting not in BC.KEYED or not any(x["id"] == own for _j, x in CO.every(c.rig)):
                return f"no bone constraint setting {what!r}: <id>.{', '.join(BC.KEYED)}"
        elif kind == "curve" and not self._curve_point(c, what):
            return f"{c.name} has no curve point {what!r}: <curve>.<point>.<x, y or z> (list_bone_curves)"
        elif kind == "bendy":
            joint, _, setting = what.rpartition(".")
            if joint not in bendy(c.rig) or setting not in BB.KEYED:
                return f"no bendy bone setting {what!r}: <joint>.{', '.join(BB.KEYED)}, of a bone with segments (set_bone)"
        elif kind == "muscle" and what not in self._muscle_names(c):
            return f"{c.name} has no muscle {what!r}"
        elif kind == "object" and (why := self._object_setting(c, what)):
            return why
        for r in d["reads"]:
            if r["kind"] == "turn" and (r["joint"], r["dof"]) not in lim._index:
                return f"no joint turn {r['joint']}.{r['dof']} (list_controls names them)"
            for k in ("of", "to"):
                if r["kind"] in ("place", "distance", "angle") and k in r and (why := self._driver_place(c, lim, r[k])):
                    return why
            if r["kind"] == "channel" and not r["channel"].startswith(DR.CHANNELS):
                return f"no channel {r['channel']!r}: {', '.join(x + '...' for x in DR.CHANNELS)}"
        return ""

    @staticmethod
    def _muscle_names(c) -> set[str]:
        from ..solvers.character import load_character

        return {m.name for m in getattr(load_character(c), "muscles", None) or ()}

    def _object_setting(self, c, ref: str) -> str:
        from ..core import nodegraph as G

        try:
            g = G.Graph(self.scene.graph or G.empty())
            node, chan = DR.setting(ref, g)
            g._channel(node, chan)
            if chan in g._node(node).get("expr", {}):
                return f"{ref} follows an expression already"
            ours = any(x["to"] == DR.OBJECT + ref and not x.get("mute") for x in DR.rows(c.rig))
            if g._node(node).get("anim", {}).get(chan) and not ours:
                return f"{ref} has keys of its own, which a driver would replace: remove them first"
        except G.GraphError as e:
            return str(e)
        return ""

    def _driver_place(self, c, lim, what: str) -> str:
        from ..core import attach as AT
        from .bone_commands import _waits_for

        if not what.startswith(DR.OBJECT):
            return "" if what in lim.sk.joints else f"no joint {what!r}; an object is 'object:<name>'"
        name, _, bone = what[len(DR.OBJECT) :].partition("|")
        data = self.scene.graph
        if data is None or name == c.name or AT.Places(data, self.scene, 0.0).place(name, "BONE" if bone else "OBJECT", bone) is None:
            return f"no object {name!r} with a place in the scene"
        if AT.loops(data, c.name, name):
            return f"{name} hangs on {c.name} itself: let it go first"
        other = next((o for o in self.scene.characters if o.name == name), None)
        return f"{name} follows {c.name} already: they can't both follow each other" if other is not None and _waits_for(self.scene, other, c.name) else ""

    # -- shapes of the skin -------------------------------------------------------------------------------------------
    def skin_shapes(self, name: str, frame: float = 0.0) -> dict[str, Any]:
        """The shapes added to the skin of character ``name``: {name: {``value`` at ``frame``, ``points`` that move, the ``most`` one moves
        in metres, whether it is ``keyed``, the ``drivers`` that move it}}."""
        c, _lim, s = self._tools_on(name)
        t = _num("frame", frame, 0.0, 1e6) * s / float(c.fps)
        out = {}
        for n, kept in c.rig.get(SS.KEY, {}).items():
            at, d = SS.unpacked(kept)
            out[n] = {"value": round(SS.amount(c, n, t), 4), "points": len(at), "most": round(float(np.linalg.norm(d, axis=1).max(initial=0.0)), 5),
                      "keyed": SS.CHANNEL + n in c.channels, "drivers": [x["id"] for x in DR.rows(c.rig) if x["to"] == SS.CHANNEL + n]}  # fmt: skip
        return {"name": name, "shapes": out}

    def add_skin_shape(self, name: str, shape: str, joint: str = "", push: float = 0.01, radius: float = 0.08, along: float = 0.5,
                       side: str = "all", mesh: str = "", frame: float | None = None) -> dict[str, Any]:  # fmt: skip
        """Add a shape called ``shape`` to the skin of character ``name`` (or make it anew): Blender's shape key. Either the skin around
        the bone of ``joint`` pushed out by ``push`` metres (in, below 0), fading over ``radius`` metres along the bone from the place
        ``along`` it (0 its joint, 1 the next), on one ``side`` of the body or "all": front, back, outside, inside, up, down. Or as ``mesh``
        has it, an object in the scene or an .obj, .ply or .stl file with the same points as the body (save_body_mesh writes one to model
        on): modelled at rest, or, with ``frame``, on the body as it stands at that frame. It shows as much as key_skin_shape or a driver says; nothing yet. One undo step."""
        from ..solvers.character import load_character

        c, lim, s = self._tools_on(name)
        ch = load_character(c)
        if ch.body.joint_indices is None:
            raise _err(f"{name} has no skin that follows bones")
        if not str(shape).strip() or "." in shape:
            raise _err("a shape needs a name, without a dot")
        if mesh:
            d = self._shape_of_mesh(c, ch, shape, mesh, None if frame is None else _num("frame", frame, 0.0, 1e6), s)
        else:
            if joint not in lim.sk.joints:
                raise _err(f"no joint {joint!r}; there is {', '.join(lim.sk.joints)}")
            if side not in SS.SIDES:
                raise _err(f"side is one of {', '.join(SS.SIDES)}, got {side!r}")
            d = SS.bulge(ch, joint, _num("push", push, -0.5, 0.5), _num("radius", radius, 1e-3, 2.0), side, _num("along", along, -1.0, 2.0))
        kept = SS.packed(d)
        if not len(SS.unpacked(kept)[0]):
            raise _err("that moves no point of the skin")
        self._tools_write(f"skin shape {shape} on {name}", c, rig={**c.rig, SS.KEY: {**c.rig.get(SS.KEY, {}), shape: kept}})
        return {"name": name, "shape": shape, **self.skin_shapes(name)["shapes"][shape]}

    def _shape_of_mesh(self, c, ch, shape: str, mesh: str, frame: float | None, s: float) -> np.ndarray:
        from ..core import attach as AT

        f = frame or 0.0
        file = mesh.lower().endswith((".obj", ".ply", ".stl"))
        if file:
            from ..core.file_read import shape as read

            try:
                P = np.asarray(read(mesh).P, float)
            except (OSError, ValueError) as e:
                raise _err(f"{mesh}: {e}") from None
        else:
            P = np.asarray(self.geometry(self._shape(mesh)[1], frame=f).P, float)
        rest = np.asarray(ch.body.points, float)
        if len(P) != len(rest):
            raise _err(f"{mesh} has {len(P)} points and {c.name}'s skin {len(rest)}: a shape is the same mesh, moved")
        if frame is None:
            M = None if file else AT.Places(self.scene.graph, self.scene, 0.0).place(mesh)
            A = np.linalg.inv(np.eye(4) if M is None else M)
            return P @ A[:3, :3].T + A[:3, 3] - rest
        world, posed = self._body_at(DR.without(c, SS.CHANNEL + shape), ch, f * s / float(c.fps))
        return SS.from_posed(ch, world, P - np.asarray(c.position, float), posed)

    @staticmethod
    def _body_at(c, ch, t: float) -> tuple[np.ndarray, np.ndarray]:
        """(the bones, the skin that follows them) at ``t`` seconds, from where the character stands."""
        from ..character.core.skinning import world_from_spec
        from ..character.core.skinning import lbs
        from ..solvers.character import root_at, root_matrix, worn_pose_at

        world, root = world_from_spec(ch, worn_pose_at(c, t)), root_at(c, t)
        if root is not None:
            world = np.einsum("ab,jbc->jac", root_matrix(root), world)
        posed = lbs(ch.body.points, ch.skeleton, ch.body.joint_indices, ch.body.joint_weights, world)
        more = SS.on_skin(c, ch, world, t)
        return world, posed if more is None else posed + more

    def save_body_mesh(self, name: str, path: str, frame: float | None = None) -> dict[str, Any]:
        """Write the skin of character ``name`` as an .obj file to model a shape on, at rest or as it stands at ``frame``; add_skin_shape
        reads it back (``mesh`` the file, ``frame`` the same). Move points only: a shape keeps the body's points and their order."""
        from pathlib import Path

        from ..flesh.setup import triangles
        from ..solvers.character import load_character

        c, _lim, s = self._tools_on(name)
        ch = load_character(c)
        if not str(path).lower().endswith(".obj"):
            raise _err(f"a body is written as .obj, got {path!r}")
        x = np.asarray(ch.body.points, float)
        if frame is not None:
            x = self._body_at(c, ch, _num("frame", frame, 0.0, 1e6) * s / float(c.fps))[1] + np.asarray(c.position, float)
        lines = [f"v {a:.7f} {b:.7f} {d:.7f}\n" for a, b, d in x.tolist()] + [f"f {a} {b} {d}\n" for a, b, d in (triangles(ch) + 1).tolist()]
        try:
            Path(path).write_text("".join(lines))
        except OSError as e:
            raise _err(f"{path}: {e.strerror or e}") from None
        return {"name": name, "path": str(path), "points": len(x), "frame": frame}

    def key_skin_shape(self, name: str, shape: str, value: float, frame: float | None = None) -> dict[str, Any]:
        """How much of skin shape ``shape`` of character ``name`` shows: 0 none, 1 all of it (-2 to 2). With ``frame`` it is keyed there;
        without, it is set for the whole shot and its keys go. One undo step."""
        from ..anim import keys as K
        from ..anim.curve import channel_parts

        c, _lim, s = self._tools_on(name)
        self._skin_shape(c, shape)
        v, p = _num("value", value, SS.LEAST, SS.MOST), SS.CHANNEL + shape
        if any(d["to"] == p and d["mix"] == "replace" for d in DR.working(c)):
            raise _err(f"a driver moves {shape}: change or mute the driver")
        channels = {k: x for k, x in c.channels.items() if k != p}
        if frame is not None:
            f = _num("frame", frame, 0.0, 1e6) * s
            old = [k for k in (channel_parts(c.channels[p])[0] if p in c.channels else ()) if abs(K.frame(k) - f) > SNAP]
            channels[p] = K.check(sorted([*old, K.make(f, v, "ease")], key=K.frame))
        elif v != 0.0:
            channels[p] = [K.make(0.0, v, "constant")]
        self._tools_write(f"skin shape {shape} of {name}", c, channels=channels)
        return {"name": name, "shape": shape, **self.skin_shapes(name, frame or 0.0)["shapes"][shape]}

    def remove_skin_shape(self, name: str, shape: str) -> dict[str, Any]:
        """Take a shape off the skin of character ``name``, with its keys and the drivers that move it. One undo step."""
        c, _lim, _s = self._tools_on(name)
        self._skin_shape(c, shape)
        p = SS.CHANNEL + shape
        rig = {**c.rig, SS.KEY: {k: v for k, v in c.rig[SS.KEY].items() if k != shape}, DR.KEY: [d for d in DR.rows(c.rig) if d["to"] != p]}
        self._tools_write(f"remove skin shape {shape} from {name}", c, rig=rig, channels={k: x for k, x in c.channels.items() if k != p})
        return {"name": name, "removed": shape}

    @staticmethod
    def _skin_shape(c, shape: str) -> None:
        if shape not in c.rig.get(SS.KEY, {}):
            raise _err(f"{c.name} has no skin shape {shape!r}; it has {', '.join(c.rig.get(SS.KEY, {})) or 'none'}")
