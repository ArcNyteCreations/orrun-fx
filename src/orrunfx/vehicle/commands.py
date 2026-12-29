# SPDX-License-Identifier: GPL-3.0-or-later
"""Vehicle commands (MCP group ``vehicles``, docs/VEHICLES.md): make a model a vehicle on a path, set its wheels one by one, hitch
one behind another, and read how the drive goes. Every other setting is a parameter of the Vehicle and Drive nodes."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from . import model as M
from . import nodes as N
from . import samples as SA

VEHICLE_COMMANDS = ("vehicle_add", "vehicle_wheels", "vehicle_suspension", "vehicle_sample", "vehicle_hitch", "vehicle_report")
VEHICLE_READS = ("vehicle_report",)


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


class VehicleCommands:
    """Mixed into the Engine (core/commands.py)."""

    if TYPE_CHECKING:
        scene: Any

        def field(self, node: str, frame: float = 0.0, graph: dict | None = None) -> Any: ...
        def _edit(self, label: str, change: Callable) -> Any: ...
        def get_node(self, name: str) -> dict: ...
        def join_objects(self, objects: list, frame: float = 0.0) -> dict: ...

    def _vehicle_nodes(self, node: str) -> tuple[str, str | None]:
        """(the Vehicle node, the Drive node after it or None) for either of them."""
        g = self.scene.graph
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        t = g["nodes"][node]["type"]
        if t == "vehicle":
            return node, next((k["to"] for k in g["links"] if k["from"] == node and g["nodes"][k["to"]]["type"] == "vehicle_drive"), None)
        if t == "vehicle_drive":
            src = next((k["from"] for k in g["links"] if k["to"] == node and k["in"] == "field"), None)
            if src is None or g["nodes"][src]["type"] != "vehicle":
                raise _err(f"{node!r} has no Vehicle node wired into it")
            return src, node
        raise _err(f"{node!r} is a {t} node: name a Vehicle or Drive node (vehicle_add puts them on a model)")

    def _cooks(self, node: str, frame: float = 0.0) -> Any:
        """The field of a node, or a CommandError with the reason it has none."""
        from ..core import nodegraph as G

        try:
            return G.Graph(self.scene.graph).evaluate(node, frame=float(frame), fps=float(self.scene.settings.fps))["field"]
        except G.GraphError as e:
            raise _err(str(e)) from None

    def vehicle_add(self, node: str, curve: str = "", ground: str = "", mode: str = "follow path", start: float = 1.0,
                    settings: dict | None = None, wheels: list | None = None) -> dict:
        """Make the field model ``node`` a vehicle and drive it: a Vehicle and a Drive node go after it. Its wheels are the
        parts called wheel or tire, else round shapes standing on the ground. ``wheels``: name them yourself, two or more: objects of
        their own (they are joined to the model, which keeps its name) or parts of it; vehicle_wheels sets each one's steering and motor.
        ``curve``: the Spline it drives along (none: a straight one of ten lengths is made, to bend in Curve mode).
        ``ground``: the terrain or street it stands on (none: the curve is the ground). ``mode``: "follow path" is exactly on
        the curve, "simulate" steers itself and can slide. ``settings``: any parameter of the two nodes, such as {speed,
        steering, drive, mass, stiffness, grip, drift}. Returns {vehicle, drive, curve, wheels}. One undo step."""
        from ..core import scene_objects as SO
        from ..fields import curves as CV
        from ..fields.commands import _insert_after

        g0 = self.scene.graph
        if node not in g0["nodes"]:
            raise _err(f"no node {node!r}")
        if g0["nodes"][node]["type"] in ("vehicle", "vehicle_drive") or any(
                k["from"] == node and g0["nodes"][k["to"]]["type"] == "vehicle" for k in g0["links"]):  # fmt: skip
            raise _err(f"{node!r} is a vehicle already: change its Vehicle and Drive nodes with set_node_param")
        f = self.field(node, frame=float(start))
        if f is None:
            raise _err(f"node {node!r} does not output a field: a vehicle is made of a field model")
        for name, what in ((curve, "curve"), (ground, "ground")):
            if name and (name not in g0["nodes"] or self.field(name, frame=float(start)) is None):
                raise _err(f"{what} {name!r} is not a field node")
        given = dict(settings or {})
        if not all(isinstance(k, str) for k in given):
            raise _err("settings is {parameter: value}")
        odd = [k for k in given if k not in N.VEHICLE and k not in N.DRIVE]
        if odd:
            raise _err(f"no setting {odd[0]!r}: Vehicle has {', '.join(N.VEHICLE)}; Drive has {', '.join(N.DRIVE)}")
        mine = {k: v for k, v in given.items() if k in N.VEHICLE}
        if wheels is not None:
            node, mine["wheels"] = self._own_wheels(node, wheels, float(start))
        drive = {"mode": mode, "start": float(start), **{k: v for k, v in given.items() if k in N.DRIVE}}
        out: dict = {}

        key = SO.of_node(self.scene.graph, node)
        whole = key is not None and SO.end_of(self.scene.graph, key) == node  # (the object stays itself: it ends in its drive)

        def add(g):
            v = g.add_node("vehicle", gr_name(g, node, "vehicle"), mine)
            _insert_after(g, node, v, "field")
            if whole and key is not None:
                SO.put(g.data, key, node=v)
            out["vehicle"] = v

        def gr_name(g, base, what):
            return g.unique_id(f"{base}_{what}", numbered=False)

        self._edit(f"make {node} a vehicle", add)
        train = N.train_of(self._cooks(out["vehicle"], start))  # (says here what is wrong with its wheels)
        v = train[0].v

        def go(g):
            line = curve
            if not line:
                F = v.shape.frame
                at = F @ (v.com + [0.5 * (v.front + v.rear), 0.0, float((v.hub[:, 2] - v.radius).min())])
                far = 10.0 * max(float(v.shape.hi[0] - v.shape.lo[0]), v.base)
                pts = [CV.point((at + F[:, 0] * far * k / 3.0).tolist()) for k in range(4)]
                line = g.add_node("field_spline", gr_name(g, node, "path"),
                                  {"points": json.dumps(CV.recalc(pts), separators=(",", ":")), "radius": 0.02 * float(v.radius.max())})  # fmt: skip
                SO.put(g.data, SO.fresh(g.data, line), node=line, render=False)  # seen while working, not in renders
            d = g.add_node("vehicle_drive", gr_name(g, node, "drive"), drive)
            _insert_after(g, out["vehicle"], d, "field")
            g.connect(line, "field", d, "curve")
            if ground:
                g.connect(ground, "field", d, "ground")
            if whole and key is not None:
                SO.put(g.data, key, node=d)
            SO.adopt(g, d)
            for name in (curve, ground):  # (shown on their own from now on)
                if name:
                    SO.adopt(g, name)
            g.data["display"] = d
            out.update(drive=d, curve=line)

        self._edit(f"drive {node}", go)
        self._cooks(out["drive"], start)
        return {**out, "wheels": [w.part for w in v.wheels]}

    def _own_wheels(self, node: str, wheels: list, start: float) -> tuple[str, str]:
        """(the model with its picked wheels in it, those wheels as a Vehicle node's text). Wheels that are objects are joined to it."""
        from ..core import scene_objects as SO

        if not isinstance(wheels, list) or not all(isinstance(w, str) for w in wheels) or len(set(wheels)) < 2:
            raise _err("name two wheels or more")
        g = self.scene.graph
        model = self.field(node, frame=start)
        assert model is not None  # (vehicle_add looked)
        ends = {w: SO.end_of(g, w) or w for w in dict.fromkeys(wheels)}
        apart = [w for w, end in ends.items() if end not in model.nodes]
        body = SO.of_node(g, node)
        if body in apart or node in ends.values():
            raise _err("the body can't be one of its own wheels")
        if apart:
            if body is None:
                raise _err(f"{node!r} is not an object, so wheels can't be joined to it")
            node = self.join_objects([body, *apart], start)["node"]
        return node, json.dumps([M.Wheel(end).to_dict() for end in ends.values()])

    def vehicle_wheels(self, node: str, wheels: list | None = None) -> dict:
        """Name a vehicle's wheels by hand, or read them (no ``wheels``). Each is a part name, or {part, tire: the part of it
        that squashes, steer: -1 to 1 (its share of the steering, below 0 against it), drive and brake: 0 to 1, hard: true for
        wood, iron or solid plastic that never presses flat, sprung: false for a wheel that sits fast in the body, more: other
        parts that turn with it}. Hard and sprung left out: as the vehicle's Wheel Type and Suspension say. An empty list finds them again. Returns each wheel with its measured middle, radius and
        width [m] and the weight on it [N]."""
        v, _ = self._vehicle_nodes(node)
        if wheels is not None:
            try:
                got = [w.to_dict() for w in M.wheels_of(wheels)]
            except M.VehicleError as e:
                raise _err(str(e)) from None
            text = json.dumps(got) if got else ""
            self._edit(f"wheels of {v}", lambda g: g.set_param(v, "wheels", text))
        c = N.train_of(self._cooks(v))[0].v
        mid = c.shape.hub @ c.shape.frame.T
        return {"vehicle": v, "wheels": [
            {**w.to_dict(), "steer": float(c.steer[i]), "drive": float(c.drive[i]), "brake": float(c.brake[i]),
             "hard": bool(c.hard[i]), "sprung": bool(c.sprung[i]),
             "middle": np.round(mid[i], 5).tolist(), "radius": round(float(c.radius[i]), 5), "width": round(float(c.width[i]), 5),
             "load": round(float(c.load[i]), 1)} for i, w in enumerate(c.wheels)]}  # fmt: skip

    def vehicle_suspension(self, node: str, type: str | None = None, axle: str = "all", parts: dict | None = None, points: dict | None = None,
                           settings: dict | None = None) -> dict:
        """Let a vehicle's own axles, arms, springs and shocks carry its wheels: puts a Suspension node before Vehicle ``node``, or
        changes the one that speaks of the same ``axle`` ("all", "front", "rear", or "1" to "6" from the front). ``type``: "auto" (from
        the parts; what a new one is), "fixed" (axle fast on the body), "straight", "solid axle", "pivot axle" (rocks round one pin, as a wagon's front one),
        "arm" (trailing arm or swing axle), "double wishbone", "strut" or "fork". ``parts``: {role: [part names]} with roles axle, arms,
        upper_arms, uprights, springs (a flat one is a leaf spring), shocks, rods (their sliding halves) and links; a role left out is found
        by such names, ["none"] says there are none. ``points``: {part: [[x, y, z] on the body, [x, y, z] at the wheel]} for ends found wrong. ``settings``: {stiffness of
        each spring [N/m], damping, travel [m]}. Returns the axles with the type, wheels, moving parts and springs of each. One undo step."""
        from . import linkage as L

        v, _ = self._vehicle_nodes(node)
        if type is not None and type not in L.TYPES:
            raise _err(f"type must be one of {', '.join(L.TYPES)}")
        given = dict(settings or {})
        odd = [k for k in given if k not in ("stiffness", "damping", "travel")]
        if odd:
            raise _err(f"no setting {odd[0]!r}: Suspension has stiffness, damping and travel")
        odd = [k for k in parts or {} if k not in L.ROLES]
        if odd:
            raise _err(f"no role {odd[0]!r}: they are {', '.join(L.ROLES)}")
        new = {"axle": str(axle), **given}
        if type is not None:
            new["type"] = type
        for role, some in (parts or {}).items():
            if not isinstance(some, (list, tuple)) or not all(isinstance(k, str) for k in some):
                raise _err(f"{role} must be a list of part names")
            new["axle_parts" if role == "axle" else role] = ", ".join(some)
        if points is not None:
            new["points"] = json.dumps(points)
        g0 = self.scene.graph
        at, have = v, None
        while (src := next((k["from"] for k in g0["links"] if k["to"] == at and k["in"] == "field"), None)) is not None and g0["nodes"][src]["type"] == "suspension":
            have = src if g0["nodes"][src]["params"].get("axle", "all") == str(axle) else have
            at = src
        to = at if str(axle) == "all" else v  # (the last one that speaks of an axle counts: one for all goes before those for one)
        last = next((k["from"] for k in g0["links"] if k["to"] == to and k["in"] == "field"), None)
        if last is None:
            raise _err(f"{v!r} has nothing wired into it")
        out = {}

        def put(g):
            if have:
                for k, x in new.items():
                    g.set_param(have, k, x)
                out["suspension"] = have
                return
            out["suspension"] = g.add_node("suspension", g.unique_id(f"{v}_suspension", numbered=False), new)
            for k in [k for k in g.data["links"] if k["to"] == to and k["in"] == "field"]:
                g.disconnect(k["from"], k["out"], to, "field")
            g.connect(last, "field", out["suspension"], "field")
            g.connect(out["suspension"], "field", to, "field")

        self._edit(f"suspension of {v}", put)
        built = N.train_of(self._cooks(v))[0].v  # (says here what doesn't fit; the scene then stays as it was)
        ln = built.links
        rows = []
        for i, g in enumerate(ln.groups if ln is not None else []):
            assert ln is not None
            rows.append({"type": g.kind, "wheels": [built.wheels[w].part for w in g.wheels], "parts": [p.part for p in ln.parts if p.group == i],
                         "travel": round(float(built.travel[g.wheels[0]]), 4),
                         "springs": [{"part": p.part, "stiffness": round(float(p.k), 1), "leaf": p.leaf} for p in ln.pushers if p.group == i and p.spring]})  # fmt: skip
        return {**out, "axles": rows}

    def vehicle_sample(self, kind: str = "solid axle", drive: bool = True) -> dict:
        """Add a plain rolling frame, only boxes, rods and coils, to see one kind of real suspension at work: "solid axle", "leaf springs",
        "trailing arm", "double wishbone", "strut", "motorcycle" or "wagon" (hard wheels, no springs, a front axle that rocks). With
        ``drive`` it goes over a strip with humps by turns left and right. Returns {model, vehicle, suspension, drive, ground}."""
        if kind not in SA.KINDS:
            raise _err(f"kind must be one of {', '.join(SA.KINDS)}")
        made, mine = SA.parts(kind)
        out: dict = {}

        def add(g):
            def put(base, some, how):
                top = g.add_node("field_boolean", g.unique_id(base, numbered=False), {"mode": "union"})
                for i, (name, (t, p)) in enumerate(some.items()):
                    k = g.add_node(t, g.unique_id(f"{base}_{name}", numbered=False), p)
                    g.connect(k, "field", top, "b" if i else "a")
                out[how] = top

            from ..core import scene_objects as SO

            put(kind.replace(" ", "_"), made, "model")
            if drive:
                put("humps", SA.bumps(18.0), "ground")
                SO.adopt(g, out["ground"])
            v = g.add_node("vehicle", g.unique_id(f"{out['model']}_vehicle", numbered=False), {"forward": "+X", **mine})
            s = g.add_node("suspension", g.unique_id(f"{v}_suspension", numbered=False), {})
            g.connect(out["model"], "field", s, "field")
            g.connect(s, "field", v, "field")
            out.update(vehicle=v, suspension=s)
            end = v
            if drive:
                from ..fields import curves as CV

                pts = [CV.point([18.0 * k / 3.0, 0.0, 0.0]) for k in range(4)]
                road = g.add_node("field_spline", g.unique_id(f"{out['model']}_path", numbered=False), {"points": json.dumps(CV.recalc(pts)), "radius": 0.01})
                SO.put(g.data, SO.fresh(g.data, road), node=road, render=False)
                end = g.add_node("vehicle_drive", g.unique_id(f"{out['model']}_drive", numbered=False), {"speed": 3.0})
                for a, i in ((v, "field"), (road, "curve"), (out["ground"], "ground")):
                    g.connect(a, "field", end, i)
                out.update(drive=end, curve=road)
            SO.adopt(g, end)
            g.data["display"] = end

        self._edit(f"{kind} sample", add)
        self._cooks(out.get("drive", out["vehicle"]), 1.0)
        return out

    def vehicle_hitch(self, node: str, trailer: str = "", hitch: list | None = None, coupling: list | None = None) -> dict:
        """Hitch vehicle ``trailer`` behind vehicle ``node`` (no trailer: unhitch). A trailer may pull another. A Drive node
        the trailer had is hidden, with its object. ``hitch``: where ``node`` pulls, ``coupling``: where the trailer is pulled, each [forward,
        left, up] in metres from its model's origin (left out: the back and the front of the body, at axle height)."""
        from ..core import scene_objects as SO

        v, own = self._vehicle_nodes(node)
        t, alone = self._vehicle_nodes(trailer) if trailer else (None, None)
        if t == v:
            raise _err("a vehicle can't pull itself: copy it first (duplicate_object)")
        g0 = self.scene.graph

        def change(g):
            for k in [k for k in g0["links"] if k["to"] == v and k["in"] == "trailer"]:
                g.disconnect(k["from"], k["out"], v, "trailer")
            if t is not None:
                g.connect(t, "field", v, "trailer")
                if alone is not None and alone != own:  # it doesn't go its own way any more
                    key = SO.of_node(g.data, alone)
                    if key is not None:
                        SO.put(g.data, key, view=False, render=False)
                    if g.data.get("display") == alone:
                        g.data["display"] = own or v
                if coupling is not None:
                    g.set_param(t, "coupling", list(coupling))
            if hitch is not None:
                g.set_param(v, "hitch", list(hitch))

        self._edit(f"hitch {t} to {v}" if t else f"unhitch {v}", change)
        train = N.train_of(self._cooks(v))
        return {"vehicle": v, "train": [u.v.name for u in train]}

    def vehicle_report(self, node: str, frame: float = 0.0, end: float | None = None, step: float = 1.0) -> dict:
        """How a drive goes at ``frame``: m along the path, speed and the speed asked for [m/s], the share of the tires' grip its
        corner needs (above 1 it can't hold it), how far it is off the path [m], and each vehicle's place, speed, wheel
        angles, wheel loads [N], grip used, spring travel and whether its body touches the ground. With ``end``: one short
        row per ``step`` frames and the worst of them."""
        _, d = self._vehicle_nodes(node)
        if d is None:
            raise _err(f"{node!r} has no Drive node after it")
        one = N.driven_of(self._cooks(d, frame))
        if one is None:
            raise _err(f"{d!r} drives nothing")
        if end is None:
            return {"drive": d, "frame": float(frame), **one}
        if not step > 0 or end < frame or (end - frame) / step > 20_000:
            raise _err("end must be at or after frame, and step above 0 (at most 20 000 rows)")
        rows = []
        for f in np.arange(float(frame), float(end) + 1e-9, float(step)):
            i = N.driven_of(self._cooks(d, f)) or one
            rows.append({"frame": float(f), **{k: round(float(i[k]), 4) for k in ("metres", "speed", "wanted", "corner", "off")},
                         "body_on_ground": any(c["body_on_ground"] for c in i["vehicles"])})  # fmt: skip
        return {"drive": d, "length": one["length"], "rows": rows,
                "worst": {"corner": max(r["corner"] for r in rows), "off": max(r["off"] for r in rows),
                          "body_on_ground": [r["frame"] for r in rows if r["body_on_ground"]][:50]}}  # fmt: skip
