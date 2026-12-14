# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit mode commands (M1, MCP group ``edit``): pick and select named features, add ops to a Field Edit node,
repair red ops, key an op on the Timeline, expand and collapse Field Edit nodes. Stage's Edit mode calls the same
commands, so everything a person does by hand an agent can do and undo. Each change is one undo step.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from . import edit as ED
from . import features as F

EDIT_COMMANDS = ("field_pick", "field_select", "field_features", "field_edit_op", "field_edit_ops", "field_edit_set",
                 "field_edit_repair", "field_edit_key", "field_edit_expand", "field_edit_collapse", "field_measure")  # fmt: skip
EDIT_READS = ("field_pick", "field_select", "field_features", "field_edit_ops", "field_measure")
HOW = ("loop", "ring", "grow", "shrink", "similar", "linked", "all")
REPAIRS = ("rebind", "disable", "enable", "move", "remove", "rollback", "clear_rollback")


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _names(v, what="names") -> list[str]:
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v) or len(v) > 10_000:
        raise _err(f"{what} must be a list of feature names such as ['hull.+z']")
    return v


class FieldEditCommands:
    """Edit mode's commands; mixed into the Engine (core/commands.py), which brings what is declared here."""

    if TYPE_CHECKING:
        scene: Any

        def field(self, node: str, frame: float = 0.0, graph: dict | None = None) -> Any: ...
        def _edit(self, label: str, change: Callable) -> Any: ...
        def undo(self) -> Any: ...
        def _ray(self, origin: Any, direction: Any) -> tuple: ...

    # -- reading ------------------------------------------------------------------------------------------
    def _edit_field(self, node: str, frame: float = 0.0):
        f = self.field(node, frame=float(frame))
        if f is None:
            raise _err(f"node {node!r} does not output a field (or cannot cook)")
        return f

    def field_pick(self, node: str, origin: list, direction: list, mode: str = "face", frame: float = 0.0) -> dict:
        """The vertex, edge, face or part (``mode``) of ``node``'s field under the ray from ``origin`` along
        ``direction``: its name (hull.+z, hull.+z|hull.-y, hull.+x+y+z, hull), kind, owner shape, middle point
        and normal; a face also says how thick the wall behind it is."""
        from . import select as S
        from .model import FieldError

        f = self._edit_field(node, frame)
        try:
            feat = S.pick(f, *self._ray(origin, direction), mode)
        except FieldError as e:
            raise _err(str(e)) from None
        out = feat.describe()
        if feat.kind == "face" and feat.normal is not None:
            w = ED.wall_thickness(f, feat.point, feat.normal)
            out["wall"] = None if w is None else round(w, 7)
        return out

    def field_select(self, node: str, names: list, how: str, by: str = "normal", face: str = "",
                     frame: float = 0.0) -> dict:
        """Blender's selection set on named features of ``node``'s field. ``how``: loop (Alt click; ``face`` says
        which side of an edge), ring (Ctrl+Alt), grow (Ctrl +), shrink (Ctrl -), similar (Shift G, ``by`` normal,
        area, length, owner or kind), linked (Ctrl L), all (every visible feature of the kind of ``names[0]``, or
        faces). Answers the new selection."""
        from . import select as S
        from .model import FieldError

        names = _names(names)
        if how not in HOW:
            raise _err(f"how must be one of {', '.join(HOW)}")
        r = self._edit_field(node, frame).recipe()
        try:
            if how == "all":
                kind = F.kind_of(names[0]) if names else "face"
                got = [f.name for f in F.all_features(r, kind) if F.visible(r, f)]
            elif how in ("grow", "shrink", "linked"):
                got = {"grow": S.grow, "shrink": S.shrink, "linked": S.linked}[how](r, names)
            elif how == "similar":
                got = S.similar(r, names, by)
            else:
                got = []
                for nm in names:
                    for x in (S.loop(r, nm, face or None) if how == "loop" else S.ring(r, nm)):
                        if x not in got:
                            got.append(x)
        except FieldError as e:
            raise _err(str(e)) from None
        return {"selection": got, "count": len(got)}

    def field_features(self, node: str, kind: str = "", frame: float = 0.0) -> dict:
        """Every visible named feature of ``node``'s field (``kind`` face, edge, corner or part narrows it), with
        its middle point and normal: what Edit mode's overlays draw."""
        if kind not in ("", "face", "edge", "corner", "part"):
            raise _err("kind must be face, edge, corner or part (or empty for all)")
        r = self._edit_field(node, frame).recipe()
        feats = [f for f in F.all_features(r, kind or None) if F.visible(r, f)]
        return {"features": [f.describe() for f in feats], "count": len(feats)}

    def field_measure(self, node: str, names: list, frame: float = 0.0) -> dict:
        """Live readouts for a selection: a face's wall thickness, an edge's length and, at an inside corner, the
        stress concentration Kt (1 + 2 sqrt(step / fillet radius), 6 when sharp); a part's size."""
        from .model import FieldError

        names = _names(names)
        f = self._edit_field(node, frame)
        r = f.recipe()
        rows = []
        for nm in names[:64]:
            try:
                feat = F.resolve(r, nm)
            except FieldError as e:
                rows.append({"name": nm, "error": str(e)})
                continue
            row = feat.describe()
            if feat.kind == "face" and feat.normal is not None:
                w = ED.wall_thickness(f, feat.point, feat.normal)
                row["wall"] = None if w is None else round(w, 7)
            if feat.kind == "edge" and not feat.info.get("rim"):
                inside = not ED._convex(ED._Work(f.nodes, f.root), feat.point, feat.info["d"], feat.info["n0"],
                                        feat.info["n1"])  # fmt: skip
                row["inside_corner"] = inside
                if inside:
                    rad = _fillet_at(self.scene.graph, node, nm)
                    step = min(_extent_from_edge(r, feat, 0), _extent_from_edge(r, feat, 1))
                    row["fillet"] = rad
                    row["stress_kt"] = round(ED.stress_factor(step, rad), 3)
            if feat.kind == "part":
                lo, hi = r._node_bounds(feat.owner)
                row["size"] = [round(float(b - a), 7) for a, b in zip(lo, hi, strict=True)]
            rows.append(row)
        return {"readouts": rows}

    # -- the op list ----------------------------------------------------------------------------------------
    def _edit_node(self, node: str) -> str | None:
        g = self.scene.graph
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        return node if g["nodes"][node]["type"] == "field_edit" else None

    def field_edit_ops(self, node: str, frame: float = 0.0) -> dict:
        """The ops of Field Edit node ``node`` with each one's state now: ok, moved (its feature was renamed
        upstream; the same place was used), red (with the reason), blocked (by a red op that made its shape), off,
        or rolled back. Also the counts and the node's one-line story."""
        if self._edit_node(node) is None:
            raise _err(f"{node!r} is not a Field Edit node")
        p = self.scene.graph["nodes"][node]["params"]
        ops = ED.parse(p.get("ops", "[]"))
        f = self.field(node, frame=float(frame))
        rep = (ED.report_of(f) if f is not None else None) or []
        counts = {s: sum(1 for r in rep if r["status"] == s) for s in ED.STATUS}
        return {"ops": ops, "report": rep, "rollback": int(p.get("rollback", -1)), "counts": counts,
                "story": story(ops, rep)}  # fmt: skip

    def field_edit_op(self, node: str, op: str, target: str | list, value=None, at: int = -1, frame: float = 0.0,
                      **options) -> dict:
        """Add one Edit mode op on a named feature of ``node``'s field: move (a face along its normal by
        ``value`` m, or a part by [x, y, z]), rotate (a part by [x, y, z] degrees about its centre or
        ``pivot``), scale (a part by [x, y, z] factors), extrude (a flat face by ``value`` m; negative cuts a
        pocket), inset (``thickness`` m in from the face's border, then ``value`` m out or in), bevel (an edge,
        radius ``value``, ``profile`` round/chamfer/smooth/curve, ``segments`` 0 = exact, ``shape`` 0-1 for
        curve), loopcut (across a box edge: ``count`` cuts, ``slide`` -1..1), rip (open a blended seam), fill
        (Grid Fill: close the hole a cutter made), delete (a part). Ops go into the Field Edit node ``node`` or
        a new one placed after it; ``at`` inserts at that position (0 = first). Moving a face that an extrude
        or inset made changes that op's depth instead of adding one. An op that can't apply now is refused with
        the reason; an edit only the poly cage can express (moving a corner or an edge) says so. ``target`` may
        be a list of names: one op each, all in one undo step (``ids`` in the result)."""
        from .model import FieldError

        targets = [target] if isinstance(target, str) else list(target) if isinstance(target, (list, tuple)) else None
        if not targets or not all(isinstance(t, str) for t in targets):
            raise _err("target must be a feature name such as hull.+z, or a list of them")
        allowed = {"thickness", "profile", "segments", "shape", "count", "slide", "pivot"}
        extra = set(options) - allowed
        if extra:
            raise _err(f"unknown options {sorted(extra)}; ops take {sorted(allowed)}")
        g = self.scene.graph
        host = self._edit_node(node)
        f = self._edit_field(node, frame)
        feats = []
        for t in targets:
            try:
                feats.append(F.resolve(f.recipe(), t))
            except FieldError as e:
                raise _err(str(e)) from None
        ops = ED.parse(g["nodes"][host]["params"].get("ops", "[]")) if host else []
        # moving the face an extrude or inset made: that op gets deeper instead
        if len(targets) == 1 and op == "move" and feats[0].kind == "face" and host and isinstance(value, (int, float)):
            maker = next((i for i, o in enumerate(ops) if o["id"] == feats[0].owner and o["op"] in ("extrude", "inset")),
                         None)  # fmt: skip
            role = F.split(targets[0])[1]
            src_role = F.split(F.rename(ops[maker]["target"], {}))[1] if maker is not None else None
            if maker is not None and role == src_role:
                now = ED.value_at(ops[maker], float(frame))  # keyed: what it is at this frame
                done = self.field_edit_set(host, maker, {"value": float(now or 0.0) + float(value)}, frame)
                done.setdefault("ids", [ops[maker]["id"]])
                return done
        news = []
        for t, feat in zip(targets, feats):
            new = {"op": op, "target": t, **options}
            if value is not None:
                new["value"] = value
            if feat.normal is not None or feat.kind != "part":
                new["anchor"] = {"p": [round(float(v), 9) for v in feat.point]}
                if feat.normal is not None:
                    new["anchor"]["n"] = [round(float(v), 6) for v in feat.normal]
            news.append(new)
        out: dict = {}

        def change(gr):
            nonlocal host
            if host is None:
                host = gr.add_node("field_edit", gr.unique_id(f"{node}_edit", numbered=False), {})
                from .commands import _insert_after

                _insert_after(gr, node, host, "field")
            cur = ED.parse(gr.nodes[host]["params"].get("ops", "[]"))
            pos = len(cur) if at is None or at < 0 else min(int(at), len(cur))
            bar = int(gr.nodes[host]["params"].get("rollback", -1))
            if bar >= 0:  # new ops go in just before the rollback bar (as in Fusion and Onshape): they apply now
                pos = min(pos, bar)
                gr.set_param(host, "rollback", bar + len(news))
            for k, new in enumerate(news):
                new["id"] = _new_id(host, cur)
                try:
                    ED.check(new, len(cur))
                except FieldError as e:
                    from ..core.nodegraph import GraphError

                    raise GraphError(str(e)) from None
                cur.insert(pos + k, new)
            gr.set_param(host, "ops", json.dumps(cur))
            out.update(node=host, index=pos, id=news[0]["id"], ids=[n["id"] for n in news])

        label = f"{op} {targets[0]}" if len(targets) == 1 else f"{op} {len(targets)} {feats[0].kind}s"
        self._edit(label, change)
        f2 = self.field(out["node"], frame=float(frame))
        rep = (ED.report_of(f2) if f2 is not None else None) or []
        rows = [rep[out["index"] + k] if out["index"] + k < len(rep) else None for k in range(len(news))]
        bad = next((r for r in rows if r is None or r["status"] not in ("ok", "moved")), "none")
        if bad != "none":
            self.undo()
            t = bad["target"] if bad else targets[0]
            raise _err(f"{op} {t}: {bad['reason'] if bad else 'the op could not be applied'}")
        out["row"] = rows[0]
        out["rows"] = rows
        return out

    def field_edit_set(self, node: str, index: int, changes: dict, frame: float = 0.0) -> dict:
        """Change op ``index`` of Field Edit node ``node``: its ``value``, ``thickness``, ``profile``,
        ``segments``, ``shape``, ``count``, ``slide`` (Edge Slide on a loop cut), ``pivot`` or ``target``
        (rebind by hand). One undo step; refused if the op would turn red."""
        if self._edit_node(node) is None:
            raise _err(f"{node!r} is not a Field Edit node")
        if not isinstance(changes, dict) or not changes:
            raise _err("changes must be an object such as {\"value\": 0.02}")
        allowed = {"value", "thickness", "profile", "segments", "shape", "count", "slide", "pivot", "target"}
        if set(changes) - allowed:
            raise _err(f"an op's {sorted(set(changes) - allowed)} can't be set; settable: {sorted(allowed)}")
        ops = ED.parse(self.scene.graph["nodes"][node]["params"].get("ops", "[]"))
        i = self._index(ops, index)
        before = self._status(node, frame, i)
        op = {**copy.deepcopy(ops[i]), **changes}
        if "value" in changes and (op.get("keys") or {}).get("value"):  # a keyed value: key it at this frame
            keys = [k for k in op["keys"]["value"] if k[0] != float(frame)] + [[float(frame), changes["value"]]]
            op["keys"] = {"value": sorted(keys, key=lambda k: k[0])}
        try:
            ED.check(op, i)
        except Exception as e:  # noqa: BLE001 - FieldError
            raise _err(str(e)) from None
        ops[i] = op
        self._set_ops(node, ops, f"set op {i + 1} of {node}")
        row = self._status(node, frame, i)
        if row["status"] not in ("ok", "moved") and before["status"] in ("ok", "moved"):
            self.undo()
            raise _err(f"op {i + 1}: {row['reason']}")
        return {"node": node, "index": i, "op": op, "row": row}

    def field_edit_repair(self, node: str, index: int, action: str, to: int = 0, frame: float = 0.0) -> dict:
        """Fix a red op (or any op) of Field Edit node ``node``: ``rebind`` aims it at the nearest feature of
        the same kind to where it was made; ``disable`` / ``enable``; ``move`` it to position ``to``;
        ``remove`` it; ``rollback`` applies only the ops before ``index`` (the rollback bar), ``clear_rollback``
        applies them all again. One undo step."""
        from .model import FieldError

        if self._edit_node(node) is None:
            raise _err(f"{node!r} is not a Field Edit node")
        if action not in REPAIRS:
            raise _err(f"action must be one of {', '.join(REPAIRS)}")
        p = self.scene.graph["nodes"][node]["params"]
        ops = ED.parse(p.get("ops", "[]"))
        if action == "clear_rollback":
            self._edit(f"clear the rollback of {node}", lambda g: g.set_param(node, "rollback", -1))
            return {"node": node, "rollback": -1}
        i = self._index(ops, index)
        if action == "rollback":
            self._edit(f"roll {node} back to op {i + 1}", lambda g: g.set_param(node, "rollback", i))
            return {"node": node, "rollback": i}
        bar = int(p.get("rollback", -1))
        new_bar = bar
        if action in ("disable", "enable"):
            ops[i] = {**ops[i], "on": action == "enable"}
        elif action == "remove":
            ops.pop(i)
            if bar > i:  # the bar stays between the same ops
                new_bar = bar - 1
        elif action == "move":
            if isinstance(to, bool) or not isinstance(to, int) or not 0 <= to < len(ops):
                raise _err(f"to must be a position from 0 to {len(ops) - 1}")
            ops.insert(to, ops.pop(i))
            if bar >= 0:  # the bar stays between the same neighbours; the moved op lands where it was put
                rest = bar - (1 if i < bar else 0)
                new_bar = rest + 1 if (to < rest or (to == rest and i < bar)) else rest
        else:  # rebind
            a = ops[i].get("anchor") or {}
            if "p" not in a:
                raise _err(f"op {i + 1} has no anchor (it was typed, not made in the viewport): set its target")
            up = self._upstream_field(node, frame, i)
            try:
                kind = F.kind_of(ops[i]["target"])
                got = ED.nearest(up.recipe(), kind, np.asarray(a["p"], np.float64),
                                 np.asarray(a["n"], np.float64) if a.get("n") else None)  # fmt: skip
            except FieldError as e:
                raise _err(str(e)) from None
            if got is None:
                raise _err(f"op {i + 1}: no {kind} facing that way is left to rebind to")
            ops[i] = {**ops[i], "target": got.name, "anchor": {"p": [round(float(v), 9) for v in got.point],
                      **({"n": [round(float(v), 6) for v in got.normal]} if got.normal is not None else {})}}  # fmt: skip
        label = f"{action} op {i + 1} of {node}"
        if new_bar != bar:
            def change(g):
                g.set_param(node, "ops", json.dumps(ops))
                g.set_param(node, "rollback", new_bar)

            self._edit(label, change)
        else:
            self._set_ops(node, ops, label)
        return {"node": node, "ops": ops, "rollback": new_bar, "report": self.field_edit_ops(node, frame)["report"]}

    def field_edit_key(self, node: str, index: int, frame: float, value=None, remove: bool = False) -> dict:
        """Key op ``index``'s value at ``frame`` (the Timeline shows it like any key; between keys the value
        is linear, past the ends held). ``value`` defaults to the op's value now; ``remove`` deletes that key."""
        if self._edit_node(node) is None:
            raise _err(f"{node!r} is not a Field Edit node")
        if isinstance(frame, bool) or not isinstance(frame, (int, float)) or not np.isfinite(frame):
            raise _err("frame must be a number")
        ops = ED.parse(self.scene.graph["nodes"][node]["params"].get("ops", "[]"))
        i = self._index(ops, index)
        op = copy.deepcopy(ops[i])
        keys = [k for k in (op.get("keys") or {}).get("value", []) if k[0] != frame]
        if remove:
            if len(keys) == len((op.get("keys") or {}).get("value", [])):
                raise _err(f"op {i + 1} has no key at frame {frame:g}")
        else:
            v = ED.value_at(op, float(frame)) if value is None else value
            if v is None:
                raise _err(f"op {i + 1} ({op['op']}) has no value to key")
            keys.append([float(frame), v])
        keys.sort(key=lambda k: k[0])
        if keys:
            op["keys"] = {"value": keys}
        else:
            op.pop("keys", None)
        ED.check(op, i)
        ops[i] = op
        self._set_ops(node, ops, f"{'unkey' if remove else 'key'} op {i + 1} of {node} at {frame:g}")
        return {"node": node, "index": i, "keys": keys}

    def field_edit_expand(self, node: str) -> dict:
        """Turn Field Edit node ``node`` into one Field Edit node per op, in a chain (the graph tells each step
        apart); collapse puts them back. Shapes the ops made keep their names, so nothing changes in the result."""
        if self._edit_node(node) is None:
            raise _err(f"{node!r} is not a Field Edit node")
        p = self.scene.graph["nodes"][node]["params"]
        ops = ED.parse(p.get("ops", "[]"))
        if len(ops) < 2:
            raise _err(f"{node} has {len(ops)} op: nothing to expand")
        if int(p.get("rollback", -1)) >= 0:
            raise _err(f"{node} has a rollback bar: clear it first (each expanded node would apply its op)")
        # each op keeps aiming at what it hits now: names a loop cut moved to its pieces are written out, since the
        # rename table lives inside one node's cook
        f = self.field(node)
        rep = (ED.report_of(f) if f is not None else None) or []
        ops = [{**op, "target": rep[k]["resolved"]} if k < len(rep) and rep[k]["status"] == "ok"
               and rep[k].get("resolved") else op for k, op in enumerate(ops)]  # fmt: skip
        made = []

        def change(g):
            from .commands import _insert_after

            g.set_param(node, "ops", json.dumps(ops[:1]))
            last = node
            for op in ops[1:]:
                nid = g.add_node("field_edit", g.unique_id(f"{node}_op", numbered=True), {"ops": json.dumps([op])})
                _insert_after(g, last, nid, "field")
                made.append(nid)
                last = nid

        self._edit(f"expand {node}", change)
        return {"nodes": [node, *made]}

    def field_edit_collapse(self, node: str) -> dict:
        """Join the chain of Field Edit nodes ``node`` is in (each feeding only the next) back into one."""
        g0 = self.scene.graph
        if self._edit_node(node) is None:
            raise _err(f"{node!r} is not a Field Edit node")

        def single_in(n):
            ls = [lk for lk in g0["links"] if lk["to"] == n and lk["in"] == "field"]
            return ls[0]["from"] if len(ls) == 1 else None

        def single_out(n):
            ls = [lk for lk in g0["links"] if lk["from"] == n]
            return ls[0]["to"] if len(ls) == 1 else None

        def is_edit(n):
            return n is not None and g0["nodes"].get(n, {}).get("type") == "field_edit"

        head = node
        while is_edit(single_in(head)) and single_out(single_in(head)) == head:
            head = single_in(head)
        chain = [head]
        while is_edit(single_out(chain[-1])) and single_in(single_out(chain[-1])) == chain[-1]:
            chain.append(single_out(chain[-1]))
        if len(chain) < 2:
            raise _err(f"{node} has no Field Edit node right before or after it to collapse with")
        barred = [n for n in chain if int(g0["nodes"][n]["params"].get("rollback", -1)) >= 0]
        if barred:
            raise _err(f"{', '.join(barred)} {'has' if len(barred) == 1 else 'have'} a rollback bar: clear it first")
        ops = [op for n in chain for op in ED.parse(g0["nodes"][n]["params"].get("ops", "[]"))]

        def change(g):
            g.set_param(head, "ops", json.dumps(ops))
            g.set_param(head, "rollback", -1)
            tail = chain[-1]
            outs = [lk for lk in g.links if lk["from"] == tail]
            for lk in outs:
                g.disconnect(tail, lk["out"], lk["to"], lk["in"])
            disp = g.data.get("display") in chain
            for n in chain[1:]:
                g.remove_node(n)
            for lk in outs:
                g.connect(head, lk["out"], lk["to"], lk["in"])
            if disp:
                g.data["display"] = head

        self._edit(f"collapse {len(chain)} Field Edit nodes", change)
        return {"node": head, "ops": len(ops), "removed": chain[1:]}

    # -- helpers --------------------------------------------------------------------------------------------
    @staticmethod
    def _index(ops: list, index) -> int:
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(ops):
            raise _err(f"index must be an op number from 0 to {len(ops) - 1}" if ops else "the node has no ops")
        return index

    def _set_ops(self, node: str, ops: list, label: str) -> None:
        self._edit(label, lambda g: g.set_param(node, "ops", json.dumps(ops)))

    def _status(self, node: str, frame: float, i: int) -> dict:
        f = self.field(node, frame=float(frame))
        rep = (ED.report_of(f) if f is not None else None) or []
        return rep[i] if i < len(rep) else {"status": "red", "reason": "the node does not cook"}

    def _upstream_field(self, node: str, frame: float, i: int):
        """What op ``i`` of the node sees: the node's input with ops before ``i`` applied."""
        g = self.scene.graph
        src = next((lk["from"] for lk in g["links"] if lk["to"] == node and lk["in"] == "field"), None)
        if src is None:
            raise _err(f"nothing is wired into {node}")
        up = self._edit_field(src, frame)
        ops = ED.parse(g["nodes"][node]["params"].get("ops", "[]"))
        out, _ = ED.apply(up, ops[:i], f"{node}:probe", float(frame))
        return out


def _new_id(host: str, ops: list) -> str:
    used = {o["id"] for o in ops}
    k = len(ops) + 1
    while f"{host}:{k}" in used:
        k += 1
    return f"{host}:{k}"


def _fillet_at(graph: dict, node: str, edge: str) -> float:
    """The radius of a bevel op on that edge in the Field Edit node ``node`` (0 if none)."""
    n = graph["nodes"].get(node) or {}
    if n.get("type") != "field_edit":
        return 0.0
    try:
        ops = ED.parse(n["params"].get("ops", "[]"))
    except Exception:  # noqa: BLE001
        return 0.0
    rad = [float(o["value"]) for o in ops if o["op"] == "bevel" and o["target"] == edge and o.get("on", True)]
    return rad[-1] if rad else 0.0


def _extent_from_edge(r, feat: F.Feature, j: int) -> float:
    """How far face ``j`` of an edge runs away from the edge (the step height at an inside corner)."""
    try:
        face = F.face(r, feat.name.split("|")[j])
    except Exception:  # noqa: BLE001
        return 0.0
    u, v = face.info.get("u"), face.info.get("v")
    if u is None:
        return 0.0
    d = feat.info["d"]
    w = u if abs(np.dot(u / max(np.linalg.norm(u), 1e-12), d)) < 0.5 else v
    return float(2.0 * np.linalg.norm(w))


def story(ops: list[dict], report: list[dict]) -> str:
    """The node's one-line story: what it does and how many ops are in trouble."""
    if not ops:
        return "No edits yet: Tab into Edit mode and work on the part"
    words = {"move": "moves", "rotate": "turns", "scale": "scales", "extrude": "extrudes", "inset": "insets",
             "bevel": "bevels", "loopcut": "loop-cuts", "rip": "rips", "fill": "fills", "delete": "deletes"}  # fmt: skip
    seen: list[str] = []
    for o in ops:
        w = words[o["op"]]
        if w not in seen:
            seen.append(w)
    head = ", ".join(seen[:4]) + (" and more" if len(seen) > 4 else "")
    red = sum(1 for r in report if r["status"] == "red")
    blocked = sum(1 for r in report if r["status"] == "blocked")
    tail = f"{len(ops)} edit{'s' if len(ops) != 1 else ''}"
    if red or blocked:
        tail += f", {red} red" + (f", {blocked} blocked" if blocked else "")
    return f"{head[0].upper()}{head[1:]} named faces and edges ({tail})"
