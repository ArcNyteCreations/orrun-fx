# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands for subnets, assets edited in place and node help cards (node networks N3).

Subnets are views on the one graph (core/nets.py): collapsing nodes into a subnet, moving nodes between
levels, promoting settings and unpacking change no cook result, so the simulation is kept. Editing an asset
in place opens it as a subnet that remembers the asset; saving makes the next version for this node only
(other nodes keep theirs, docs/ASSETS.md), putting it back restores the node as it was.
"""

from __future__ import annotations

import copy
import math
from typing import Any, cast

from . import nets as N
from . import nodegraph as G

NET_COMMANDS = (
    "create_subnet", "explode_subnet", "set_subnet", "move_to_subnet", "promote_param", "set_promoted",
    "unpromote_param", "describe_subnet", "look_inside_asset", "edit_asset", "finish_asset_edit", "node_help",
    "add_node_example", "set_subnet_output",
)  # fmt: skip
NET_READS = ("describe_subnet", "look_inside_asset", "node_help")


def _err():
    from .commands import CommandError

    return CommandError


def _check_pos(pos) -> None:
    """``pos`` is None or [x, y] of finite numbers (the fuzz test passes None, bools and strings inside)."""
    if pos is None:
        return
    if not isinstance(pos, list) or len(pos) != 2 or not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in pos
    ):
        raise _err()("pos is [x, y]")


def _graph(self) -> dict:
    if self.scene.graph is None:
        raise _err()("this scene has no node graph yet")
    return self.scene.graph


def _net(data: dict, net: Any, allow_none: bool = False) -> str | None:
    if net is None and allow_none:
        return None
    if not isinstance(net, str) or net not in N.nets(data):
        have = sorted(N.nets(data))
        raise _err()(f"no subnet {net!r}; subnets are {have}" if have else f"no subnet {net!r}: the graph has none")
    return net


def _ids(data: dict, ids: Any, what: str = "nodes") -> list[str]:
    if not isinstance(ids, list) or not all(isinstance(k, str) for k in ids):
        raise _err()(f"{what} is a list of node or subnet ids")
    out = list(dict.fromkeys(ids))
    for k in out:
        if k not in data["nodes"] and k not in N.nets(data):
            raise _err()(f"no node or subnet {k!r}")
    return out


def _move(g, ids: list[str], net: str | None, rec: dict) -> None:
    for k in ids:
        if k in g.nodes:
            n = g.edit_node(k)
            if net is None:
                n.pop(N.KEY, None)
            else:
                n[N.KEY] = net
        else:
            if net is None:
                rec[k].pop(N.KEY, None)
            else:
                rec[k][N.KEY] = net
    N.decor_follow(g, ids, net)


def _centre(data: dict, ids: list[str]) -> list[float]:
    rec = N.nets(data)
    pts = [data["nodes"][k]["pos"] if k in data["nodes"] else rec[k].get("pos", [0.0, 0.0]) for k in ids]
    return [sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)]


class NetCommands:
    """Mixed into Engine (core/commands.py)."""

    view_net: str | None = None  # the level the artist is looking at: new nodes from the app land there
    scene: Any  # both come from Engine
    _edit: Any

    # -- subnets ------------------------------------------------------------------------------------------
    def set_subnet_output(self, net: str, output: str, source: str, socket: str) -> dict:
        """Let an output of a subnet come from another node in it: ``output`` is "node.socket" as the Subnet Outputs show it, and
        everything outside the subnet that took it takes ``source``'s ``socket`` instead. One undo step."""
        data = _graph(self)
        _net(data, net)
        held = N.inside(data, net)
        was, _, out = output.rpartition(".")
        onward = [dict(e) for e in data["links"] if e["from"] == was and e["out"] == out and e["to"] not in held]
        if was not in held or not onward:
            raise _err()(f"{output!r} is not an output of this subnet that something outside takes")
        if source not in held:
            raise _err()(f"{source!r} is not in this subnet")

        def change(g):
            for e in onward:
                g.disconnect(e["from"], e["out"], e["to"], e["in"])
                g.connect(source, socket, e["to"], e["in"], e.get("mode"))

        self._edit(f"wire {source} to the subnet's output", change)
        return {"net": net, "wires": len(onward)}

    def create_subnet(self, nodes: list | None = None, label: str = "Subnet", pos: list | None = None,
                      net: str | None = None) -> dict:
        """Put nodes (and subnets) in a new subnet, a network of their own inside the one graph. They must
        share a level; the subnet takes their place there. With no nodes, an empty subnet at ``net`` (the top
        level by default). Wires keep working across the subnet's edge; cooking is unchanged."""
        data = _graph(self)
        ids = _ids(data, nodes or [])
        if not isinstance(label, str) or not label.strip() or len(label) > 80:
            raise _err()("label is text of 1 to 80 characters")
        levels = {N.level_of(data, k) for k in ids}
        if len(levels) > 1:
            raise _err()(f"the nodes are on different levels ({sorted(str(x) for x in levels)}); "
                         "collapse nodes that sit side by side")
        level = levels.pop() if ids else _net(data, net, allow_none=True)
        _check_pos(pos)
        at = [float(v) for v in pos] if pos is not None else (_centre(data, ids) if ids else [0.0, 0.0])
        sid = N.unique(data, label)

        def change(g):
            rec = N.editable(g)
            rec[sid] = {"label": label.strip(), "pos": at, "params": []}
            if level is not None:
                rec[sid][N.KEY] = level
            _move(g, ids, sid, rec)

        self._edit(f"collapse into {label.strip()}", change)
        return {"net": sid, "label": label.strip(), "holds": sorted(N.inside(self.scene.graph, sid)),
                "path": N.path(self.scene.graph, sid)}

    def explode_subnet(self, net: str) -> dict:
        """Unpack a subnet: its nodes go back to the level it sits on, laid out where it was. Settings it
        promoted stay on their nodes."""
        data = _graph(self)
        _net(data, net)
        rec0 = N.nets(data)[net]
        if rec0.get("asset"):
            raise _err()(f"{net!r} is an asset being edited: finish_asset_edit saves or puts it back")
        level = rec0.get(N.KEY)
        direct = N.members(data, net) + N.child_nets(data, net)

        def change(g):
            rec = N.editable(g)
            dx = dy = 0.0
            if direct:
                cx, cy = _centre(g.data, direct)
                dx, dy = rec[net]["pos"][0] - cx, rec[net]["pos"][1] - cy
                for k in direct:
                    if k in g.nodes:
                        p = g.nodes[k]["pos"]
                        g.edit_node(k)["pos"] = [p[0] + dx, p[1] + dy]
                    else:
                        p = rec[k].get("pos", [0.0, 0.0])
                        rec[k]["pos"] = [p[0] + dx, p[1] + dy]
            _move(g, direct, level, rec)
            N.decor_rehome(g, net, level, (dx, dy) if direct else (0.0, 0.0))
            del rec[net]
            N.tidy(g)

        self._edit(f"unpack {net}", change)
        return {"unpacked": net, "nodes": direct, "level": level}

    def set_subnet(self, net: str, label: str | None = None, pos: list | None = None) -> dict:
        """Rename a subnet or move it (layout only)."""
        data = _graph(self)
        _net(data, net)
        if label is not None and (not isinstance(label, str) or not label.strip() or len(label) > 80):
            raise _err()("label is text of 1 to 80 characters")
        _check_pos(pos)

        def change(g):
            rec = N.editable(g)
            if label is not None:
                rec[net]["label"] = label.strip()
            if pos is not None:
                rec[net]["pos"] = [float(pos[0]), float(pos[1])]

        self._edit(f"rename {net}" if label is not None else f"move {net}", change)
        return dict(N.nets(self.scene.graph)[net])

    def move_to_subnet(self, nodes: list, net: str | None) -> dict:
        """Move nodes (and subnets) into subnet ``net`` (None: the top level). Wires stay as they are."""
        data = _graph(self)
        ids = _ids(data, nodes)
        net = _net(data, net, allow_none=True)
        if net is not None:
            for k in ids:
                if k == net or (k in N.nets(data) and net in N.nets_inside(data, k)):
                    raise _err()(f"{k!r} cannot go inside itself")

        def change(g):
            rec = N.editable(g)
            _move(g, ids, net, rec)
            N.tidy(g)

        self._edit(f"move into {net or 'the top level'}", change)
        return {"moved": ids, "net": net}

    def promote_param(self, net: str, param: str, name: str | None = None, label: str | None = None,
                      group: str | None = None) -> dict:
        """Show an inner setting ("node.param") on the subnet, under ``name`` and in ``group`` (a heading in
        the Lens). Changing it there changes the inner node."""
        data = _graph(self)
        _net(data, net)
        if not isinstance(param, str) or "." not in param:
            raise _err()("param names an inner setting as \"node.param\"")
        node, _, p = param.partition(".")
        if node not in N.inside(data, net):
            raise _err()(f"{node!r} is not inside {net!r}")
        t = G.Graph(data).type_of(node)
        if p not in t.params:
            raise _err()(f"{t.label} has no setting {p!r}; it has {sorted(t.params)}")
        try:
            item = N.promotion(N.nets(data)[net], param, name, label, group, t.params[p].label)
        except N.NetError as e:
            raise _err()(str(e)) from None

        def change(g):
            N.editable(g)[net].setdefault("params", []).append(item)

        self._edit(f"promote {param}", change)
        return {"net": net, "params": copy.deepcopy(N.nets(self.scene.graph)[net]["params"])}

    def set_promoted(self, net: str, name: str, label: str | None = None, group: str | None = None,
                     index: int | None = None) -> dict:
        """Relabel a promoted setting, put it in another ``group`` ("" for none) or move it to ``index``."""
        data = _graph(self)
        _net(data, net)
        params = N.nets(data)[net].get("params", [])
        at = next((i for i, p in enumerate(params) if p["name"] == name), None)
        if at is None:
            raise _err()(f"{net!r} has no promoted setting {name!r}; it has {[p['name'] for p in params]}")
        for v, what in ((label, "label"), (group, "group")):
            if v is not None and (not isinstance(v, str) or len(v) > 60):
                raise _err()(f"{what} is text of 60 characters at most")
        if index is not None and (not isinstance(index, int) or not 0 <= index < len(params)):
            raise _err()(f"index is 0 to {len(params) - 1}")

        def change(g):
            lst = N.editable(g)[net]["params"]
            item = lst.pop(at)
            if label:
                item["label"] = label
            if group is not None:
                if group:
                    item["group"] = group
                else:
                    item.pop("group", None)
            lst.insert(at if index is None else index, item)

        self._edit(f"change {net}.{name}", change)
        return {"net": net, "params": copy.deepcopy(N.nets(self.scene.graph)[net]["params"])}

    def unpromote_param(self, net: str, name: str) -> dict:
        """Take a promoted setting off the subnet (the inner node keeps its value)."""
        data = _graph(self)
        _net(data, net)
        if not any(p["name"] == name for p in N.nets(data)[net].get("params", [])):
            raise _err()(f"{net!r} has no promoted setting {name!r}")

        def change(g):
            rec = N.editable(g)[net]
            rec["params"] = [p for p in rec["params"] if p["name"] != name]

        self._edit(f"unpromote {net}.{name}", change)
        return {"net": net, "params": copy.deepcopy(N.nets(self.scene.graph)[net]["params"])}

    def describe_subnet(self, net: str | None = None) -> dict:
        """One level of the graph as the editor shows it: its nodes, each subnet in it as one node (with the
        inner [node, socket] behind each of its sockets) and the wires drawn there. Also the path from the
        top. describe_graph lists every node with the subnet it is in (``net``)."""
        data = _graph(self)
        net = _net(data, net, allow_none=True)
        v = N.view(G.Graph(data).describe(), data, net)
        for e in v["edges"]:
            e.pop("real", None)
        return v

    # -- assets edited in place ------------------------------------------------------------------------------
    def _asset_defn(self, node: str) -> tuple[dict, dict]:
        from . import assets as AS

        data = _graph(self)
        try:
            t = G.Graph(data).type_of(node)
        except G.GraphError as e:
            raise _err()(str(e)) from None
        if not AS.is_asset(t.name):
            raise _err()(f"{node!r} is a {t.label}, not an asset")
        defn = data.get("assets", {}).get(t.name, {}).get(str(t.version))
        if defn is None:
            raise _err()(f"the definition of {t.label} v{t.version} is not stored in this scene")
        return copy.deepcopy(defn), data["nodes"][node]

    def look_inside_asset(self, node: str) -> dict:
        """The network inside an asset node, read only, with this node's promoted values in place: what the
        editor shows when you dive into an asset. edit_asset opens it to change."""
        defn, n = self._asset_defn(node)
        inner = copy.deepcopy(defn["graph"])
        for p in defn["params"]:
            k, _, param = p["target"].partition(".")
            if p["name"] in n["params"]:
                inner["nodes"][k]["params"][param] = copy.deepcopy(n["params"][p["name"]])
        d = G.Graph(inner).describe()
        return {"node": node, "type": defn["type"], "version": defn["version"], "label": defn["label"],
                "help": defn["help"], "nodes": d["nodes"], "edges": d["edges"],
                "inputs": defn["inputs"], "outputs": defn["outputs"], "params": defn["params"]}

    def edit_asset(self, node: str) -> dict:
        """Open an asset node in place to change its network: it becomes a subnet (same id, same wires, its
        promoted settings) that remembers the asset. finish_asset_edit saves it as the asset's next version
        for this node, or puts the node back as it was. Other nodes of the asset keep their version."""
        defn, n0 = self._asset_defn(node)
        data = _graph(self)
        level = n0.get(N.KEY)
        made: dict[str, str] = {}
        ins = [copy.deepcopy(e) for e in data["links"] if e["to"] == node]
        outs = [copy.deepcopy(e) for e in data["links"] if e["from"] == node]

        def change(g):
            n = g.nodes[node]
            display = g.data.get("display") == node
            keep = {"type": n["type"], "version": n.get("version", 1), "label": defn["label"], "node": node,
                    "params": copy.deepcopy(n["params"]), "links": ins + outs, "display": display}
            for key in ("anim", "expr", "curves", "flags"):
                if n.get(key):
                    keep[key] = copy.deepcopy(n[key])
            base = n["pos"]
            inner = defn["graph"]
            cx = sum(m["pos"][0] for m in inner["nodes"].values()) / len(inner["nodes"])
            cy = sum(m["pos"][1] for m in inner["nodes"].values()) / len(inner["nodes"])
            g.remove_node(node)
            for k in inner["nodes"]:
                made[k] = g.unique_id(k)
            for k, m in inner["nodes"].items():
                g.nodes[made[k]] = {**copy.deepcopy(m), "pos": [base[0] + m["pos"][0] - cx,
                                                               base[1] + m["pos"][1] - cy], N.KEY: node}
                g.edit_node(made[k])
            promoted = []
            for p in defn["params"]:
                k, _, param = p["target"].partition(".")
                m = g.edit_node(made[k])
                m["params"][param] = copy.deepcopy(keep["params"][p["name"]])
                for key in ("anim", "expr", "curves"):
                    for chan in [c for c in m.get(key, {}) if c.split(".")[0] == param]:
                        del m[key][chan]
                    for chan, val in cast(dict, keep.get(key, {})).items():
                        if chan.split(".")[0] == p["name"]:
                            m.setdefault(key, {})[param + chan[len(p["name"]):]] = copy.deepcopy(val)
                promoted.append({"name": p["name"], "target": f"{made[k]}.{param}", "label": p["label"]})
            for e in inner["links"]:
                g.links.append({**copy.deepcopy(e), "from": made[e["from"]], "to": made[e["to"]]})
            by_in = {i["name"]: i for i in defn["inputs"]}
            for e in ins:
                for k, sock in by_in[e["in"]]["to"]:
                    g.connect(e["from"], e["out"], made[k], sock)
            by_out = {o["name"]: o for o in defn["outputs"]}
            for e in outs:
                o = by_out[e["out"]]
                g.connect(made[o["node"]], o["socket"], e["to"], e["in"])
            if display:
                g.set_flag(made[defn["outputs"][0]["node"]], "display")
            rec = N.editable(g)
            rec[node] = {"label": defn["label"], "pos": list(base), "params": promoted, "asset": keep}
            if level is not None:
                rec[node][N.KEY] = level

        self._edit(f"edit {defn['label']} in place", change)
        return {"net": node, "nodes": made, "type": defn["type"], "version": defn["version"],
                "path": N.path(self.scene.graph, node)}

    def finish_asset_edit(self, net: str, save: bool = True, library: bool = True) -> dict:
        """Close an asset opened with edit_asset. ``save``: its network becomes the asset's next version and this
        node uses it (``library`` also writes it to the asset library); otherwise the node is put back exactly
        as it was before the edit."""
        from . import assets as AS

        data = _graph(self)
        _net(data, net)
        rec0 = N.nets(data)[net]
        a = rec0.get("asset")
        if not a:
            raise _err()(f"{net!r} is a subnet, not an asset being edited")
        level = rec0.get(N.KEY)
        held = sorted(N.inside(data, net))
        subs = N.nets_inside(data, net) | {net}
        if not save:
            def put_back(g):
                rec = N.editable(g)
                for k in held:
                    g.remove_node(k)
                for k in subs:
                    rec.pop(k, None)
                g.nodes[a["node"]] = {"type": a["type"], "version": a["version"], "params": copy.deepcopy(a["params"]),
                                      "pos": list(rec0.get("pos", [0.0, 0.0]))}
                n = g.edit_node(a["node"])
                for key in ("anim", "expr", "curves", "flags"):
                    if a.get(key):
                        n[key] = copy.deepcopy(a[key])
                if level is not None:
                    n[N.KEY] = level
                for e in a.get("links", []):
                    if e["from"] in g.nodes and e["to"] in g.nodes:
                        g.connect(e["from"], e["out"], e["to"], e["in"], e.get("mode"))
                if a.get("display"):
                    g.set_flag(a["node"], "display")
                N.tidy(g)

            self._edit(f"put back {a['label']}", put_back)
            return {"node": a["node"], "type": a["type"], "version": a["version"], "saved": False}
        g0 = G.Graph(data)
        old = data.get("assets", {}).get(a["type"], {}).get(str(a["version"]), {})
        try:
            version = max(G.NODE_VERSIONS.get(a["type"], {0: None})) + 1
            promote = [{"param": p["target"], "name": p["name"], "label": p.get("label") or p["name"]}
                       for p in rec0.get("params", [])]
            defn, wiring = AS.collapse(g0, held, a["type"], a.get("label"), old.get("help", ""), promote, version)
        except (AS.AssetError, G.GraphError) as e:
            raise _err()(f"cannot save {a.get('label', a['type'])} v{a['version'] + 1}: {e}") from None
        nid = a["node"]

        def change(g):
            AS.register(defn)
            g.store_asset(defn)
            anim, expr, curves = {}, {}, {}
            for p in defn["params"]:
                node_id, _, param = p["target"].partition(".")
                for key, into in (("anim", anim), ("expr", expr), ("curves", curves)):
                    for chan, val in g.nodes[node_id].get(key, {}).items():
                        if chan.split(".")[0] == param:
                            into[p["name"] + chan[len(param):]] = copy.deepcopy(val)
            display = g.data.get("display") in held
            rec = N.editable(g)
            for k in held:
                g.remove_node(k)
            for k in subs:
                rec.pop(k, None)
            g.add_node(defn["type"], nid, pos=list(rec0.get("pos", wiring["pos"])))
            n = g.edit_node(nid)
            n[N.KEY] = level
            for key, val in (("anim", anim), ("expr", expr), ("curves", curves)):
                if val:
                    n[key] = val
            if a.get("flags"):
                n["flags"] = copy.deepcopy(a["flags"])
            for src, out, inp in wiring["inputs"]:
                g.connect(src, out, nid, inp)
            for out, dst, inp in wiring["outputs"]:
                g.connect(nid, out, dst, inp)
            if display:
                g.set_flag(nid, "display")
            N.tidy(g)

        self._edit(f"save {defn['label']} v{version}", change)
        path = error = None
        if library:
            try:
                path = str(AS.save_file(defn))
            except OSError as e:
                error = f"not saved to the asset library: {e.strerror or e}"
        return {"node": nid, "type": defn["type"], "version": version, "saved": True, "library": path,
                "save_error": error, "inputs": [i["name"] for i in defn["inputs"]],
                "outputs": [o["name"] for o in defn["outputs"]]}

    # -- help ------------------------------------------------------------------------------------------------
    def node_help(self, type: str) -> dict:
        """A node type's help card, the one the editor shows on F1: what it does, its sentence with default
        settings, its sockets and settings, and a small example network (add_node_example drops it in)."""
        from . import node_help

        try:
            return node_help.card(type)
        except G.GraphError as e:
            raise _err()(str(e)) from None

    def add_node_example(self, type: str, pos: list | None = None) -> dict:
        """Add a node type's example network (its help card's) at ``pos``: one undo step."""
        from . import node_help

        try:
            ex = node_help.example(type)
        except G.GraphError as e:
            raise _err()(str(e)) from None
        _check_pos(pos)
        at = [float(v) for v in pos] if pos is not None else [0.0, 0.0]
        made: dict[str, str] = {}

        def change(g):
            for i, (k, t, params) in enumerate(ex["nodes"]):
                made[k] = g.add_node(t, g.unique_id(k, numbered=True), params=params,
                                     pos=[at[0] + 130.0 * i, at[1]])
            for a, out, b, inp in ex["links"]:
                g.connect(made[a], out, made[b], inp)

        self._edit(f"add {type} example", change)
        return {"nodes": list(made.values())}
