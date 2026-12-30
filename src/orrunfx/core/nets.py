# SPDX-License-Identifier: GPL-3.0-or-later
"""Subnets: networks inside a node, in the one graph (node networks N3).

The graph stays flat. A node may name the subnet it lives in (``node["net"]``); the subnets themselves are
records in ``graph["nets"]``::

    "nets": {"sea_wall": {"label": "Sea wall", "pos": [x, y], "net": "harbour",      # parent; absent = top
                          "params": [{"name": "pieces", "target": "crack.pieces", "label": "Pieces",
                                      "group": "Break"}],                          # promoted settings
                          "asset": {...}}}                                         # only while an asset is edited

Cooking, cache keys and node ids do not look at any of it: a subnet only changes what the editor shows at a
level (``view``) and where new nodes land. Wires simply cross subnet edges; at a level, a wire whose end is
inside a subnet is drawn to that subnet's node, and inside a subnet a wire from outside comes in from the
"Subnet Inputs" rail on the left (the "Subnet Outputs" rail on the right takes wires that leave).

Node ids and subnet ids share one namespace, so a path (``Scene › Harbour › Sea wall``) and a node id never
clash. Assets stay what they were (a packaged, versioned network, core/assets.py); editing one in place opens
it as a subnet that remembers the asset (``"asset"``) until it is saved as the next version or put back.
"""

from __future__ import annotations

import copy
import re
from typing import Any

KEY = "net"
IN, OUT = "__in__", "__out__"  # the two rails inside a subnet (view only, never in the graph)
MAX_DEPTH = 32
_ID = re.compile(r"(?:[^:]{1,64}:)*[A-Za-z_][A-Za-z0-9_.\-]{0,63}")  # one of a referenced scene is "<reference>:<id>" (scene/compose.py)


class NetError(ValueError):
    pass


def nets(data: dict) -> dict[str, dict]:
    v = data.get("nets") if isinstance(data, dict) else None
    return v if isinstance(v, dict) else {}


def editable(g) -> dict[str, dict]:
    """``g.data["nets"]`` as a fresh copy the caller may change (a fork shares the old dict with the live scene)."""
    fresh = copy.deepcopy(nets(g.data))
    g.data["nets"] = fresh
    return fresh


DECOR = ("boxes", "notes")  # network boxes and sticky notes (node networks N2) carry an optional ``net``


def _redo_decor(g, fn) -> None:
    """Rewrite boxes and notes through ``fn(item) -> item | None`` (None drops it), copy on write."""
    for key in DECOR:
        items = g.data.get(key)
        if not items:
            continue
        out = [y for y in (fn(x) for x in items) if y is not None]
        if out != items:
            g.data[key] = out


def _at(item: dict, net: str | None) -> dict:
    out = {k: v for k, v in item.items() if k != KEY}
    if net is not None:
        out[KEY] = net
    return out


def decor_follow(g, ids, net: str | None) -> None:
    """Boxes whose nodes all moved (``ids``) go with them to ``net``."""
    moved = set(ids)
    _redo_decor(g, lambda x: _at(x, net) if x.get("nodes") and set(x["nodes"]) <= moved else x)


def decor_rehome(g, net: str, to: str | None, shift: tuple[float, float] = (0.0, 0.0)) -> None:
    """Boxes and notes in subnet ``net`` move to ``to`` (an unpacked subnet), shifted like its nodes."""
    def move(x):
        if x.get(KEY) != net:
            return x
        y = _at(x, to)
        r = x.get("rect")
        if isinstance(r, list) and len(r) == 4:
            y["rect"] = [r[0] + shift[0], r[1] + shift[1], r[2], r[3]]
        return y
    _redo_decor(g, move)


def known(data: dict, net: str | None) -> None:
    """Refuse a subnet that is not there (the artist looked at it when they asked, and it was deleted since)."""
    if net is not None and net not in nets(data):
        from .nodegraph import GraphError

        raise GraphError(f"no subnet {net!r}")


def found(data: dict) -> dict:
    """``data`` with the nodes of subnets that are not there at the top level: a scene saved after a paste into a
    deleted subnet (builds up to 2026-12-30) opens. Nodes that move are new dicts, the others are shared."""
    have, nodes = nets(data), data["nodes"]
    lost = {k: {x: v for x, v in n.items() if x != KEY} for k, n in nodes.items() if n.get(KEY) is not None and n[KEY] not in have}
    return {**data, "nodes": {**nodes, **lost}} if lost else data


def tidy(g) -> None:
    """Boxes and notes in a subnet that is gone go with it; an empty ``nets`` is dropped so a scene without
    subnets saves exactly as before."""
    alive = set(nets(g.data))
    _redo_decor(g, lambda x: x if x.get(KEY) in (None, *alive) else None)
    if "nets" in g.data and not g.data["nets"]:
        del g.data["nets"]


def forget(g, names) -> None:
    """Settings that subnets show of nodes that are gone go with them."""
    gone = set(names)
    dead = lambda p: p["target"].partition(".")[0] in gone  # noqa: E731
    if any(dead(p) for r in nets(g.data).values() for p in r.get("params", [])):
        for r in editable(g).values():
            if "params" in r:
                r["params"] = [p for p in r["params"] if not dead(p)]


def level_of(data: dict, k: str) -> str | None:
    """The subnet that holds node or subnet ``k`` (None: the top level)."""
    n = data["nodes"].get(k)
    if n is not None:
        return n.get(KEY) or None
    rec = nets(data).get(k)
    return (rec.get(KEY) or None) if rec is not None else None


def chain(data: dict, net: str | None) -> list[str]:
    """The subnets from the top down to ``net`` (``[]`` for the top level)."""
    out: list[str] = []
    rec = nets(data)
    while net is not None and len(out) <= MAX_DEPTH:
        out.append(net)
        net = (rec.get(net) or {}).get(KEY) or None
    return out[::-1]


def path(data: dict, net: str | None) -> list[dict]:
    """The path bar: ``[{"id": None, "label": "Scene"}, {"id": "sea_wall", "label": "Sea wall"}, ...]``."""
    rec = nets(data)
    return [{"id": None, "label": "Scene"}] + [{"id": k, "label": rec[k].get("label", k),
                                                 "asset": bool(rec[k].get("asset"))} for k in chain(data, net)]


def child_nets(data: dict, net: str | None) -> list[str]:
    return [k for k, r in nets(data).items() if (r.get(KEY) or None) == net]


def members(data: dict, net: str | None) -> list[str]:
    """Nodes directly at a level (not inside its subnets)."""
    return [k for k, n in data["nodes"].items() if (n.get(KEY) or None) == net]


def inside(data: dict, net: str) -> set[str]:
    """Every node in a subnet, however deep."""
    subs = {net}
    grew = True
    rec = nets(data)
    while grew:
        grew = False
        for k, r in rec.items():
            if k not in subs and r.get(KEY) in subs:
                subs.add(k)
                grew = True
    return {k for k, n in data["nodes"].items() if n.get(KEY) in subs}


def nets_inside(data: dict, net: str) -> set[str]:
    subs = {net}
    rec = nets(data)
    grew = True
    while grew:
        grew = False
        for k, r in rec.items():
            if k not in subs and r.get(KEY) in subs:
                subs.add(k)
                grew = True
    return subs - {net}


def rep(data: dict, k: str, level: str | None) -> str | None:
    """What stands for node ``k`` at ``level``: the node itself, the subnet at that level holding it, or None
    when ``k`` is outside the level altogether."""
    rec = nets(data)
    x: str | None = k
    for _ in range(MAX_DEPTH + 2):
        if x is None:
            return None
        if level_of(data, x) == level:
            return x
        x = level_of(data, x)
        if x is not None and x not in rec:
            return None
    return None


def unique(data: dict, base: str) -> str:
    base = re.sub(r"[^A-Za-z0-9_]+", "_", base.strip().lower()).strip("_") or "subnet"
    if not base[0].isalpha():
        base = "net_" + base
    taken = set(data["nodes"]) | set(nets(data))
    if base not in taken:
        return base
    i = 1
    while f"{base}{i}" in taken:
        i += 1
    return f"{base}{i}"


# -- checking ------------------------------------------------------------------------------------------------
def check(data: dict, specs=None) -> None:
    """Check ``graph["nets"]`` and the nodes' ``net`` keys (a file, an agent). ``specs(node id) -> {param:
    spec}`` checks promoted settings name real parameters; promotions whose node is gone are dropped (like a
    display flag on a deleted node). Raises NetError with the reason."""
    rec = data.get("nets", {})
    if not isinstance(rec, dict):
        raise NetError("nets must be {subnet id: {label, pos, net?, params?}}")
    for k, r in rec.items():
        if not isinstance(k, str) or not _ID.fullmatch(k):
            raise NetError(f"subnet id {k!r}: use letters, digits and _ (64 at most)")
        if k in data["nodes"]:
            raise NetError(f"subnet {k!r} has the same id as a node")
        if not isinstance(r, dict):
            raise NetError(f"subnet {k!r} is not a record")
        if not isinstance(r.get("label", ""), str) or len(r.get("label", "")) > 80:
            raise NetError(f"subnet {k!r}: label is text of 80 characters at most")
        pos = r.get("pos", [0, 0])
        if (not isinstance(pos, list) or len(pos) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pos)):
            raise NetError(f"subnet {k!r}: pos is [x, y]")
        parent = r.get(KEY)
        if parent is not None and parent not in rec:
            raise NetError(f"subnet {k!r} is inside {parent!r}, which is not a subnet")
        if not isinstance(r.get("params", []), list):
            raise NetError(f"subnet {k!r}: params is a list")
        if "asset" in r and not isinstance(r["asset"], dict):
            raise NetError(f"subnet {k!r}: asset is a record")
    for k in rec:  # no subnet inside itself
        if len(chain(data, k)) > MAX_DEPTH:
            raise NetError(f"subnet {k!r} is nested more than {MAX_DEPTH} deep, or inside itself")
    for k, n in data["nodes"].items():
        net = n.get(KEY)
        if net is not None and net not in rec:
            raise NetError(f"node {k!r} is in subnet {net!r}, which does not exist")
    for k, r in rec.items():
        kept, names = [], set()
        held = inside(data, k)
        for p in r.get("params", []):
            if not isinstance(p, dict) or not isinstance(p.get("target"), str) or "." not in p["target"]:
                raise NetError(f"subnet {k!r}: bad promoted setting {p!r}")
            node, _, param = p["target"].partition(".")
            if node not in held:
                continue  # its node was deleted or moved out: the promotion goes with it
            if specs is not None and param not in specs(node):
                raise NetError(f"subnet {k!r}: {node} has no setting {param!r}")
            name = p.get("name")
            if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name) or name in names:
                raise NetError(f"subnet {k!r}: promoted name {name!r} must be unique, lower case letters, digits, _")
            for key in ("label", "group"):
                if not isinstance(p.get(key, ""), str) or len(p.get(key, "")) > 60:
                    raise NetError(f"subnet {k!r}: promoted {key} is text of 60 characters at most")
            names.add(name)
            kept.append(p)
        if "params" in r:
            r["params"] = kept


def promotion(rec: dict, target: str, name: str | None, label: str | None, group: str | None,
              param_label: str) -> dict:
    """A promoted setting for subnet record ``rec`` (checked against the names it already has)."""
    names = {p["name"] for p in rec.get("params", [])}
    if any(p["target"] == target for p in rec.get("params", [])):
        raise NetError(f"{target} is already on this subnet")
    base = name or target.partition(".")[2]
    if name is None:
        n, i = base, 2
        while n in names:
            n, i = f"{base}{i}", i + 1
        name = n
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name) or name in names:
        raise NetError(f"promoted name {name!r} must be unique, lower case letters, digits and _")
    out = {"name": name, "target": target, "label": (label or param_label)[:60]}
    if group:
        out["group"] = str(group)[:60]
    return out


# -- what a level shows ---------------------------------------------------------------------------------------
def _label(names: list[str], sock: str, node_title: str) -> str:
    return sock if names.count(sock) == 1 else f"{node_title} · {sock}"


def view(desc: dict, data: dict, level: str | None, status: dict | None = None) -> dict:
    """The nodes and wires one level of the graph shows, from ``describe()``'s ``desc`` and the graph ``data``.

    Nodes at the level come as they are; each subnet at the level becomes one node (``"kind": "subnet"``) whose
    sockets are the wires crossing its edge (``"ports"`` maps a socket to the inner ``[node, socket]``) plus the
    open ends inside it; inside a subnet the ``__in__`` and ``__out__`` rails carry the wires that cross.
    Every drawn wire keeps the real link it stands for under ``"real"``. ``status`` (get_node_status) adds a
    subnet's status: counts from the nodes its outputs come from, the sum of their cook times, the first error."""
    status = status or {}
    by_id = {n["id"]: n for n in desc["nodes"]}
    rec = nets(data)
    if level is not None and level not in rec:
        level = None
    shown: dict[str, dict] = {k: n for k, n in by_id.items() if (n.get(KEY) or None) == level}
    subs = {k: rec[k] for k in child_nets(data, level)}
    ins: dict[str, dict] = {k: {} for k in subs}  # subnet -> port name -> [node, socket]
    outs: dict[str, dict] = {k: {} for k in subs}
    rail_in: dict[str, list] = {}
    rail_out: dict[str, list] = {}
    edges: list[dict] = []
    seen: set[tuple] = set()
    fed = {(e["from"], e["out"]) for e in desc["edges"]}
    title = lambda k: by_id[k].get("title", k) if k in by_id else k  # noqa: E731

    def add(e: dict, a: str, out: str, b: str, inp: str) -> None:
        key = (a, out, b, inp)
        if key not in seen:
            seen.add(key)
            edges.append({**{x: v for x, v in e.items() if x not in ("from", "out", "to", "in")},
                          "from": a, "out": out, "to": b, "in": inp, "real": e})

    for e in desc["edges"]:
        a, b = rep(data, e["from"], level), rep(data, e["to"], level)
        if a is not None and a == b:
            continue  # inside one subnet
        if a is None and b is None:
            continue  # elsewhere in the graph
        out = e["out"] if a == e["from"] else f"{e['from']}.{e['out']}"
        inp = e["in"] if b == e["to"] else f"{e['to']}.{e['in']}"
        if a in subs:
            outs[a][out] = [e["from"], e["out"]]
        if b in subs:
            ins[b][inp] = [e["to"], e["in"]]
        if a is None:
            a = IN
            rail_in[out] = [e["from"], e["out"]]
        if b is None:
            b, inp = OUT, f"{e['from']}.{e['out']}"
            rail_out[inp] = [e["from"], e["out"]]
        add(e, a, out, b, inp)
    nodes = list(shown.values())
    for k, r in subs.items():
        held = sorted(inside(data, k))
        # open ends: outputs inside that feed nothing, so a wire can be drawn from the subnet onward
        for x in held:
            n = by_id.get(x)
            if n is None:
                continue
            for o in n.get("outputs", []):
                if (x, o) not in fed and n.get("socket_types", {}).get(o) in ("geometry", "objects"):
                    outs[k].setdefault(f"{x}.{o}", [x, o])
        nodes.append(subnet_node(k, r, data, by_id, held, ins[k], outs[k], status))
    if level is not None:
        xs = [n["pos"] for n in nodes] or [rec[level].get("pos", [0.0, 0.0])]
        lo_x, hi_x = min(p[0] for p in xs), max(p[0] for p in xs)
        mid_y = sum(p[1] for p in xs) / len(xs)
        for rid, ports, x, label in ((IN, rail_in, lo_x - 130.0, "Subnet Inputs"),
                                     (OUT, rail_out, hi_x + 130.0, "Subnet Outputs")):
            if not ports:
                continue
            names = list(ports)
            socks = {p: by_id.get(ports[p][0], {}).get("socket_types", {}).get(ports[p][1], "geometry")
                     for p in names}
            short = [ports[p][1] for p in names]
            labels = {p: _label(short, ports[p][1], title(ports[p][0])) for p in names}
            parent = rec[level].get(KEY)
            node = {"id": rid, "type": "subnet_rail", "kind": "subnet", "title": label, "rail": True,
                    "type_label": rec[parent].get("label", parent) if parent else "Scene",
                    "inputs": names if rid == OUT else [], "outputs": names if rid == IN else [],
                    "socket_types": socks, "socket_labels": labels, "ports": dict(ports),
                    "params": {}, "pos": [x, mid_y],
                    "summary_parts": [["Wires from ", False], ["outside", True], [" this subnet", False]]
                    if rid == IN else [["Wires to ", False], ["outside", True], [" this subnet", False]]}
            nodes.append(node)
    return {"nodes": nodes, "edges": edges, "level": level, "path": path(data, level),
            "display": desc.get("display")}


def subnet_node(k: str, r: dict, data: dict, by_id: dict, held: list[str], ins: dict, outs: dict,
                status: dict) -> dict:
    """One subnet drawn as a node at its parent's level."""
    socks = {}
    for ports in (ins, outs):
        for p, (node, s) in ports.items():
            socks[p] = by_id.get(node, {}).get("socket_types", {}).get(s, "geometry")
    labels = {}
    for ports in (ins, outs):
        short = [s for _n, s in ports.values()]
        for p, (node, s) in ports.items():
            labels[p] = _label(short, s, by_id.get(node, {}).get("title", node))
    params = {}
    for p in r.get("params", []):
        node, _, param = p["target"].partition(".")
        if node in by_id and param in by_id[node].get("params", {}):
            params[p["name"]] = by_id[node]["params"][param]
    direct = [x for x in held if data["nodes"][x].get(KEY) == k]
    subs = child_nets(data, k)
    asset = r.get("asset")
    parts: list[list] = []
    if asset:
        parts = [["Editing ", False], [asset.get("label", asset.get("type", "asset")), True],
                 [f" v{asset.get('version', 1)}: save as v{asset.get('version', 1) + 1} or put it back", False]]
    else:
        names = [by_id[x].get("title", x) for x in direct[:3] if x in by_id]
        more = len(direct) + len(subs) - len(names)
        parts = [["Holds ", False], [str(len(held)), True], [" node" + ("s" if len(held) != 1 else ""), False]]
        if names:
            parts.append([": " + ", ".join(names) + (f" and {more} more" if more > 0 else ""), False])
    st = status_of(status, held, outs)
    node = {"id": k, "type": "subnet", "kind": "subnet", "title": r.get("label") or k, "subnet": True,
            "type_label": "Asset (editing)" if asset else "Subnet", "inputs": list(ins), "outputs": list(outs),
            "socket_types": socks, "socket_labels": labels, "ports": {**ins, **outs}, "params": params,
            "pos": list(r.get("pos", [0.0, 0.0])), "summary_parts": parts,
            "summary": "".join(t for t, _ in parts), "holds": held, "nets": subs,
            "help": f"A subnet: {len(held)} nodes in a network of their own. Enter goes in, U comes back up.",
            "display_inside": data.get("display") in held, "status": st}
    if r.get(KEY):
        node[KEY] = r[KEY]
    return node


def status_of(status: dict, held: list[str], outs: dict) -> dict:
    """A subnet's status from its nodes' (get_node_status rows)."""
    rows = [status[x] for x in held if x in status]
    if not rows:
        return {}
    st: dict[str, Any] = {"counts": {}}
    for p, (node, s) in outs.items():
        c = (status.get(node, {}).get("counts") or {}).get(s)
        if c:
            st["counts"][p] = c
    ms = [r.get("cook_ms") for r in rows if isinstance(r.get("cook_ms"), (int, float))]
    if ms:
        st["cook_ms"] = float(sum(ms))
    broken = next((x for x in held if status.get(x, {}).get("error")), None)
    if broken is not None:
        st["error"] = f"Broken inside: {broken}: {status[broken]['error']}"
    if any(r.get("time_dependent") for r in rows):
        st["time_dependent"] = True
    kept = [r.get("kept") for r in rows if r.get("kept")]
    if kept and len(kept) == len(rows):
        st["kept"] = kept[0]
    st["cooked"] = any(r.get("cooked") for r in rows)
    st["key"] = "|".join(str(status.get(x, {}).get("key")) for x in held)
    return st
