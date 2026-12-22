# SPDX-License-Identifier: GPL-3.0-or-later
"""A field's Shapes list (F4): every shape node that went into a field node, in order, with whether it adds
material or cuts it, and the view-only solo and hide the Lens's Shapes section uses.

Names are the graph's node names (field recipe ids are the node names), never invented ones. Reordering
changes the order of the wires into a Field Boolean's B input (each cutter is taken away in turn, so the
order decides which cutter owns a face where two overlap). Solo and hide only change what the viewport shows:
the scene, its saved file and every output keep the whole field.
"""

from __future__ import annotations

from .model import FieldError, FieldModel


def rows(f: FieldModel, graph: dict) -> list[dict]:
    """One row per shape of the field, in the recipe's order: name, node type, ``adds`` (False for a cutter)
    and ``boolean`` (the Field Boolean it is wired into, and on which input), as the Shapes list shows them."""
    r = f.recipe()
    out = []
    parent: dict[str, tuple[str, int]] = {}
    for nid, n in r.nodes.items():
        for i, c in enumerate(n.get("children") or ()):
            parent[c] = (nid, i)
        if "child" in n:
            parent[n["child"]] = (nid, 0)
    seen = set()
    for sid in _whole(r, graph):
        if sid in seen:
            continue
        seen.add(sid)
        adds, owner, side = True, None, None
        cur = sid
        while cur in parent:
            p, i = parent[cur]
            if r.nodes[p]["kind"] == "subtract" and i > 0:
                adds = not adds
            if owner is None and p in graph["nodes"] and graph["nodes"][p]["type"] == "field_boolean":
                owner, side = p, ("a" if i == 0 else "b")
            cur = p
        node = graph["nodes"].get(sid)
        out.append({"name": sid, "type": node["type"] if node else r.nodes[sid]["kind"], "adds": adds,
                    "boolean": owner, "input": side})
    return out


def _whole(r, graph: dict) -> list[str]:
    """The recipe's shapes, with those a node is made of (a drawn cutter's ``cut:0``, ``cut:1`` ...) as that one node.
    A node that also holds other nodes' shapes (a weld, a coat) can't stand for its pieces: they stay as they are."""
    ids = r.shape_ids()
    own: dict[str, bool] = {}

    def all_its(name: str) -> bool:
        if name not in own:
            todo, own[name] = [name], True
            while todo:
                k = todo.pop()
                n = r.nodes[k]
                if n["kind"] in ("band", "external") or not (k == name or k.startswith(name + ":")):
                    own[name] = False
                    break
                todo += list(n.get("children") or ()) + ([n["child"]] if "child" in n else [])
        return own[name]

    out = []
    for sid in ids:
        name = sid.split(":", 1)[0]
        out.append(name if sid not in graph["nodes"] and name in graph["nodes"] and name in r.nodes and all_its(name)
                   else sid)
    return out


def view(f: FieldModel, hidden=(), solo: str | None = None) -> FieldModel:
    """The field as the viewport shows it with shapes hidden or one shape soloed (view only)."""
    hidden = set(hidden or ())
    nodes = f.nodes
    if solo is not None:
        if solo not in nodes:
            raise FieldError(f"no shape {solo!r} in this field; its shapes are {f.shapes()}")
        keep = f.subtree(solo)
        return FieldModel({k: v for k, v in nodes.items() if k in keep}, solo)
    if not hidden:
        return f
    dropped = set()
    for h in hidden & set(nodes):
        dropped |= f.subtree(h)

    def prune(nid):
        """The node id standing for nid once hidden shapes are gone (None: nothing left)."""
        if nid in dropped:
            return None
        n = nodes[nid]
        if n.get("children"):
            kids = [prune(c) for c in n["children"]]
            if kids[0] is None and n["kind"] in ("subtract", "intersect"):
                return None  # the body itself is hidden: its cutters have nothing to cut
            kids = [k for k in kids if k is not None]
            if not kids:
                return None
            n["children"] = kids
        elif "child" in n:
            c = prune(n["child"])
            if c is None:
                return None
            n["child"] = c
        return nid

    root = prune(f.root)
    if root is None:
        raise FieldError("every shape is hidden")
    live = set()

    def mark(nid):
        live.add(nid)
        n = nodes[nid]
        for c in n.get("children") or ():
            mark(c)
        if "child" in n:
            mark(n["child"])

    mark(root)
    return FieldModel({k: v for k, v in nodes.items() if k in live}, root)


def reorder(graph: dict, boolean: str, order: list[str]) -> list[dict]:
    """The graph's links with the wires into ``boolean``'s B input put in ``order`` (its cutter or joined
    node names, every one of them once)."""
    if boolean not in graph["nodes"] or graph["nodes"][boolean]["type"] != "field_boolean":
        raise FieldError(f"{boolean!r} is not a Field Boolean")
    into = [lk for lk in graph["links"] if lk["to"] == boolean and lk["in"] == "b"]
    names = [lk["from"] for lk in into]
    if sorted(order) != sorted(names) or len(set(order)) != len(order):
        raise FieldError(f"order must name each of {names} once")
    rest = [lk for lk in graph["links"] if not (lk["to"] == boolean and lk["in"] == "b")]
    by = {lk["from"]: lk for lk in into}
    return rest + [by[n] for n in order]
