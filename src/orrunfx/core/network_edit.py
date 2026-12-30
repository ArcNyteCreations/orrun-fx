"""Editing a node network quickly (node networks N2, docs/NODE_GRAPH.md "Editing"): copy and paste with wires,
insert a node on a wire, add a node already wired, swap a node's type keeping its wires, reroute dots on wires,
network boxes and sticky notes.

Boxes, notes and dots are drawing aids: they live in the graph data (``graph["boxes"]``, ``graph["notes"]``,
``link["via"]``) and never change what cooks. Every function here writes copy-on-write, so it is safe on a
``Graph.fork`` (new lists and new dicts, never an edit in place of something the live graph shares).
"""

from __future__ import annotations

import copy
import re
from typing import Any

from . import nodegraph as G
from .nets import known

BOX_COLOURS = ("none", "geometry", "objects", "solver", "field", "coupling", "amber", "red")  # node_look tints
NOTE_COLOURS = ("paper", "amber", "cyan", "grey")
MAX_TEXT = 4000  # characters in a note or a box title
MAX_DOTS = 64  # reroute dots on one wire
MAX_ITEMS = 2000  # boxes or notes in one graph
CLIP_KIND = "orrun-nodes"  # what copy_nodes returns, so paste can tell a node clipboard from other JSON


# -- checking (Graph.validate calls this for a graph from a file or an agent) ---------------------------------
def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and abs(float(v)) < 1e7


def _rect(v, what: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 4 or not all(_num(c) for c in v):
        raise G.GraphError(f"{what} rect is [x, y, width, height]")
    x, y, w, h = (float(c) for c in v)
    if w <= 0 or h <= 0:
        raise G.GraphError(f"{what} rect needs a positive width and height")
    return [x, y, w, h]


def _text(v, what: str) -> str:
    if not isinstance(v, str) or len(v) > MAX_TEXT:
        raise G.GraphError(f"{what} is text of at most {MAX_TEXT} characters")
    return v


def _choice(v, options, what: str) -> str:
    if v not in options:
        raise G.GraphError(f"{what} {v!r} is not one of {list(options)}")
    return v


def _net(item: dict, what: str) -> None:
    """The optional ``net`` key (node networks N3: the subnet an item lives in) is a name or absent."""
    if "net" in item and not (isinstance(item["net"], str) and item["net"]):
        raise G.GraphError(f"{what} net must be a subnet name")


def check_box(b: Any, nodes: dict) -> dict:
    """A network box as stored, checked. Node ids that are gone are dropped (a box never blocks a load)."""
    if not isinstance(b, dict) or not isinstance(b.get("id"), str) or not b["id"]:
        raise G.GraphError("a network box is {id, title, nodes, rect, color, folded}")
    what = f"box {b['id']!r}"
    out = {"id": b["id"], "title": _text(b.get("title", ""), f"{what} title"),
           "nodes": [k for k in b.get("nodes", []) if isinstance(k, str) and k in nodes],
           "rect": _rect(b.get("rect"), what),
           "colour": _choice(b.get("colour", "none"), BOX_COLOURS, f"{what} colour"),
           "folded": b.get("folded", False)}
    if not isinstance(b.get("nodes", []), list) or not isinstance(out["folded"], bool):
        raise G.GraphError(f"{what}: nodes is a list of node ids and folded is true or false")
    _net(b, what)
    if "net" in b:
        out["net"] = b["net"]
    return out


def check_note(n: Any) -> dict:
    if not isinstance(n, dict) or not isinstance(n.get("id"), str) or not n["id"]:
        raise G.GraphError("a sticky note is {id, text, rect, color}")
    what = f"note {n['id']!r}"
    out = {"id": n["id"], "text": _text(n.get("text", ""), f"{what} text"), "rect": _rect(n.get("rect"), what),
           "colour": _choice(n.get("colour", "paper"), NOTE_COLOURS, f"{what} colour")}
    _net(n, what)
    if "net" in n:
        out["net"] = n["net"]
    return out


def check_dots(v: Any, what: str = "a wire's") -> list[list[float]]:
    if not isinstance(v, list) or len(v) > MAX_DOTS or not all(
            isinstance(p, (list, tuple)) and len(p) == 2 and all(_num(c) for c in p) for p in v):
        raise G.GraphError(f"{what} dots are a list of at most {MAX_DOTS} points [x, y]")
    return [[float(p[0]), float(p[1])] for p in v]


def check(data: dict) -> None:
    """Check (and normalise in place) the boxes, notes and wire dots of graph ``data`` loaded from a file. Called
    by ``Graph.validate`` after its own checks; the data is the validating graph's own copy."""
    for key, fn in (("boxes", lambda b: check_box(b, data["nodes"])), ("notes", check_note)):
        if key not in data:
            continue
        items = data[key]
        if not isinstance(items, list) or len(items) > MAX_ITEMS:
            raise G.GraphError(f"graph {key} is a list of at most {MAX_ITEMS}")
        checked = [fn(x) for x in items]
        ids = [x["id"] for x in checked]
        if len(set(ids)) != len(ids):
            raise G.GraphError(f"graph {key} ids must be unique")
        data[key] = checked
    if any("via" in e for e in data["links"]):
        data["links"] = [{**e, "via": check_dots(e["via"])} if "via" in e else e for e in data["links"]]


def forget_node(data: dict, node_id: str) -> None:
    """A deleted node leaves every box it was in, and its library note goes with it (copy on write)."""
    if node_id in (data.get("library") or ()):
        data["library"] = {k: v for k, v in data["library"].items() if k != node_id}
        if not data["library"]:
            data.pop("library")
    if any(node_id in b["nodes"] for b in data.get("boxes", ())):
        data["boxes"] = [{**b, "nodes": [k for k in b["nodes"] if k != node_id]} if node_id in b["nodes"] else b
                         for b in data["boxes"]]


# -- copy and paste --------------------------------------------------------------------------------------------
def copy_nodes(data: dict, ids: list[str]) -> dict:
    """The clipboard for ``ids``: the nodes as stored (type, version, params, keys, flags, position), the wires
    between them (with their dots), and the boxes and notes wholly inside the copy. Plain JSON."""
    nodes = data["nodes"]
    missing = [k for k in ids if k not in nodes]
    if missing:
        raise G.GraphError(f"no node {missing[0]!r}; nodes are {sorted(nodes)}")
    ids = [*ids, *_paint_of(data, ids)]
    keep = set(ids)
    out = {"kind": CLIP_KIND, "nodes": {k: copy.deepcopy(nodes[k]) for k in ids},
           "links": [copy.deepcopy(e) for e in data["links"] if e["from"] in keep and e["to"] in keep]}
    boxes = [copy.deepcopy(b) for b in data.get("boxes", ()) if b["nodes"] and set(b["nodes"]) <= keep]
    if boxes:
        out["boxes"] = boxes
    if data.get("display") in keep:
        out["display"] = data["display"]
    return out


def _paint_of(data: dict, ids: list[str]) -> list[str]:
    """The layers, masks and textures that feed the Paint Surfaces among ``ids``: a copy without them has no paint."""
    hosts = [k for k in ids if data["nodes"][k].get("type") == "field_paint"]
    if not hosts:
        return []
    from ..paint.graph import upstream

    return sorted(set().union(*(upstream(data, k) for k in hosts)) - set(ids))


def _fresh(taken, base: str) -> str:
    """``base`` if free, else base with the next number (``box2`` -> ``box3``, ``wall`` -> ``wall1``)."""
    if base not in taken:
        return base
    m = re.match(r"^(.*?)(\d+)$", base)
    stem, i = (m.group(1), int(m.group(2)) + 1) if m else (base, 1)
    while f"{stem}{i}" in taken:
        i += 1
    return f"{stem}{i}"


_REF = re.compile(r"""(\bch\(\s*["'])([^"'.]+)(\.)""")


def paste_nodes(g: G.Graph, clip: dict, at: list[float] | None = None, net: str | None = None) -> dict[str, str]:
    """Add the nodes of a ``copy_nodes`` clipboard with their wires and boxes. Names that are taken get
    the next number. ``at`` puts the copy's top-left node there (else it lands offset from the original).
    ``net`` puts everything in that subnet (the level being viewed). Returns {copied id: new id}."""
    if not isinstance(clip, dict) or clip.get("kind") != CLIP_KIND or not isinstance(clip.get("nodes"), dict):
        raise G.GraphError("that is not a node clipboard (copy_nodes makes one)")
    src: dict = clip["nodes"]
    if not src:
        raise G.GraphError("the clipboard has no nodes")
    if len(src) > 5000:
        raise G.GraphError("at most 5000 nodes at a time")
    known(g.data, net)
    links = clip.get("links", [])
    if not isinstance(links, list) or not all(isinstance(e, dict) for e in links):
        raise G.GraphError("clipboard links are a list of wires")
    poss = []
    for k, n in src.items():
        if not isinstance(n, dict) or not isinstance(n.get("pos"), (list, tuple)) or len(n["pos"]) != 2 or not all(
                _num(c) for c in n["pos"]):
            raise G.GraphError(f"clipboard node {k!r} has no position")
        poss.append(n["pos"])
    x0, y0 = min(float(p[0]) for p in poss), min(float(p[1]) for p in poss)
    if at is None:
        dx, dy = 40.0, 40.0
    else:
        if not isinstance(at, (list, tuple)) or len(at) != 2 or not all(_num(c) for c in at):
            raise G.GraphError("at is a point [x, y]")
        dx, dy = float(at[0]) - x0, float(at[1]) - y0
    names: dict[str, str] = {}
    for k, n in src.items():
        t = n.get("type")
        if t not in G.NODE_TYPES:
            raise G.GraphError(f"clipboard node {k!r} has unknown type {t!r}")
        if G.NODE_TYPES[t].category == "output" and g.of_type("output"):
            raise G.GraphError("the graph already has an Output node; it was not pasted")
        new = _fresh(set(g.nodes) | set(names.values()), str(k))
        names[k] = new
        node = copy.deepcopy(n)
        node["pos"] = [float(n["pos"][0]) + dx, float(n["pos"][1]) + dy]
        node.pop("net", None)
        if net is not None:
            node["net"] = net
        g.nodes[new] = node
        g._owned.add(new)  # a pasted node is the fork's own
    for new in names.values():  # what one copied node reads from another, its copy reads from that one's copy
        node = g.nodes[new]
        if node.get("expr"):
            node["expr"] = {k: _REF.sub(lambda m: m[1] + names.get(m[2], m[2]) + m[3], t) if isinstance(t, str) else t for k, t in node["expr"].items()}
    for e in links:
        if e.get("from") not in names or e.get("to") not in names:
            continue
        g.connect(names[e["from"]], e.get("out"), names[e["to"]], e.get("in"), e.get("mode"))
        if "via" in e:
            set_dots(g, names[e["from"]], e["out"], names[e["to"]], e["in"],
                     [[p[0] + dx, p[1] + dy] for p in check_dots(e["via"])])
    taken = {b["id"] for b in g.data.get("boxes", ())}
    boxes = list(g.data.get("boxes", ()))
    for b in clip.get("boxes", ()):
        b = check_box(b, src)
        r = b["rect"]
        bid = _fresh(taken, b["id"])
        taken.add(bid)
        box = {**b, "id": bid, "nodes": [names[k] for k in b["nodes"]], "rect": [r[0] + dx, r[1] + dy, r[2], r[3]]}
        box.pop("net", None)
        if net is not None:
            box["net"] = net
        boxes.append(box)
    if len(boxes) > MAX_ITEMS:
        raise G.GraphError(f"at most {MAX_ITEMS} network boxes")
    if boxes:
        g.data["boxes"] = boxes
    if clip.get("display") in names and not g.display_node():
        g.data["display"] = names[clip["display"]]
    check_nodes(g, list(names.values()))
    _pack_paint(g, names, src, net)
    return names


def _pack_paint(g: G.Graph, names: dict[str, str], src: dict, net: str | None) -> None:
    """Pasted paint nodes that came from a Paint Surface's own subnet go into one of the new Paint Surface's."""
    from . import nets as N

    for k, new in names.items():
        if src[k].get("type") != "field_paint":
            continue
        from ..paint.graph import upstream

        home = src[k].get(N.KEY)
        back = {v: o for o, v in names.items()}
        mine = [m for m in upstream(g.data, new) if m in back and src[back[m]].get(N.KEY) not in (None, home)
                and g.nodes[m].get(N.KEY) == net]
        if not mine:
            continue
        sub = N.unique(g.data, f"{new}_layers")
        x, y = g.nodes[new]["pos"]
        rec: dict = {"label": "Paint layers", "pos": [x - 130.0, y + 62.0]}
        if net is not None:
            rec[N.KEY] = net
        N.editable(g)[sub] = rec
        for m in mine:
            g.edit_node(m)[N.KEY] = sub


def check_nodes(g: G.Graph, ids: list[str]) -> None:
    """Check pasted nodes the way a file's nodes are checked (type, version, parameters, keys), on a graph of
    just them, so the cost does not grow with the rest of the graph."""
    sub = G.Graph({"nodes": {k: g.nodes[k] for k in ids}, "links": [], **(
        {"assets": g.data["assets"]} if "assets" in g.data else {})})
    try:
        sub.validate()
    except G.GraphError as e:
        raise G.GraphError(f"cannot paste: {e}") from None
    for k in ids:  # validate filled in missing parameters on its own copies
        g.nodes[k] = sub.nodes[k]


def delete_nodes(g: G.Graph, ids: list[str]) -> None:
    for k in dict.fromkeys(ids):
        g.remove_node(k)
        forget_node(g.data, k)


# -- wires -----------------------------------------------------------------------------------------------------
def _link_index(g: G.Graph, source: str, output: str, target: str, input: str) -> int:
    for i, e in enumerate(g.links):
        if (e["from"], e["out"], e["to"], e["in"]) == (source, output, target, input):
            return i
    raise G.GraphError(f"no wire from {source}.{output} to {target}.{input}")


def set_dots(g: G.Graph, source: str, output: str, target: str, input: str, dots: list) -> dict:
    """Put reroute dots on a wire (graph coordinates, in order from the source). An empty list removes them."""
    i = _link_index(g, source, output, target, input)
    e = {k: v for k, v in g.links[i].items() if k != "via"}
    pts = check_dots(dots)
    if pts:
        e["via"] = pts
    g.links[i] = e
    return e


def _sockets(t: G.NodeType, kind: str, inputs: bool):
    return [s for s in (t.inputs if inputs else t.outputs) if s.type == kind]


def insert_node(g: G.Graph, node: str, source: str, output: str, target: str, input: str) -> list[dict]:
    """Put ``node`` on the wire source.output -> target.input: the wire goes into the node's first input of its
    type and the node's first output of that type goes on to the target. The wire's dots are dropped."""
    i = _link_index(g, source, output, target, input)
    kind = g.type_of(source).output(output).type
    t = g.type_of(node)
    ins, outs = _sockets(t, kind, True), _sockets(t, g.type_of(target).input(input).type, False)
    if not ins or not outs:
        raise G.GraphError(f"{t.label} has no {kind} input and output to put on this wire")
    if node in (source, target):
        raise G.GraphError("a node cannot be put on its own wire")
    if not ins[0].multi and any(e["to"] == node and e["in"] == ins[0].name for e in g.links):
        raise G.GraphError(f"{node}.{ins[0].name} is already wired; unwire it first")
    mode = g.links[i].get("mode")
    del g.links[i]
    return [g.connect(source, output, node, ins[0].name, mode), g.connect(node, outs[0].name, target, input, mode)]


def create_wired(g: G.Graph, type_name: str, pos: list[float] | None, source: str | None, output: str | None,
                 target: str | None, input: str | None, name: str | None = None, show: bool = False) -> tuple[str, list[dict]]:
    """Add a node of ``type_name`` and wire it at once: from source.output into its first input of that type,
    and/or from its first matching output into target.input. With both, and a wire between them, the node goes
    on that wire. ``show``: a new node after the displayed one is displayed in its place, and one is when nothing is, if it
    makes a shape."""
    if (source is not None and output is None) or (target is not None and input is None):
        raise G.GraphError("a wire end needs its socket: source with output, target with input")
    node = g.add_node(type_name, name, None, pos)
    t = g.type_of(node)
    if source is not None and output is not None and target is not None and input is not None and any(
            (e["from"], e["out"], e["to"], e["in"]) == (source, output, target, input) for e in g.links):
        return node, insert_node(g, node, source, output, target, input)
    made = []
    if show and g.data.get("display") not in g.nodes and any(s.type in G.SHOWN_TYPES for s in t.outputs):  # nothing is shown yet: this is
        g.set_flag(node, "display")
    if source is not None and output is not None:
        kind = g.type_of(source).output(output).type
        ins = _sockets(t, kind, True)
        if not ins:
            raise G.GraphError(f"{t.label} takes no {kind} input")
        made.append(g.connect(source, output, node, ins[0].name))
        if show and target is None and kind in G.SHOWN_TYPES and g.data.get("display") == source and any(s.type in G.SHOWN_TYPES for s in t.outputs):
            g.set_flag(node, "display")
    if target is not None and input is not None:
        kind = g.type_of(target).input(input).type
        outs = _sockets(t, kind, False)
        if not outs:
            raise G.GraphError(f"{t.label} makes no {kind}")
        made.append(g.connect(node, outs[0].name, target, input))
    return node, made


def swap_node(g: G.Graph, node: str, type_name: str) -> dict:
    """Make ``node`` a node of another type in place: same name and position, the newest version, parameters
    with the same name and a valid value kept, and every wire moved to the socket of the same name (else the
    first free one of its type). Wires with no place are dropped and listed."""
    if type_name not in G.NODE_TYPES:
        raise G.GraphError(f"unknown node type {type_name!r}")
    old = copy.deepcopy(g._node(node))
    old_t = g.type_of(node)
    t = G.NODE_TYPES[type_name]
    if t.category == "output" and old_t.category != "output" and g.of_type("output"):
        raise G.GraphError("the graph already has an Output node")
    params = {}
    for k, v in old["params"].items():
        if k in t.params:
            try:
                params[k] = g._checked(t, k, v)
            except G.GraphError:
                pass
    wires = [e for e in g.links if node in (e["from"], e["to"])]
    g.data["links"] = [e for e in g.links if node not in (e["from"], e["to"])]
    display = g.data.get("display") == node
    boxes = [b["id"] for b in g.data.get("boxes", ()) if node in b["nodes"]]
    g.remove_node(node)
    g.add_node(type_name, node, params, old["pos"])
    n = g.edit_node(node)
    for key in ("flags", "net"):
        if key in old:
            n[key] = copy.deepcopy(old[key])
    for key in ("anim", "expr", "curves"):  # keys and expressions on parameters that still exist
        chans = {c: copy.deepcopy(x) for c, x in old.get(key, {}).items() if c.split(".")[0] in t.params}
        if chans:
            n[key] = chans
    if display:
        g.data["display"] = node
    if boxes:  # it stays in the boxes it was in (remove_node took it out)
        g.data["boxes"] = [{**b, "nodes": [*b["nodes"], node]} if b["id"] in boxes else b for b in g.data["boxes"]]
    dropped, used = [], set()
    # wires to a socket of the same name first, so a fallback never takes a socket an exact match needs
    wires.sort(key=lambda e: 0 if (e["in"] if e["to"] == node else e["out"]) in
               {s.name for s in (t.inputs if e["to"] == node else t.outputs)} else 1)
    for e in wires:
        mine_in = e["to"] == node
        kind = (g.type_of(e["from"]).output(e["out"]).type if mine_in else g.type_of(e["to"]).input(e["in"]).type)
        socks = t.inputs if mine_in else t.outputs
        name = e["in"] if mine_in else e["out"]
        pick = next((s for s in socks if s.name == name and s.type == kind
                     and (s.multi or not mine_in or s.name not in used)), None)
        if pick is None:
            pick = next((s for s in socks if s.type == kind and (s.multi or not mine_in or (s.name not in used))),
                        None)
        if pick is None:
            dropped.append(f"{e['from']}.{e['out']} → {e['to']}.{e['in']}")
            continue
        try:
            if mine_in:
                g.connect(e["from"], e["out"], node, pick.name, e.get("mode"))
                used.add(pick.name)
            else:
                g.connect(node, pick.name, e["to"], e["in"], e.get("mode"))
        except G.GraphError:
            dropped.append(f"{e['from']}.{e['out']} → {e['to']}.{e['in']}")
    return {"node": node, "type": type_name, "dropped_wires": dropped}


# -- boxes and notes -------------------------------------------------------------------------------------------
PAD = 24.0  # graph units around the nodes a new box holds


def fit_rect(g: G.Graph, ids: list[str], size=(116.0, 52.0)) -> list[float]:
    """A box rect around nodes ``ids`` (graph units; ``size`` is a node's footprint there)."""
    xs = [g.nodes[k]["pos"][0] for k in ids]
    ys = [g.nodes[k]["pos"][1] for k in ids]
    x0, y0 = min(xs) - PAD, min(ys) - PAD
    return [x0, y0, max(xs) + size[0] + PAD - x0, max(ys) + size[1] + PAD - y0]


def set_box(g: G.Graph, box: str | None, title: str | None, nodes: list | None, rect: list | None,
            colour: str | None, folded: bool | None, net: str | None) -> dict:
    boxes = list(g.data.get("boxes", ()))
    if len(boxes) >= MAX_ITEMS and box is None:
        raise G.GraphError(f"at most {MAX_ITEMS} network boxes")
    i = next((j for j, b in enumerate(boxes) if b["id"] == box), None)
    if box is not None and i is None:
        raise G.GraphError(f"no network box {box!r}; boxes are {[b['id'] for b in boxes]}")
    cur = dict(boxes[i]) if i is not None else {"id": _fresh({b["id"] for b in boxes}, "box1"), "title": "",
                                                "nodes": [], "colour": "none", "folded": False}
    if nodes is not None:
        if not isinstance(nodes, (list, tuple)):
            raise G.GraphError("nodes: a list of node names")
        missing = [k for k in nodes if not isinstance(k, str) or k not in g.nodes]
        if missing:
            raise G.GraphError(f"no node {missing[0]!r}")
        cur["nodes"] = list(dict.fromkeys(nodes))
    if rect is not None:
        cur["rect"] = rect
    elif "rect" not in cur:
        if not cur["nodes"]:
            raise G.GraphError("a new box needs nodes or a rect")
        cur["rect"] = fit_rect(g, cur["nodes"])
    if title is not None:
        cur["title"] = title
    if colour is not None:
        cur["colour"] = colour
    if folded is not None:
        cur["folded"] = folded
    if net is not None:
        known(g.data, net)
        cur["net"] = net
    cur = check_box(cur, g.nodes)
    if i is None:
        boxes.append(cur)
    else:
        boxes[i] = cur
    g.data["boxes"] = boxes
    return cur


def delete_box(g: G.Graph, box: str, with_nodes: bool = False) -> dict:
    boxes = list(g.data.get("boxes", ()))
    b = next((b for b in boxes if b["id"] == box), None)
    if b is None:
        raise G.GraphError(f"no network box {box!r}")
    g.data["boxes"] = [x for x in boxes if x["id"] != box]
    if with_nodes:
        delete_nodes(g, b["nodes"])
    return b


def set_note(g: G.Graph, note: str | None, text: str | None, rect: list | None, colour: str | None,
             net: str | None) -> dict:
    notes = list(g.data.get("notes", ()))
    if len(notes) >= MAX_ITEMS and note is None:
        raise G.GraphError(f"at most {MAX_ITEMS} sticky notes")
    i = next((j for j, n in enumerate(notes) if n["id"] == note), None)
    if note is not None and i is None:
        raise G.GraphError(f"no sticky note {note!r}; notes are {[n['id'] for n in notes]}")
    cur = dict(notes[i]) if i is not None else {"id": _fresh({n["id"] for n in notes}, "note1"), "text": "",
                                                "rect": [0.0, 0.0, 110.0, 50.0], "colour": "paper"}
    if text is not None:
        cur["text"] = text
    if rect is not None:
        cur["rect"] = rect
    if colour is not None:
        cur["colour"] = colour
    if net is not None:
        known(g.data, net)
        cur["net"] = net
    cur = check_note(cur)
    if i is None:
        notes.append(cur)
    else:
        notes[i] = cur
    g.data["notes"] = notes
    return cur


def delete_note(g: G.Graph, note: str) -> None:
    notes = list(g.data.get("notes", ()))
    if not any(n["id"] == note for n in notes):
        raise G.GraphError(f"no sticky note {note!r}")
    g.data["notes"] = [n for n in notes if n["id"] != note]


def move(g: G.Graph, boxes: dict | None, notes: dict | None, dots: list | None) -> None:
    """Layout of boxes ({id: rect, or {"rect": rect, "nodes": [...]}} when a drag moved nodes in or out),
    notes ({id: rect}) and wire dots ([[from, out, to, in, [[x, y], ...]]])."""
    for key, moves in (("boxes", boxes), ("notes", notes)):
        if not moves:
            continue
        if not isinstance(moves, dict):
            raise G.GraphError(f"{key} is {{id: [x, y, width, height]}}")
        items = list(g.data.get(key, ()))
        ids = {x["id"]: j for j, x in enumerate(items)}
        for k, r in moves.items():
            if k not in ids:
                raise G.GraphError(f"no {'note' if key == 'notes' else 'box'} {k!r}")
            new = dict(items[ids[k]])
            if key == "boxes" and isinstance(r, dict):
                if "nodes" in r:
                    if not isinstance(r["nodes"], list) or any(n not in g.nodes for n in r["nodes"]):
                        raise G.GraphError(f"box {k!r}: nodes are names of nodes in the graph")
                    new["nodes"] = list(dict.fromkeys(r["nodes"]))
                r = r.get("rect", new["rect"])
            new["rect"] = _rect(r, k)
            items[ids[k]] = new
        g.data[key] = items
    for d in dots or ():
        if not isinstance(d, (list, tuple)) or len(d) != 5:
            raise G.GraphError("dots are [[from, out, to, in, [[x, y], ...]], ...]")
        set_dots(g, *d)


def visible(items, net: str | None):
    """The boxes or notes on one level of the network (node networks N3): those whose ``net`` is ``net``."""
    return [x for x in items if x.get("net") == net]
