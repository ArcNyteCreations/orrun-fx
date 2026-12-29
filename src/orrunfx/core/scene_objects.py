# SPDX-License-Identifier: GPL-3.0-or-later
"""The objects a scene's nodes make: which node each one is, its name, and whether it is seen (docs/SCENE_OBJECTS.md).

``graph["objects"] = {id: {"node": node id, "label": text, "view": bool, "render": bool, "look":
{...}}}``, only what differs from the
default (label = id, view and render on). An object is the *end* of a chain of nodes: when an edit goes on from that end
(a bevel, a sculpt layer, a transform) the object moves along, so its id and its name last. A simulated object (a rigid
box, a garment) is one by itself; it has a record only when it was renamed, and that record has no ``node``.

``graph["display"]`` stays what it was: the one active node, which the editing tools work on. A scene with no records
shows that node alone, exactly as before.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from . import groups

KEY = "objects"
HANG = "hang_along"
SHOWN = ("field", "geometry", "objects")
FIELDS = {"node", "label", "view", "render", "look", "collides"}
COLLIDER = "/collides"  # ends the name of the Field Collider that an object's Collides switch keeps in the scene
# what an object is made of to look at: a base material, and its colour (sRGB), roughness and metal in place of the material's
LOOK = {"material", "colour", "roughness", "metallic"}
# wires a node only looks along (the road a vehicle drives on): what is there stays an object of its own
LOOKS_AT = {("vehicle_drive", "curve"), ("vehicle_drive", "path"), ("vehicle_drive", "ground")}
LOOK_MATERIALS = ("plastic", "clay", "rubber", "concrete", "brick", "stone", "wood", "steel", "aluminium", "copper", "gold", "brass",
                  "glass", "ice")
MAX_LABEL = 64


def records(data: dict | None) -> dict[str, dict]:
    return (data or {}).get(KEY) or {}


def _write(data: dict, rec: dict[str, dict]) -> None:
    """Records are replaced, never changed in place: an edit's fork shares them with the live graph."""
    if rec:
        data[KEY] = rec
    else:
        data.pop(KEY, None)


def put(data: dict, key: str, **values) -> None:
    """Set some of a record's values; None (or the default) takes one out, and an empty record goes."""
    rec = dict(records(data))
    now = {**rec.get(key, {}), **values}
    now = {k: v for k, v in now.items() if v is not None and not (k in ("view", "render") and v is True)
           and not (k == "label" and v == key)}  # fmt: skip
    if now:
        rec[key] = now
    else:
        rec.pop(key, None)
    _write(data, rec)


def drop(data: dict, keys: Iterable[str]) -> None:
    gone = set(keys)
    if gone & set(records(data)):
        _write(data, {k: v for k, v in records(data).items() if k not in gone})


# the names the app gives what the menus simulate (box1, sand_pour2), and the word for each on screen where it is another
_ADDED = {k: k.replace("_", " ").title() for k in (
    "box", "cloth", "wall", "water", "ocean", "river", "weather", "sand", "powder_snow", "packed_snow", "mud", "jelly", "campfire", "candle",
    "dust", "explosion", "smoke", "spell", "steam", "thruster", "torch", "wreckage", "wind", "fan", "whirlwind", "whirlpool", "magnet",
    "turbulence", "push", "drag", "spring", "bend", "tap", "hose", "shower", "burst", "drain", "pump", "collider", "body")}
_ADDED |= {"hw": "Hardware"}
_ADDED |= {"whirlwind": "Vortex", "whirlpool": "Water Vortex", "magnet": "Magnetic", "push": "Force", "spring": "Harmonic",
           "plate": "Metal Sheet", "mpm_domain": "MPM Domain", "gas_domain": "Smoke Domain", "fire": "Fire", "mist": "Mist", "inflow": "Inflow", "outflow": "Outflow", "groom_strokes": "Groom Strokes", "sand_pour": "Sand Pour", "powder_snow_pour": "Snow Pour",
           "mud_pour": "Mud Pour"}


# what the app adds to an id for the steps it makes itself (after a number anything counts: field_box1_cut_place)
_STEP = ("place|cut|join|overlap|path|end|lens|focus|field|rocks|liquid|layers|bevels?|cage|edit|op|paint|part|piece|pose|quads|rig|"
         "sculpt|skin|slot|solid|solver|trim")  # fmt: skip


def _added_name(data: dict | None, key: str) -> str | None:
    """Words for an id a menu made up (box2: "Box 2"; field_box1_water1, from the shape Crate: "Crate Water"), None for any other.
    A name an object was given already gets a number: two things never read the same."""
    m = re.fullmatch(rf"(?:(field_[a-z_]+?\d+)(?:_(?:{_STEP})\d*)*_)?([a-z][a-z_]*?)(\d*)", key)
    if m is not None and not (m.group(1) or m.group(3) or key.endswith("_domain")):  # a plain word is a name somebody typed
        return None
    word = _ADDED.get(m.group(2)) if m is not None else None
    if m is None or word is None:
        return None
    rec = records(data)
    if m.group(1) in rec:
        word = f"{label(data, m.group(1))} {word}"
    taken, n = {r.get("label") for k, r in rec.items() if k != key}, int(m.group(3) or 1)
    name = word if n == 1 else f"{word} {n}"
    return name if name not in taken else next(s for i in range(1, len(taken) + 2) if (s := f"{name}.{i:03d}") not in taken)


def label(data: dict | None, key: str) -> str:
    return records(data).get(key, {}).get("label") or _added_name(data, key) or key


def _made_name(node: str) -> re.Match | None:
    """The match of an id the app made up (field_box1, field_box1_cut_place), None for a name somebody typed (force_left)."""
    from .nodegraph import NODE_TYPES

    m = re.fullmatch(r"([a-z][a-z0-9_]*?)(\d+)(_.*)?", node) or re.fullmatch(rf"([a-z][a-z0-9_]*?)()((?:_(?:{_STEP})\d*)*)", node)
    return m if m is not None and m.group(1) in NODE_TYPES else None


def node_name(data: dict | None, node: str) -> str:
    """What to call a node on screen: the shape an object starts from has the object's name, a step has its kind (Cut,
    Transform), and a node whose id somebody typed keeps it. Ids stay for expressions and commands."""
    from .nodegraph import type_for

    rec = records(data).get(node, {})
    if rec.get("label"):
        return rec["label"]
    n = ((data or {}).get("nodes") or {}).get(node)
    made = _made_name(node)
    if re.fullmatch(r"terrain_build\d*", node):  # the land in the shot (terrain_commands.BUILD_NODE)
        return "Terrain"
    if n is not None and node == n["type"]:  # the scene's own solver, sky ...
        return type_for(n).label.removeprefix("Field ").removeprefix("Mesh ")
    if n is not None and node.endswith("_shown") and n["type"] == "effect_output":  # what draws it beside the rest (plant_commands._show)
        return node_name(data, node.removesuffix("_shown"))
    if n is None or made is None:
        plain = re.fullmatch(r"([a-z_]+?)_?(\d*)", node)
        if n is not None and plain is not None and (n["type"].startswith("terrain_") or "_" in node and n["type"].startswith("plant")):
            return " ".join(plain[1].replace("colour", "color").split("_")).title() + (f" {plain[2]}" if plain[2] else "")  # a name the terrain tools gave it
        return _added_name(data, node) or node
    number = "" if made.group(3) or made.group(2) in ("", "1") else f" {made.group(2)}"  # two of a kind stay two names
    return type_for(n).label.removeprefix("Field ").removeprefix("Mesh ") + number


def shown_name(data: dict | None, key: str, owners: Owners | None = None) -> str:
    """What to call an object, or a node of one, on screen: the object's name, and the step when it is one inside it. ``owners``
    when many names of one graph are asked for."""
    if data is None or key not in (data.get("nodes") or {}):
        return label(data, key)
    owner = (owners or Owners(data)).of(key)
    if owner is None:
        return node_name(data, key)
    whole = records(data)[owner].get("label") or node_name(data, owner)
    return whole if key in (owner, end_of(data, owner)) else f"{whole} · {node_name(data, key)}"


SIDES = {"-x": "left", "+x": "right", "-y": "front", "+y": "back", "-z": "bottom", "+z": "top"}
_SIDE = r"[+-][xyz]"


def in_words(data: dict | None, text: str) -> str:
    """``text`` with the ids in it as the names on screen: "delete field_box1_cut" reads "delete Crate". File names, paths and names
    somebody typed stay."""
    from .nodegraph import NODE_TYPES

    nodes = (data or {}).get("nodes") or {}

    def word(m: re.Match) -> str:
        t = m[0]
        if t in nodes or t in records(data):
            shown = shown_name(data, t)
            kind = nodes[t]["type"] if t in nodes else None
            # a node nobody named is called by its type's code: say the type's own words
            return NODE_TYPES[kind].label if shown == t and kind in NODE_TYPES and (kind.startswith("camera_") or re.fullmatch(kind + r"_?\d*", t)) else shown
        if (added := _added_name(data, t)) is not None:  # deleted, or not made yet
            return added
        made = _made_name(t)
        return t if made is None else NODE_TYPES[made.group(1)].label.removeprefix("Field ").removeprefix("Mesh ")

    text = re.sub(r"(?<![\w./\\-])[A-Za-z]\w*[\d_]\w*(?![\w/\\-]|\.\w)", word, text)
    # faces and edges by their side, as you see them from the front: "Cube.-y" is Cube's front face, "Cube.+z|Cube.-y" its top front edge
    text = re.sub(rf"([\w ]*?\w(?:\.\d+)?)\.({_SIDE})\|[\w .]*?\.({_SIDE})(?![\w|])", lambda m: f"{m[1]}'s {SIDES[m[2]]} {SIDES[m[3]]} edge", text)
    return re.sub(rf"(\w(?:\.\d+)?)\.({_SIDE})(?![\w|])", lambda m: f"{m[1]}'s {SIDES[m[2]]} face", text)


def look(data: dict | None, name: str | None, owners: Owners | None = None) -> dict:
    """The look of the object that ``name`` is or ends ({} when it was given none). ``owners`` when many are asked for."""
    rec = records(data)
    if name in rec and rec[name].get("look"):
        return rec[name]["look"]
    if name is None or not any(r.get("look") for r in rec.values()):
        return {}
    key = (owners or Owners(data)).of(name) if data else None
    return rec.get(key, {}).get("look") or {}


def looks(data: dict | None) -> tuple:
    """Every object's look as one value to compare."""
    return tuple((k, tuple(sorted((a, tuple(v) if isinstance(v, list) else v) for a, v in r["look"].items())))
                 for k, r in records(data).items() if r.get("look"))


def check_look(v) -> None:
    """Raises ValueError for a look that is not one."""
    if not isinstance(v, dict) or set(v) - LOOK:
        raise ValueError(f"a look is {{{', '.join(sorted(LOOK))}}}")
    if "material" in v and v["material"] not in LOOK_MATERIALS:
        raise ValueError(f"material is one of {list(LOOK_MATERIALS)}")
    c = v.get("colour", [0.0] * 3)
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and 0.0 <= x <= 1.0  # noqa: E731
    if not isinstance(c, (list, tuple)) or len(c) != 3 or not all(num(x) for x in c):
        raise ValueError("color is [red, green, blue], each 0 to 1")
    if not all(num(v.get(k, 0.0)) for k in ("roughness", "metallic")):
        raise ValueError("roughness and metallic are 0 to 1")


def sync_colliders(scene) -> None:
    """One solid Field Collider for each object that collides, always at the end of its chain (scene: the one being made)."""
    data = scene.graph
    solid = {k: r for k, r in records(data).items() if "collides" in r and r.get("node") in (data or {}).get("nodes", {})}
    parts = parents(data) if solid else {}  # what cut a hole is not solid itself: the shape with the hole is
    want = {k + COLLIDER: (r["node"], float(r["collides"])) for k, r in solid.items() if k not in parts}
    have = {c.name: (c.node, c.friction) for c in scene.field_colliders if c.name.endswith(COLLIDER)}
    if want == have:
        return
    from ..scene.scene import FieldCollider

    kept = [c for c in scene.field_colliders if not c.name.endswith(COLLIDER) or want.get(c.name) == have[c.name]]
    names = {c.name for c in kept}
    scene.field_colliders = kept + [FieldCollider(n, node, friction=mu, solid=True) for n, (node, mu) in want.items() if n not in names]


def _feeds(data: dict) -> dict[str, list[str]]:
    into: dict[str, list[str]] = {}
    nodes = data.get("nodes", {})
    hung = {k for k, n in nodes.items() if n.get("type") == HANG}  # what hangs on a cable is no part made of the cable, nor of the lamp it repeats
    ends = {r.get("node") for r in records(data).values()} if hung else set()
    if hung:
        hung |= {e["from"] for e in data.get("links", ()) if e["to"] in hung and e["from"] not in ends and nodes.get(e["from"], {}).get("type") == "field_to_mesh"}
    for e in data.get("links", ()):
        if _looks(data, e) or (e["to"] in hung and (e["from"] in ends or e["in"] == "curve")):
            continue
        into.setdefault(e["to"], []).append(e["from"])
    return into


def _looks(data: dict, e: dict) -> bool:
    return ((data.get("nodes") or {}).get(e["to"], {}).get("type"), e["in"]) in LOOKS_AT


def looked_at(data: dict, nodes) -> list[dict]:
    """The wires along which ``nodes`` look at others that are not among them (a copy looks at the same ones)."""
    mine = set(nodes)
    return [e for e in data.get("links", ()) if e["to"] in mine and e["from"] not in mine and _looks(data, e)]


def upstream(data: dict, node: str, into: dict[str, list[str]] | None = None) -> set[str]:
    """Every node that ``node`` is made from (not itself, nor what it only looks at)."""
    into = _feeds(data) if into is None else into
    seen: set[str] = set()
    todo = list(into.get(node, ()))
    while todo:
        k = todo.pop()
        if k not in seen:
            seen.add(k)
            todo += into.get(k, ())
    return seen


def parents(data: dict) -> dict[str, str]:
    """{object: the object it is a part of}: its end is used by another object (the cutter of a hole)."""
    ends = {r["node"]: k for k, r in records(data).items() if r.get("node") in data["nodes"]}
    if len(ends) < 2:
        return {}
    into = _feeds(data)
    held = {k: upstream(data, n, into) for n, k in ends.items()}
    over: dict[str, str] = {}  # end: the nearest object that uses it, which is itself inside all the others
    for o, up in held.items():
        for n in up & ends.keys():
            if n not in over or len(up) < len(held[over[n]]):
                over[n] = o
    return {k: over[n] for n, k in ends.items() if n in over}


class Owners:
    """Which object each node of one graph belongs to (``of_node``), for whoever asks about many of its nodes: the wires are read once."""

    def __init__(self, data: dict) -> None:
        self.data = data
        self._ends: dict[str, str] = {}  # end node: its object
        for k, r in records(data).items():
            if r.get("node") in data["nodes"]:
                self._ends.setdefault(r["node"], k)
        self._up: dict[str, set[str]] | None = None

    def of(self, node: str | None) -> str | None:
        if node is None or node not in self.data["nodes"]:
            return None
        if node in self._ends:
            return self._ends[node]
        if self._up is None:
            into = _feeds(self.data)
            self._up = {k: upstream(self.data, n, into) for n, k in self._ends.items()}
        return min(((len(up), k) for k, up in self._up.items() if node in up), default=(0, None))[1]


def of_node(data: dict, node: str | None) -> str | None:
    """The object a node belongs to: the one it ends, else the one it is a step of."""
    return Owners(data).of(node)


def end_of(data: dict, key: str) -> str | None:
    n = records(data).get(key, {}).get("node")
    return n if n in data["nodes"] else None


def shown(data: dict, what: str = "view") -> list[str]:
    """The nodes to draw besides the displayed one: every object that is switched on (``what``: view or render) and is
    not a part of another. When the displayed node is a step of an object, it stands in for that object."""
    here = of_node(data, data.get("display"))
    inside = parents(data)
    off = groups.off(data, what)
    return [r["node"] for k, r in records(data).items()
            if r.get("node") in data["nodes"] and k != here and k not in inside and k not in off and r.get(what, True)]


def display_shown(data: dict, what: str = "view") -> bool:
    """Whether the displayed node itself is drawn: not when its object is switched off."""
    here = of_node(data, data.get("display"))
    return here is None or bool(records(data)[here].get(what, True)) and groups.lets(data, here, what)


def adopt(g, node: str | None) -> str | None:
    """Make ``node`` an object if it is in none yet; the object it is (part of)."""
    if node is None or node not in g.nodes:
        return None
    have = of_node(g.data, node)
    if have is not None:
        return have
    if not any(s.type in SHOWN for s in g.type_of(node).outputs):
        return None
    key = fresh(g.data, node)
    put(g.data, key, node=node)
    return key


def fresh(data: dict, base: str) -> str:
    """``base``, or base with the next number, so that no object or node has the name."""
    from .network_edit import _fresh

    return _fresh(set(records(data)), base)


def fresh_label(data: dict, want: str, names: Iterable[str] = ()) -> str:
    """A name no other object has: Blender's way, ``Leg`` then ``Leg.001``."""
    taken = {label(data, k) for k in records(data)} | {label(data, n) for n in names}
    if want not in taken:
        return want
    head, _, tail = want.rpartition(".")
    stem = head if head and tail.isdigit() else want
    i = 1
    while f"{stem}.{i:03d}" in taken:
        i += 1
    return f"{stem}.{i:03d}"


def follow(old: dict | None, g) -> None:
    """After an edit: each object goes on being the end of its chain. ``old`` is the graph before, ``g`` the edited one."""
    data = g.data
    rec = records(data)
    if not rec:
        return
    was = (old or {}).get("display")
    now = data.get("display")
    out = dict(rec)
    for k, r in rec.items():
        n = r.get("node")
        if n is None or n in g.nodes:
            continue
        heir = _heir(old or {"links": []}, n, g)  # its last step was deleted: the step before is the end again
        if heir is not None and not any(o.get("node") == heir for o in out.values()):
            out[k] = {**r, "node": heir}
        else:
            out.pop(k)
            if k in (data.get("props") or {}):  # its small settings go with it
                data["props"] = {a: b for a, b in data["props"].items() if a != k}
    if now is not None and now != was and now in g.nodes and not any(r.get("node") == now for r in out.values()):
        up = upstream(data, now)
        mine = [k for k, r in out.items() if r.get("node") in up]
        if mine:
            first = next((k for k in mine if out[k]["node"] == was), None)  # the one that was being worked on
            if first is None:
                kin = _feeds(data).get(now, [])
                first = next((k for n in kin for k in mine if out[k]["node"] == n), mine[0])
            out[first] = {**out[first], "node": now}
    if out != rec:
        _write(data, out)


def _heir(old: dict, node: str | None, g) -> str | None:
    into = _feeds(old)
    seen = set()
    while node is not None and node not in seen:
        seen.add(node)
        node = next(iter(into.get(node, ())), None)
        if node in g.nodes:
            return node if any(s.type in SHOWN for s in g.type_of(node).outputs) else None
    return None


def check(data: dict) -> None:
    """Refuse a file whose records are not records; one whose node is gone is dropped (nothing depends on it)."""
    from .nodegraph import GraphError

    if KEY not in data:
        return
    rec = data[KEY]
    if not isinstance(rec, dict) or not all(isinstance(k, str) and k and isinstance(r, dict) for k, r in rec.items()):
        raise GraphError("the graph's objects are {name: {node, label, view, render}}")
    for k, r in rec.items():
        if set(r) - FIELDS:
            raise GraphError(f"object {k!r} has unknown settings {sorted(set(r) - FIELDS)}")
        if "node" in r and not isinstance(r["node"], str):
            raise GraphError(f"object {k!r}: node is a node's name")
        text = r.get("label", k)
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_LABEL:
            raise GraphError(f"object {k!r}: its name is a text of 1 to {MAX_LABEL} letters")
        if not all(isinstance(r.get(f, True), bool) for f in ("view", "render")):
            raise GraphError(f"object {k!r}: view and render are true or false")
        if "collides" in r:
            v = r["collides"]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= 2.0:
                raise GraphError(f"object {k!r}: collides is its friction, 0 to 2")
        if "look" in r:
            try:
                check_look(r["look"])
            except ValueError as e:
                raise GraphError(f"object {k!r}: {e}") from None
    kept = {k: r for k, r in rec.items() if "node" not in r or r["node"] in data["nodes"]}
    if len(kept) != len(rec):
        _write(data, kept)


__all__ = ["KEY", "LOOK_MATERIALS", "MAX_LABEL", "adopt", "check", "check_look", "display_shown", "drop", "end_of", "follow", "fresh", "fresh_label", "label", "look", "looks",
           "node_name", "of_node", "parents", "put", "records", "shown", "shown_name", "sync_colliders", "upstream"]
