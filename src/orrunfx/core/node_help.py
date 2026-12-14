# SPDX-License-Identifier: GPL-3.0-or-later
"""Help cards: one per node type, for the editor (F1) and for agents (``node_help``, the skill reference).

A card says what the node does (its help), the sentence it writes on itself with default settings, its sockets
(by kind, as the editor draws them), its settings with limits and units, and a small example network that shows
it working. Agents read the same card through ``node_help`` and in the reference (agent/__init__.py), so the
artist and the agent always learn the same thing from one source.
"""

from __future__ import annotations

from . import nodegraph as G

SHAPES = {"geometry": "circle", "objects": "square", "field": "diamond", "solver": "hexagon", "coupling": "ring"}
# what feeds an input of each kind in an example network (a node with no inputs, or one already fed here)
FEEDER = {"geometry": "grid", "objects": "rigid_box", "field": "field_box"}
# example networks where the generic one would not show the node well: [(id, type, params)], [(a, out, b, in)]
EXAMPLES: dict[str, dict] = {
    "fluid_solver": {"nodes": [("water", "fluid_block", {}), ("fluid_solver", "fluid_solver", {}),
                               ("output", "output", {})],
                     "links": [("water", "objects", "fluid_solver", "objects"),
                               ("fluid_solver", "state", "output", "solvers")]},
    "gas_solver": {"nodes": [("smoke", "gas_domain", {}), ("gas_solver", "gas_solver", {}), ("output", "output", {})],
                   "links": [("smoke", "objects", "gas_solver", "objects"), ("gas_solver", "state", "output", "solvers")]},
    "rigid_solver": {"nodes": [("crate", "rigid_box", {}), ("rigid_solver", "rigid_solver", {}),
                               ("output", "output", {})],
                     "links": [("crate", "objects", "rigid_solver", "objects"),
                               ("rigid_solver", "state", "output", "solvers")]},
    "output": {"nodes": [("crate", "rigid_box", {}), ("rigid_solver", "rigid_solver", {}), ("output", "output", {})],
               "links": [("crate", "objects", "rigid_solver", "objects"), ("rigid_solver", "state", "output", "solvers")]},
    "hair_roots": {"nodes": [("head", "sphere_mesh", {}), ("hair_roots", "hair_roots", {})],
                   "links": [("head", "geometry", "hair_roots", "skin")]},
    "copy_to_points": {"nodes": [("ground", "grid", {}), ("scatter", "scatter", {}),
                                 ("copy_to_points", "copy_to_points", {})],
                       "links": [("ground", "geometry", "scatter", "geometry"),
                                 ("scatter", "geometry", "copy_to_points", "geometry")]},
}


def _type(name: str) -> G.NodeType:
    if not isinstance(name, str) or name not in G.NODE_TYPES:
        raise G.GraphError(f"unknown node type {name!r}; describe_node_types lists them")
    return G.NODE_TYPES[name]


def example(name: str) -> dict:
    """A small network that shows ``name`` at work: {"nodes": [(id, type, params)], "links": [(a, out, b, in)]},
    in the order they read left to right. Every input that takes geometry, objects or a field is fed."""
    t = _type(name)
    if name in EXAMPLES:
        return EXAMPLES[name]
    nodes: list[tuple] = []
    links: list[tuple] = []
    for s in t.inputs:
        src = FEEDER.get(s.type)
        if src is None or src == name:
            continue
        k = src if not any(n[0] == src for n in nodes) else f"{src}_{s.name}".replace(" ", "_")
        nodes.append((k, src, {}))
        links.append((k, G.NODE_TYPES[src].outputs[0].name, name, s.name))
    nodes.append((name, name, {}))
    return {"nodes": nodes, "links": links}


def card(name: str) -> dict:
    """The help card for node type ``name`` (see the module doc)."""
    from . import node_story

    t = _type(name)
    sentence = ""
    if t.summary:
        sentence = "".join(text for text, _ in node_story.summary_parts(t.summary, dict(t.defaults), t.params))
    params = []
    for k, spec in t.params.items():
        d = spec.to_dict()
        params.append({"name": k, "label": spec.label, "default": G._plain(t.defaults[k]), "help": spec.help,
                       "unit": spec.unit, "min": d.get("min"), "max": d.get("max"),
                       "choices": list(spec.choices) or None, "kind": _kind(spec)})
    ex = example(name)
    chain = " → ".join(G.NODE_TYPES[tp].label for _k, tp, _p in ex["nodes"])
    return {"type": name, "label": t.label, "category": t.category, "version": t.version, "help": t.help,
            "sentence": sentence,
            "inputs": [{"name": s.name, "type": s.type, "shape": SHAPES.get(s.type, "circle"), "many": s.multi}
                       for s in t.inputs],
            "outputs": [{"name": s.name, "type": s.type, "shape": SHAPES.get(s.type, "circle")} for s in t.outputs],
            "params": params, "example": {**ex, "reads": chain}}


def _kind(spec) -> str:
    if spec.choices:
        return "choice"
    if spec.text:
        return "text"
    if spec.toggle:
        return "toggle"
    if spec.vector:
        return "vector"
    return "whole number" if spec.integer else "number"


def markdown(c: dict) -> list[str]:
    """A card as reference lines (agent/__init__.py reference())."""
    ins = ", ".join(f"{s['name']} ({s['type']}{', many' if s['many'] else ''})" for s in c["inputs"]) or "none"
    outs = ", ".join(f"{s['name']} ({s['type']})" for s in c["outputs"]) or "none"
    out = [f"### {c['label']} (`{c['type']}`)", "", c["help"], ""]
    if c["sentence"]:
        out.append(f"- Says (default settings): {c['sentence']}")
    out += [f"- Inputs: {ins}", f"- Outputs: {outs}", f"- Example: {c['example']['reads']}"]
    return out
