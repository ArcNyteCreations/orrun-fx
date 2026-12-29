# SPDX-License-Identifier: GPL-3.0-or-later
"""The steps that bring a scene saved by an earlier build up to this one's format (docs/SCENE_FORMAT.md).

Every scene saved since format ``OLDEST`` opens in every later build (owner 2026-12-29). ``STEPS[n]`` turns a scene of
format ``n`` into one of format ``n + 1``; they run one after another. A format that only adds things has ``Step()``.

A step works on plain data and imports nothing of the app: what it calls would change under it. It is also given pieces of
scenes (a layer that holds only what it changes, a library item, a preset), so it touches only what is there.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

OLDEST = 67  # the build of 2026-12-29 (test-20261229-1f5cfb6): the first one scenes are kept from
_CH = re.compile(r"""\bch\(\s*(['"])(.+?)\1\s*\)""")


@dataclass(frozen=True)
class Step:
    """What changed after a format. ``change`` runs first and sees the old names; then ``settings``, ``sockets``, ``types``."""

    change: Callable[[dict], None] | None = None  # anything else: changes the scene's dict in place
    settings: dict[str, dict[str, str | None]] = field(default_factory=dict)  # node type -> {setting: its new name, None: gone}
    sockets: dict[str, dict[str, str]] = field(default_factory=dict)  # node type -> {input or output: its new name}
    types: dict[str, str] = field(default_factory=dict)  # node type -> its new name


STEPS: dict[int, Step] = {
    67: Step(),  # 68 adds the render option glass_samples
}


def graphs(d: dict) -> Iterator[dict]:
    """The scene's node graph and the ones inside its node assets."""
    g = d.get("graph")
    if not isinstance(g, dict):
        return
    yield g
    for a in _definitions(g):
        if isinstance(a.get("graph"), dict):
            yield a["graph"]


def nodes(d: dict) -> Iterator[dict]:
    """Every node of the scene, also inside node assets. One that a layer only changes has the type of what it changes."""
    for g in graphs(d):
        yield from _nodes(g).values()


def _nodes(g: dict) -> dict[str, dict]:
    ns = g.get("nodes")
    return {k: n for k, n in ns.items() if isinstance(n, dict)} if isinstance(ns, dict) else {}


def _definitions(g: dict) -> list[dict]:
    have = g.get("assets")
    return [a for vs in (have.values() if isinstance(have, dict) else ()) if isinstance(vs, dict) for a in vs.values() if isinstance(a, dict)]


def _promoted(d: dict) -> Iterator[tuple[dict, dict, str]]:
    """(graph, what holds the list, node type its instances have) of every list of promoted settings: subnets' and assets'."""
    g = d.get("graph")
    if not isinstance(g, dict):
        return
    for x in graphs(d):
        for net in (x.get("nets") or {}).values() if isinstance(x.get("nets"), dict) else ():
            if isinstance(net, dict):
                yield x, net, ""
    for a in _definitions(g):
        if isinstance(a.get("graph"), dict):
            yield a["graph"], a, str(a.get("type", ""))


def _split(ref: str, types: dict[str, str]) -> tuple[str, str, str] | None:
    """``box1.size.x`` as (node, setting, the rest); a node's own name may have dots."""
    for i in (m.start() for m in reversed(list(re.finditer(r"\.", ref)))):
        if ref[:i] in types:
            name, dot, rest = ref[i + 1:].partition(".")
            return ref[:i], name, dot + rest
    return None


def _settings(d: dict, table: dict[str, dict[str, str | None]], known: dict[str, str]) -> None:
    gone: dict[str, dict[str, str | None]] = {}  # settings an asset had only to show one that is gone
    for x, holder, asset in _promoted(d):
        types = {**known, **{k: str(n.get("type")) for k, n in _nodes(x).items()}}
        keep = []
        for p in holder.get("params") or () if isinstance(holder.get("params"), list) else ():
            at = _split(p["target"], types) if isinstance(p, dict) and isinstance(p.get("target"), str) else None
            if at and at[1] in table.get(types[at[0]], {}):
                to = table[types[at[0]]][at[1]]
                if to is None:
                    if asset:
                        gone.setdefault(asset, {})[str(p.get("name"))] = None
                    continue
                p["target"] = f"{at[0]}.{to}{at[2]}"
            keep.append(p)
        if isinstance(holder.get("params"), list):
            holder["params"] = keep
    for x in graphs(d):
        types = {**known, **{k: str(n.get("type")) for k, n in _nodes(x).items()}}

        def renamed(m: re.Match, types: dict[str, str] = types) -> str:
            at = _split(m[2], types)
            to = table.get(types[at[0]], {}).get(at[1]) if at else None
            return f"ch({m[1]}{at[0]}.{to}{at[2]}{m[1]})" if at and to else m[0]

        for n in _nodes(x).values():
            names = table.get(str(n.get("type")), {})
            for part in ("params", "anim", "expr", "curves"):  # the last three are by channel: size.x
                if isinstance(n.get(part), dict):
                    out = {}
                    for k, v in n[part].items():
                        name, dot, axis = k.partition(".")
                        to = names.get(name, name)
                        if to is not None:
                            out[to + dot + axis] = _CH.sub(renamed, v) if part == "expr" and isinstance(v, str) else v
                    n[part] = out
    if gone:
        _settings(d, gone, known)


def _sockets(d: dict, table: dict[str, dict[str, str]], known: dict[str, str]) -> None:
    for x in graphs(d):
        types = {**known, **{k: str(n.get("type")) for k, n in _nodes(x).items()}}
        for e in x.get("links") or () if isinstance(x.get("links"), list) else ():
            if isinstance(e, dict):
                for end, socket in (("from", "out"), ("to", "in")):
                    names = table.get(types.get(str(e.get(end)), ""), {})
                    e[socket] = names.get(e.get(socket), e.get(socket))
    for a in _definitions(d["graph"]) if isinstance(d.get("graph"), dict) else ():
        types = {k: str(n.get("type")) for k, n in _nodes(a.get("graph") or {}).items()}
        for i in a.get("inputs") or ():
            for to in i.get("to") or () if isinstance(i, dict) else ():
                to[1] = table.get(types.get(to[0], ""), {}).get(to[1], to[1])
        for o in a.get("outputs") or ():
            if isinstance(o, dict):
                o["socket"] = table.get(types.get(str(o.get("node")), ""), {}).get(o.get("socket"), o.get("socket"))


def _type_at(name: str, version: int, newest: int) -> str:
    """What node type ``name`` of this build was called in format ``version``."""
    for v in range(newest - 1, version - 1, -1):
        name = next((old for old, new in STEPS[v].types.items() if new == name), name)
    return name


def run(d: dict, version: int, newest: int, under: dict | None = None) -> dict:
    """Scene data ``d`` of format ``version`` as format ``newest``; ``d`` itself is left alone. ``under``: what lies under a
    layer, already in this build's format. A layer's node that only changes one of those doesn't say its type."""
    if version >= newest:
        return d
    d = copy.deepcopy(d)
    known = {k: _type_at(str(n.get("type")), version, newest) for k, n in _nodes((under or {}).get("graph") or {}).items()}
    own = _nodes(d["graph"]) if isinstance(d.get("graph"), dict) else {}
    lent = [k for k, n in own.items() if "type" not in n and k in known and "$delete" not in n]
    for k in lent:
        own[k]["type"] = known[k]
    for v in range(version, newest):
        s = STEPS[v]
        if s.change is not None:
            s.change(d)
        if s.settings:
            _settings(d, s.settings, known)
        if s.sockets:
            _sockets(d, s.sockets, known)
        if s.types:
            for n in nodes(d):
                if n.get("type") in s.types:
                    n["type"] = s.types[n["type"]]
            known = {k: s.types.get(t, t) for k, t in known.items()}
    now = _nodes(d["graph"]) if isinstance(d.get("graph"), dict) else {}
    for k in lent:
        if k in now:
            now[k].pop("type", None)
    return d


def piece(kind: str, data: Any, version: int, newest: int) -> Any:
    """Something saved outside a scene file that holds a part of one, brought up to ``newest``: a node ``asset``'s definition,
    a library ``object`` (library/objects.py), saved ``lighting``, or a ``preset`` ({node type: its settings})."""
    if version >= newest or not isinstance(data, dict):
        return data
    if kind == "asset":
        t, v = str(data.get("type")), str(data.get("version"))
        return run({"graph": {"nodes": {}, "links": [], "assets": {t: {v: data}}}}, version, newest)["graph"]["assets"][t][v]
    if kind == "lighting":
        return run({"lighting": data}, version, newest)["lighting"]
    if kind == "preset":
        ns = run({"graph": {"nodes": {k: {"type": k, "params": v} for k, v in data.items()}, "links": []}}, version, newest)["graph"]["nodes"]
        return {n["type"]: n["params"] for n in ns.values()}
    clip, held = data.get("clip"), data.get("scene") or {}
    defs = {str(i): {"0": a} for i, a in enumerate(data.get("assets") or ())}  # (by place: what one is called doesn't matter here)
    g: Any = {**(clip or {"nodes": {}, "links": []}), "assets": defs, **({"props": data["props"]} if "props" in data else {})}
    into = {f"$solver:{kind}": {"type": f"{kind}_solver"} for _k, _out, kind, _in in data.get("solvers") or ()}  # its wires to solvers, as wires
    wires = [{"from": k, "out": out, "to": f"$solver:{kind}", "in": i} for k, out, kind, i in data.get("solvers") or ()]
    g = {**g, "nodes": {**g["nodes"], **into}, "links": [*g["links"], *wires]}
    d = run({**held, "graph": g, **{k: data[k] for k in ("joints", "bricks") if k in data}}, version, newest)
    g = d.pop("graph")
    out = {**data, **{k: d.pop(k) for k in ("joints", "bricks") if k in data}}
    if "solvers" in data:
        out["solvers"] = [[e["from"], e["out"], g["nodes"][e["to"]]["type"].removesuffix("_solver"), e["in"]] for e in g["links"] if e["to"] in into]
        g["links"] = [e for e in g["links"] if e["to"] not in into]
        g["nodes"] = {k: n for k, n in g["nodes"].items() if k not in into}
    if "assets" in data:
        out["assets"] = [g["assets"][k]["0"] for k in defs]
    if "props" in data:
        out["props"] = g["props"]
    if clip:
        out["clip"] = {k: v for k, v in g.items() if k in clip and k not in ("assets", "props")} | {k: clip[k] for k in ("assets", "props") if k in clip}
    if "scene" in data:
        out["scene"] = d
    return out
