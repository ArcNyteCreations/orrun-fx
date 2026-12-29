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
SAVED = "$format"  # on a layer's change to something that is gone: the format it is in, for when that comes back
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
    68: Step(),  # 69 adds the frame range: settings.frame_start and settings.frame_end, 0 until they are set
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


def _promoted(d: dict) -> Iterator[tuple[dict, dict]]:
    """(graph, what holds the list) of every list of promoted settings: subnets' and node assets'."""
    g = d.get("graph")
    if not isinstance(g, dict):
        return
    for x in graphs(d):
        for net in (x.get("nets") or {}).values() if isinstance(x.get("nets"), dict) else ():
            if isinstance(net, dict):
                yield x, net
    for a in _definitions(g):
        if isinstance(a.get("graph"), dict):
            yield a["graph"], a


def _split(ref: str, types: dict[str, str]) -> tuple[str, str, str] | None:
    """``box1.size.x`` as (node, setting, the rest); a node's own name may have dots."""
    for i in (m.start() for m in reversed(list(re.finditer(r"\.", ref)))):
        if ref[:i] in types:
            name, dot, rest = ref[i + 1:].partition(".")
            return ref[:i], name, dot + rest
    return None


def _settings(d: dict, table: dict[str, dict[str, str | None]], known: dict[str, str]) -> None:
    for x, holder in _promoted(d):
        types = {**known, **{k: str(n.get("type")) for k, n in _nodes(x).items()}}
        keep = []
        for p in holder.get("params") or () if isinstance(holder.get("params"), list) else ():
            at = _split(p["target"], types) if isinstance(p, dict) and isinstance(p.get("target"), str) else None
            if at and at[1] in table.get(types[at[0]], {}):
                to = table[types[at[0]]][at[1]]
                if to is None:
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


def _fit_assets(d: dict, shown: dict[tuple[str, Any], set[str]], known: dict[str, dict]) -> None:
    """After settings were dropped: a node asset that showed one doesn't any more, so its nodes lose it too, and so on for
    what shows theirs. ``shown``: the settings of assets defined elsewhere, by type and version."""
    while True:
        shown = shown | {(str(a.get("type")), a.get("version")): {p["name"] for p in a["params"]} for a in _definitions(d.get("graph") or {})
                         if isinstance(a.get("params"), list)}  # fmt: skip

        def fits(n: dict, name: str, shown: dict = shown) -> bool:
            have = shown.get((str(n.get("type")), n.get("version")))
            return have is None or name in have

        for x in graphs(d):
            for k, n in _nodes(x).items():
                like = {"version": known.get(k, {}).get("version"), **n}
                for part in ("params", "anim", "expr", "curves"):
                    if isinstance(n.get(part), dict):
                        n[part] = {c: v for c, v in n[part].items() if fits(like, c.partition(".")[0])}
        again = False
        for x, holder in _promoted(d):
            if isinstance(holder.get("params"), list):
                ns = known | _nodes(x)
                types = dict.fromkeys(ns, "")
                keep = [p for p in holder["params"] if not (at := _split(str(p.get("target")), types)) or fits(ns[at[0]], at[1])]
                again |= len(keep) != len(holder["params"])
                holder["params"] = keep
        if not again:
            return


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


def names_of(kind: str) -> list[str]:
    """What node type ``kind`` of this build has been called, newest first."""
    out = [kind]
    for v in sorted(STEPS, reverse=True):
        out += [old for old, new in STEPS[v].types.items() if new == out[-1]]
    return out


def type_at(name: str, version: int, newest: int) -> str:
    """What node type ``name`` of this build was called in format ``version``."""
    for v in range(newest - 1, version - 1, -1):
        name = next((old for old, new in STEPS[v].types.items() if new == name), name)
    return name


def run(d: dict, version: int, newest: int, under: dict | None = None, shown: dict[tuple[str, Any], set[str]] | None = None) -> dict:
    """Scene data ``d`` of format ``version`` as format ``newest``; ``d`` itself is left alone. ``under``: what lies under a
    layer, already in this build's format. A layer's node that only changes one of those doesn't say its type. ``shown``: the
    settings of node assets defined elsewhere."""
    if version >= newest:
        return d if under is None else _back(d, newest, under)
    d = copy.deepcopy(d)
    below = _nodes((under or {}).get("graph") or {})
    known = {k: type_at(str(n.get("type")), version, newest) for k, n in below.items()}
    own = _nodes(d["graph"]) if isinstance(d.get("graph"), dict) else {}
    lent = [k for k, n in own.items() if "type" not in n and k in known and "$delete" not in n]
    for k in lent:
        own[k]["type"] = known[k]
    waiting = _set_aside(d["graph"], version, known) if under is not None and isinstance(d.get("graph"), dict) else {}
    held = d["compose"].get("orphans") if isinstance(d.get("compose"), dict) else None  # (a flat copy of a layer has them here)
    held = held.get("graph") if isinstance(held, dict) else None
    if isinstance(held, dict):
        for x in (*_nodes(held).values(), *(e for e in held.get("links") or () if isinstance(e, dict))):
            x.setdefault(SAVED, version)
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
    if any(to is None for v in range(version, newest) for names in STEPS[v].settings.values() for to in names.values()):
        defs = {(str(a.get("type")), a.get("version")): {p["name"] for p in a.get("params") or ()} for a in _definitions((under or {}).get("graph") or {})}
        _fit_assets(d, {**(shown or {}), **defs}, below)
    now = _nodes(d["graph"]) if isinstance(d.get("graph"), dict) else {}
    for k in lent:
        if k in now:
            now[k].pop("type", None)
    if waiting:
        d["graph"].setdefault("nodes", {}).update(waiting["nodes"])
        d["graph"].setdefault("links", []).extend(waiting["links"])
    return d if under is None else _back(d, newest, under)


def _set_aside(g: dict, version: int, known: dict[str, str]) -> dict:
    """Takes a layer's changes to nodes that are gone, and wires to them, out of ``g`` and marks them with their format: what
    they are changes to isn't known now."""
    ns = _nodes(g)
    out = {k: {SAVED: version, **n} for k, n in ns.items() if SAVED in n or ("type" not in n and "$delete" not in n)}
    there = {*known, *(k for k in ns if k not in out)}
    links = g.get("links") if isinstance(g.get("links"), list) else []
    lost = [e for e in links or () if isinstance(e, dict) and (SAVED in e or e.get("from") not in there or e.get("to") not in there)]
    if out:
        g["nodes"] = {k: n for k, n in g["nodes"].items() if k not in out}
    if lost:
        g["links"] = [e for e in links or () if e not in lost]
    return {"nodes": out, "links": [{SAVED: version, **e} for e in lost]} if out or lost else {}


def _back(d: dict, newest: int, under: dict) -> dict:
    """What ``_set_aside`` marked, brought up to ``newest`` where what it changes is there again."""
    g = d.get("graph")
    if not isinstance(g, dict):
        return d
    links = g.get("links") if isinstance(g.get("links"), list) else []
    if not any(SAVED in x for x in (*_nodes(g).values(), *(e for e in links if isinstance(e, dict)))):
        return d
    below = _nodes(under.get("graph") or {})
    there = {**below, **{k: n for k, n in _nodes(g).items() if "type" in n}}

    def now(part: dict, was: int) -> dict:
        return run({"graph": part}, was, newest, {"graph": {"nodes": there, "assets": (under.get("graph") or {}).get("assets") or {}}})["graph"]

    def bare(x: dict) -> dict:
        return {k: v for k, v in x.items() if k != SAVED}

    ns = {k: now({"nodes": {k: bare(n)}}, n[SAVED])["nodes"][k] if isinstance(n, dict) and SAVED in n and k in there else n for k, n in (g.get("nodes") or {}).items()}
    wires = [now({"links": [bare(e)]}, e[SAVED])["links"][0] if isinstance(e, dict) and SAVED in e and e.get("from") in there and e.get("to") in there else e
             for e in links]  # fmt: skip
    return {**d, "graph": {**g, **({"nodes": ns} if "nodes" in g else {}), **({"links": wires} if "links" in g else {})}}


def piece(kind: str, data: Any, version: int, newest: int, shown: dict[tuple[str, Any], set[str]] | None = None) -> Any:
    """Something saved outside a scene file that holds a part of one, brought up to ``newest``: a node ``asset``'s definition,
    a library ``object`` (library/objects.py), saved ``lighting``, or a ``preset`` ({node type: its settings}). ``shown``: the settings of the node assets it may use."""
    if version >= newest or not isinstance(data, dict):
        return data
    if kind == "asset":
        t, v = str(data.get("type")), str(data.get("version"))
        return run({"graph": {"nodes": {}, "links": [], "assets": {t: {v: data}}}}, version, newest, shown=shown)["graph"]["assets"][t][v]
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
