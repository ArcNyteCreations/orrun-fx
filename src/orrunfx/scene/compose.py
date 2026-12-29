# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene composition: layers, references, payloads and overrides (scene format 13, docs/COMPOSITION.md).

The model is OpenUSD's core subset. A scene file is a **layer**. It may stack weaker layers under it
(``sublayers``) and bring in other scene files under a name (``references``; a **payload** is a reference that is
only read when it is loaded). What the file itself holds are its **opinions**: on top of the composed result of
its sublayers and references it adds new things, overrides values (sparse: only what differs is written) and
deletes things (``{"$delete": true}``). Strength, strongest first, as in USD's LIVRPS for the arcs we have:
the file's own opinions, then its sublayers in order (each composed the same way), then references, then
payloads.

The app keeps working on one flat ``Scene``: composition happens when a file is loaded or its arcs change
(``compose``) and when it is saved (``sparse``: the flat scene minus what the weaker layers already say). Only
the parts of a scene that are not cooked compose: the node graph (the source of truth for every object), brick
objects, settings, render settings, markers and the node layout. Everything here is plain data; nothing runs
code from a file.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DELETE = "$delete"
SEP = ":"  # a referenced thing's name is "<reference>:<its name in the referenced file>"
COMPOSED = ("graph", "bricks", "settings", "render", "markers", "sounds")
MAX_DEPTH = 32  # layers and references nested deeper than this are refused (a cycle is refused at once)
MAX_LAYER_BYTES = 256 * 2**20
SHARED_TYPES = frozenset({"rigid_solver", "gas_solver", "hair_solver", "mpm_solver", "liquid_solver", "force_solver",
                          "sim_scene", "output", "tank"})


class ComposeError(ValueError):
    pass


# -- keyed merge and diff -------------------------------------------------------------------------------------
def _key_of(path: tuple, item: dict):
    """The identity of an element of a keyed list at ``path``; None for lists that are values (replaced whole)."""
    if path == ("bricks",):
        return item.get("name")
    if path == ("markers",):
        return (item.get("frame"), item.get("name"))
    if path == ("graph", "links"):
        return (item.get("from"), item.get("out"), item.get("to"), item.get("in"))
    if path in (("sounds",), ("graph", "boxes"), ("graph", "notes")):
        return item.get("id")
    return None


_KEYED = {("bricks",): ("name",), ("markers",): ("frame", "name"), ("sounds",): ("id",), ("graph", "links"): ("from", "out", "to", "in"),
          ("graph", "boxes"): ("id",), ("graph", "notes"): ("id",)}


def _plain(v):
    return json.loads(json.dumps(v))


def merge(weak: Any, strong: Any, path: tuple = ()) -> Any:
    """``strong``'s opinions over ``weak``: dicts merge key by key, keyed lists element by element, anything
    else is replaced. ``{"$delete": true}`` (or a keyed element carrying it) removes. Never changes its inputs."""
    if path in _KEYED and isinstance(weak, list) and isinstance(strong, list):
        out: dict = {}
        for it in weak:
            out[_key_of(path, it)] = copy.deepcopy(it)
        for it in strong:
            k = _key_of(path, it)
            if it.get(DELETE):
                out.pop(k, None)
            elif k in out and path != ("graph", "links"):
                out[k] = merge(out[k], {a: b for a, b in it.items()}, path + ("*",))
            else:
                out[k] = copy.deepcopy(it)
        return list(out.values())
    if isinstance(weak, dict) and isinstance(strong, dict):
        out = {k: copy.deepcopy(v) for k, v in weak.items()}
        for k, v in strong.items():
            if isinstance(v, dict) and v.get(DELETE) is True and len(v) == 1:
                out.pop(k, None)
            elif k in out:
                out[k] = merge(out[k], v, path + (k,))
            else:
                out[k] = _strip_deletes(v)
        return out
    return copy.deepcopy(strong)


def _strip_deletes(v):
    if isinstance(v, dict):
        return {k: _strip_deletes(x) for k, x in v.items() if not (isinstance(x, dict) and x.get(DELETE) is True
                                                                       and len(x) == 1)}
    return copy.deepcopy(v)


_SAME = object()


def diff(flat: Any, weak: Any, path: tuple = ()) -> Any:
    """The sparse opinions that turn ``weak`` into ``flat`` (``merge(weak, diff(flat, weak)) == flat`` up to the
    order of keyed lists). Returns ``None`` when they are equal."""
    d = _diff(flat, weak, path)
    return None if d is _SAME else d


def _diff(flat: Any, weak: Any, path: tuple) -> Any:
    if flat == weak and type(flat) is type(weak):
        return _SAME
    if path in _KEYED and isinstance(flat, list) and isinstance(weak, list):
        ids = _KEYED[path]
        w = {_key_of(path, it): it for it in weak}
        f = {_key_of(path, it): it for it in flat}
        out = []
        for k, it in f.items():
            if k not in w:
                out.append(copy.deepcopy(it))
            elif it != w[k]:
                d = _diff(it, w[k], path + ("*",))
                out.append({**{i: it[i] for i in ids}, **({} if d is _SAME else d)})
        for k, it in w.items():
            if k not in f:
                out.append({**{i: it[i] for i in ids if i in it}, DELETE: True})
        return out or _SAME
    if isinstance(flat, dict) and isinstance(weak, dict):
        out = {}
        for k, v in flat.items():
            if k not in weak:
                out[k] = copy.deepcopy(v)
            else:
                d = _diff(v, weak[k], path + (k,))
                if d is not _SAME:
                    out[k] = d
        for k in weak:
            if k not in flat:
                out[k] = {DELETE: True}
        return out or _SAME
    return copy.deepcopy(flat)


# -- reading one layer ---------------------------------------------------------------------------------------
def _read(path: Path) -> dict:
    try:
        if path.stat().st_size > MAX_LAYER_BYTES:
            raise ComposeError(f"{path.name} is too large to be a scene layer")
        data = json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        raise ComposeError(f"layer {path} is missing") from None
    except (OSError, ValueError, RecursionError) as e:
        raise ComposeError(f"layer {path} cannot be read: {str(e)[:200]}") from None
    if not isinstance(data, dict):
        raise ComposeError(f"layer {path} is not a scene file")
    return data


def normalize(data: dict, where: str = "scene") -> tuple[dict, dict | None]:
    """A scene dict as (its composed parts, its ``compose`` block). A layer without
    a node graph gets the graph that cooks to its objects, so every layer composes on the graph. The parts of a layer
    with arcs stay in the format they were saved in (``layer`` upgrades them)."""
    from . import fileformat
    from .scene import Scene

    try:
        data = fileformat.check(data)
    except ValueError as e:
        raise ComposeError(f"{where}: {e}") from None
    block = data.get("compose")
    if block is not None and not block.get("flat"):
        parts = {k: _plain(data[k]) for k in COMPOSED if k in data}
        return parts, block
    try:
        scene = Scene.from_dict(data)
    except (TypeError, KeyError, AttributeError, ValueError) as e:
        raise ComposeError(f"{where}: not a valid scene ({e})") from None
    if scene.graph is None:
        from ..core import nodegraph as G

        scene.graph = G.graph_from_scene(scene)
    d = scene.to_dict()
    return {k: _plain(d[k]) for k in COMPOSED}, block


# -- arcs ----------------------------------------------------------------------------------------------------
def _num3(v, what):
    if not isinstance(v, (list, tuple)) or len(v) != 3 or not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and abs(x) < 1e9 for x in v):
        raise ComposeError(f"{what} must be 3 numbers")
    return [float(x) for x in v]


def _samples(v, what: str, one) -> list:
    """A value or its time samples ``[[frame, value], ...]`` (held linearly between, as USD timeSamples) -> a
    sorted sample list; a plain value is one sample at frame 0."""
    if isinstance(v, list) and v and isinstance(v[0], list) and len(v[0]) == 2 and not isinstance(v[0][0], list):
        out = []
        for s in v:
            if not isinstance(s, list) or len(s) != 2 or not isinstance(s[0], (int, float)) or isinstance(s[0], bool):
                raise ComposeError(f"{what}: time samples are [[frame, value], ...]")
            out.append([float(s[0]), one(s[1], what)])
        frames = [s[0] for s in out]
        if len(set(frames)) != len(frames):
            raise ComposeError(f"{what}: two samples at one frame")
        return sorted(out, key=lambda s: s[0])
    return [[0.0, one(v, what)]]


def _scale(v, what):
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not 0.01 <= v <= 100.0:
        raise ComposeError(f"{what} must be a number from 0.01 to 100")
    return float(v)


def check_block(block: Any) -> dict:
    """A ``compose`` block checked and normalised: sublayers (paths), references (name, asset, payload, loaded,
    translate, scale), flat (the dict holds the composed result, not opinions). Raises ComposeError with the reason."""
    from ..core import validate as V

    if not isinstance(block, dict):
        raise ComposeError("compose is {sublayers, references}")
    extra = set(block) - {"sublayers", "references", "flat", "orphans"}
    if extra:
        raise ComposeError(f"compose has unknown keys {sorted(extra)}")
    subs = block.get("sublayers", [])
    if not isinstance(subs, list) or not all(isinstance(s, str) and s.strip() for s in subs):
        raise ComposeError("compose.sublayers is a list of scene file paths")
    if len(set(subs)) != len(subs):
        raise ComposeError("a sublayer is listed twice")
    refs = []
    names = set()
    for r in block.get("references", []) or []:
        if not isinstance(r, dict) or not {"name", "asset"} <= set(r) or set(r) - {
                "name", "asset", "payload", "loaded", "translate", "scale"}:
            raise ComposeError(f"a reference is {{name, asset, payload?, loaded?, translate?, scale?}}, got {r!r}")
        try:
            V.check_name(r["name"])
        except ValueError as e:
            raise ComposeError(str(e)) from None
        if SEP in r["name"]:
            raise ComposeError(f"reference name {r['name']!r} cannot contain {SEP!r}")
        if r["name"] in names:
            raise ComposeError(f"two references are called {r['name']!r}")
        names.add(r["name"])
        if not isinstance(r["asset"], str) or not r["asset"].strip():
            raise ComposeError(f"reference {r['name']!r}: asset is a scene file path")
        out = {"name": r["name"], "asset": r["asset"], "payload": bool(r.get("payload", False))}
        if out["payload"]:
            out["loaded"] = bool(r.get("loaded", True))
        if "translate" in r:
            out["translate"] = _samples(r["translate"], f"reference {r['name']!r} translate", _num3)
        if "scale" in r:
            out["scale"] = _samples(r["scale"], f"reference {r['name']!r} scale", _scale)
        refs.append(out)
    out = {"sublayers": list(subs), "references": refs}
    if block.get("flat"):
        out["flat"] = True
    if block.get("orphans"):
        if not isinstance(block["orphans"], dict) or set(block["orphans"]) - set(COMPOSED):
            raise ComposeError("compose.orphans holds opinions on the composed parts of a scene")
        out["orphans"] = _plain(block["orphans"])
    return out


def _resolve(p: str, base: Path | None) -> Path:
    q = Path(os.path.expanduser(p))
    if not q.is_absolute():
        if base is None:
            raise ComposeError(f"{p!r} is a relative path, but the scene has not been saved yet")
        q = base / q
    return Path(os.path.normpath(q))


def _rename_expr(expr: str, ids: list[str], ref: str) -> str:
    """Point ``ch("node.param")`` references in an expression at the renamed nodes (longest id first)."""
    import re

    def sub(m):
        body = m.group(2)
        for nid in ids:
            if body == nid or body.startswith(nid + "."):
                return f'ch({m.group(1)}{ref}{SEP}{body}{m.group(1)})'
        return m.group(0)

    return re.sub(r'ch\((["\'])([^"\']*)\1\)', sub, expr)


def _namespace(parts: dict, ref: str) -> dict:
    """A referenced scene's parts under ``ref``: node ids, subnets, boxes, notes, brick objects and markers get the
    ``ref:`` prefix; solver and Output nodes keep their ids, so the reference's objects join the scene's solvers."""
    g: dict = parts.get("graph") or {"nodes": {}, "links": []}
    nodes: dict = g.get("nodes", {})
    shared = {nid for nid, n in nodes.items() if n.get("type") in SHARED_TYPES}
    renamed = sorted((nid for nid in nodes if nid not in shared), key=len, reverse=True)
    nets: dict = g.get("nets") or {}

    def rn(nid):
        return nid if nid in shared or nid is None else f"{ref}{SEP}{nid}"

    def shown(target):  # node.setting
        return target if any(target.startswith(f"{nid}.") for nid in shared) else rn(target)

    new_nodes = {}
    for nid, n in nodes.items():
        n = copy.deepcopy(n)
        if n.get("net") is not None:
            n["net"] = f"{ref}{SEP}{n['net']}"
        if isinstance(n.get("expr"), dict):
            n["expr"] = {k: _rename_expr(v, renamed, ref) if isinstance(v, str) else v for k, v in n["expr"].items()}
        if n.get("type") in ("liquid_body", "mpm_body", "gas_source") and isinstance(n.get("params"), dict):
            p = n["params"]
            p.update({key: rn(p[key]) for key in ("attach_to", "model") if p.get(key) in nodes})
        if n.get("type") == "force" and isinstance(n.get("params"), dict):  # the things it rides on and pulls came along
            p = n["params"]
            for key in ("attach_to", "pulls"):
                if isinstance(p.get(key), str) and p[key]:
                    p[key] = ", ".join(rn(x) if x in nodes else x for x in (y.strip() for y in p[key].split(",")) if x)
            if isinstance(p.get("weights"), str) and p["weights"]:
                from ..coupling.forces import rename_weights

                p["weights"] = rename_weights(p["weights"], lambda x: rn(x) if x in nodes else x)
        new_nodes[rn(nid)] = n
    # graph-wide view state (the display flag) stays the scene's own: a reference brings nodes, not a view
    out_g = {"nodes": new_nodes,
             "links": [{**e, "from": rn(e["from"]), "to": rn(e["to"])} for e in g.get("links", [])]}
    if nets:
        out_g["nets"] = {f"{ref}{SEP}{k}": {**copy.deepcopy(v), **({"net": f"{ref}{SEP}{v['net']}"}
                                                                   if v.get("net") is not None else {}),
                                               **({"params": [{**p, "target": shown(p["target"])} for p in v["params"]]} if v.get("params") else {})}
                         for k, v in nets.items()}
    if g.get("assets"):  # what its asset nodes are made of
        out_g["assets"] = copy.deepcopy(g["assets"])
    for key in ("boxes", "notes"):
        if g.get(key):
            out_g[key] = [{**copy.deepcopy(b), "id": f"{ref}{SEP}{b['id']}",
                           **({"nodes": [rn(x) for x in b["nodes"]]} if "nodes" in b else {})} for b in g[key]]
    return {"graph": out_g,
            "bricks": [{**copy.deepcopy(b), "name": f"{ref}{SEP}{b['name']}"} for b in parts.get("bricks", [])]}


def _place(parts: dict, r: dict) -> dict:
    """Put a Transform node (move + uniform scale, keyed from the reference's time samples) on every wire that
    carries the reference's objects into a solver or the Output, so the whole reference moves as one."""
    tr: list = r.get("translate") or [[0.0, [0.0, 0.0, 0.0]]]
    sc: list = r.get("scale") or [[0.0, 1.0]]
    if len(tr) == 1 and tr[0][1] == [0.0, 0.0, 0.0] and len(sc) == 1 and sc[0][1] == 1.0:
        return parts
    g = parts["graph"]
    nodes = g["nodes"]
    shared = {nid for nid, n in nodes.items() if n.get("type") in SHARED_TYPES}
    params: dict[str, Any] = {"translate": list(tr[0][1]), "scale": sc[0][1]}
    anim = {}
    if len(tr) > 1:
        for i, ax in enumerate("xyz"):
            anim[f"translate.{ax}"] = [[f, v[i], "linear"] for f, v in tr]
    if len(sc) > 1:
        anim["scale"] = [[f, v, "linear"] for f, v in sc]
    from ..core.nodegraph import NODE_TYPES

    def carries_objects(e) -> bool:
        t = NODE_TYPES.get(nodes.get(e["from"], {}).get("type"))
        try:
            return t is not None and t.output(e["out"]).type == "objects"
        except (KeyError, ValueError, AttributeError):
            return False

    links = []
    n = 0
    for e in g["links"]:
        if e["to"] in shared and e["from"] not in shared and carries_objects(e):
            pid = f"{r['name']}{SEP}{SEP}place{n}"  # "::" never comes from renaming a referenced node
            while pid in nodes:
                n += 1
                pid = f"{r['name']}{SEP}{SEP}place{n}"
            n += 1
            nodes[pid] = {"type": "transform", "version": 1, "params": dict(params), "pos": [0.0, 0.0]}
            if anim:
                nodes[pid]["anim"] = copy.deepcopy(anim)
            links.append({"from": e["from"], "out": e["out"], "to": pid, "in": "objects"})
            links.append({**e, "from": pid, "out": "objects"})
        else:
            links.append(e)
    g["links"] = links
    return parts


def drop_unfed_placements(g) -> list[str]:
    """Remove the placement Transform nodes (``<ref>::place<n>``) nothing is wired into any more, after an edit
    deleted or unwired what they moved. ``g`` is a ``nodegraph.Graph``. Returns the ids removed."""
    fed = {e["to"] for e in g.links}
    gone = [nid for nid, n in g.nodes.items()
            if f"{SEP}{SEP}place" in nid and n.get("type") == "transform" and nid not in fed]
    for nid in gone:
        g.remove_node(nid)
    return gone


# -- composing a layer stack ---------------------------------------------------------------------------------
@dataclass
class Composition:
    """The result of composing a scene's arcs: what the weaker layers say (``weak``), the flat result, the opinions
    of the root that have nothing under them any more (``orphans``: kept and written back, as USD keeps an
    ``over`` whose prim is gone), and where each brick store can be read (``store_folders``: hash -> folder)."""

    block: dict
    base: Path | None
    weak: dict
    flat: dict = field(default_factory=dict)
    orphans: dict = field(default_factory=dict)
    store_folders: dict = field(default_factory=dict)
    rest: dict = field(default_factory=dict)
    whole: bool = False  # also the payloads that are switched off
    layers: list = field(default_factory=list)  # every file read, strongest first, for describe_composition


def _brick_hashes(parts: dict) -> list[str]:
    out = []
    for b in parts.get("bricks", []):
        if isinstance(b.get("store"), str):
            out.append(b["store"])
        out += [h for _f, h in b.get("frames", []) if isinstance(h, str)]
    for n in (parts.get("graph") or {}).get("nodes", {}).values():
        if n.get("type") == "sculpt_layer":
            from ..sculpt.layer import stored_hashes

            out += list(stored_hashes((n.get("params") or {}).get("gens")))
    return out


def _empty() -> dict:
    return {"graph": {"nodes": {}, "links": []}, "bricks": []}


def layer(data: dict, path: Path) -> tuple[dict, dict | None]:
    """``normalize``, with the parts of a layer an earlier build saved brought up to this build's format."""
    from . import fileformat

    parts, block = normalize(data, str(path))
    if block is not None and not block.get("flat") and fileformat.version_of(data) != fileformat.FORMAT_VERSION:
        block = check_block(block)
        parts = _upgraded(parts, data, _under(data, block, path.parent, (path,), None))
    return parts, block


def _upgraded(parts: dict, data: dict, under: dict) -> dict:
    from . import fileformat

    return {k: v for k, v in fileformat.upgraded({**parts, "format": data.get("format")}, under).items() if k != "format"}


def _under(data: dict, block: dict, base: Path | None, stack: tuple, weak: dict | None) -> dict:
    """What a layer's changes are changes to, for the steps that convert them: ``weak``, or in a file of an earlier format
    also the payloads that are switched off (where one can't be read, its changes wait: upgrade.SAVED)."""
    from . import fileformat

    if weak is not None and fileformat.version_of(data) == fileformat.FORMAT_VERSION:
        return weak
    try:
        return _compose_arcs(block, base, stack, Composition(block={}, base=None, weak={}, whole=True))
    except ComposeError:
        return weak if weak is not None else _compose_arcs(block, base, stack, Composition(block={}, base=None, weak={}))


def _compose_file(path: Path, stack: tuple, comp: Composition) -> dict:
    if path in stack:
        raise ComposeError(f"layers loop: {' -> '.join(p.name for p in (*stack, path))}")
    if len(stack) >= MAX_DEPTH:
        raise ComposeError(f"layers are nested more than {MAX_DEPTH} deep")
    data = _read(path)
    parts, block = normalize(data, str(path))
    comp.layers.append(str(path))
    folder = path.with_name(path.name + ".bricks")
    for h in _brick_hashes(parts):
        comp.store_folders.setdefault(h, folder)
    if block is None:
        return parts
    block = check_block(block)
    weak = _compose_arcs(block, path.parent, (*stack, path), comp)
    if block.get("flat"):
        return parts
    flat, _orph = over(weak, _upgraded(parts, data, _under(data, block, path.parent, (*stack, path), weak)))
    return flat


def _compose_arcs(block: dict, base: Path | None, stack: tuple, comp: Composition) -> dict:
    """What a layer's arcs say, without its own opinions: payloads, then references, then sublayers (weakest
    first), each stronger one merged over the last."""
    out = _empty()
    refs = block.get("references", [])
    for want_payload in (True, False):
        for r in refs:
            if r.get("payload", False) != want_payload or (want_payload and not r.get("loaded", True) and not comp.whole):
                continue
            parts = _compose_file(_resolve(r["asset"], base), stack, comp)
            out = merge(out, _place(_namespace(parts, r["name"]), r))
    for s in reversed(block.get("sublayers", [])):
        out = merge(out, _compose_file(_resolve(s, base), stack, comp))
    return out


def _complete_node(n) -> bool:
    return isinstance(n, dict) and isinstance(n.get("type"), str)


def _dangling_deletes(own: dict, weak: dict) -> dict:
    """The deletes in ``own`` whose target ``weak`` does not hold: kept as orphans so they apply again when it
    comes back (a payload loaded again, a reference put back)."""
    out: dict = {}
    wn = (weak.get("graph") or {}).get("nodes", {})
    for nid, n in ((own.get("graph") or {}).get("nodes") or {}).items():
        if isinstance(n, dict) and n.get(DELETE) is True and nid not in wn:
            out.setdefault("graph", {}).setdefault("nodes", {})[nid] = {DELETE: True}
    wl = {_key_of(("graph", "links"), e) for e in (weak.get("graph") or {}).get("links", [])}
    for e in (own.get("graph") or {}).get("links", []) or ():
        if e.get(DELETE) and _key_of(("graph", "links"), e) not in wl:
            out.setdefault("graph", {}).setdefault("links", []).append(dict(e))
    wb = {b.get("name") for b in weak.get("bricks", [])}
    for b in own.get("bricks", []) or ():
        if b.get(DELETE) and b.get("name") not in wb:
            out.setdefault("bricks", []).append(dict(b))
    return out


def over(weak: dict, own: dict) -> tuple[dict, dict]:
    """``own``'s opinions over ``weak``: the flat result and the orphans (opinions with nothing under them)."""
    from . import fileformat, upgrade

    own = upgrade.run(own, fileformat.FORMAT_VERSION, fileformat.FORMAT_VERSION, weak)  # what waited for something that is back
    flat, orphans = split_orphans(merge(weak, own))
    dangling = _dangling_deletes(own, weak)
    return flat, _union(orphans, dangling) if dangling else orphans


def _with(orphans: dict, own: dict) -> dict:
    """``own`` over the changes that wait for something gone; one of those is dropped where ``own`` has a whole node by that name."""
    nodes = (own.get("graph") or {}).get("nodes") or {}
    if any(_complete_node(nodes.get(k)) for k in (orphans.get("graph") or {}).get("nodes") or {}):
        g = orphans["graph"]
        orphans = {**orphans, "graph": {**g, "nodes": {k: n for k, n in g["nodes"].items() if not _complete_node(nodes.get(k))}}}
    return merge(orphans, own)


def _union(a: dict, b: dict) -> dict:
    """Both sets of opinions, kept as written (``$delete`` markers included): dicts by key, lists joined."""
    out = copy.deepcopy(a)
    for k, v in b.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict) and not v.get(DELETE):
            out[k] = _union(out[k], v)
        elif k in out and isinstance(out[k], list) and isinstance(v, list):
            out[k] = out[k] + [x for x in v if x not in out[k]]
        else:
            out[k] = copy.deepcopy(v)
    return out


def split_orphans(merged: dict) -> tuple[dict, dict]:
    """Opinions with nothing under them (a node override whose node is gone, a wire to a missing node, a brick
    override without a store) are taken out of the flat result and returned on their own."""
    flat = copy.deepcopy(merged)
    orphans: dict = {}
    g = flat.get("graph") or {}
    nodes = g.get("nodes", {})
    bad = [nid for nid, n in nodes.items() if not _complete_node(n)]
    if bad:
        orphans.setdefault("graph", {})["nodes"] = {nid: nodes.pop(nid) for nid in bad}
    links = g.get("links", [])
    keep = [e for e in links if e.get("from") in nodes and e.get("to") in nodes]
    if len(keep) != len(links):
        orphans.setdefault("graph", {})["links"] = [e for e in links if e not in keep]
        g["links"] = keep
    nets = g.get("nets") or {}
    for nid, n in nodes.items():
        if n.get("net") is not None and n["net"] not in nets:
            n.pop("net")  # its subnet came from a layer that is gone: the node shows at the top level
    bricks = flat.get("bricks", [])
    okb = [b for b in bricks if isinstance(b.get("store"), str)]
    if len(okb) != len(bricks):
        orphans["bricks"] = [b for b in bricks if b not in okb]
        flat["bricks"] = okb
    return flat, orphans


def compose(scene_dict: dict, path: str | Path | None) -> Composition:
    """Compose a scene whose ``compose`` block names its arcs: ``flat`` is what the app works on. A layer file
    holds only its opinions over its arcs; a scene dict marked ``"flat": true`` (the app's own copy: undo steps,
    the autosave, ``describe_scene``) already holds the composed result and is taken as it is. ``rest`` is what else the
    scene dict holds (its cloth, characters...), in this build's format like all of the result."""
    from . import fileformat

    block = check_block(scene_dict.get("compose") or {})
    base = Path(path).parent if path is not None else None
    comp = Composition(block=block, base=base, weak={})
    stack = (Path(path),) if path is not None else ()
    comp.weak = _compose_arcs(block, base, stack, comp)
    scene_dict = fileformat.upgraded(scene_dict, _under(scene_dict, block, base, stack, comp.weak))
    comp.rest = {k: v for k, v in scene_dict.items() if k not in COMPOSED and k != "compose"}
    own = {k: _plain(scene_dict[k]) for k in COMPOSED if k in scene_dict}
    if block.get("flat"):
        comp.flat = own
        comp.orphans = block.get("orphans") or {}
    else:
        comp.flat, comp.orphans = over(comp.weak, own)
    return comp


def rebase(flat: dict, old: Composition | None, new: Composition) -> dict:
    """The scene's own opinions (``flat`` minus ``old``'s weak layers) put over ``new``'s weak layers: what the
    scene becomes when its arcs change (a reference added, a payload loaded). Orphans that now have something
    under them come back."""
    own = diff({k: flat.get(k) for k in COMPOSED if k in flat}, old.weak if old else _empty()) or {}
    if old is None:  # a plain scene getting its first arcs: its untouched defaults are not opinions
        from .scene import Scene

        fresh = Scene().to_dict()
        for k in ("settings", "render"):
            if k in own:
                d = diff(own[k], _plain(fresh[k]))
                if d is None:
                    own.pop(k)
                else:
                    own[k] = d
    orphans = (old.block.get("orphans") or old.orphans) if old else None
    if orphans:
        own = _with(orphans, own)
    new.flat, new.orphans = over(new.weak, own)
    return new.flat


def sparse(flat: dict, comp: Composition, to: str | Path) -> dict:
    """The file a composed scene saves as: its own opinions over its arcs, with paths relative to ``to``."""
    parts = {k: _plain(flat[k]) for k in COMPOSED if k in flat}
    own = diff(parts, comp.weak) or {}
    orphans = comp.block.get("orphans") or comp.orphans
    if orphans:
        own = _with(orphans, own)
    return {**own, "compose": relative_block(comp.block, Path(to).parent)}


def relative_block(block: dict, base: Path) -> dict:
    def rel(p: str) -> str:
        q = Path(p)
        if not q.is_absolute():
            return p
        try:
            return Path(os.path.relpath(q, base)).as_posix()
        except ValueError:  # another drive on Windows
            return str(q)

    out = {"sublayers": [rel(s) for s in block.get("sublayers", [])],
           "references": [{**r, "asset": rel(r["asset"])} for r in block.get("references", [])]}
    return out


def absolute_block(block: dict, base: Path | None) -> dict:
    """The block with every path made absolute against ``base`` (the scene file's folder), as the app holds it."""
    block = check_block(block)
    return {**block, "flat": True,
            "sublayers": [str(_resolve(s, base)) for s in block["sublayers"]],
            "references": [{**r, "asset": str(_resolve(r["asset"], base))} for r in block["references"]]}


def held(frames: list, frame: float):
    """The sample held at ``frame`` in ``[[frame, value], ...]`` sorted: the last at or before it, else the
    first (USD's held interpolation, used for brick store sequences)."""
    out = frames[0][1]
    for f, v in frames:
        if f <= frame:
            out = v
        else:
            break
    return out
