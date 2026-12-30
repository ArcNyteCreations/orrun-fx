# SPDX-License-Identifier: GPL-3.0-or-later
"""Assets: a network of nodes packaged as one reusable node, like a Houdini Digital Asset.

An asset has a type name (``asset.<name>``), a label, help text, a version, the inner network, its inputs
(wired to sockets inside), its outputs (taken from sockets inside) and promoted parameters (inner
parameters shown on the asset node). It is stored three ways, all the same JSON:

- inside the scene that uses it (``graph["assets"][type][version]``), so a scene always opens on its own;
- as a ``.orrunasset`` file in the asset library (``library_dir()``), to share between scenes and people;
- registered as a node type for this session, so it shows in the Add menu and cooks like any node.

Versions follow the node-version rules (docs/SCENE_FORMAT.md): saving changes under the same name makes the
next version; nodes made from an older version keep it until upgraded. Promoted parameters with the same
name carry over on upgrade. See docs/ASSETS.md.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from ..folders import app_dir
from ..scene import fileformat as SF
from ..scene import upgrade as UP
from . import nodegraph as G

PREFIX = "asset."
FORMAT = "orrun-asset"
FORMAT_VERSION = 1
SUFFIX = ".orrunasset"
INSIDE = ("geometry", "attribute", "modify", "asset", "value", "text", "material")  # node categories an asset may hold


def may_hold(t) -> bool:
    """Whether a node type can be inside an asset: it only makes something out of its inputs and settings."""
    return (t.category in INSIDE or t.name.startswith("volume_")) and not t.makes

MAX_BYTES = 32 * 2**20


class AssetError(ValueError):
    pass


def type_name(name: str) -> str:
    """``"Rock scatter"`` -> ``"asset.rock_scatter"``."""
    if not isinstance(name, str):
        raise AssetError("an asset name is text")
    s = re.sub(r"[^a-z0-9]+", "_", name.strip().lower().removeprefix(PREFIX)).strip("_")
    if not s or not s[0].isalpha() or len(s) > 64:
        raise AssetError(f"asset name {name!r}: use letters, digits and spaces, starting with a letter (64 at most)")
    return PREFIX + s


def is_asset(type_name_: str) -> bool:
    return isinstance(type_name_, str) and type_name_.startswith(PREFIX)


def library_dir() -> Path:
    """Where shared assets live: ORRUNFX_ASSET_DIR, else the user's app data folder (never a synced folder)."""
    env = os.environ.get("ORRUNFX_ASSET_DIR")
    if env:
        return Path(env)
    if sys.platform == "win32":
        return app_dir(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "assets"
    return app_dir(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "assets"


def digest(defn: dict) -> str:
    return hashlib.sha1(json.dumps(defn, sort_keys=True).encode()).hexdigest()


# -- making a definition from nodes ------------------------------------------------------------------
def collapse(graph: G.Graph, node_ids: list[str], name: str, label: str | None = None, help: str = "",
             promote: list | None = None, version: int = 1) -> tuple[dict, dict]:
    """A definition from some nodes of ``graph``, and how to wire its node in their place:
    ({definition}, {"inputs": [[from, out, input name]], "outputs": [[output name, to, in]], "pos": [x, y]})."""
    if not isinstance(node_ids, list) or not node_ids:
        raise AssetError("choose at least one node to put in the asset")
    sel = list(dict.fromkeys(node_ids))
    for k in sel:
        t = graph.type_of(k)
        if not may_hold(t):
            raise AssetError(f"node {k!r} ({t.label}) cannot go in an asset: assets hold geometry, attribute, "
                             "modify and asset nodes (objects, solvers and the Output stay in the scene)")
    tname = type_name(name)
    inner_types = {graph.nodes[k]["type"] for k in sel}
    if tname in inner_types:
        raise AssetError(f"{tname} cannot contain itself")
    inside = set(sel)
    nodes = {k: copy.deepcopy(graph.nodes[k]) for k in sel}
    for n in nodes.values():
        n.pop("flags", None)
        n.pop("net", None)  # subnets inside the selection flatten: an asset holds one network
    links = [copy.deepcopy(e) for e in graph.links if e["from"] in inside and e["to"] in inside]
    if any(e.get("mode") for e in graph.links if (e["from"] in inside) != (e["to"] in inside)):
        raise AssetError("a coupling wire crosses the edge of the selection; keep coupled nodes together")
    names: set[str] = set()

    def unique(base: str) -> str:
        n, i = base, 2
        while n in names:
            n, i = f"{base}{i}", i + 1
        names.add(n)
        return n

    inputs, wire_in = [], []
    sources: dict[tuple[str, str], dict] = {}
    for e in graph.links:
        if e["to"] in inside and e["from"] not in inside:
            src = (e["from"], e["out"])
            if src not in sources:
                sock = graph.type_of(e["to"]).input(e["in"])
                sources[src] = {"name": unique(e["in"]), "type": sock.type, "to": []}
                inputs.append(sources[src])
                wire_in.append([e["from"], e["out"], sources[src]["name"]])
            sources[src]["to"].append([e["to"], e["in"]])
    names.clear()
    outputs, wire_out = [], []
    made: dict[tuple[str, str], str] = {}
    for e in graph.links:
        if e["from"] in inside and e["to"] not in inside:
            src = (e["from"], e["out"])
            if src not in made:
                sock = graph.type_of(e["from"]).output(e["out"])
                made[src] = unique(e["out"])
                outputs.append({"name": made[src], "type": sock.type, "node": e["from"], "socket": e["out"]})
            wire_out.append([made[src], e["to"], e["in"]])
    if not outputs:  # nothing downstream yet: the nodes that feed nothing inside become the outputs
        fed = {e["from"] for e in links}
        for k in sel:
            if k in fed:
                continue
            for s in graph.type_of(k).outputs:
                if s.type in ("geometry", "objects"):
                    outputs.append({"name": unique(s.name), "type": s.type, "node": k, "socket": s.name})
    if not outputs:
        raise AssetError("the asset would have no outputs: include a node that outputs geometry or objects")
    params = _promotions(graph, sel, promote)
    defn = {"format": FORMAT, "format_version": FORMAT_VERSION, "type": tname,
            "label": (label or name).strip()[:80] or tname, "help": str(help)[:4000], "version": int(version),
            "graph": {"nodes": nodes, "links": links}, "inputs": inputs, "outputs": outputs, "params": params}
    pos = [sum(graph.nodes[k]["pos"][i] for k in sel) / len(sel) for i in (0, 1)]
    check(defn)
    return defn, {"inputs": wire_in, "outputs": wire_out, "pos": pos}


def _promotions(graph: G.Graph, sel: list[str], promote) -> list[dict]:
    """Promoted parameters. None: every parameter changed from its default (the knobs the artist touched)."""
    out: list[dict] = []
    if promote is None:
        promote = []
        for k in sel:
            t = graph.type_of(k)
            for p, v in graph.nodes[k]["params"].items():
                if G._plain(t.defaults[p]) != v or p in {c.split(".")[0] for c in graph.nodes[k].get("anim", {})}:
                    promote.append(f"{k}.{p}")
    if not isinstance(promote, list):
        raise AssetError("promote is a list like [\"scatter1.count\"] or [{\"param\": ..., \"name\": ...}]")
    seen = set()
    for item in promote:
        if isinstance(item, str):
            item = {"param": item}
        if not isinstance(item, dict) or not isinstance(item.get("param"), str) or "." not in item["param"]:
            raise AssetError(f"cannot promote {item!r}: name an inner parameter as \"node.param\"")
        node_id, _, param = item["param"].partition(".")
        if node_id not in sel:
            raise AssetError(f"cannot promote {item['param']!r}: {node_id!r} is not in the asset")
        t = graph.type_of(node_id)
        if param not in t.params:
            raise AssetError(f"cannot promote {item['param']!r}: {t.label} has no parameter {param!r}")
        name = item.get("name") or (param if param not in seen else f"{node_id}_{param}")
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name) or name in seen:
            raise AssetError(f"promoted name {name!r} must be unique, lower case letters, digits and _")
        seen.add(name)
        out.append({"name": name, "target": item["param"], "label": str(item.get("label") or t.params[param].label)[:60]})
    return out


# -- checking and registering ------------------------------------------------------------------------
def check(defn: Any) -> dict:
    """Check a definition from a file, a scene or an agent. Raises AssetError with the reason."""
    if not isinstance(defn, dict) or defn.get("format") != FORMAT:
        raise AssetError("not an Orrastra asset")
    if not isinstance(defn.get("format_version"), int) or defn["format_version"] > FORMAT_VERSION:
        raise AssetError(f"asset format {defn.get('format_version')!r} is newer than this build reads "
                         f"({FORMAT_VERSION}); update Orrastra")
    t = defn.get("type")
    if not is_asset(t) or type_name(t) != t:
        raise AssetError(f"asset type {t!r} must look like asset.name")
    v = defn.get("version")
    if not isinstance(v, int) or isinstance(v, bool) or v < 1:
        raise AssetError("asset version must be a whole number from 1")
    for key, kind in (("label", str), ("help", str), ("graph", dict), ("inputs", list), ("outputs", list),
                      ("params", list)):
        if not isinstance(defn.get(key), kind):
            raise AssetError(f"asset {t}: {key} is missing or of the wrong kind")
    inner = defn["graph"]
    if not isinstance(inner.get("nodes"), dict) or not isinstance(inner.get("links"), list):
        raise AssetError(f"asset {t}: graph needs nodes and links")
    for k, n in inner["nodes"].items():
        if not isinstance(n, dict) or n.get("type") == t:
            raise AssetError(f"asset {t}: node {k!r} is not a node (or is the asset itself)")
    data = {"nodes": copy.deepcopy(inner["nodes"]), "links": copy.deepcopy(inner["links"])}
    g = G.Graph(data)
    try:
        g.validate()
    except G.GraphError as e:
        raise AssetError(f"asset {t}: {e}") from None
    for k in g.nodes:
        tt = g.type_of(k)
        if not may_hold(tt):
            raise AssetError(f"asset {t}: {tt.label} nodes cannot be inside an asset")
    names = set()
    for i in defn["inputs"]:
        if not isinstance(i, dict) or i.get("type") not in ("geometry", "objects") or not isinstance(i.get("to"), list):
            raise AssetError(f"asset {t}: bad input {i!r}")
        for pair in i["to"]:
            if not (isinstance(pair, list) and len(pair) == 2 and pair[0] in g.nodes):
                raise AssetError(f"asset {t}: input {i.get('name')!r} feeds an unknown node {pair!r}")
            if g.type_of(pair[0]).input(pair[1]).type != i["type"]:
                raise AssetError(f"asset {t}: input {i['name']!r} is {i['type']} but {pair[0]}.{pair[1]} is not")
        names.add(_name(i, t, names, "input"))
    names = set()
    for o in defn["outputs"]:
        if not isinstance(o, dict) or o.get("node") not in g.nodes:
            raise AssetError(f"asset {t}: bad output {o!r}")
        if g.type_of(o["node"]).output(o.get("socket")).type != o.get("type"):
            raise AssetError(f"asset {t}: output {o.get('name')!r} type does not match {o['node']}.{o.get('socket')}")
        names.add(_name(o, t, names, "output"))
    if not defn["outputs"]:
        raise AssetError(f"asset {t} has no outputs")
    names = set()
    for p in defn["params"]:
        if not isinstance(p, dict) or not isinstance(p.get("target"), str) or "." not in p["target"]:
            raise AssetError(f"asset {t}: bad promoted parameter {p!r}")
        node_id, _, param = p["target"].partition(".")
        if node_id not in g.nodes or param not in g.type_of(node_id).params:
            raise AssetError(f"asset {t}: promoted {p['target']!r} names no inner parameter")
        names.add(_name(p, t, names, "parameter"))
    return defn


def _name(item, t, seen, what) -> str:
    n = item.get("name")
    if not isinstance(n, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", n) or n in seen:
        raise AssetError(f"asset {t}: {what} name {n!r} must be unique, lower case letters, digits and _")
    return n


def register(defn: dict) -> G.NodeType:
    """Make a definition a node type for this session (idempotent). The same type and version with
    different contents is refused: save changes as a new version instead."""
    check(defn)
    t, v = defn["type"], defn["version"]
    known = G.NODE_VERSIONS.get(t, {}).get(v)
    if known is not None:
        if getattr(known.cook, "asset_digest", None) != digest(defn):
            raise AssetError(f"{defn['label']} version {v} is already loaded with different contents; "
                             "save your change as a new version (or rename it)")
        return known
    inner = G.Graph({"nodes": copy.deepcopy(defn["graph"]["nodes"]), "links": copy.deepcopy(defn["graph"]["links"])})
    params, defaults = {}, {}
    for p in defn["params"]:
        node_id, _, param = p["target"].partition(".")
        spec = inner.type_of(node_id).params[param]
        params[p["name"]] = dataclasses.replace(spec, label=p["label"])
        defaults[p["name"]] = copy.deepcopy(inner.nodes[node_id]["params"][param])
    promoted = {p["target"].partition(".")[0] for p in defn["params"]}
    timed = any(inner.time_dependent(k) or inner.type_of(k).time_dependent for k in inner.nodes
                if k not in promoted or inner.nodes[k].get("anim") or inner.nodes[k].get("expr"))
    cook = _cooker(defn)
    nt = G.NodeType(t, defn["label"], "asset", "asset",
                    tuple(G.Socket(i["name"], i["type"]) for i in defn["inputs"]),
                    tuple(G.Socket(o["name"], o["type"]) for o in defn["outputs"]),
                    params, defaults, cook, defn["help"] or f"Asset {defn['label']}", version=v,
                    upgrade=_upgrader(defn), time_dependent=timed)
    G.NODE_VERSIONS.setdefault(t, {})[v] = nt
    if t not in G.NODE_TYPES or v > G.NODE_TYPES[t].version:
        G.NODE_TYPES[t] = nt
    return nt


def _upgrader(defn: dict):
    names = [p["name"] for p in defn["params"]]

    def upgrade(old: dict) -> dict:  # promoted parameters with the same name carry over; new ones get defaults
        t = G.node_type(defn["type"], defn["version"])
        return {n: old[n] if n in old else copy.deepcopy(t.defaults[n]) for n in names}

    return upgrade


def _cooker(defn: dict):
    frozen = copy.deepcopy(defn)

    def cook(ctx, inputs, p):
        data = copy.deepcopy(frozen["graph"])
        for spec in frozen["params"]:  # the asset node's value wins over anything inside
            node_id, _, param = spec["target"].partition(".")
            n = data["nodes"][node_id]
            v = p[spec["name"]]
            n["params"][param] = list(v) if isinstance(v, tuple) else v
            for key in ("anim", "expr", "curves"):
                for chan in [c for c in n.get(key, {}) if c.split(".")[0] == param]:
                    del n[key][chan]
        data |= {k: v for k, v in (("view", ctx.view), ("final", ctx.final)) if v}
        g = G.Graph(data)
        given: dict[tuple[str, str], list] = {}
        for i in frozen["inputs"]:
            val = inputs.get(i["name"])
            if val is not None:
                for node_id, sock in i["to"]:
                    given.setdefault((node_id, sock), []).append(val)
        run = G._Run(g, {}, G.Cooked(), ctx.frame, ctx.fps, given=given)
        out = {}
        try:
            for o in frozen["outputs"]:
                out[o["name"]] = run.value(o["node"])[o["socket"]]
        except G.GraphError as e:
            raise G.GraphError(f"inside {frozen['label']} ({ctx.node_id!r}): {e}") from None
        return out

    cook.asset_digest = digest(defn)
    return cook


# -- files --------------------------------------------------------------------------------------------
def file_name(defn: dict) -> str:
    return f"{defn['type'].removeprefix(PREFIX)}-v{defn['version']}{SUFFIX}"


def save_file(defn: dict, path: Path | None = None) -> Path:
    from ..scene.scene import atomic_write_text

    check(defn)
    path = Path(path) if path is not None else library_dir() / file_name(defn)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps({**defn, "scene_format": SF.FORMAT_VERSION}, indent=1, ensure_ascii=False, allow_nan=False))
    return path


def load_file(path: Path) -> dict:
    path = Path(path)
    try:
        if path.stat().st_size > MAX_BYTES:
            raise AssetError(f"{path.name} is too large to be an asset")
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise AssetError(f"could not read {path}: {e.strerror or e}") from None
    except (ValueError, RecursionError) as e:
        raise AssetError(f"{path.name} is not an asset file: {str(e)[:200]}") from None
    if isinstance(data, dict):  # its nodes are a part of a scene, saved by some build
        was = data.pop("scene_format", UP.OLDEST)
        try:
            shown = {(t, v): set(nt.params) for t, vs in list(G.NODE_VERSIONS.items()) if is_asset(t) for v, nt in list(vs.items())}
            data = UP.piece("asset", data, SF.check_piece(was), SF.FORMAT_VERSION, shown)
        except ValueError as e:
            raise AssetError(f"{path.name}: {e}") from None
    return check(data)


def library() -> list[dict]:
    """Every asset file in the library: {type, label, version, path, help}, newest versions first."""
    d = library_dir()
    out = []
    if d.is_dir():
        for p in sorted(d.glob(f"*{SUFFIX}")):
            try:
                defn = load_file(p)
            except AssetError as e:
                out.append({"path": str(p), "error": str(e)})
                continue
            out.append({"type": defn["type"], "label": defn["label"], "version": defn["version"],
                        "help": defn["help"], "path": str(p)})
    return sorted(out, key=lambda a: (a.get("type", ""), -a.get("version", 0)))
