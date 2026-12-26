# SPDX-License-Identifier: GPL-3.0-or-later
"""A paint stack as nodes, and back (core/paint_layer_nodes.py has the nodes).

``read`` gives a Field Paint's layers as the data every ``paint_*`` command and the Paint box work on, each layer, mask
and source with the ``node`` that makes it. ``write`` changes the nodes so that they make a changed stack: it keeps the
nodes that still fit (their wires, places, keys and expressions with them), sets only what differs, adds what is new and
removes what nothing uses any more. So a layer row and its node are one thing, whichever side is edited.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np

from ..core import nets as N
from ..core import paint_layer_nodes as L
from ..core.nodegraph import Ctx, GraphError, type_for

NODE = "node"
COL, ROW = 260.0, 62.0  # editor units between new nodes


# -- without the nodes' names --------------------------------------------------------------------------------------------
def plain(layers) -> list:
    """The layers without the names of the nodes that made them: what is painted, hashed and compared."""
    return [_plain_layer(d) for d in layers]


def _plain_layer(d: dict) -> dict:
    out = {k: v for k, v in d.items() if k != NODE}
    if "masks" in out:
        out["masks"] = [plain_mask(m) for m in out["masks"]]
    if isinstance(out.get("layers"), (list, tuple)):
        out["layers"] = plain(out["layers"])
    if isinstance(out.get("channels"), dict):
        out["channels"] = {c: plain_source(s) for c, s in out["channels"].items()}
    return out


def plain_mask(m: dict) -> dict:
    if not isinstance(m, dict):
        return m
    out = {k: v for k, v in m.items() if k != NODE}
    if out.get("kind") == "texture" and isinstance(out.get("params"), dict):
        out["params"] = {**out["params"], "source": plain_source(out["params"].get("source"))}
    return out


def plain_source(s):
    if not isinstance(s, dict):
        return s
    out = {k: v for k, v in s.items() if k != NODE}
    if isinstance(out.get("tex"), dict):
        t = {k: plain_source(v) if k in ("a", "b", "factor") else v for k, v in out["tex"].items()}
        if "masks" in t:
            t["masks"] = [plain_mask(m) for m in t["masks"]]
        out["tex"] = t
    return out


def _text(v) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"))


# -- reading -------------------------------------------------------------------------------------------------------------
class _Reader:
    """What each paint node of a graph (its data) puts on its wire, from the settings as they stand (no keys)."""

    def __init__(self, data: dict):
        self.nodes = data["nodes"]
        self.into: dict[tuple[str, str], tuple[str, str]] = {}
        for e in data["links"]:
            self.into[e["to"], e["in"]] = (e["from"], e["out"])
        self.memo: dict[str, dict] = {}

    def value(self, nid: str) -> dict:
        got = self.memo.get(nid)
        if got is None:
            t = type_for(self.nodes[nid])
            inputs = {s.name: self.at(nid, s.name) for s in t.inputs}
            got = self.memo[nid] = t.cook(Ctx(nid), inputs, self.nodes[nid]["params"])
        return got

    def at(self, nid: str, name: str):
        src = self.into.get((nid, name))
        if src is None or type_for(self.nodes[src[0]]).category != "paint":
            return None
        return self.value(src[0])[src[1]]

    def upstream(self, nid: str, names=("layers",)) -> set[str]:
        """The paint nodes that feed ``nid`` through ``names``, all the way up."""
        out: set[str] = set()
        todo = [self.into[nid, n][0] for n in names if (nid, n) in self.into]
        while todo:
            k = todo.pop()
            if k in out or type_for(self.nodes[k]).category != "paint":
                continue
            out.add(k)
            todo += [self.into[k, s.name][0] for s in type_for(self.nodes[k]).inputs if (k, s.name) in self.into]
        return out


def upstream(data: dict, host: str) -> set[str]:
    """The paint nodes that feed Field Paint ``host``."""
    return _Reader(data).upstream(host)


def read(data: dict, host: str) -> list:
    """The layers of Field Paint ``host`` in graph ``data``, bottom first (a fresh copy)."""
    n = data["nodes"][host]
    under = json.loads(n["params"].get("stack") or "[]")
    if n.get("version", 1) < 2:
        return under
    return [*under, *json.loads(json.dumps(_Reader(data).at(host, "layers") or ()))]


# -- data -> a node's settings ---------------------------------------------------------------------------------------------
def _only(d: dict, *keys) -> bool:
    return all(k in keys for k in d)


def _num(v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError
    return float(v)


def _three(v) -> list[float]:
    if isinstance(v, (list, tuple)):
        if len(v) != 3:
            raise ValueError
        return [_num(x) for x in v]
    return [_num(v)] * 3


def _own(d: dict, defaults: dict, keys) -> dict:
    """Settings ``keys`` out of ``d``, each as its default's kind; ValueError when ``d`` holds anything else."""
    if not _only(d, *keys):
        raise ValueError
    out = {}
    for k in keys:
        v, was = d.get(k, defaults[k]), defaults[k]
        if isinstance(was, tuple):
            if not isinstance(v, (list, tuple)):
                raise ValueError
            out[k] = _three(v)
        elif isinstance(was, (bool, str)):
            if type(v) is not type(was):
                raise ValueError
            out[k] = v
        elif isinstance(was, int):
            if _num(v) != int(v):
                raise ValueError
            out[k] = int(v)
        else:
            out[k] = _num(v)
    return out


def _defaults(name: str) -> dict:
    from ..core.nodegraph import NODE_TYPES

    return NODE_TYPES[name].defaults


def mask_node(m: dict) -> tuple[str, dict]:
    """(node type, settings) that make mask ``m``; Mask Data for what has no settings of its own."""
    m = plain_mask(m)
    if m.get("values", 0) is None:  # the paint core writes the field out when it is empty
        del m["values"]
    try:
        return _mask_node(m)
    except (ValueError, TypeError, KeyError, StopIteration):
        return "mask_data", {"data": _text({k: v for k, v in m.items() if k != "enabled"}), "enabled": bool(m.get("enabled", True))}


def _mask_node(m: dict) -> tuple[str, dict]:
    if not _only(m, "kind", "params", "op", "lo", "hi", "contrast", "invert", "opacity", "enabled"):
        raise ValueError
    kind, q = m["kind"], dict(m.get("params", {}))
    gen = q.pop("type") if kind == "generator" else ""
    name = next(k for k, (kd, g, _p) in L.MASK_NODES.items() if kd == kind and g == gen)
    d = _defaults(name)
    p: dict[str, Any] = {"op": m.get("op", "multiply"), "invert": bool(m.get("invert", False)),
                         "strength": _num(m.get("opacity", 1.0)), "enabled": bool(m.get("enabled", True))}
    if gen:
        if any(k in m for k in ("lo", "hi", "contrast")):
            raise ValueError
    else:
        p.update(lo=_num(m.get("lo", 0.0)), hi=_num(m.get("hi", 1.0)), contrast=_num(m.get("contrast", 0.0)))
    if name == "mask_flood":
        p.update(anchor=_dump(q.pop("anchor", {})), frames=str(q.pop("frames", "")))
        p.update(_own(q, d, ("point", "by", "angle")))
    elif name in ("mask_gradient", "mask_height"):
        if name == "mask_gradient":
            p["fade"] = _num(q.pop("contrast", 0.0))
        ends = [q.pop(k, None) for k in ("start", "end")]
        if (ends[0] is None) != (ends[1] is None):
            raise ValueError
        p["auto"] = ends[0] is None
        if not p["auto"]:
            p["start"], p["end"] = (_num(x) for x in ends)
        p.update(_own(q, d, ("axis",)))
    elif name == "mask_region":
        p["falloff"] = _num(q.pop("falloff", 0.0))
        if "radius" in q:
            p.update(shape="ball", **_own(q, d, ("center", "radius")))
        else:
            if not _only(q, "min", "max"):
                raise ValueError
            lo, hi = _three(q["min"]), _three(q["max"])
            c, h = [(a + b) / 2 for a, b in zip(lo, hi, strict=True)], [(b - a) / 2 for a, b in zip(lo, hi, strict=True)]
            if [a - b for a, b in zip(c, h, strict=True)] != lo or [a + b for a, b in zip(c, h, strict=True)] != hi:
                raise ValueError  # the halves don't give these corners back to the last digit
            p.update(shape="box", center=c, half=h)
    elif name == "mask_filter":
        p.update(filter_params(q))
    elif name == "mask_texture":
        if not _only(q, "source"):
            raise ValueError
    else:
        p.update(_own(q, d, L.MASK_NODES[name][2]))
    return name, p


def tex_node(s: dict) -> tuple[str, dict, dict]:
    """(node type, settings, {input: source or masks}) that make source ``s``; Texture Data for the rest."""
    try:
        return _tex_node({k: v for k, v in s.items() if k != NODE})
    except (ValueError, TypeError, KeyError, StopIteration):
        return "tex_data", {"data": _text(plain_source(s))}, {}


def _lohi(s: dict) -> dict:
    return {"low": _three(s.get("lo", 0.0)), "high": _three(s.get("hi", 1.0))}


def _tex_node(s: dict) -> tuple[str, dict, dict]:
    if "tex" in s:
        if not _only(s, "tex"):
            raise ValueError
        t = dict(s["tex"])
        op = t.pop("op")
        kids = {k: t.pop(k) for k in ("a", "b", "factor") if isinstance(t.get(k), dict)}
        if op == "mask":
            if not _only(t, "masks"):
                raise ValueError
            return "tex_mask", {}, {"mask": t["masks"]}
        if op == "math":
            t["op"] = t.pop("do")
        name = "tex_" + op
        d = _defaults(name)
        return name, _own(t, d, tuple(k for k in d if k in t)), kids
    if "value" in s and _only(s, "value"):
        return "tex_value", {"value": _three(s["value"])}, {}
    if "noise" in s and _only(s, "noise", "lo", "hi"):
        return "tex_noise", {**_own(s["noise"], _defaults("tex_noise"), ("scale", "octaves", "roughness", "seed")), **_lohi(s)}, {}
    if "bump" in s and _only(s, "bump"):
        return "tex_bump", _own(s["bump"], _defaults("tex_bump"), ("scale", "octaves", "strength", "seed")), {}
    if "grooves" in s and _only(s, "grooves", "lo", "hi", "strength"):
        g = s["grooves"]
        d = dict(_defaults("tex_grooves"))
        if g.get("pattern", "linear") in ("turned", "milled"):
            d["axis"] = (0.0, 0.0, 1.0)
        if g.get("pattern", "linear") != "milled":
            d["radius"] = 0.004
        keys = tuple(k for k in L._GROOVE)
        return "tex_grooves", {**_own(g, d, keys), **_lohi(s), "strength": _num(s.get("strength", 0.1))}, {}
    if "triplanar" in s and _only(s, "triplanar", "lo", "hi", "strength", "directx"):
        d = _defaults("tex_image")
        return "tex_image", {**_own(s["triplanar"], d, ("image", "scale", "sharpness", "offset")), "low": _num(s.get("lo", 0.0)),
                             "high": _num(s.get("hi", 1.0)), "strength": _num(s.get("strength", 1.0)),
                             "directx": bool(s.get("directx", False))}, {}
    raise ValueError


def filter_params(spec: dict) -> dict:
    """A filter's settings (paint.filters) as the Filter nodes have them."""
    from .filters import DEFAULTS

    q, op = {k: v for k, v in spec.items() if k != "channels"}, spec["op"]
    q.pop("op")
    if not _only(q, *DEFAULTS[op]):
        raise ValueError
    return {"filter": op, **{v: q.get(k, DEFAULTS[op][k]) for k, v in L.FILTERS[op].items()}}


def path_params(d: dict) -> dict | None:
    """A path layer as the Paint Path node's settings; None when it has more than a path has (it is strokes then)."""
    st = d.get("strokes", [])
    if len(st) != 1 or "path" not in st[0] or d.get("blend"):
        return None
    s = dict(st[0])
    try:
        q, ch, dflt = s.pop("path"), s.pop("channels", {}), _defaults("paint_path")
        if s.pop("snap", False) is not True or not _only(ch, *L.PATH_CHANNELS):
            return None
        p = {"points": _dump(q["points"]), "tip": s.pop("tip", "round"), "frames": d.get("frames") or "",
             **_own({k: v for k, v in q.items() if k != "points"}, {**dflt, "hardness": 0.5}, ("closed", "smooth", "radius", "hardness", "flow", "spacing"))}
        for c in L.PATH_CHANNELS:
            p[f"set_{c}"] = c in ch
            if c in ch:
                p[L.value_param(c)] = _three(ch[c]) if L.CHANNELS[c][1] else _num(ch[c])
        return {**p, "more": _dump(s)}
    except (ValueError, TypeError, KeyError):
        return None


# -- writing -------------------------------------------------------------------------------------------------------------
class _Writer:
    def __init__(self, g, host: str):
        self.g, self.host = g, host
        self.was = _Reader(g.data)  # its values are cooked before anything changes
        self.old = self.was.upstream(host)
        for k in self.old:
            self.was.value(k)
        self.used: dict[str, str] = {}  # node -> what it makes now, with what feeds it (a second user must want the same)
        self.net: str | None = None
        self.at = [0.0, 0.0]

    # -- nodes
    def subnet(self) -> str:
        """The subnet the host's paint nodes live in (made with the first one)."""
        if self.net is None:
            for k in self.old:
                if self.g.nodes[k].get(N.KEY):
                    self.net = self.g.nodes[k][N.KEY]
                    return self.net
            base = N.unique(self.g.data, f"{self.host}_layers")
            rec: dict = {"label": "Paint layers", "pos": [self.g.nodes[self.host]["pos"][0] - 0.5 * COL,
                                                          self.g.nodes[self.host]["pos"][1] + ROW]}
            parent = self.g.nodes[self.host].get(N.KEY)
            if parent:
                rec[N.KEY] = parent
            N.editable(self.g)[base] = rec
            self.net = base
        return self.net

    def node(self, want: str | None, kind: str, params: dict, name: str) -> str:
        """Node ``want`` with these settings when it is there, of this type and not taken; else a new one."""
        g = self.g
        if want in g.nodes and want not in self.used and want in self.old and g.nodes[want]["type"] == kind:
            have = g.nodes[want]["params"]
            for k, v in params.items():
                if have[k] != v:
                    g.set_param(want, k, v)
            return str(want)
        nid = g.add_node(kind, g.unique_id(name), params, pos=list(self.at))
        self.at[1] += ROW
        g.edit_node(nid)[N.KEY] = self.subnet()
        return nid

    def first(self, nid: str) -> str:
        """What texture or mask node ``nid`` made before this write (a mask: its own part of the chain)."""
        out = self.was.value(nid)
        return _text(plain_source(out["texture"]) if "texture" in out else plain_mask(out["mask"][-1]))

    def first_key(self, nid: str) -> str:
        if "texture" in self.was.value(nid):
            return self.first(nid)
        return f"{self.was.into.get((nid, 'mask'), (None,))[0]}|{self.first(nid)}"

    def wire(self, nid: str, name: str, src: str | None, out: str) -> None:
        have = self.was.into.get((nid, name))
        if have == ((src, out) if src else None):
            return
        if src is not None:
            self.g.connect(src, out, nid, name)
        elif have is not None:
            self.g.disconnect(have[0], have[1], nid, name)

    # -- the parts of a stack
    def layers(self, items: list) -> str | None:
        below = None
        for d in items:
            nid = self.layer(d)
            self.wire(nid, "layers", below, "layers")
            below = nid
        return below

    def layer(self, d: dict) -> str:
        kind = d.get("kind", "fill")
        self.at = [self.at[0] + COL, 0.0]
        p = {"name": str(d.get("name", {"fill": "Layer", "folder": "Folder"}.get(kind, "Layer")))[:256],
             "enabled": bool(d.get("enabled", True)), "opacity": float(d.get("opacity", 1.0)), "meta": _dump(d.get("meta", {}))}
        want = d.get(NODE)
        wires: dict[str, Any] = {}
        if kind != "fill" and want in self.old and want not in self.used and self.own(self.was.value(want)["layers"][-1]) == self.own(d):
            nid = str(want)  # as it was
        elif kind == "folder":
            nid = self.node(want, "paint_folder", p, "folder")
        elif kind == "filter":
            on = d["filter"].get("channels", ("albedo", "roughness", "metal"))
            nid = self.node(want, "paint_filter", {**p, **filter_params(d["filter"]), **{f"on_{c}": c in on for c in L.CHANNELS}}, "filter")
        elif kind == "paint" and d.get("path") and (q := path_params(d)) is not None:
            nid = self.node(want, "paint_path", {**p, **q}, "path")
        elif kind == "paint":
            p.update(strokes=json.dumps(d.get("strokes", []), separators=(",", ":")), frames=d.get("frames") or "")
            p.update(self.blend(want, d, [c for s in d.get("strokes", []) for c in s.get("channels", {})]))
            nid = self.node(want, "paint_strokes", p, "paint")
        else:
            chans = d.get("channels", {})
            p.update(self.blend(want, d, list(chans)))
            for ch, (_l, vec, *_r) in L.CHANNELS.items():
                spec = chans.get(ch)
                v = self.value(ch, vec, spec)
                p[f"set_{ch}"] = v is not None
                if v is not None:
                    p[L.value_param(ch)] = v
                elif spec is not None:
                    wires[ch] = spec
            nid = self.node(want, "paint_fill", p, "fill")
        self.used[nid] = ""
        mine = self.at
        self.at = [mine[0] - 0.5 * COL, ROW]
        if kind == "folder":
            self.wire(nid, "inside", self.layers(list(d.get("layers", []))), "layers")
        elif kind == "fill":
            for ch in L.CHANNELS:
                self.wire(nid, ch, self.texture(wires[ch], ch) if ch in wires else None, "texture")
        self.wire(nid, "mask", self.masks(d.get("masks", [])), "mask")
        self.at = [max(mine[0], self.at[0]), 0.0]
        return nid

    @staticmethod
    def own(d: dict) -> dict:
        """A layer without what other nodes put into it."""
        return {k: v for k, v in d.items() if k not in (NODE, "masks", "layers")}

    def value(self, ch: str, vec: bool, spec) -> Any:
        """A channel's plain value for the Fill Layer's own setting, or None: it needs a texture node."""
        if not isinstance(spec, dict) or set(spec) != {"value"}:
            return None
        v = spec["value"]
        try:
            v = _three(v) if vec and isinstance(v, (list, tuple)) else _num(v) if not vec else None
            if v is not None:
                L._CH[L.value_param(ch)].check(ch, v)
        except (ValueError, TypeError):
            return None
        return v

    def blend(self, want, d: dict, chans: list) -> dict:
        b = d.get("blend") or {}
        have = self.g.nodes[want]["params"] if want in self.g.nodes and "blends" in self.g.nodes[want]["params"] else None
        if have is not None:  # as the node says it now, when that still gives the same
            all_ = {c: have["blend"] for c in chans} if have["blend"] != "auto" else {}
            if {**all_, **json.loads(have["blends"] or "{}")} == b:
                return {"blend": have["blend"], "blends": have["blends"]}
        modes = set(b.values())
        if chans and set(b) == set(chans) and len(modes) == 1:
            return {"blend": next(iter(modes)), "blends": "{}"}
        return {"blend": "auto", "blends": _dump(b)}

    def masks(self, items: list) -> str | None:
        prev = None
        for m in items:
            key = f"{prev}|{_text(plain_mask(m))}"
            want = m.get(NODE)
            if want in self.used and self.used[want] == key:
                prev = want  # one mask on two layers
                continue
            if want in self.old and want not in self.used and self.first(want) == _text(plain_mask(m)):
                kind, p, nid = self.g.nodes[want]["type"], {}, str(want)  # as it was, whatever kind of node says it
            else:
                kind, p = mask_node(m)
                nid = self.node(want, kind, p, kind)
            self.used[nid] = key
            if kind == "mask_texture":
                src = (m.get("params") or {}).get("source")
                blank = src == {"value": 1.0}
                self.wire(nid, "texture", None if blank or src is None else self.texture(src), "texture")
            self.wire(nid, "mask", prev, "mask")
            prev = nid
        return prev

    def texture(self, s: dict, name: str = "") -> str:
        key = _text(plain_source(s))
        want = s.get(NODE)
        if want in self.used and self.used[want] == key:
            return str(want)
        if want in self.old and self.first(want) == key:
            ups = [want, *self.was.upstream(want, [x.name for x in type_for(self.was.nodes[want]).inputs])]
            keys = {u: self.first_key(u) for u in ups}
            if all(self.used.get(u, k) == k for u, k in keys.items()):  # as it was, and nothing under it changed
                self.used.update(keys)
                return str(want)
        kind, p, kids = tex_node(s)
        nid = self.node(want, kind, p, kind)
        self.used[nid] = key
        for i in [x.name for x in self.g.type_of(nid).inputs]:
            k = kids.get(i)
            if i == "mask":
                self.wire(nid, i, self.masks(k or []), "mask")
            elif k is None or (NODE not in k and set(k) == {"value"} and k == self.unwired(nid, i)):
                self.wire(nid, i, None, "texture")
            else:
                self.wire(nid, i, self.texture(k), "texture")
        return nid

    def unwired(self, nid: str, name: str) -> dict | None:
        """What a texture node reads from input ``name`` with nothing wired into it."""
        t = self.g.type_of(nid)
        got = t.cook(Ctx(nid), {x.name: None for x in t.inputs}, self.g.nodes[nid]["params"])["texture"]
        return got.get("tex", {}).get(name)

    def finish(self, top: str | None) -> None:
        g = self.g
        self.wire(self.host, "layers", top, "layers")
        gone = self.old - set(self.used)
        while True:  # a node something else reads stays, and so does what feeds it
            kept = {e["from"] for e in g.links if e["from"] in gone and e["to"] not in gone}
            if not kept:
                break
            gone -= kept
        for k in gone:
            g.remove_node(k)
        if self.net is None:
            self.net = next((g.nodes[k][N.KEY] for k in self.used if g.nodes[k].get(N.KEY)), None)


def _dump(v) -> str:
    return json.dumps(v, separators=(",", ":"))


def write(g, host: str, stack: list) -> None:
    """Make the nodes wired into Field Paint ``host`` (version 2) of Graph ``g`` give ``stack``."""
    if g.nodes[host].get("version", 1) < 2:
        raise GraphError(f"{host!r} keeps its layers as data (version 1); turn them into nodes first")
    if _changes_others(g, host, stack):
        stack = _own_copies(g, host, stack)
    _write(g, host, stack)


def _others(g, host: str) -> list[str]:
    """The other Field Paint nodes that some of ``host``'s paint nodes feed too."""
    r = _Reader(g.data)
    mine = r.upstream(host)
    return [k for k, n in g.nodes.items() if k != host and n["type"] == "field_paint" and r.upstream(k) & mine]


def _changes_others(g, host: str, stack: list) -> bool:
    """Whether writing ``stack`` would change what another object shows, through nodes they share."""
    from ..core.nodegraph import Graph

    others = _others(g, host)
    if not others:
        return False
    was = {k: plain(read(g.data, k)) for k in others}
    trial = Graph(copy.deepcopy(g.data))
    _write(trial, host, stack)
    return any(plain(read(trial.data, k)) != was[k] for k in others)


def _own_copies(g, host: str, stack: list) -> list:
    """Give ``host`` nodes of its own in place of those it shares with other objects; ``stack`` with their names."""
    r = _Reader(g.data)
    theirs = set().union(*(r.upstream(k) for k in _others(g, host)))
    mine = r.upstream(host)
    new: dict[str, str] = {}
    for k in sorted(mine & theirs):
        n = g.nodes[k]
        new[k] = g.add_node(n["type"], g.unique_id(k), copy.deepcopy(n["params"]), pos=[n["pos"][0], n["pos"][1] + 2 * ROW])
        g.edit_node(new[k]).update({x: copy.deepcopy(n[x]) for x in (N.KEY, "anim", "expr", "curves", "flags") if x in n})
    for e in [dict(x) for x in g.links]:
        if e["from"] not in new:
            continue
        if e["to"] in new:
            g.connect(new[e["from"]], e["out"], new[e["to"]], e["in"])
        elif e["to"] in mine or e["to"] == host:
            g.connect(new[e["from"]], e["out"], e["to"], e["in"])

    def named(v):
        if isinstance(v, dict):
            return {k: new.get(x, x) if k == NODE and isinstance(x, str) else named(x) for k, x in v.items()}
        return [named(x) for x in v] if isinstance(v, (list, tuple)) else v

    return named(stack)


def _write(g, host: str, stack: list) -> None:
    w = _Writer(g, host)
    if stack:
        w.at = [-COL, 0.0]
    top = w.layers(stack)
    w.finish(top)
    if g.nodes[host]["params"].get("stack") not in ("", "[]"):
        g.set_param(host, "stack", "[]")


def shown(layers: list, show: str, node: str) -> list:
    """What Field Paint's ``show`` paints instead of the whole stack: ``layer``: the layer node ``node`` alone (in its
    folders); ``mask``: where it shows, white on black. The whole stack when it isn't there."""

    def find(items):
        for d in items:
            if d.get(NODE) == node:
                return [d]
            if d.get("kind") == "folder" and (got := find(d.get("layers") or [])):
                return [d, *got]
        return None

    way = find(layers) if show != "picture" else None
    if not way:
        return layers
    top = {**way[-1], "enabled": True}
    if show == "mask":
        top = {"name": "Mask", "channels": {"albedo": {"value": 0.8}}, "masks": top.get("masks") or []}
    for f in reversed(way[:-1]):
        top = {**f, "enabled": True, "layers": [top], **({"opacity": 1.0} if show == "mask" else {})}
    if show != "mask":
        return [top]
    flat = {"albedo": 0.0, "roughness": 1.0, "metal": 0.0, "specular": 0.0, "coat": 0.0, "opacity": 1.0, "emission": [0.0] * 3}
    return [{"name": "Black", "channels": {c: {"value": v} for c, v in flat.items()}}, top]


def same(a: list, b: list) -> bool:
    """Two stacks that paint the same: defaults written out or not, one number or three equal ones."""
    return _norm(plain(a)) == _norm(plain(b))


def _norm(v):
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    return round(float(v), 12) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else v
