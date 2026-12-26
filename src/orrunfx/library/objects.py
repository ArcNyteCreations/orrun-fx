# SPDX-License-Identifier: GPL-3.0-or-later
"""Objects of a scene as an asset: ``capture`` reads them into plain data, ``put`` adds that data to a scene.

An object is whatever makes it: the nodes that feed it (with their keys, paint and asset definitions), or the scene
data of a garment, strap, body or character, with the pins and joints between the parts that are saved together.
Solver settings are the shot's, not the object's: a placed object joins the scene's solver of the same kind.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np

from ..core import constraints as CN
from ..core import network_edit as NE
from ..core import nodegraph as G
from ..coupling.forces import rename_weights
from .store import LibraryError

# A placed node's own position settings (others are moved by a Transform node after them, or can't be moved).
MOVES = {"rigid_box": ("position",), "breakable": ("position", "impact"), "pyro_preset": ("position",), "gas_source": ("center",), "force": ("position",),
         **{k: ("lo", "hi") for k in ("fluid_block", "tank", "gas_domain", "mpm_domain", "mpm_body", "liquid_body")}}
MOVER = {"field": ("field_transform", "field"), "geometry": ("transform_geometry", "geometry")}
SPLIT = "."  # a preset's parts are named after it: campfire.fire


def _outs(g: G.Graph, node: str) -> dict[str, str]:
    return {s.name: s.type for s in g.type_of(node).outputs}


def _apart(g: G.Graph, node: str) -> bool:
    return g.type_of(node).category in ("solver", "output")


def _roots(engine, names: list[str]) -> tuple[list[str], list[str], list[str]]:
    """The asked for names as (nodes, scene objects, brick objects)."""
    from ..core import nets as N
    from ..core import scene_objects as SO

    scene = engine.scene
    graph = scene.graph or {"nodes": {}, "links": []}
    bricks = {b["name"] for b in scene.bricks}
    made = engine._report["makers"]
    nodes, held, stores = [], [], []
    for n in dict.fromkeys(names):
        if n in bricks:
            stores.append(n)
        elif (end := SO.end_of(graph, n)) is not None:  # an object: with every step up to its last
            nodes.append(end)
        elif n in graph["nodes"]:
            nodes.append(n)
        elif n in N.nets(graph):
            nodes += sorted(N.inside(graph, n))
        elif n in scene.object_names():
            if engine._in_scene(scene.find(n)):
                held.append(n)
            elif made.get(n) in graph["nodes"]:
                nodes.append(made[n])
            else:
                raise LibraryError(f"{n!r} can't be saved: no node makes it")
        else:
            raise LibraryError(f"nothing in the scene is called {n!r}")
    return list(dict.fromkeys(nodes)), held, stores


def _closure(g: G.Graph, nodes: list[str], made: dict[str, str]) -> list[str]:
    """``nodes``, everything that feeds them, the modifiers their objects go through, and what they ride on."""
    todo, keep = list(nodes), {}
    while todo:
        k = todo.pop()
        if k in keep or k not in g.nodes or _apart(g, k):
            continue
        keep[k] = True
        todo += [e["from"] for e in g.links if e["to"] == k]
        ride = g.nodes[k]["params"].get("attach_to")
        if isinstance(ride, str) and ride:
            todo.append(made.get(ride, ride))
        model = g.nodes[k]["params"].get("model") if g.nodes[k]["type"] in ("liquid_body", "mpm_body", "gas_source") else None  # what a water takes its shape from
        if isinstance(model, str) and model:
            todo.append(model)
        if not todo:  # a modifier fed only by what is saved belongs to it (a merge with other objects does not)
            for e in g.links:
                to = e["to"]
                if (e["from"] in keep and to not in keep and not _apart(g, to)
                        and _outs(g, e["from"]).get(e["out"]) == "objects"
                        and all(x["from"] in keep for x in g.links if x["to"] == to)):
                    todo.append(to)
    return [k for k in g.nodes if k in keep]


def _solvers(g: G.Graph, node: str, out: str) -> set[tuple[str, str]]:
    """The solver inputs a node's objects reach: {(solver kind, input)}."""
    found, todo, seen = set(), [(node, out)], set()
    while todo:
        k, o = todo.pop()
        for e in g.links:
            if e["from"] != k or e["out"] != o:
                continue
            t = g.type_of(e["to"])
            if t.category == "solver":
                found.add((g.nodes[e["to"]]["type"].removesuffix("_solver"), e["in"]))
            elif t.category != "output" and e["to"] not in seen:
                seen.add(e["to"])
                todo += [(e["to"], s.name) for s in t.outputs if s.type == "objects"]
    return found


def _definitions(graph: dict, nodes: dict) -> list[dict]:
    """The node asset definitions the nodes use, and those these use inside."""
    have = graph.get("assets") or {}
    out, todo = {}, [(n["type"], str(n.get("version", 1))) for n in nodes.values()]
    while todo:
        key = todo.pop()
        d = have.get(key[0], {}).get(key[1])
        if d is None or key in out:
            continue
        out[key] = copy.deepcopy(d)
        text = json.dumps(d)
        todo += [(t, v) for t, vs in have.items() if t != key[0] and json.dumps(t) in text for v in vs]
    return list(out.values())


def _belongs(name: str, to: set[str]) -> bool:
    return name in to or name.split(SPLIT)[0] in to


def _bounds(engine, g: G.Graph, names: set[str], ends: list[str]) -> list | None:
    boxes = [(p.lo, p.hi) for p in engine._map_proxies() if p.name in names]
    for k in ends:
        kinds = _outs(g, k).values()
        try:
            if "field" in kinds:
                f = engine.field(k)
                b = f.bounds() if f is not None else None
            elif "geometry" in kinds:
                pts = np.asarray(engine.geometry(k).P, float).reshape(-1, 3)
                b = (pts.min(0), pts.max(0)) if len(pts) else None
            else:
                b = None
        except Exception:  # noqa: BLE001 - a node that does not cook now has no size; the rest still has
            b = None
        if b is not None:
            boxes.append(b)
    boxes = [b for b in boxes if np.all(np.isfinite(np.asarray(b, float)))]
    if not boxes:
        return None
    return [np.min([np.asarray(b[0], float) for b in boxes], 0).tolist(),
            np.max([np.asarray(b[1], float) for b in boxes], 0).tolist()]


def capture(engine, names: list[str], files: Path) -> tuple[dict, list[str]]:
    """The payload of ``names`` (objects, nodes, subnets or brick objects) and notes on what could not come along.
    Brick stores are written into ``files``; paths of other files are still the real ones."""
    nodes, held, stores = _roots(engine, names)
    scene, notes = engine.scene, []
    graph: dict[str, Any] = scene.graph or {"nodes": {}, "links": []}
    g = G.Graph(graph)
    made = engine._report["makers"]
    keep = _closure(g, nodes, made)
    if nodes and not keep:
        raise LibraryError("a solver or the Output is not an object; choose what feeds it")
    data: dict[str, Any] = {"kind": "object"}
    objects = {n for n, k in made.items() if k in keep} | set(held)
    ends = [k for k in keep if not any(e["from"] == k and e["to"] in keep for e in graph["links"])]
    if keep:
        clip = NE.copy_nodes(graph, keep)
        for n in clip["nodes"].values():
            if n["type"] == "sculpt_layer":  # kept brick stores belong to the scene file; the strokes make them again
                n["params"]["gens"] = ""
        data["clip"] = clip
        data["solvers"] = [[k, s.name, kind, into] for k in ends for s in g.type_of(k).outputs if s.type == "objects"
                           for kind, into in sorted(_solvers(g, k, s.name))]
        data["assets"] = _definitions(graph, clip["nodes"])
        shown = graph.get("display")
        data["show"] = shown if shown in keep else next(
            (k for k in [*nodes, *ends] if k in ends and set(_outs(g, k).values()) & set(MOVER)), None)
    if held:
        from ..cloth.closures import as_shut

        d = {**scene.to_dict(), "garments": [asdict(as_shut(x)) for x in scene.garments]}  # a timed front is laid again by put
        for sewn in d["garments"]:
            for c in sewn["closures"]:
                c.pop("snaps", None)
        lists = {f.name for f in fields(scene)}
        want = set(held)
        data["scene"] = {k: [o for o in v if isinstance(o, dict) and o.get("name") in want] for k, v in d.items()
                         if k in lists and isinstance(v, list) and k not in ("bricks", "markers", "attachments", "joints")}
        data["scene"] = {k: v for k, v in data["scene"].items() if v}
        pins = [a for a in d["attachments"] if a["object"] in want]
        data["scene"]["attachments"] = [a for a in pins if a["target"] == "world" or a["target"] in objects]
        notes += [f"the pin from {a['object']} to {a['target']} is not saved ({a['target']} is not part of the asset)"
                  for a in pins if a not in data["scene"]["attachments"]]
    joints = [j for j in scene.to_dict()["joints"] if j["a"].split("/")[0] in objects
              and (j["b"].split("/")[0] in objects or j["b"] in ("", "world"))] if scene.joints else []
    if joints:
        data["joints"] = joints
    if stores:
        from ..unified import genstore

        data["bricks"] = []
        for b in scene.bricks:
            if b["name"] in stores:
                data["bricks"].append(copy.deepcopy(b))
                for h in {b["store"], *(h for _f, h in b.get("frames") or ())}:
                    genstore.save(engine._gens[h], files / "bricks")
    props = {k: v for k, v in dict(graph.get("props") or {}).items() if _belongs(k, objects | set(keep))}
    if props:
        data["props"] = copy.deepcopy(props)
        keys = {p: ch for p, ch in ((scene.anim or {}).get("channels") or {}).items()
                if p.startswith(CN.OWNER) and p[len(CN.OWNER):].split("/")[0] in props}  # fmt: skip
        if keys:
            data["constraint_keys"] = copy.deepcopy(keys)
        on = {n for k, p in props.items() if p.get("parent") or p.get("parent_later") or p.get("parent_inverse") or p.get("constraints")
              for n in (k, p.get("parent"), *(c.get("target") for c in p.get("constraints") or ()), *(r.get("parent") for r in p.get("parent_later") or ()))}
        recs = {k: copy.deepcopy(r) for k, r in (graph.get("objects") or {}).items() if k in on and r.get("node") in keep}
        if recs:  # what hangs on something, and what it hangs on, are known by these
            data["records"] = recs
    data["roots"] = [n for n in dict.fromkeys(names)]
    box = _bounds(engine, g, objects | set(stores), ends)
    if box:
        data["bounds"] = box
    return data, notes


# -- placing -------------------------------------------------------------------------------------------------------
def _shift_keys(node: dict, param: str, by: list[float]) -> None:
    from ..anim.keys import value

    for i, axis in enumerate("xyz"):
        for k in node.get("anim", {}).get(f"{param}.{axis}", []):
            v = value(k) + by[i]
            if isinstance(k, dict):
                k["v"] = v
            else:
                k[1] = v


def _plus(p, by):
    return [float(a) + b for a, b in zip(p, by, strict=True)]


def _move_scene(kind: str, o: dict, by: list[float]) -> None:
    """Move one scene object's data (scene.scene's dataclasses as JSON)."""
    if kind == "garments":
        for p in o.get("panels", []):
            p["position"] = _plus(p.get("position") or (0, 0, 0), by)
            if p.get("spine"):
                p["spine"] = [[s[0], *_plus(s[1:4], by)] for s in p["spine"]]
            if p.get("path"):
                p["path"] = [[q[0] + by[0], q[1] + by[1]] for q in p["path"]]
            if p.get("rings"):
                p["rings"] = [[r[0], r[1] + by[0], r[2] + by[1], *r[3:]] for r in p["rings"]]
        return
    if kind == "straps":
        for k in ("start", "end"):
            o[k] = _plus(o[k], by)
        o["path"] = [_plus(q, by) for q in o.get("path") or ()]
        return
    if "position" in o:
        o["position"] = _plus(o["position"] or (0, 0, 0), by)
    if kind in ("hardware", "animated_boxes"):
        for k in o.get("keys", []):
            k["position"] = _plus(k["position"], by)
    if kind == "breakables" and o.get("impact"):
        o["impact"] = _plus(o["impact"], by)


def _new_name(name: str, names: dict[str, str]) -> str:
    """``name`` after the renames, also for a part (``campfire.fire``) and a joint's body (``arm/bone``)."""
    for cut in ("", "/", SPLIT):
        head, sep, tail = name.partition(cut) if cut else (name, "", "")
        if head in names:
            return names[head] + sep + tail
    return name


def _rehang(p: dict, names: dict[str, str], by) -> None:
    """What an object of the asset hangs on, after the renames and the move ``by``; when that did not come along it lets go."""
    from ..core.attach import KEYS, rigid

    if p.get("constraints"):  # they look at the copy of what came along; at nothing when it did not
        p["constraints"] = [{**c, "target": "" if _new_name(c["target"], names) == c["target"] and c["target"] not in names else _new_name(c["target"], names)}
                            if c.get("target") else c for c in p["constraints"]]  # fmt: skip
    rows = [p, *(p.get("parent_later") or ())]
    if any(r.get("parent") and _new_name(r["parent"], names) == r["parent"] and r["parent"] not in names for r in rows):
        for k in KEYS:
            p.pop(k, None)
        return
    if p.get("parent_later"):
        p["parent_later"] = [dict(r) for r in p["parent_later"]]
    there, back = rigid(np.asarray(by, float)), rigid(-np.asarray(by, float))
    for r in [p, *(p.get("parent_later") or ())]:
        offset = np.array(r["parent_inverse"], float).reshape(4, 4) if r.get("parent_inverse") else np.eye(4)
        if r.get("parent"):  # its parent was moved as well as itself: once is enough
            r["parent"] = _new_name(r["parent"], names)
            offset = offset @ back
        elif r.get("parent_inverse"):
            offset = there @ offset @ back
        else:
            continue
        r["parent_inverse"] = [] if np.allclose(offset, np.eye(4), atol=1e-12) else [float(v) for v in offset.reshape(-1)]
        if not r["parent_inverse"]:
            r.pop("parent_inverse")


def _move_nodes(g: G.Graph, new: list[str], by: list[float], show: str) -> dict[tuple[str, str], str]:
    """Move pasted nodes. Where objects leave the asset, a plain source moves by its own position; anything after it (a
    scale, an array, an expression on the position) gets a Transform at the end, so the offset is not scaled or copied.
    A field or geometry gets its Transform where it is shown (``show``), leaves the asset or becomes hair.
    Returns {(node, output): the Transform that now stands for it}."""
    after: dict[tuple[str, str], str] = {}
    fresh = set(new)

    def wrap(type_: str, k: str, out: str, into: str) -> str:
        x, y = g.nodes[k]["pos"]
        t = after[k, out] = g.add_node(type_, g.unique_id(f"{k}_place"), {"translate": list(by)}, pos=[x + 220.0, y])
        g.connect(k, out, t, into)
        return t

    for k in new:
        for out, kind in _outs(g, k).items():
            uses = [e for e in g.links if e["from"] == k and e["out"] == out]
            if kind == "objects" and not uses:
                n = g.nodes[k]
                moves = MOVES.get(n["type"], ())
                if n["type"] in ("gas_source", "force", "liquid_body") and n["params"].get("attach_to"):
                    continue  # its place is measured from the body it rides on, which moves
                if n["type"] == "hair_object":
                    continue  # its fibres and body are moved before it
                if not moves or any(c.split(".")[0] in moves for c in (*n.get("expr", {}), *n.get("curves", {}))):
                    wrap("transform", k, out, "objects")
                    continue
                for p in moves:
                    g.set_param(k, p, _plus(n["params"][p], by))
                    _shift_keys(g.edit_node(k), p, by)
            elif kind in MOVER:
                hair = [e for e in uses if e["to"] in fresh and g.nodes[e["to"]]["type"] == "hair_object"]
                if uses and not hair and k != show:
                    continue
                t = wrap(MOVER[kind][0], k, out, MOVER[kind][1])
                for e in hair:
                    g.data["links"] = [q for q in g.links if q is not e]
                    g.connect(t, MOVER[kind][1], e["to"], e["in"], e.get("mode"))
    return after


def moved_store(gen, by: list[float]):
    """The same bricks with their grid's corner moved."""
    if not any(by):
        return gen
    levels = [[(cid, gen.chunk_bytes(lv, i)) for i, (cid, _d) in enumerate(gen.chunk_list(lv))]
              for lv in range(gen.levels)]
    return type(gen).from_chunks(_plus(gen.origin, by), gen.cell, gen.band, gen.lipschitz, bool(gen.dense_top),
                                 list(gen.top0), list(gen.top), gen.edge_angle, levels)


def offset(data: dict, position: list[float] | None) -> list[float]:
    """How far a placed copy moves so that the middle of its underside sits at ``position``."""
    box = data.get("bounds")
    if position is None:
        return [0.0, 0.0, 0.0]
    if not box:
        return [float(x) for x in position]
    lo, hi = box
    return [float(position[0]) - (lo[0] + hi[0]) / 2, float(position[1]) - (lo[1] + hi[1]) / 2,
            float(position[2]) - lo[2]]


def _free(taken: set[str], name: str) -> str:
    new = NE._fresh(taken, name)
    taken.add(new)
    return new


def put(engine, data: dict, by: list[float], files: Path, note_use: Callable[[G.Graph, list[str]], None]) -> dict:
    """Add a payload to the engine's scene, moved ``by``. ``note_use(graph, names)`` records where the copies came
    from. Returns {"names": {saved name: new name}, "notes"}. The caller makes it one undo step."""
    from ..cloth.closures import set_times
    from ..core import assets as AS
    from ..core.commands import CommandError
    from ..scene.scene import Scene

    notes: list[str] = []
    scene = engine.scene
    for d in data.get("assets") or ():
        try:
            AS.register(d)
        except AS.AssetError as e:
            raise CommandError(str(e)) from None
    taken = set(scene.object_names()) | {b["name"] for b in scene.bricks} | set((scene.graph or {}).get("nodes", {}))
    names: dict[str, str] = {}
    still = not any(abs(x) > 1e-9 for x in by)
    held = copy.deepcopy(data.get("scene") or {})
    for kind, rows in held.items():
        if kind != "attachments":
            for o in rows:
                names[o["name"]] = _free(taken, o["name"])
    for b in data.get("bricks") or ():
        names[b["name"]] = _free(taken, b["name"])
    moved: dict[tuple[str, str], str] = {}

    def change(g: G.Graph) -> None:
        for d in data.get("assets") or ():
            g.store_asset(d)
        clip = data.get("clip")
        if clip:
            clip = copy.deepcopy(clip)
            clip.pop("display", None)
            renamed = {}  # a node named like an object of the scene that no node has would clash when it cooks
            for k in clip["nodes"]:
                if NE._fresh(taken, k) != k:
                    renamed[k] = _free(taken, k)
            clip = _rename_clip(clip, renamed)
            got = NE.paste_nodes(g, clip)
            back = {v: k for k, v in renamed.items()}
            names.update({back.get(k, k): v for k, v in got.items()})
            for k in got.values():
                for p, v in list(g.nodes[k]["params"].items()):
                    if (p in ("attach_to", "weld") or p == "model" and g.nodes[k]["type"] in ("liquid_body", "mpm_body", "gas_source")) and isinstance(v, str) and v:
                        g.set_param(k, p, _new_name(v, names))
                    elif p == "weights" and v and g.nodes[k]["type"] == "force":
                        g.set_param(k, p, rename_weights(v, lambda x: _new_name(x, names)))
                    elif p == "pulls" and v:
                        g.set_param(k, p, ", ".join(_new_name(x.strip(), names) for x in v.split(",") if x.strip()))
            if not still:
                moved.update(_move_nodes(g, list(got.values()), by, names.get(data.get("show") or "", "")))
            for k, out, kind, into in data.get("solvers") or ():
                if f"{kind}_solver" in G.NODE_TYPES:
                    t = moved.get((names[k], out))
                    g.connect(t or names[k], "objects" if t else out, engine._ensure_solver(g, kind), into)
            show = data.get("show")
            if show in names:
                k = names[show]
                g.data["display"] = next((t for (n, o), t in moved.items() if n == k and _outs(g, k)[o] in MOVER), k)
        from ..core import scene_objects as SO

        for k, r in (data.get("records") or {}).items():
            node = names.get(r["node"])
            if node is None:
                continue
            node = next((t for (n, _o), t in moved.items() if n == node), node)
            names.setdefault(k, _free(taken, k))
            SO.put(g.data, names[k], **{**r, "node": node, "label": SO.fresh_label(g.data, r.get("label") or k)})
        props = {_new_name(k, names): v for k, v in (data.get("props") or {}).items()}
        props = copy.deepcopy(props)
        for p in props.values():
            _rehang(p, names, [0.0] * 3 if still else by)
        if props:
            g.data["props"] = {**(g.data.get("props") or {}), **copy.deepcopy(props)}
        note_use(g, [names[n] for n in data.get("roots") or () if n in names] or list(names.values())[:1])

    engine._edit("place", change)
    if data.get("constraint_keys"):
        st: dict[str, Any] = dict(engine.scene.anim or {"channels": {}, "layers": []})
        new = {}
        for p, ch in data["constraint_keys"].items():
            who, _, rest = p[len(CN.OWNER) :].partition("/")
            new[f"{CN.OWNER}{_new_name(who, names)}/{rest}"] = copy.deepcopy(ch)
        engine.scene.anim = {**st, "channels": {**(st.get("channels") or {}), **new}}
    if held or data.get("joints") or data.get("bricks"):
        engine._checkpoint("place")
        scene = engine.scene
        for kind, rows in held.items():
            for o in rows:
                if kind == "attachments":
                    o["object"], o["target"] = _new_name(o["object"], names), _new_name(o["target"], names)
                    if o.get("path"):
                        o["path"] = [[q[0], *_plus(q[1:4], by)] for q in o["path"]]
                    continue
                o["name"] = names[o["name"]]
                if kind == "snaps":
                    o["a"], o["b"] = _new_name(o["a"], names), _new_name(o["b"], names)
                _move_scene(kind, o, by)
        joints = copy.deepcopy(data.get("joints") or [])
        used = {j.name for j in scene.joints}
        for j in joints:
            j["name"] = _free(used, j["name"])
            j["a"], j["b"] = _new_name(j["a"], names), _new_name(j["b"], names)
            if j.get("point"):
                j["point"] = _plus(j["point"], by)
        extra = Scene.from_dict({**held, "joints": joints})
        for o in extra.objects():
            scene.add(o)
        scene.attachments += extra.attachments
        for g in extra.garments:
            for c in list(g.closures):
                if c.get("opens") or c.get("closes"):
                    set_times(scene, g.name, c["name"], c.get("opens"), c.get("closes"), c.get("first", "top"))
        scene.joints = [*scene.joints, *extra.joints]
        _put_bricks(engine, data, names, by, files)
        engine._invalidate()
    return {"names": names, "notes": notes}


def _put_bricks(engine, data: dict, names: dict[str, str], by: list[float], files: Path) -> None:
    from ..unified import genstore
    from ..unified.gen import remember

    if not data.get("bricks"):
        return
    got: dict[str, str] = {}

    def store(h: str) -> str:
        if h not in got:
            gen = moved_store(genstore.load(files / "bricks", h), by)
            got[h] = gen.hash()
            engine._gens.setdefault(got[h], gen)
            remember(gen)
        return got[h]

    for b in data["bricks"]:
        row = {**b, "name": names[b["name"]], "store": store(b["store"])}
        if b.get("frames"):
            row["frames"] = [[f, store(h)] for f, h in b["frames"]]
        engine.scene.bricks = [*engine.scene.bricks, row]
    engine._trim_undo()


def _rename_clip(clip: dict, names: dict[str, str]) -> dict:
    if not names:
        return clip
    out = {**clip, "nodes": {names.get(k, k): n for k, n in clip["nodes"].items()},
           "links": [{**e, "from": names.get(e["from"], e["from"]), "to": names.get(e["to"], e["to"])}
                     for e in clip["links"]]}
    if clip.get("boxes"):
        out["boxes"] = [{**b, "nodes": [names.get(k, k) for k in b["nodes"]]} for b in clip["boxes"]]
    return out
