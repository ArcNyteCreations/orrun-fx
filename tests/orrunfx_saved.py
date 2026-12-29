# SPDX-License-Identifier: GPL-3.0-or-later
"""What a saved scene can hold, written down (docs/SCENE_FORMAT.md "Scenes keep opening").

``tests/data/scenes/saved/shape.jsonl`` lists it for this build: node types with their sockets and settings, the fields of
the scene's objects, render options, object settings, and which versions of the files beside a scene are read. When a
change takes something of it away, scenes that use it would not open any more: test_saved_scenes.py then fails until the
scene format is raised and a step converts them. ``gone.jsonl`` keeps what was taken away, to test those steps with.

After adding something:   python tests/orrunfx_saved.py"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

SAVED = Path(__file__).parent / "data" / "scenes" / "saved"
SHAPE, GONE = SAVED / "shape.jsonl", SAVED / "gone.jsonl"
# where in a scene each class lies that isn't in one of its lists of objects
WHERE: dict[str, tuple] = {
    "Settings": ("settings",), "RenderSettings": ("render",), "Tank": ("tank",), "MetalSheet": ("metal_sheets", 0), "Attachment": ("attachments", 0),
    "Joint": ("joints", 0), "Panel": ("garments", 0, "panels", 0), "Seam": ("garments", 0, "seams", 0), "Fastener": ("garments", 0, "fasteners", 0),
    "Fray": ("garments", 0, "frays", 0), "Tack": ("garments", 0, "tacks", 0), "Keyframe": ("animated_boxes", 0, "keys", 0),
    "PoseKey": ("characters", 0, "keys", 0), "Scene": (), "Look": ("lighting",), "Light": ("lighting", "lights", 0), "World": ("lighting", "world"),
    "Material": ("lighting", "floor"), "Backdrop": ("lighting", "backdrop"), "Atmosphere": ("lighting", "atmosphere"),
    "Blocker": ("lighting", "blockers", 0), "Night": ("lighting", "night"), "Moon": ("lighting", "night", "moons", 0),
}  # fmt: skip


def classes() -> dict[str, Any]:
    from orrunfx import look
    from orrunfx.scene import scene as S

    out = {c.__name__: c for c in S.Scene()._lists()}
    return out | {n: getattr(S, n, None) or getattr(look, n) for n in WHERE}


def where(cls: str) -> tuple:
    from orrunfx.scene.scene import Scene

    if cls in WHERE:
        return WHERE[cls]
    s = Scene()
    lists = {id(v): f.name for f in fields(s) if isinstance(v := getattr(s, f.name), list)}
    return next((lists[id(v)], 0) for c, v in s._lists().items() if c.__name__ == cls)


def setting(spec) -> dict:
    """What a setting (a ParamSpec) takes: only what differs from a plain number without limits."""
    kind = "text" if spec.text else "yes/no" if spec.toggle else "choice" if spec.choices else "whole" if spec.integer else "number"
    d: dict[str, Any] = {"is": kind + (" x3" if spec.vector and kind in ("whole", "number") else "")}
    if kind == "choice":
        d["choices"] = list(spec.choices)
    elif kind == "text":
        d["most"] = spec.max_len
    elif kind != "yes/no":
        d |= {k: v for k, v in (("least", spec.min), ("most", spec.max)) if math.isfinite(v)}
    return d


def shape() -> dict[tuple[str, str], dict]:
    """{(part, name): what it holds} for this build."""
    from orrunfx.assembly import spec as assembly
    from orrunfx.character import body_look, face, pattern
    from orrunfx.character.core import conventions
    from orrunfx.cloth import outfit_file
    from orrunfx.core import assets, nodegraph as G, params, render_options, view_options
    from orrunfx.core.commands import Engine  # noqa: F401 - registers every node
    from orrunfx.library import store
    from orrunfx.rig import part
    from orrunfx.scene import object_props
    from orrunfx.story import model
    from orrunfx.unified import genstore

    out: dict[tuple[str, str], dict] = {}
    for k, t in G.NODE_TYPES.items():
        if not k.startswith((assets.PREFIX, "test_")):  # a person's own, or a test's
            out["node", k] = {"in": {s.name: s.type for s in t.inputs}, "out": {s.name: s.type for s in t.outputs},
                              "settings": {p: setting(s) for p, s in t.params.items()}}
    for k, c in classes().items():
        out["class", k] = {"fields": sorted(f.name for f in fields(c))}
    for k, specs in params.SPECS.items():
        out["object", k] = {"settings": {p: setting(s) for p, s in specs.items()}}
    out["render", "options"] = {"settings": {k: setting(o.spec) for k, o in render_options.OPTIONS.items()}}
    out["render", "fields"] = {"settings": {k: setting(o.spec) for k, o in render_options.FIELDS.items()}}
    out["render", "viewing"] = {"settings": {k: setting(o.spec) for k, o in view_options.OPTIONS.items()}}
    out["render", "looks"] = {"views": list(render_options.VIEWS), "displays": list(render_options.DISPLAYS)}
    out["props", "object"] = {"settings": {p.key: {"is": p.kind, **({"choices": list(p.options)} if p.options else {}), "least": p.lo, "most": p.hi}
                                           for p in object_props.COMMON}}  # fmt: skip
    # the files a scene names or keeps beside it have versions of their own: the ones this build reads
    out["files", "versions"] = {
        "brick store": list(genstore.READS), "character": list(conventions.READABLE_FORMAT_VERSIONS), "body look": list(range(1, body_look.VERSION + 1)),
        "face": [face.VERSION], "stone pattern": [pattern.VERSION], "rig part": [part.VERSION], "parts": [assembly.VERSION],
        "outfit": list(range(1, outfit_file.VERSION + 1)), "node asset": list(range(1, assets.FORMAT_VERSION + 1)),
        "library": list(range(1, store.FORMAT_VERSION + 1)), "story": list(range(1, model.FORMAT_VERSION + 1)),
    }  # fmt: skip
    return {k: json.loads(json.dumps(v)) for k, v in out.items()}


def lost(had: Any, has: Any, at: str = "") -> list[str]:
    """What ``had`` allows and ``has`` does not, in words."""
    if isinstance(had, dict) and isinstance(has, dict):
        if "is" in had:
            out = [] if had["is"] == has["is"] else [f"{at} was {had['is']}, is {has['is']}"]
            for k, less in (("least", lambda a, b: b > a), ("most", lambda a, b: b < a)):
                a, b = had.get(k, -math.inf if k == "least" else math.inf), has.get(k, -math.inf if k == "least" else math.inf)
                out += [f"{at} went {'down' if k == 'least' else 'up'} to {a:g}, now {b:g}"] if less(a, b) else []
            return out + lost(had.get("choices", []), has.get("choices", []), at)
        return [x for k, v in had.items() for x in (lost(v, has[k], f"{at} {k}".strip()) if k in has else [f"{at} {k} is gone".strip()])]
    if isinstance(had, list) and isinstance(has, list):
        return [f"{at} {x} is gone" for x in had if x not in has]
    return [] if had == has else [f"{at} was {had}, is {has}"]


def values(s: dict) -> list:
    """Values that reach every corner of a setting: each choice, the least and the most."""
    kind, _, three = s["is"].partition(" ")
    if kind in ("whole", "number"):
        got = [s.get("least", -1), s.get("most", 1)]
        got = [int(v) if kind == "whole" else float(v) for v in got]
        return [[v] * 3 for v in got] if three else got
    return {"choice": s.get("choices", []), "text": [""], "yes/no": [False, True]}.get(kind, [])


def holders(row: dict) -> list[Any]:
    """Scenes of the format of a row of gone.jsonl that hold what was taken away."""
    had, name = row["had"], row["name"]
    if row["part"] == "node":
        ps = {k: values(s) for k, s in had["settings"].items()}
        links: Any = [{"from": "it", "out": o, "to": "other", "in": "x"} for o in had["out"]] + [{"from": "other", "out": "x", "to": "it", "in": i} for i in had["in"]]
        most = max([1, *(len(v) for v in ps.values())])
        return [{"graph": {"nodes": {"it": {"type": name, "version": 1, "params": {k: v[i % len(v)] for k, v in ps.items() if v}}}, "links": links}}
                for i in range(most)]  # fmt: skip
    if row["part"] == "class":
        d: Any = {f: None for f in had["fields"]}
        for at in reversed(where(name)):
            d = [d] if at == 0 else {at: d}
        return [d]
    if row["part"] == "render" and "settings" in had:
        part = {"options": ("render", "options"), "viewing": ("render", "viewing"), "fields": ("render",)}[name]
        out = []
        for k, s in had["settings"].items():
            for v in values(s):
                d = {k: v}
                for at in reversed(part):
                    d = {at: d}
                out.append(d)
        return out
    if row["part"] == "props":
        return [{"graph": {"nodes": {}, "links": [], "props": {"it": {k: v}}}} for k, s in had["settings"].items() if "choices" in s for v in s["choices"]] + [
            {"graph": {"nodes": {}, "links": [], "props": {"it": {k: None for k in had["settings"]}}}}]
    return []  # limits of an object's settings and versions of files: their own tests


def unknown(d: dict) -> list[str]:
    """What scene ``d`` (from ``holders``, brought up to this build) still holds that this build doesn't know."""
    from orrunfx.core import nodegraph as G, render_options, view_options
    from orrunfx.scene import object_props

    out = []
    g = d.get("graph") or {}
    for k, n in (g.get("nodes") or {}).items():
        t = G.NODE_TYPES.get(n["type"])
        if t is None:
            out.append(f"node type {n['type']}")
            continue
        for p, v in n["params"].items():
            if p not in t.params:
                out.append(f"{t.name}.{p}")
                continue
            try:
                t.params[p].check(p, v)
            except ValueError as e:
                out.append(f"{t.name}: {e}")
        for e in g["links"]:
            if e["from"] == k and e["out"] not in {s.name for s in t.outputs}:
                out.append(f"{t.name} output {e['out']}")
            if e["to"] == k and e["in"] not in {s.name for s in t.inputs}:
                out.append(f"{t.name} input {e['in']}")
    for p in (g.get("props") or {}).values():
        for k, v in p.items():
            q = object_props.COMMON_BY_KEY.get(k)
            if q is None or (q.options and v is not None and v not in q.options):
                out.append(f"object setting {k} = {v}")
    for part, known in (("options", render_options.OPTIONS), ("viewing", view_options.OPTIONS), ("", render_options.FIELDS)):
        r = d.get("render") or {}
        for k, v in ((r.get(part) or {}) if part else {k: v for k, v in r.items() if k in known}).items():
            try:
                known[k].spec.check(k, v)
            except (KeyError, ValueError) as e:
                out.append(f"render {part} {k}: {e}")
    for name, cls in classes().items():
        at: Any = d
        for step in where(name):
            at = at[step] if (isinstance(at, dict) and step in at) or (isinstance(at, list) and at) else None
        if isinstance(at, dict) and name != "Scene":
            out += [f"{name}.{k}" for k in at if k not in {f.name for f in fields(cls)}]
    return out + [f"scene {k}" for k in d if k != "format" and k not in {f.name for f in fields(classes()["Scene"])}]


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines()] if path.exists() else []


def recorded() -> tuple[int, dict[tuple[str, str], dict]]:
    head, *rows = read(SHAPE)
    return head["format"], {(r["part"], r["name"]): r["holds"] for r in rows}


def _line(d: dict) -> str:
    return json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n"


def main() -> int:
    from orrunfx.scene.fileformat import FORMAT_VERSION

    now = shape()
    if SHAPE.exists():
        was, had = recorded()
        gone = {k: what for k, v in had.items() if (what := lost(v, now[k], k[1]) if k in now else [f"{k[1]} is gone"])}
        if gone and was == FORMAT_VERSION:
            print("Scenes saved so far can hold what this takes away:", *(f"  {x}" for v in gone.values() for x in v), sep="\n")
            print("Raise FORMAT_VERSION (scene/fileformat.py), add the step that converts it (scene/upgrade.py) and run this again.")
            return 1
        with GONE.open("a", encoding="utf-8", newline="\n") as f:
            f.writelines(_line({"format": was, "part": k[0], "name": k[1], "lost": v, "had": had[k]}) for k, v in gone.items())
    SAVED.mkdir(parents=True, exist_ok=True)
    rows = [_line({"part": p, "name": n, "holds": v}) for (p, n), v in sorted(now.items())]
    SHAPE.write_text(_line({"format": FORMAT_VERSION}) + "".join(rows), "utf-8", newline="\n")
    print(f"wrote {SHAPE.name}: {len(rows)} rows")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
    sys.exit(main())
