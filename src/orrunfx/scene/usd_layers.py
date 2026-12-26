# SPDX-License-Identifier: GPL-3.0-or-later
"""A composed scene as a USD layer stack (docs/COMPOSITION.md "USD mapping").

Every Orrastra layer file becomes one ``.usda`` with the same arcs, so the composition opens in any USD tool and
composes there the same way: sublayers -> ``subLayers`` (same order, strongest first), a reference ->
``references`` on ``/World/<name>``, a payload -> ``payloads``, the reference's move and scale ->
``xformOp:translate`` / ``xformOp:scale`` (time samples kept), a node -> a prim under ``/World`` (``def`` where the
layer makes it, ``over`` where it only changes it, ``active = false`` where it deletes it), its parameters ->
``orrun:params:<name>`` attributes (keyframes -> time samples) and a brick object -> a prim whose
``orrun:store`` asset points at the store's manifest (time samples for a store sequence). ``ref:node`` ids are
nested prims, so an override of a referenced node lands on the referenced prim, as in USD.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..anim import keys as _K
from . import compose as C


def _ident(name: str) -> str:
    from pxr import Tf

    return Tf.MakeValidIdentifier(name)


def _prim_path(nid: str) -> str:
    return "/World/" + "/".join(_ident(p) for p in nid.split(C.SEP))


def _set(prim, name: str, value: Any, samples: list | None = None) -> None:
    from pxr import Sdf, Vt

    if isinstance(value, bool):
        t = Sdf.ValueTypeNames.Bool
    elif isinstance(value, int):
        t = Sdf.ValueTypeNames.Int
    elif isinstance(value, float):
        t = Sdf.ValueTypeNames.Double
    elif isinstance(value, str):
        t = Sdf.ValueTypeNames.String
    elif isinstance(value, list) and len(value) == 3 and all(isinstance(x, (int, float)) for x in value):
        t = Sdf.ValueTypeNames.Double3
        value = tuple(float(x) for x in value)
    elif isinstance(value, list) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value):
        t = Sdf.ValueTypeNames.DoubleArray
        value = Vt.DoubleArray([float(x) for x in value])
    else:
        t = Sdf.ValueTypeNames.String
        value = json.dumps(value)
    a = prim.CreateAttribute(name, t, custom=True)
    if value is not None:
        a.Set(value)
    for f, v in samples or ():
        a.Set(v, f)


def _node(stage, nid: str, n: dict) -> None:
    from pxr import Sdf

    path = Sdf.Path(_prim_path(nid))
    if n.get(C.DELETE):
        stage.OverridePrim(path).SetActive(False)
        return
    prim = stage.DefinePrim(path) if C._complete_node(n) else stage.OverridePrim(path)
    if n.get("type"):
        prim.SetCustomDataByKey("orrun:type", n["type"])
        prim.SetCustomDataByKey("orrun:version", int(n.get("version", 1)))
    prim.SetCustomDataByKey("orrun:id", nid)
    anim = n.get("anim") or {}
    for k, v in (n.get("params") or {}).items():
        if isinstance(v, dict) and v.get(C.DELETE):
            continue
        keys = anim.get(k)
        _set(prim, f"orrun:params:{_ident(k)}", v, [(_K.frame(k), _K.value(k)) for k in keys] if keys else None)
    for ch, keys in anim.items():  # vector channels ("translate.x") keep their own attribute
        if ch not in (n.get("params") or {}) and isinstance(keys, list):
            _set(prim, f"orrun:anim:{_ident(ch)}", None if not keys else float(_K.value(keys[0])),
                 [(_K.frame(k), float(_K.value(k))) for k in keys])
    for k, c in (n.get("curves") or {}).items():  # what works on the keys: as text, the time samples are the keys alone
        _set(prim, f"orrun:curves:{_ident(k)}", json.dumps(c))
    for k, e in (n.get("expr") or {}).items():
        _set(prim, f"orrun:expr:{_ident(k)}", e)


def _brick(stage, b: dict, folder: str) -> None:
    from pxr import Sdf

    path = Sdf.Path(_prim_path(b["name"]))
    if b.get(C.DELETE):
        stage.OverridePrim(path).SetActive(False)
        return
    prim = stage.DefinePrim(path) if "store" in b else stage.OverridePrim(path)
    prim.SetCustomDataByKey("orrun:kind", "bricks")

    def asset(h):
        return Sdf.AssetPath(f"{folder}/{h.split(':', 1)[1]}.json")

    a = prim.CreateAttribute("orrun:store", Sdf.ValueTypeNames.Asset, custom=True)
    if "store" in b:
        a.Set(asset(b["store"]))
    for f, h in b.get("frames", ()):
        a.Set(asset(h), float(f))


def _layer(parts: dict, block: dict | None, src: Path, out: Path, names: dict, todo: list, fps: float) -> None:
    from pxr import Gf, Sdf, Usd, UsdGeom

    # a layer on its file (not in memory), so relative arcs resolve next to it; written after the layers it names
    layer = Sdf.Layer.FindOrOpen(str(out)) if out.exists() else None
    if layer is not None:
        layer.Clear()
    else:
        layer = Sdf.Layer.CreateNew(str(out))
    stage = Usd.Stage.Open(layer)
    world = stage.DefinePrim("/World", "Xform")
    stage.SetDefaultPrim(world)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    # every layer gets the composed scene's rate: USD rescales samples of layers whose rate differs from the root's
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    root = stage.GetRootLayer()
    base = src.parent
    subs = [_name_for(C._resolve(s, base), names, todo) for s in block.get("sublayers", [])] if block else []
    if block:
        for r in block.get("references", []):
            target = _name_for(C._resolve(r["asset"], base), names, todo)
            prim = stage.DefinePrim(f"/World/{_ident(r['name'])}", "Xform")
            prim.SetCustomDataByKey("orrun:reference", r["name"])
            arcs = prim.GetPayloads() if r.get("payload") else prim.GetReferences()
            (arcs.AddPayload if r.get("payload") else arcs.AddReference)(f"./{target}", Sdf.Path("/World"))
            x = UsdGeom.Xformable(prim)
            if r.get("translate"):
                op = x.AddTranslateOp()
                for f, v in r["translate"]:
                    op.Set(Gf.Vec3d(*v), f)
            if r.get("scale"):
                op = x.AddScaleOp()
                for f, v in r["scale"]:
                    op.Set(Gf.Vec3d(v, v, v), f)
    g = parts.get("graph") or {}
    for nid, n in sorted((g.get("nodes") or {}).items()):
        _node(stage, nid, n)
    folder = (src.parent / (src.name + ".bricks")).as_posix()  # absolute: the .usda files live elsewhere
    for b in parts.get("bricks", []) or ():
        _brick(stage, b, folder)
    links = [e for e in g.get("links", []) if not e.get(C.DELETE)]
    if links:
        world.SetCustomDataByKey("orrun:links", json.dumps(links))
    root.subLayerPaths = subs
    root.Save()


def _name_for(src: Path, names: dict, todo: list) -> str:
    key = str(src)
    if key not in names:
        stem, n = src.stem, 1
        taken = set(names.values())
        name = f"{stem}.usda"
        while name in taken:
            n += 1
            name = f"{stem}-{n}.usda"
        names[key] = name
        todo.append(src)
    return names[key]


def _arcs_of(block: dict | None, src: Path, names: dict, todo: list) -> None:
    for s in (block or {}).get("sublayers", []):
        _name_for(C._resolve(s, src.parent), names, todo)
    for r in (block or {}).get("references", []):
        _name_for(C._resolve(r["asset"], src.parent), names, todo)


def export_stack(own: dict, block: dict | None, root_src: Path, out_dir: str | Path, fps: float = 24.0) -> list[str]:
    """Write ``root_src``'s layer (its opinions ``own`` and arcs ``block``) and every layer under it as ``.usda``
    files in ``out_dir``. Returns the files written, the root first."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names: dict = {}
    todo: list = []
    _name_for(root_src, names, todo)  # the root keeps its own name
    todo.clear()
    # find every layer first, then write them deepest first, so each layer's arcs open files that exist
    jobs = [(own, block, root_src)]
    _arcs_of(block, root_src, names, todo)
    done = {str(root_src)}
    while todo:
        src = todo.pop(0)
        if str(src) in done:
            continue
        done.add(str(src))
        parts, blk = C.normalize(C._read(src), str(src))
        blk = C.check_block(blk) if blk else None
        jobs.append((parts, blk, src))
        _arcs_of(blk, src, names, todo)
    for parts, blk, src in reversed(jobs):
        _layer(parts, blk, src, out_dir / names[str(src)], names, [], fps)
    written = [str(out_dir / names[str(src)]) for _p, _b, src in jobs]
    return written
