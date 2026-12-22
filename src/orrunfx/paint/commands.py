# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene paint commands (MCP group ``paint``): paint a field node's surface through the Field Paint node after it
(made on first use). Each change is one undo step; the stack is plain data an agent can read back
(``paint_layers``) and its result seen with ``render_final``, ``scene_image`` or ``capture_view``."""

from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING, Any

import numpy as np

PAINT_COMMANDS = ("paint_layers", "paint_describe", "paint_shelf", "paint_add_layer", "paint_add_folder",
                  "paint_set_layer", "paint_move_layer", "paint_remove_layer", "paint_add_mask", "paint_set_mask",
                  "paint_remove_mask", "paint_smart_material", "paint_save_smart", "paint_stroke", "paint_erase",
                  "paint_path", "paint_set_path", "paint_fill_region", "paint_duplicate_layer",
                  "paint_project_image", "paint_fill_image", "paint_text", "paint_material_folder", "paint_detail",
                  "paint_to_nodes", "paint_add_filter", "paint_show", "paint_library_search",
                  "paint_library_add", "paint_export", "paint_ai_views", "paint_ai_texture")  # fmt: skip
PAINT_READS = ("paint_layers", "paint_describe", "paint_shelf", "paint_export", "paint_ai_views",
               "paint_library_search")  # fmt: skip
MAX_DABS = 4096
CHANNEL_ARGS = ("roughness", "metal", "specular", "anisotropy", "height", "opacity", "coat")


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _vec3(v, what: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise _err(f"{what} must be 3 numbers")
    try:
        out = [float(a) for a in v]
    except (TypeError, ValueError):
        raise _err(f"{what} must be 3 numbers") from None
    if not all(np.isfinite(out)):
        raise _err(f"{what} must be finite")
    return out


def _num(v, what: str, lo: float, hi: float) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise _err(f"{what} must be a number") from None
    if not (np.isfinite(x) and lo <= x <= hi):
        raise _err(f"{what} must be {lo:g} to {hi:g}")
    return x


def _check_layer(d) -> dict:
    from .graph import plain
    from .node import parse

    if not isinstance(d, dict):
        raise _err("a layer is a dict: {name, channels: {channel: source}, masks: [...], opacity, blend}")
    try:
        parse(plain([d]))
    except ValueError as e:
        raise _err(str(e).replace("layer 0: ", "")) from None
    return d


def _check_mask(m) -> dict:
    from splatchar.paint.layers import Mask

    from .generators import expand
    from .graph import plain_mask

    if not isinstance(m, dict):
        raise _err("a mask is a dict: {kind, params, op, lo, hi, contrast, invert, opacity}")
    clean = plain_mask(m)
    try:
        for x in (expand(clean) if m.get("kind") == "generator" else [clean]):
            Mask(**x)
    except (TypeError, ValueError) as e:
        raise _err(f"mask: {e}") from None
    return m


def _path(index) -> list[int]:
    """A layer's place: a whole number (top level; negative counts from the top) or "2.0" (layer 0 in the
    folder at 2)."""
    if isinstance(index, bool):
        raise _err("index is a whole number or a path like \"2.0\" (a layer in a folder)")
    if isinstance(index, int):
        return [index]
    if isinstance(index, str) and index.strip():
        try:
            return [int(x) for x in index.strip().split(".")]
        except ValueError:
            pass
    raise _err("index is a whole number or a path like \"2.0\" (a layer in a folder)")


def _items_at(stack: list, path: list[int], what: str = "folder") -> list:
    """The list a path's last step indexes into (the stack, or a folder's layers)."""
    cur = stack
    for k in path[:-1]:
        if not -len(cur) <= k < len(cur) or cur[k].get("kind") != "folder":
            raise _err(f"no {what} at {'.'.join(map(str, path[:-1]))}")
        cur = cur[k].setdefault("layers", [])
    return cur


def _get(stack: list, index) -> tuple[list, int]:
    path = _path(index)
    items = _items_at(stack, path)
    i = path[-1]
    if i < 0:
        i += len(items)
    if not 0 <= i < len(items):
        raise _err(f"no paint layer {index} (there are {len(items)} there)")
    return items, i


def _srgb(color, what: str = "color") -> list[float]:
    from splatchar.paint.colors import srgb_to_acescg

    c = _vec3(color, what)
    if not all(0.0 <= v <= 1.0 for v in c):
        raise _err(f"{what} is sRGB 0..1")
    return [float(x) for x in srgb_to_acescg([c])[0]]


class PaintCommands:
    """Paint commands; mixed into the Engine (core/commands.py)."""

    if TYPE_CHECKING:
        scene: Any

        def _edit(self, label: str, change, verify=None) -> Any: ...

        def field(self, node: str, frame: float = 0.0, graph: dict | None = None) -> Any: ...

    def _paint_host(self, node: str) -> str | None:
        """The Field Paint node that paints ``node``: itself, or the one its field feeds; None if none yet."""
        g = self.scene.graph
        if not isinstance(node, str) or node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        if g["nodes"][node]["type"] == "field_paint":
            return node
        for lk in g.get("links", []):
            if lk["from"] == node and lk["out"] == "field" and g["nodes"][lk["to"]]["type"] == "field_paint":
                return lk["to"]
        from ..core.nodegraph import NODE_TYPES

        outs = [s.type for s in NODE_TYPES[g["nodes"][node]["type"]].outputs]
        if "field" not in outs:
            raise _err(f"node {node!r} has no field to paint")
        return None

    def _paint_stack(self, host: str | None) -> list:
        if host is None:
            return []
        from ..core.nodegraph import GraphError
        from .graph import read

        try:
            return read(self.scene.graph, host)
        except GraphError as e:
            raise _err(str(e)) from None

    def _paint_under(self, node: str):
        """The field a Field Paint node (or the node it will be put after) paints: the field under the paint."""
        host = self._paint_host(node)
        if host is None:
            return self.field(node)
        for lk in self.scene.graph.get("links", []):
            if lk["to"] == host and lk.get("in", "field") == "field":
                return self.field(lk["from"])
        return None

    def _set_paint_stack(self, node: str, label: str, edit) -> dict:
        """Change the stack of ``node``'s Field Paint (``edit(list) -> result``), one undo step."""
        host = self._paint_host(node)
        stack = copy.deepcopy(self._paint_stack(host))
        result = edit(stack)
        from .graph import plain, write
        from .node import parse

        try:
            parse(plain(stack))
        except ValueError as e:
            raise _err(str(e)) from None
        out: dict = {}

        def change(gr):
            h = host
            if h is None:
                from ..fields.commands import _insert_after

                h = gr.add_node("field_paint", gr.unique_id(f"{node}_paint", numbered=False), {})
                _insert_after(gr, node, h, "field")
            if gr.nodes[h].get("version", 1) < 2:  # an older scene's: its layers stay data until paint_to_nodes
                gr.set_param(h, "stack", json.dumps(stack, separators=(",", ":")))
            else:
                write(gr, h, stack)
            out["node"] = h

        self._edit(label, change)
        return {"node": out["node"], "layers": len(stack), **(result or {})}

    # -- reading --------------------------------------------------------------------------------------------------
    def paint_layers(self, node: str) -> dict:
        """The paint layers on field node ``node`` (or of Field Paint node ``node``), bottom first. Each layer, mask and
        texture is a node in the graph and says which (``node``); change it here or there. They are fill layers
        (channels with their sources), paint layers (their brush strokes) and folders (their own ``layers``), each
        with its masks and generators, as data paint_set_layer takes back. A layer in a folder is named by a path:
        "2.0" is layer 0 inside the folder at 2."""
        host = self._paint_host(node)
        return {"node": host, "layers": self._paint_stack(host)}

    def paint_describe(self, node: str) -> dict:
        """The paint stack of ``node`` in plain words, one line a layer (indented inside folders): kind, name,
        opacity, what it sets and where (masks, generators, strokes). For an agent to read before it changes
        anything; ``paint_layers`` gives the data."""
        host = self._paint_host(node)
        lines: list[str] = []

        def walk(items, pre, ind):
            for i, d in enumerate(items):
                path = f"{pre}{i}"
                kind = d.get("kind", "fill")
                word = f"{ind}[{path}] {kind} {d.get('name', '')!r} opacity {float(d.get('opacity', 1.0)):g}"
                if d.get("enabled", True) is False:
                    word += " (hidden)"
                if kind == "folder":
                    lines.append(word + f", {len(d.get('layers', []))} layers")
                    walk(d.get("layers", []), path + ".", ind + "  ")
                    continue
                if kind == "paint":
                    st = d.get("strokes", [])
                    chans = sorted({c for s in st for c in s.get("channels", {})})
                    er = sum(1 for s in st if s.get("erase"))
                    word += f": {len(st)} strokes ({er} erase) of {', '.join(chans) or 'nothing'}"
                elif kind == "filter":
                    f = d["filter"]
                    word += f": {f['op']} of {', '.join(f.get('channels', ['albedo', 'roughness', 'metal']))}"
                else:
                    word += ": " + ", ".join(f"{c} from {next(iter(v))}" for c, v in d.get("channels", {}).items())
                masks = d.get("masks", [])
                if masks:
                    word += "; where: " + ", ".join(
                        (m["params"].get("type", "?") if m.get("kind") == "generator" else m.get("kind", "?"))
                        + (" (inverted)" if m.get("invert") else "") for m in masks)
                lines.append(word)

        stack = self._paint_stack(host)
        walk(stack, "", "")
        return {"node": host, "text": "\n".join(lines) or "(no paint layers)", "layers": len(stack)}

    def paint_shelf(self) -> dict:
        """What paint can add: built-in smart materials, generators (with their settings and defaults), brush
        tips, the channels a brush or fill sets, fill sources, export presets, and the person's own shelf of saved
        smart materials and smart masks."""
        from . import export as X
        from .generators import GENERATORS
        from .smart import builtin_names, shelf_items
        from .stack import CHANNELS
        from .strokes import PAINTABLE, TIPS

        return {"smart_materials": builtin_names(), "shelf": shelf_items(),
                "generators": {k: {"about": v[0], "settings": v[1]} for k, v in GENERATORS.items()},
                "tips": list(TIPS), "brush_channels": list(PAINTABLE), "fill_channels": list(CHANNELS),
                "fill_sources": ["value", "noise", "bump", "grooves", "projection", "triplanar", "planar",
                                 "cylindrical", "text"],
                "export_presets": {k: v["about"] for k, v in X.PRESETS.items()}}

    # -- layers and folders ----------------------------------------------------------------------------------------
    def paint_add_layer(self, node: str, layer: dict, index: int = -1, folder: str | int | None = None) -> dict:
        """Add a layer to field node ``node``'s surface (a Field Paint node is put after it on first use).
        A fill layer: {"name", "opacity", "channels": {channel: source}, "masks": [...], "blend": {channel: mode}}.
        Channels: albedo (linear ACEScg rgb), roughness, metal, specular, normal, anisotropy, tangent, emission
        (linear rgb), height (mm), opacity, coat. Sources: {"value": v}, {"noise": {scale, octaves, roughness,
        seed}, "lo", "hi"}, {"bump": {scale, octaves, strength, seed}} (normal), {"grooves": {...}} (brushed and
        machined marks), {"triplanar" | "planar" | "cylindrical": {"image", ...}} and {"text": {...}} (paint.fills).
        An empty paint layer for brush strokes: {"kind": "paint", "name"}. ``index`` -1 puts it on top;
        ``folder`` (its index or path) puts it inside that folder."""
        _check_layer(layer)

        def edit(stack):
            items = _items_at(stack, [*_path(folder), 0]) if folder is not None else stack
            i = len(items) if index is None or int(index) < 0 else min(int(index), len(items))
            items.insert(i, layer)
            return {"index": i if folder is None else f"{folder}.{i}"}

        return self._set_paint_stack(node, f"paint layer {layer.get('name', '')}".strip(), edit)

    def paint_add_folder(self, node: str, name: str = "Folder", layers: list | None = None, index: int = -1,
                         opacity: float = 1.0, masks: list | None = None) -> dict:
        """Add a folder: a group of layers composited together, then laid over what is below by the folder's own
        opacity and masks (generators too). ``layers``: paths of existing layers to move into it (they keep their
        order), or none for an empty folder. One undo step."""
        opacity = _num(opacity, "opacity", 0.0, 1.0)
        for m in masks or []:
            _check_mask(m)

        def edit(stack):
            moved = []
            paths = sorted((_path(x) for x in layers or []), reverse=True)
            for p in paths:
                items, i = _get(stack, ".".join(map(str, p)))
                moved.insert(0, items.pop(i))
            f = {"kind": "folder", "name": str(name), "opacity": opacity, "masks": list(masks or []), "layers": moved}
            dest, at, pre = stack, len(stack), []
            if index is not None and int(index) >= 0:
                at = min(int(index), len(stack))
            elif paths and len({tuple(p[:-1]) for p in paths}) == 1:  # where the lowest of them was
                pre = paths[-1][:-1]
                dest = _items_at(stack, paths[-1])
                low = paths[-1][-1]
                at = max(0, min(low + len(dest) + len(paths) if low < 0 else low, len(dest)))
            dest.insert(at, f)
            return {"index": ".".join(map(str, [*pre, at])) if pre else at, "moved": len(moved)}

        return self._set_paint_stack(node, f"paint folder {name}", edit)

    def paint_set_layer(self, node: str, index, changes: dict) -> dict:
        """Change paint layer or folder ``index`` (a whole number, or a path "2.0" inside a folder) of ``node``:
        any of name, opacity, enabled, channels, masks, blend (a folder: name, opacity, enabled, masks)."""
        if not isinstance(changes, dict):
            raise _err("changes is a dict of layer fields")

        def edit(stack):
            items, i = _get(stack, index)
            items[i] = _check_layer({**items[i], **changes})
            return {"index": index}

        return self._set_paint_stack(node, "paint layer settings", edit)

    def paint_move_layer(self, node: str, index, to) -> dict:
        """Move a layer or folder from ``index`` to ``to`` (paths: "3", "1.0" inside the folder at 1; ``to`` is
        where it lands, counted after it is taken out). Moving into a folder: ``to`` = "folder.k"."""

        def edit(stack):
            items, i = _get(stack, index)
            it = items.pop(i)
            tp = _path(to)
            dest = _items_at(stack, tp)
            j = tp[-1]
            j = len(dest) if j < 0 or j > len(dest) else j
            dest.insert(j, it)
            return {"index": ".".join(map(str, tp[:-1] + [j]))}

        return self._set_paint_stack(node, "move paint layer", edit)

    def paint_remove_layer(self, node: str, index) -> dict:
        """Remove paint layer or folder ``index`` (a folder takes its layers with it) of ``node``."""

        def edit(stack):
            items, i = _get(stack, index)
            del items[i]

        return self._set_paint_stack(node, "remove paint layer", edit)

    # -- masks ---------------------------------------------------------------------------------------------------
    def paint_add_mask(self, node: str, layer, mask: dict | str) -> dict:
        """Add a mask to layer or folder ``layer`` of ``node``: {"kind", "params", "op", "lo", "hi", "contrast",
        "invert", "opacity"}. Kinds: curvature {side}, ao, cavity, thickness, noise {scale, octaves, seed}, height
        {axis, start, end}, facing {direction, power}, region {center, radius | min, max, falloff}, constant,
        feature {name: a named face, edge, corner or part from field_features, width}, strokes {dabs} and
        generator {type: edge_wear, dirt, dust, cavity_grime, position, world_normal, id, thickness, drips, and its
        settings (paint_shelf lists them)}. A shelf smart mask by its name (a string) adds its masks."""
        if isinstance(mask, str):
            from .smart import shelf_masks

            try:
                ms = shelf_masks(mask)
            except ValueError as e:
                raise _err(str(e)) from None
        else:
            ms = [mask]
        for m in ms:
            _check_mask(m)

        def edit(stack):
            items, i = _get(stack, layer)
            items[i] = {**items[i], "masks": [*items[i].get("masks", []), *ms]}
            return {"index": layer, "mask": len(items[i]["masks"]) - 1}

        word = mask if isinstance(mask, str) else (mask.get("params", {}).get("type") if mask.get("kind") ==
                                                     "generator" else mask.get("kind", ""))
        return self._set_paint_stack(node, f"paint mask {word}", edit)

    def paint_set_mask(self, node: str, layer, mask: int, changes: dict) -> dict:
        """Change mask ``mask`` of layer ``layer``: any of params (a generator's settings), op, lo, hi, contrast,
        invert, opacity, enabled. ``params`` merge into the mask's own."""
        if not isinstance(changes, dict):
            raise _err("changes is a dict of mask fields")

        def edit(stack):
            items, i = _get(stack, layer)
            ms = list(items[i].get("masks", []))
            k = int(mask)
            if not -len(ms) <= k < len(ms):
                raise _err(f"layer {layer} has no mask {mask} (it has {len(ms)})")
            new = {**ms[k], **{c: v for c, v in changes.items() if c != "params"}}
            if "params" in changes:
                if not isinstance(changes["params"], dict):
                    raise _err("params is a dict")
                new["params"] = {**ms[k].get("params", {}), **changes["params"]}
            ms[k] = _check_mask(new)
            items[i] = {**items[i], "masks": ms}
            return {"index": layer, "mask": k}

        return self._set_paint_stack(node, "paint mask settings", edit)

    def paint_remove_mask(self, node: str, layer, mask: int) -> dict:
        """Remove mask ``mask`` of layer ``layer``."""

        def edit(stack):
            items, i = _get(stack, layer)
            ms = list(items[i].get("masks", []))
            k = int(mask)
            if not -len(ms) <= k < len(ms):
                raise _err(f"layer {layer} has no mask {mask} (it has {len(ms)})")
            del ms[k]
            items[i] = {**items[i], "masks": ms}

        return self._set_paint_stack(node, "remove paint mask", edit)

    # -- smart materials and the shelf ---------------------------------------------------------------------------
    def paint_smart_material(self, node: str, name: str, opacity: float = 1.0, grooves: dict | None = None,
                             folder: bool = False) -> dict:
        """Add a smart material's layers to ``node``: a built-in (paint_shelf lists them: brushed_aluminium,
        turned_steel, milled_aluminium, weld_bead, painted_metal_worn, bare_steel, rust, dust, dirt_cavities,
        skin_base, gold, copper_patina, chrome, painted_plastic, rubber, leather, varnished_wood, concrete,
        chipped_paint, glazed_ceramic) or one saved on the person's shelf. ``grooves`` overrides the marks of the
        machined ones (axis, centre, feed, radius, pitch...). ``folder``: put its layers in a folder of its name."""
        from .smart import material_layers

        try:
            stack_add = material_layers(str(name))
        except ValueError as e:
            raise _err(str(e)) from None
        opacity = _num(opacity, "opacity", 0.0, 1.0)
        if grooves is not None and not isinstance(grooves, dict):
            raise _err("grooves is a dict (axis, centre, feed, radius, pitch, streak, pattern)")
        stack_add = copy.deepcopy(stack_add)
        for d in stack_add:
            if not folder:
                d["opacity"] = float(d.get("opacity", 1.0)) * opacity
            d.setdefault("meta", {})["smart"] = str(name)
            if grooves:
                for spec in d.get("channels", {}).values():
                    if "grooves" in spec:
                        spec["grooves"] = {**spec["grooves"], **grooves}

        def edit(stack):
            first = len(stack)
            if folder:
                stack.append({"kind": "folder", "name": str(name), "opacity": opacity, "layers": stack_add,
                              "meta": {"smart": str(name)}})
            else:
                stack.extend(stack_add)
            return {"index": first, "added": len(stack_add)}

        return self._set_paint_stack(node, f"smart material {name}", edit)

    def paint_save_smart(self, node: str, name: str, layers: list | None = None, mask_of=None,
                         description: str = "") -> dict:
        """Save to the person's shelf: the layers at ``layers`` (paths; all when none) as a smart material, or
        the masks of layer ``mask_of`` as a smart mask. Paint layers keep their strokes only where they were
        painted, so a smart material keeps fills and folders. Changes nothing in the scene."""
        from .graph import plain
        from .smart import save

        stack = plain(self._paint_stack(self._paint_host(node)))
        if mask_of is not None:
            items, i = _get(stack, mask_of)
            ms = items[i].get("masks", [])
            if not ms:
                raise _err(f"layer {mask_of} has no masks to save")
            kind, out = "mask", ms
        else:
            if layers:
                out = []
                for p in layers:
                    items, i = _get(stack, p)
                    out.append(items[i])
            else:
                out = stack

            def fills_only(ls):  # folders too; one left with nothing goes
                kept = [{**d, "layers": fills_only(d.get("layers", []))} if d.get("kind") == "folder" else d
                        for d in ls if d.get("kind", "fill") != "paint"]
                return [d for d in kept if d.get("kind") != "folder" or d["layers"]]

            out = fills_only(out)
            if not out:
                raise _err("nothing to save: smart materials keep fill layers and folders (paint layers are "
                           "strokes on this object)")
            kind = "material"
        try:
            path = save(str(name), kind, copy.deepcopy(out), description)
        except (ValueError, OSError) as e:
            raise _err(str(e)) from None
        return {"name": path.stem, "kind": kind, "path": str(path)}

    # -- brushes ---------------------------------------------------------------------------------------------------
    def paint_stroke(self, node: str, points: list, radius: float, color: list | None = None,
                     roughness: float | None = None, metal: float | None = None, hardness: float = 0.5,
                     flow: float = 1.0, spacing: float | None = None, layer=None, channels: dict | None = None,
                     emission: list | None = None, erase: bool = False, tip: str = "round", seed: int = 0,
                     mirror: str = "", origin: list | None = None, pressure: list | None = None,
                     pressure_to: str = "radius", brush: str = "paint", strength: float = 1.0,
                     source: list | None = None, touch: list | None = None, radial: dict | None = None) -> dict:
        """A brush stroke on ``node``'s surface along the 3D polyline ``points`` (metres, world; points off the
        surface paint what lies within ``radius`` of them). It lays down ``color`` (sRGB 0..1), ``roughness``,
        ``metal``, ``emission`` (sRGB colour; brightness from ``channels``) and any of ``channels``: {specular,
        anisotropy, height (mm), opacity, coat, emission_strength}. The stroke goes into paint layer ``layer``
        (its index or path; with no channels given, that layer's last brush again) or a new paint layer on top;
        ``erase`` takes paint away there instead (of the channels
        it names, or all). Dabs every ``spacing`` (default a quarter of the radius), each full out to ``hardness``
        of the radius and soft to its rim, at ``flow``. ``tip``: round, square, spatter, grain, chalk.
        ``mirror``: "x", "xz", ... paints the mirror images too, across planes through ``origin`` (default the
        object's centre). ``radial`` {"count", "axis"} repeats it turned about that point. ``brush``: "smudge" drags the
        paint already there along the stroke, "soften" blurs it, "clone" copies it from ``source`` (the point to copy
        from when the brush is at the stroke's first point); each by ``strength`` 0..1 on the channels ``touch`` (default
        albedo, roughness, metal), over what lies below; they take no colour. ``pressure``: one 0..1 per point (a pen) scales the ``pressure_to`` radius, flow or both.
        On a Character Body the stroke is kept in the body's rest pose, so it stays put when the body is posed;
        on other fields it is anchored to the shape under it and moves when that shape is moved or resized."""
        from . import pickup
        from .anchors import anchor_for
        from .strokes import TIPS, check_stroke, encode_dabs

        if not isinstance(points, (list, tuple)) or not points:
            raise _err("points must be a list of [x, y, z]")
        pts = np.array([_vec3(p, "each point") for p in points], np.float64)
        radius = _num(radius, "radius", 1e-6, 100.0)
        spacing = radius * 0.25 if spacing is None else _num(spacing, "spacing", 1e-7, 100.0)
        hardness = _num(hardness, "hardness", 0.0, 1.0)
        flow = _num(flow, "flow", 0.0, 1.0)
        if tip not in TIPS:
            raise _err(f"tip is one of {', '.join(TIPS)}")
        moving = brush in pickup.OPS
        if not moving and brush != "paint":
            raise _err(f"brush is paint, {', '.join(pickup.OPS)}")
        if moving and (erase or tip != "round"):
            raise _err(f"a {brush} stroke is round and doesn't erase")
        if (source is not None) != (brush == "clone"):
            raise _err("a clone stroke needs source: the point to copy from" if source is None else "source is for the clone brush")
        if not isinstance(mirror, str) or any(a not in "xyz" for a in mirror):
            raise _err("mirror is letters of x, y, z (or empty)")
        if pressure_to not in ("radius", "flow", "both"):
            raise _err("pressure_to is radius, flow or both")
        prs = None
        if pressure is not None:
            if not isinstance(pressure, (list, tuple)) or len(pressure) != len(pts):
                raise _err("pressure has one number 0..1 per point")
            prs = np.array([_num(x, "pressure", 0.0, 1.0) for x in pressure])
        with np.errstate(over="ignore"):
            steps = np.ceil(np.linalg.norm(np.diff(pts, axis=0), axis=1) / spacing) if len(pts) > 1 else np.zeros(0)
        total = 1 + float(steps.sum())
        if not np.isfinite(total) or total > MAX_DABS:
            raise _err(f"the stroke needs {total:.0f} dabs (at most {MAX_DABS}); use a larger spacing")
        dabs, pr = [pts[0]], [prs[0] if prs is not None else 1.0]
        for j, (a, b, n) in enumerate(zip(pts[:-1], pts[1:], steps.astype(np.int64).tolist(), strict=True)):
            for i in range(1, n + 1):
                dabs.append(a + (b - a) * (i / n))
                pr.append(prs[j] + (prs[j + 1] - prs[j]) * (i / n) if prs is not None else 1.0)
        D = np.zeros((len(dabs), 6))
        D[:, :3] = dabs
        p_ = np.asarray(pr)
        D[:, 3] = radius * (np.maximum(p_, 0.05) if pressure_to in ("radius", "both") else 1.0)
        D[:, 4] = hardness
        D[:, 5] = flow * (p_ if pressure_to in ("flow", "both") else 1.0)
        chans: dict = {}
        if color is not None:
            chans["albedo"] = _srgb(color)
        if roughness is not None:
            chans["roughness"] = _num(roughness, "roughness", 0.0, 1.0)
        if metal is not None:
            chans["metal"] = _num(metal, "metal", 0.0, 1.0)
        extra = dict(channels or {})
        if not isinstance(channels or {}, dict):
            raise _err("channels is a dict channel -> value")
        glow = _num(extra.pop("emission_strength", 1.0), "emission_strength", 0.0, 1e6)
        if emission is not None:
            e = _vec3(emission, "emission")
            lin = [((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92 for v in e]
            chans["emission"] = [float(v) * glow for v in lin]
        for c, v in extra.items():
            if c == "height":
                chans[c] = _num(v, "height (mm)", -100.0, 100.0)
            elif c in CHANNEL_ARGS:
                chans[c] = _num(v, c, 0.0, 1.0)
            elif c == "albedo":
                chans[c] = _srgb(v, "albedo")
            elif c == "emission":
                chans[c] = [float(x) * glow for x in _vec3(v, "emission")]
            else:
                raise _err(f"channel {c!r} isn't painted by brush (color, emission, {', '.join(CHANNEL_ARGS)})")
        if moving and chans:
            raise _err(f"a {brush} stroke moves the paint that is there: give touch (channel names), not colours")
        if not chans and not erase and not moving and layer is None:
            raise _err("give color, roughness, metal, emission or channels for a paint stroke (or erase=True)")
        f = self._paint_under(node)
        stroke: dict = {"d64": encode_dabs(D), "channels": chans, "tip": tip}
        if erase:
            stroke["erase"] = True
        if seed:
            stroke["seed"] = int(seed)
        if moving:
            stroke.update(op=brush, strength=_num(strength, "strength", 0.0, 1.0), channels={})
            if touch is not None:
                stroke["touch"] = ["albedo" if c == "color" else c for c in touch] if isinstance(touch, list) else touch
            if source is not None:
                stroke["from"] = [a - float(b) for a, b in zip(_vec3(source, "source"), pts[0], strict=True)]
        if radial is not None:
            stroke["radial"] = radial
        try:
            check_stroke({**stroke, "erase": True} if erase else stroke if chans or moving else {**stroke, "erase": True})
        except ValueError as x:
            raise _err(str(x).replace("stroke 0: ", "")) from None
        lo = hi = None
        if f is not None:
            lo, hi = (np.asarray(b, np.float64) for b in f.bounds())
        if mirror or radial:
            if mirror:
                stroke["mirror"] = mirror
            stroke["origin"] = _vec3(origin, "origin") if origin is not None else \
                [float(v) for v in ((lo + hi) / 2 if lo is not None else np.zeros(3))]
        body = None
        if f is not None:
            from ..core.sculpt_nodes import body_of

            try:
                body = body_of(f)
            except Exception:  # noqa: BLE001 - a field the sculpt core can't read
                body = None
            if body is not None and (mirror or radial) and origin is None:  # a body mirrors across its own rest centre
                _names, a, b, _r = body.state.bone_rows(posed=False)
                ends = np.concatenate([a, b])
                stroke["origin"] = [float(v) for v in (ends.min(0) + ends.max(0)) / 2]
            if body is None:
                a = anchor_for(f, D[:, :3])
                if a is not None:
                    stroke["anchor"] = a

        def edit(stack):
            if layer is not None:
                items, i = _get(stack, layer)
                ly = items[i]
                if ly.get("kind", "fill") == "fill":  # a P1 stroke layer: a fill with a strokes mask
                    masks = ly.get("masks", [])
                    k = next((j for j, m in enumerate(masks) if m.get("kind") == "strokes"), None)
                    if k is None or erase or mirror or radial or moving or tip != "round":
                        raise _err(f"paint layer {layer} is a fill layer (pick a paint layer, or none for a new one)")
                    masks = copy.deepcopy(masks)
                    if len(masks[k]["params"]["dabs"]) + len(D) > 16 * MAX_DABS:
                        raise _err("that stroke layer is full; start a new one")
                    masks[k]["params"]["dabs"] += [[float(x) for x in row] for row in D]
                    items[i] = {**ly, "masks": masks}
                    return {"index": layer, "dabs": len(D)}
                if ly.get("kind") != "paint":
                    raise _err(f"layer {layer} is a {ly.get('kind')}: strokes go into a paint layer")
                if ly.get("path"):
                    raise _err(f"layer {layer} is a path: change it with paint_set_path, or paint into another paint layer")
                if not chans and not erase and not moving:  # no channels given: the layer's last brush again
                    last = next((x for x in reversed(ly.get("strokes", [])) if not x.get("erase") and not x.get("op")), None)
                    if last is None:
                        raise _err("give color, roughness, metal, emission or channels for a paint stroke")
                    stroke["channels"] = copy.deepcopy(last["channels"])
                st = self._body_stroke(ly, stroke, body, D)
                items[i] = {**ly, "strokes": [*ly.get("strokes", []), st[0]], **st[1]}
                return {"index": layer, "dabs": len(D)}
            if erase:
                raise _err("an erase stroke goes into an existing paint layer (layer=)")
            ly = {"kind": "paint", "name": brush.capitalize(), "strokes": []}
            st = self._body_stroke(ly, stroke, body, D)
            stack.append({**ly, "strokes": [st[0]], **st[1]})
            return {"index": len(stack) - 1, "dabs": len(D)}

        return self._set_paint_stack(node, "paint erase" if erase else f"{brush} stroke" if moving else "paint stroke", edit)

    @staticmethod
    def _body_stroke(layer: dict, stroke: dict, body, D: np.ndarray) -> tuple[dict, dict]:
        """On a Character Body: the stroke's dabs moved into the layer's rest frames (captured on its first
        stroke), as Sculpt Layers keep theirs; returns (stroke, layer fields to set)."""
        if body is None:
            return stroke, {}
        from ..sculpt.body import Frames
        from .strokes import encode_dabs

        state = body.state
        ft = layer.get("frames") or ""
        frames = Frames.from_dict(json.loads(ft)) if ft else Frames.capture(state, "skin")
        set_: dict = {}
        if not ft:
            set_["frames"] = json.dumps(frames.to_dict(), separators=(",", ":"))
        if not frames.identity(state):
            D = D.copy()
            first = D[0, :3].copy()
            D[:, :3] = frames.map(state, D[:, :3], to_rest=True)
            stroke = {**stroke, "d64": encode_dabs(D)}
            if "from" in stroke:
                src = frames.map(state, (first + np.asarray(stroke["from"]))[None], to_rest=True)[0]
                stroke["from"] = [float(v) for v in src - D[0, :3]]
        return stroke, set_

    def paint_erase(self, node: str, points: list, radius: float, layer, hardness: float = 0.5, flow: float = 1.0,
                    channels: list | None = None, mirror: str = "", tip: str = "round") -> dict:
        """Erase paint layer ``layer``'s paint along the polyline ``points`` (all its channels, or those named in
        ``channels``), as paint_stroke with erase=True."""
        ch = None
        if channels:
            if not isinstance(channels, list):
                raise _err("channels is a list of channel names")
            ch = {c: (0.0 if c not in ("albedo", "emission") else [0.0, 0.0, 0.0]) for c in channels}
            ch = {("albedo" if c == "color" else c): v for c, v in ch.items()}
        return self._erase_stroke(node, points, radius, layer, hardness, flow, ch, mirror, tip)

    def _erase_stroke(self, node, points, radius, layer, hardness, flow, ch, mirror, tip) -> dict:
        extra = {k: v for k, v in (ch or {}).items() if k not in ("albedo", "emission")}
        return self.paint_stroke(node, points, radius, color=[0, 0, 0] if ch and "albedo" in ch else None,
                                 emission=[0, 0, 0] if ch and "emission" in ch else None, hardness=hardness,
                                 flow=flow, layer=layer, channels=extra or None, erase=True, mirror=mirror, tip=tip)

    # -- paths and regions -------------------------------------------------------------------------------------------
    def paint_path(self, node: str, points: list, radius: float = 0.005, color: list | None = None,
                   channels: dict | None = None, closed: bool = False, smooth: bool = True, hardness: float = 0.8,
                   flow: float = 1.0, spacing: float = 0.25, tip: str = "round", mirror: str = "",
                   origin: list | None = None, radial: dict | None = None, name: str = "Path", layer=None) -> dict:
        """A brush line through ``points`` on ``node``'s surface (world metres) as a layer that stays a path: move its
        points or change its brush later (paint_set_path) and it is laid down again. ``smooth`` curves through the
        points, ``closed`` joins the ends, ``spacing`` in radii (over 2 leaves gaps: rivets, stitches). ``color`` (sRGB)
        and ``channels`` {roughness, metal, specular, height (mm), opacity, coat, emission, anisotropy} are what it lays
        down. ``mirror``, ``origin`` and ``radial`` as paint_stroke. It follows the shape under it as strokes do."""
        from .anchors import anchor_for

        if not isinstance(points, (list, tuple)) or not points:
            raise _err("points must be a list of [x, y, z]")
        pts = np.array([_vec3(p, "each point") for p in points], np.float64)
        ch = dict(channels or {})
        if color is not None:
            ch["albedo"] = _srgb(color)
        if not ch:
            raise _err("give color or channels for the path to lay down")
        st: dict = {"path": {"points": pts.tolist(), "closed": bool(closed), "smooth": bool(smooth),
                             "radius": _num(radius, "radius", 1e-6, 100.0), "hardness": _num(hardness, "hardness", 0.0, 1.0),
                             "flow": _num(flow, "flow", 0.0, 1.0), "spacing": _num(spacing, "spacing", 0.01, 100.0)},
                    "channels": ch, "tip": tip, "snap": True}
        if radial is not None:
            st["radial"] = radial
        f = self._paint_under(node)
        body = self._paint_body(f)
        if mirror or radial:
            if mirror:
                st["mirror"] = mirror
            st["origin"] = _vec3(origin, "origin") if origin is not None else self._paint_middle(f, body)
        d: dict = {"kind": "paint", "name": str(name), "path": True}
        if body is not None:
            from ..sculpt.body import Frames

            frames = Frames.capture(body.state, "skin")
            d["frames"] = json.dumps(frames.to_dict(), separators=(",", ":"))
            st["path"]["points"] = frames.map(body.state, pts, to_rest=True).tolist()
        elif f is not None and (a := anchor_for(f, pts)) is not None:
            st["anchor"] = a
        return self.paint_add_layer(node, {**d, "strokes": [st]}, folder=layer)

    def paint_set_path(self, node: str, layer, changes: dict) -> dict:
        """Change path layer ``layer`` of ``node``: any of points (the whole list), closed, smooth, radius, hardness,
        flow, spacing, tip and channels {channel: value, or null to stop painting it}. Points are where they lie now (a
        Character Body's: as it is posed). One undo step."""
        if not isinstance(changes, dict):
            raise _err("changes is a dict of path settings")
        keys = ("points", "closed", "smooth", "radius", "hardness", "flow", "spacing")
        if any(k not in (*keys, "tip", "channels") for k in changes):
            raise _err(f"a path has {', '.join(keys)}, tip and channels")

        def edit(stack):
            items, i = _get(stack, layer)
            ly = items[i]
            if not ly.get("path") or not ly.get("strokes"):
                raise _err(f"paint layer {layer} is not a path")
            st = copy.deepcopy(ly["strokes"][0])
            st["path"].update({k: v for k, v in changes.items() if k in keys})
            if "points" in changes:
                st["path"]["points"] = [_vec3(p, "each point") for p in changes["points"]]
                f = self._paint_under(node)
                body = self._paint_body(f)
                if ly.get("frames") and body is not None:
                    from ..sculpt.body import Frames

                    frames = Frames.from_dict(json.loads(ly["frames"]))
                    st["path"]["points"] = frames.map(body.state, np.array(st["path"]["points"]), to_rest=True).tolist()
                if "anchor" in st and f is not None:
                    from .anchors import anchor_for

                    st["anchor"] = anchor_for(f, np.array(st["path"]["points"])) or st["anchor"]
            if "tip" in changes:
                st["tip"] = changes["tip"]
            ch = {**st["channels"], **(changes.get("channels") or {})}
            st["channels"] = {c: v for c, v in ch.items() if v is not None}
            items[i] = _check_layer({**ly, "strokes": [st]})
            return {"index": layer}

        return self._set_paint_stack(node, "paint path", edit)

    @staticmethod
    def _paint_body(f):
        from ..core.sculpt_nodes import body_of

        try:
            return body_of(f) if f is not None else None
        except Exception:  # noqa: BLE001 - a field the sculpt core can't read
            return None

    @staticmethod
    def _paint_middle(f, body) -> list[float]:
        """What symmetry goes about when no origin is given: a body's rest centre, else the object's."""
        if body is not None:
            _names, a, b, _r = body.state.bone_rows(posed=False)
            ends = np.concatenate([a, b])
            return [float(v) for v in (ends.min(0) + ends.max(0)) / 2]
        if f is None:
            return [0.0, 0.0, 0.0]
        lo, hi = (np.asarray(b, np.float64) for b in f.bounds())
        return [float(v) for v in (lo + hi) / 2]

    def paint_fill_region(self, node: str, point: list | None = None, name: str = "", by: str = "angle",
                          angle: float = 30.0, color: list | None = None, channels: dict | None = None) -> dict:
        """A fill layer on one region of ``node``'s surface. By a ``point`` on it: the surface reached from there without
        turning more than ``angle`` degrees (``by`` "angle"), also facing the same way as the start ("flat": one face),
        or the whole connected piece ("connected"). Or by the ``name`` of a face, edge or part (field_features lists
        them). ``color`` (sRGB) and ``channels`` {roughness, metal, ...} are what it lays down."""
        from .anchors import anchor_for

        if (point is None) == (not name):
            raise _err("give the region by a point on it or by a feature's name")
        ch: dict = {c: {"value": v} for c, v in (channels or {}).items()}
        if color is not None:
            ch["albedo"] = {"value": _srgb(color)}
        if not ch:
            raise _err("give color or channels to fill with")
        if name:
            mask: dict = {"kind": "feature", "params": {"name": str(name)}}
        else:
            q: dict = {"point": _vec3(point, "point"), "by": by, "angle": _num(angle, "angle", 0.0, 180.0)}
            f = self._paint_under(node)
            body = self._paint_body(f)
            if body is not None:  # kept in the rest pose, as strokes are: posing the body leaves the region alone
                from ..sculpt.body import Frames

                frames = Frames.capture(body.state, "skin")
                q["point"] = [float(v) for v in frames.map(body.state, np.array([q["point"]]), to_rest=True)[0]]
                q["frames"] = json.dumps(frames.to_dict(), separators=(",", ":"))
            elif f is not None and (a := anchor_for(f, np.array([q["point"]]))):
                q["anchor"] = a
            mask = {"kind": "flood", "params": q}
        return self.paint_add_layer(node, {"name": f"Fill {name}" if name else "Fill region", "channels": ch, "masks": [mask]})

    def paint_duplicate_layer(self, node: str, index) -> dict:
        """Copy layer or folder ``index`` of ``node`` and put the copy just above it."""

        def edit(stack):
            items, i = _get(stack, index)
            d = copy.deepcopy(items[i])
            d["name"] = f"{d.get('name', 'Layer')} copy"
            items.insert(i + 1, d)
            return {"index": ".".join(map(str, [*_path(index)[:-1], i + 1])) if len(_path(index)) > 1 else i + 1}

        return self._set_paint_stack(node, "duplicate paint layer", edit)

    def paint_add_filter(self, node: str, op: str = "blur", settings: dict | None = None, channels: list | None = None,
                         opacity: float = 1.0, index: int = -1, mask_of=None) -> dict:
        """Add a filter: it changes all the paint under it, and stays a layer you can edit, mask, fade or hide. ``op``
        and its ``settings``: blur (size, metres), sharpen (size, amount), warp (amount, metres; scale, octaves, seed), levels
        (in_low, in_high, gamma, out_low, out_high) or hue (hue in degrees, saturation, brightness). ``channels``: what it
        works on (default albedo, roughness, metal). ``mask_of``: a layer's index: the filter goes on that layer's mask
        instead, after the masks it has (not hue). One undo step."""
        from . import filters as F

        if channels is not None and not channels:
            raise _err("give the filter a channel to work on")
        spec = {"op": op, **(settings or {})}
        try:
            if mask_of is None:
                spec = F.check({**spec, **({"channels": channels} if channels is not None else {})})
            else:
                spec = F.check(spec, mask=True)
        except (TypeError, ValueError) as e:
            raise _err(str(e)) from None
        if mask_of is not None:
            return self.paint_add_mask(node, mask_of, {"kind": "filter", "params": spec, "op": "replace"})
        return self.paint_add_layer(node, {"kind": "filter", "name": op.capitalize(), "filter": spec,
                                           "opacity": _num(opacity, "opacity", 0.0, 1.0)}, index)

    def paint_show(self, node: str, show: str = "picture", layer=None) -> dict:
        """Look at one layer of ``node``'s paint: ``layer`` shows layer (or folder) ``layer`` alone, ``mask`` where it
        shows, white on black, ``picture`` everything again. It is for looking: paint_export takes the whole picture."""
        if show not in ("picture", "layer", "mask"):
            raise _err("show is picture, layer or mask")
        host = self._paint_host(node)
        if host is None:
            raise _err(f"{node!r} has no paint yet (add a layer first)")
        if self.scene.graph["nodes"][host].get("version", 1) < 2:
            raise _err("this paint is from an older scene: turn it into nodes first (paint_to_nodes)")
        of = ""
        if show != "picture":
            if layer is None:
                raise _err("say which layer to show")
            items, i = _get(self._paint_stack(host), layer)
            of = items[i].get("node", "")
            if not of:
                raise _err("that layer is still data from an older scene: turn it into nodes first (paint_to_nodes)")

        def change(gr):
            gr.set_param(host, "show", show)
            gr.set_param(host, "show_layer", of)

        self._edit(f"show paint {show}", change)
        return {"node": host, "show": show, "layer": of}

    # -- fills ---------------------------------------------------------------------------------------------------
    def paint_project_image(self, node: str, image: str, camera: dict, channel: str = "albedo",
                            opacity: float = 1.0) -> dict:
        """Project an image file onto ``node``'s surface from a camera ({"position", "target", "up", "fov"
        degrees across}) as a new layer (a decal or stencil): what the camera sees gets the image (its alpha too);
        hidden or back-facing surface is left alone. ``channel``: albedo, or roughness / metal from the image's
        red."""
        from pathlib import Path

        if not isinstance(image, str) or not Path(image).expanduser().is_file():
            raise _err(f"no image file {image!r}")
        if channel not in ("albedo", "roughness", "metal"):
            raise _err("channel is albedo, roughness or metal")
        if not isinstance(camera, dict):
            raise _err("camera is a dict: position, target, up, fov")
        cam = {"position": _vec3(camera.get("position"), "camera position"),
               "target": _vec3(camera.get("target", [0.0, 0.0, 0.0]), "camera target"),
               "up": _vec3(camera.get("up", [0.0, 0.0, 1.0]), "camera up"),
               "fov": _num(camera.get("fov", 40.0), "camera fov", 1.0, 170.0)}
        spec = {"image": str(Path(image).expanduser().resolve()), "camera": cam}
        layer = {"name": f"Projected {Path(image).name}", "opacity": _num(opacity, "opacity", 0.0, 1.0),
                 "channels": {channel: {"projection": spec}}, "masks": [{"kind": "projection", "params": spec}]}

        def edit(stack):
            stack.append(layer)
            return {"index": len(stack) - 1}

        return self._set_paint_stack(node, "project image", edit)

    def paint_fill_image(self, node: str, image: str, mapping: str = "triplanar", channels: list | None = None,
                         settings: dict | None = None, opacity: float = 1.0, name: str = "") -> dict:
        """A fill layer from an image file laid on without UVs. ``mapping``: triplanar (settings: scale metres a
        tile, sharpness, offset), planar (origin, u, v: the image's corner and its width and height as vectors;
        tile) or cylindrical (axis, centre, height, turns, tile). ``channels``: which channels read it (default
        albedo): albedo, emission, normal (a normal map; settings directx: true flips green), or roughness, metal,
        height (mm), opacity, coat from its red between settings lo and hi."""
        from pathlib import Path

        if not isinstance(image, str) or not Path(image).expanduser().is_file():
            raise _err(f"no image file {image!r}")
        if mapping not in ("triplanar", "planar", "cylindrical"):
            raise _err("mapping is triplanar, planar or cylindrical")
        st = dict(settings or {})
        top = {k: st.pop(k) for k in ("lo", "hi", "directx", "strength") if k in st}
        src = {mapping: {**st, "image": str(Path(image).expanduser().resolve())}}
        chans = {c: {**src, **top} for c in (channels or ["albedo"])}
        layer = {"name": name or f"{mapping.capitalize()} {Path(image).name}",
                 "opacity": _num(opacity, "opacity", 0.0, 1.0), "channels": chans}
        return self.paint_add_layer(node, layer)

    def paint_text(self, node: str, text: str, origin: list, u: list, v: list, color: list | None = None,
                   size_px: int = 128, font: str = "Rajdhani", channel: str = "albedo", value: float = 1.0) -> dict:
        """Words laid on the surface as a decal (labels, serial numbers): drawn by Qt into an image whose
        bottom-left corner sits at ``origin`` with its width and height along the vectors ``u`` and ``v``
        (metres), on the side facing u x v. ``color`` (sRGB) for albedo; for other channels the letters set
        ``value`` (emission: color times value)."""
        spec = {"text": {"text": str(text), "size_px": int(size_px), "font": str(font),
                         "colour": [float(c) for c in (color or [1.0, 1.0, 1.0])],
                         "origin": _vec3(origin, "origin"), "u": _vec3(u, "u"), "v": _vec3(v, "v")}}
        if channel not in ("albedo", "emission", "roughness", "metal", "height", "opacity", "coat"):
            raise _err("channel is albedo, emission, roughness, metal, height, opacity or coat")
        if channel == "emission":
            spec["strength"] = float(value)
        elif channel != "albedo":
            spec["lo"] = spec["hi"] = float(value)
        return self.paint_add_layer(node, {"name": f"Text {str(text)[:24]}", "channels": {channel: spec}})

    def paint_material_folder(self, node: str, folder: str, scale: float = 1.0, height_mm: float = 2.0) -> dict:
        """A fill layer from a folder of PBR texture maps (a CC0 material from ambientCG or Poly Haven: Color,
        Roughness, Metalness, NormalGL or NormalDX, Displacement), laid on triplanar ``scale`` metres a tile."""
        from .fills import material_folder

        try:
            layer = material_folder(folder, _num(scale, "scale", 1e-4, 1e4), _num(height_mm, "height_mm", 0, 100))
        except ValueError as e:
            raise _err(str(e)) from None
        return self.paint_add_layer(node, layer)

    def paint_library_search(self, words: str = "", source: str = "", limit: int = 40) -> dict:
        """Find free (CC0) materials to paint with, on Poly Haven and ambientCG: those whose name or tags hold every
        word ("rusty metal"), or the most used ones. ``source``: polyhaven, ambientcg or both. Reads the sites' lists
        (kept a week, so it works offline after); downloads no material. Changes nothing in the scene."""
        from . import library as L

        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 2000:
            raise _err("limit is 1 to 2000")
        try:
            return L.search(str(words), str(source), limit)
        except L.LibraryError as e:
            raise _err(str(e)) from None

    def paint_library_add(self, node: str, source: str, material: str, resolution: str = "2k", scale: float = 0.0,
                          height_mm: float = 0.0, index: int = -1, folder: str | int | None = None) -> dict:
        """Paint ``node`` with a material from the free library (paint_library_search gives ``source`` and its id): a Fill
        Layer node with an Image node for each map, laid on with no UVs. Downloads the maps the first time (1k, 2k, 4k or
        8k) and keeps them. ``scale``: metres a tile (0: its real size); ``height_mm``: relief of its height map (0: none)."""
        from . import library as L
        from .fills import material_folder

        scale, height_mm = _num(scale, "scale", 0.0, 1e4), _num(height_mm, "height_mm", 0.0, 100.0)
        self._paint_host(node)  # a wrong node is said before anything downloads
        try:
            got = L.fetch(str(source), material, str(resolution))
            layer = material_folder(got["folder"], scale or got["size_m"] or 1.0, height_mm)
        except (L.LibraryError, ValueError) as e:
            raise _err(str(e)) from None
        if height_mm == 0:
            layer["channels"].pop("height", None)
        layer["name"] = got["name"]
        layer["meta"] = {"library": {k: got[k] for k in ("source", "id", "res", "licence")}}
        return self.paint_add_layer(node, layer, index, folder)

    def paint_to_nodes(self, node: str) -> dict:
        """Turn the paint of an older scene (its layers kept as data in Field Paint) into nodes: a node for every
        layer, folder, mask and texture, with the same look. New paint is nodes from the start. One undo step."""
        from .graph import read, write

        host = self._paint_host(node)
        if host is None:
            raise _err(f"{node!r} has no paint yet (add a layer first)")
        stack = read(self.scene.graph, host)
        made: list = []

        def change(gr):
            before = set(gr.nodes)
            gr.upgrade_node(host)
            write(gr, host, stack)
            made.extend(sorted(set(gr.nodes) - before))

        self._edit("paint as nodes", change)
        return {"node": host, "layers": len(stack), "nodes": made}

    def paint_detail(self, node: str, detail: int) -> dict:
        """Texels a tile side the paint is laid down at: 0 the surface's own (8 on a new field), 8, 16 or 32 (4x
        and 16x the texels and memory of 8), -1 picks from the finest brush stroke. One undo step."""
        from .node import DETAILS

        if isinstance(detail, bool) or detail not in (-1, 0, *DETAILS):
            raise _err("detail is 0 (the surface's own), -1 (auto), 8, 16 or 32")
        host = self._paint_host(node)
        if host is None:
            raise _err(f"{node!r} has no paint yet (add a layer first)")

        def change(gr):
            gr.set_param(host, "detail", int(detail))

        self._edit(f"paint detail {detail}", change)
        return {"node": host, "detail": int(detail)}

    # -- export --------------------------------------------------------------------------------------------------
    def paint_export(self, node: str, path: str, preset: str = "gltf", size: int = 2048, exr: bool = False,
                     udim: int = 1, faces: int = 5000) -> dict:
        """Export the painted field as a textured mesh with a named preset: gltf (glTF 2.0 + KHR_materials,
        ORM packed), usd (OpenUSD + MaterialX OpenPBR), unreal (BaseColor, ORM, DirectX normal), unity (Albedo +
        alpha, MetallicSmoothness, OpenGL normal), blender (Cycles: separate maps, OpenGL normal). ``exr``: the
        linear maps (roughness, metal, height, emission; colour in linear Rec.709) as half-float EXR (not glTF). ``udim``:
        k > 1 bakes k x k UDIM tiles (1001...) of ``size`` each, with the mesh's UVs across them (OBJ + USD; not
        glTF). ``path``: a folder. Changes nothing in the scene."""
        from . import export as X

        if preset not in X.PRESETS:
            raise _err(f"preset is one of {', '.join(X.PRESETS)}")
        if isinstance(size, bool) or not isinstance(size, int) or size not in (256, 512, 1024, 2048, 4096, 8192):
            raise _err("size must be 256, 512, 1024, 2048, 4096 or 8192")
        if isinstance(udim, bool) or not isinstance(udim, int) or not 1 <= udim <= 10:
            raise _err("udim is 1 (one image) to 10 (10 x 10 tiles)")
        if udim > 1 and preset == "gltf":
            raise _err("glTF has no UDIM tiles: use usd, unreal, unity or blender with udim")
        if exr and preset == "gltf":
            raise _err("glTF reads PNG maps only: use usd, unreal, unity or blender with exr")
        if isinstance(faces, bool) or not isinstance(faces, int) or not 16 <= faces <= 200_000:
            raise _err("faces must be a whole number from 16 to 200000")
        if not isinstance(path, str) or not path.strip():
            raise _err("path is a folder")
        host = self._paint_host(node)
        target = host or node
        try:
            tiles, qm, name = X.prepare(self, target, faces)
            return X.export(tiles, qm, path.strip(), name, preset, size, bool(exr), int(udim))
        except ValueError as e:
            raise _err(f"{target}: {e}") from None
        except OSError as e:
            raise _err(f"could not write {path}: {e}") from None

    # -- AI texturing (opt-in plug-in) ---------------------------------------------------------------------------
    def paint_ai_views(self, node: str, folder: str, views: int = 4, size: int = 768) -> dict:
        """The pictures an image model needs to texture ``node``: from ``views`` cameras round it, a depth, a
        normal and an object-mask image each (PNG in ``folder``), plus the cameras as JSON. Nothing leaves the machine;
        an agent or a script can send them to any model and bring the answers back with paint_ai_texture
        (images=...). Changes nothing in the scene."""
        from . import ai

        f = self._paint_under(node)
        if f is None:
            raise _err(f"there is no field under {node!r}")
        try:
            return ai.render_views(f, folder, int(views), int(size))
        except ValueError as e:
            raise _err(str(e)) from None

    def paint_ai_texture(self, node: str, prompt: str = "", backend: str = "", views: int = 4, size: int = 768,
                         images: list | None = None, cameras: list | None = None, seed: int = 0) -> dict:
        """AI texturing as one ordinary, editable layer (off unless the person set it up): renders depth and
        normal views of ``node`` (paint_ai_views), sends them with ``prompt`` to the image model backend the
        person configured in Preferences > AI texturing (``backend``: its name; a ComfyUI server they run, or an
        HTTP endpoint with their own key; a hosted one only after they allowed sending views to it), and projects
        the pictures it returns back onto the surface, each view where it sees the surface squarely. Or give
        ``images`` (one per camera of ``cameras``, from paint_ai_views) made any other way. The layer carries
        meta.made_by = "ai" and its recipe (prompt, backend, seed, views)."""
        from . import ai

        f = self._paint_under(node)
        if f is None:
            raise _err(f"there is no field under {node!r}")
        try:
            layer = ai.texture_layer(f, prompt, backend, int(views), int(size), images, cameras, int(seed))
        except ai.AIError as e:
            raise _err(str(e)) from None
        return self.paint_add_layer(node, layer)
