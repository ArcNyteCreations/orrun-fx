# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene paint commands (MCP group ``paint``): paint a field node's surface through the Field Paint node after it
(made on first use). Each change is one undo step; the stack is plain data an agent can read back
(``paint_layers``) and its result seen with ``render_final``, ``scene_image`` or ``capture_view``."""

from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING, Any

import numpy as np

PAINT_COMMANDS = ("paint_layers", "paint_add_layer", "paint_set_layer", "paint_remove_layer", "paint_add_mask",
                  "paint_smart_material", "paint_stroke", "paint_project_image")  # fmt: skip
PAINT_READS = ("paint_layers",)
MAX_DABS = 4096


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
    from .node import parse

    if not isinstance(d, dict):
        raise _err("a layer is a dict: {name, channels: {channel: source}, masks: [...], opacity, blend}")
    try:
        parse([d])
    except ValueError as e:
        raise _err(str(e).replace("layer 0: ", "")) from None
    return d


def _check_mask(m) -> dict:
    from splatchar.paint.layers import Mask

    if not isinstance(m, dict):
        raise _err("a mask is a dict: {kind, params, op, lo, hi, contrast, invert, opacity}")
    try:
        Mask(**m)
    except (TypeError, ValueError) as e:
        raise _err(f"mask: {e}") from None
    return m


class PaintCommands:
    """Paint commands; mixed into the Engine (core/commands.py)."""

    if TYPE_CHECKING:
        scene: Any

        def _edit(self, label: str, change, verify=None) -> Any: ...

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
        return json.loads(self.scene.graph["nodes"][host]["params"].get("stack", "[]") or "[]")

    def _set_paint_stack(self, node: str, label: str, edit) -> dict:
        """Change the stack of ``node``'s Field Paint (``edit(list) -> result``), one undo step."""
        host = self._paint_host(node)
        stack = copy.deepcopy(self._paint_stack(host))
        result = edit(stack)
        from .node import parse

        try:
            parse(stack)
        except ValueError as e:
            raise _err(str(e)) from None
        out: dict = {}

        def change(gr):
            h = host
            if h is None:
                from ..fields.commands import _insert_after

                h = gr.add_node("field_paint", gr.unique_id(f"{node}_paint", numbered=False), {})
                _insert_after(gr, node, h, "field")
            gr.set_param(h, "stack", json.dumps(stack))
            out["node"] = h

        self._edit(label, change)
        return {"node": out["node"], "layers": len(stack), **(result or {})}

    # -- reading --------------------------------------------------------------------------------------------------
    def paint_layers(self, node: str) -> dict:
        """The paint layers on field node ``node`` (or of Field Paint node ``node``), bottom first: each layer's
        name, opacity, channels with their sources and masks, as data paint_set_layer takes back."""
        host = self._paint_host(node)
        return {"node": host, "layers": self._paint_stack(host)}

    # -- changing -------------------------------------------------------------------------------------------------
    def paint_add_layer(self, node: str, layer: dict, index: int = -1) -> dict:
        """Add a paint layer to field node ``node``'s surface (a Field Paint node is put after it on first use).
        ``layer``: {"name", "opacity", "channels": {channel: source}, "masks": [...], "blend": {channel: mode}}.
        Channels: albedo (linear ACEScg rgb), roughness, metal, specular, normal, anisotropy, tangent. Sources:
        {"value": v}, {"noise": {scale, octaves, roughness, seed}, "lo", "hi"}, {"bump": {scale, octaves, strength,
        seed}} (normal), {"grooves": {pattern: linear|turned|milled|weld, axis, feed, centre, radius, pitch,
        streak}, "lo", "hi", "strength"} (brushed and machined marks). ``index`` -1 puts it on top."""
        _check_layer(layer)

        def edit(stack):
            i = len(stack) if index is None or int(index) < 0 else min(int(index), len(stack))
            stack.insert(i, layer)
            return {"index": i}

        return self._set_paint_stack(node, f"paint layer {layer.get('name', '')}".strip(), edit)

    def _paint_layer_index(self, stack: list, index) -> int:
        try:
            i = int(index)
        except (TypeError, ValueError):
            raise _err("index must be a whole number") from None
        if i < 0:
            i += len(stack)
        if not 0 <= i < len(stack):
            raise _err(f"no paint layer {index} (there are {len(stack)})")
        return i

    def paint_set_layer(self, node: str, index: int, changes: dict) -> dict:
        """Change paint layer ``index`` of ``node``: any of name, opacity, enabled, channels, masks, blend."""
        if not isinstance(changes, dict):
            raise _err("changes is a dict of layer fields")

        def edit(stack):
            i = self._paint_layer_index(stack, index)
            stack[i] = _check_layer({**stack[i], **changes})
            return {"index": i}

        return self._set_paint_stack(node, "paint layer settings", edit)

    def paint_remove_layer(self, node: str, index: int) -> dict:
        """Remove paint layer ``index`` of ``node``."""

        def edit(stack):
            del stack[self._paint_layer_index(stack, index)]

        return self._set_paint_stack(node, "remove paint layer", edit)

    def paint_add_mask(self, node: str, layer: int, mask: dict) -> dict:
        """Add a mask to paint layer ``layer`` of ``node``: {"kind", "params", "op", "lo", "hi", "contrast",
        "invert", "opacity"}. Kinds: curvature {side}, ao, cavity, thickness, noise {scale, octaves, seed}, height
        {axis, start, end}, facing {direction, power}, region {center, radius | min, max, falloff}, constant,
        feature {name: a named face, edge, corner or part from field_features, width} and strokes {dabs}."""
        _check_mask(mask)

        def edit(stack):
            i = self._paint_layer_index(stack, layer)
            stack[i] = {**stack[i], "masks": [*stack[i].get("masks", []), mask]}
            return {"index": i}

        return self._set_paint_stack(node, f"paint mask {mask.get('kind', '')}", edit)

    def paint_smart_material(self, node: str, name: str, opacity: float = 1.0, grooves: dict | None = None) -> dict:
        """Add a smart material's layers to ``node`` (``name`` a built-in: brushed_aluminium, turned_steel,
        milled_aluminium, weld_bead, painted_metal_worn, bare_steel, rust, dust, dirt_cavities, skin_base, or a
        saved .json). ``grooves`` overrides the marks of the machined ones: axis, centre, feed, radius, pitch..."""
        from splatchar.paint.layers import layers_to_json
        from splatchar.paint.smart import smart_material_layers

        try:
            layers = smart_material_layers(str(name))
        except ValueError as e:
            raise _err(str(e)) from None
        opacity = _num(opacity, "opacity", 0.0, 1.0)
        if grooves is not None and not isinstance(grooves, dict):
            raise _err("grooves is a dict (axis, centre, feed, radius, pitch, streak, pattern)")
        stack_add, arrays = layers_to_json(layers)
        if arrays:
            raise _err(f"smart material {name!r} carries images; it can't go on bricks yet")
        for d in stack_add:
            d["opacity"] = float(d.get("opacity", 1.0)) * opacity
            d.setdefault("meta", {})["smart"] = str(name)
            if grooves:
                for spec in d.get("channels", {}).values():
                    if "grooves" in spec:
                        spec["grooves"] = {**spec["grooves"], **grooves}

        def edit(stack):
            first = len(stack)
            stack.extend(stack_add)
            return {"index": first, "added": len(stack_add)}

        return self._set_paint_stack(node, f"smart material {name}", edit)

    def paint_stroke(self, node: str, points: list, radius: float, color: list | None = None,
                     roughness: float | None = None, metal: float | None = None, hardness: float = 0.5,
                     flow: float = 1.0, spacing: float | None = None, layer: int | None = None) -> dict:
        """A brush stroke on ``node``'s surface along the 3D polyline ``points`` (metres, world; points off the
        surface paint what lies within ``radius`` of them). A new layer gets ``color`` (sRGB 0..1), ``roughness``
        and ``metal``; ``layer`` adds the stroke to an existing stroke layer instead. Dabs every ``spacing``
        (default a quarter of the radius), each full out to ``hardness`` of the radius and soft to its rim."""
        from splatchar.paint.colors import srgb_to_acescg

        if not isinstance(points, (list, tuple)) or not points:
            raise _err("points must be a list of [x, y, z]")
        pts = np.array([_vec3(p, "each point") for p in points], np.float64)
        radius = _num(radius, "radius", 1e-6, 100.0)
        spacing = radius * 0.25 if spacing is None else _num(spacing, "spacing", 1e-7, 100.0)
        hardness = _num(hardness, "hardness", 0.0, 1.0)
        flow = _num(flow, "flow", 0.0, 1.0)
        with np.errstate(over="ignore"):
            steps = np.ceil(np.linalg.norm(np.diff(pts, axis=0), axis=1) / spacing) if len(pts) > 1 else np.zeros(0)
        total = 1 + float(steps.sum())
        if not np.isfinite(total) or total > MAX_DABS:
            raise _err(f"the stroke needs {total:.0f} dabs (at most {MAX_DABS}); use a larger spacing")
        dabs = [pts[0]]
        for a, b, n in zip(pts[:-1], pts[1:], steps.astype(np.int64).tolist(), strict=True):
            dabs += [a + (b - a) * (i / n) for i in range(1, n + 1)]
        rows = [[*map(float, d), radius, hardness, flow] for d in dabs]
        channels: dict = {}
        if color is not None:
            channels["albedo"] = {"value": [float(x) for x in srgb_to_acescg([_vec3(color, "color")])[0]]}
        if roughness is not None:
            channels["roughness"] = {"value": _num(roughness, "roughness", 0.0, 1.0)}
        if metal is not None:
            channels["metal"] = {"value": _num(metal, "metal", 0.0, 1.0)}

        def edit(stack):
            if layer is not None:
                i = self._paint_layer_index(stack, layer)
                masks = stack[i].get("masks", [])
                k = next((j for j, m in enumerate(masks) if m.get("kind") == "strokes"), None)
                if k is None:
                    raise _err(f"paint layer {i} has no strokes (start one without layer=)")
                masks = copy.deepcopy(masks)
                if len(masks[k]["params"]["dabs"]) + len(rows) > 16 * MAX_DABS:
                    raise _err("that stroke layer is full; start a new one")
                masks[k]["params"]["dabs"] += rows
                stack[i] = {**stack[i], "masks": masks}
                return {"index": i, "dabs": len(rows)}
            if not channels:
                raise _err("give color, roughness or metal for a new stroke layer (or layer= to add to one)")
            stack.append({"name": "Strokes", "channels": channels,
                          "masks": [{"kind": "strokes", "params": {"dabs": rows}}]})
            return {"index": len(stack) - 1, "dabs": len(rows)}

        return self._set_paint_stack(node, "paint stroke", edit)

    def paint_project_image(self, node: str, image: str, camera: dict, channel: str = "albedo",
                            opacity: float = 1.0) -> dict:
        """Project an image file onto ``node``'s surface from a camera ({"position", "target", "up", "fov"
        degrees across}) as a new layer: what the camera sees gets the image (its alpha too); hidden or back-
        facing surface is left alone. ``channel``: albedo, or roughness / metal from the image's red."""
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
