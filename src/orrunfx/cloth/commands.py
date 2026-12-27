# SPDX-License-Identifier: GPL-3.0-or-later
"""Pattern commands of the command API (MCP group ``pattern``): edit a garment's flat pattern.

The 2D pattern window sends exactly these commands, so a person and an agent edit patterns the same way
and every edit is one undo step. Each edit works on a copy of the garment, re-meshes it at the garment's
resolution to check it still makes cloth, and only then replaces the old one; a refused edit changes nothing.
Results carry ``warnings``: sentences about anything the edit could not carry over exactly.

Units: pattern coordinates (u, v) in metres. Edge i of a panel runs from outline point i to point i + 1.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from typing import Any

import numpy as np

from . import edit as E
from . import pattern as PT

# these change how cloth is drawn or what it is laid on, not what it does: simulated frames stay
KEEPS_FRAMES = ("set_cloth_finish", "set_garment_trim", "add_body_guide", "remove_body_guide")
PATTERN_COMMANDS = (
    "describe_pattern", "add_panel", "remove_panel", "set_panel", "set_fabric", "set_cloth_finish",
    "set_garment_trim", "list_closures", "set_closure", "duplicate_panel", "transform_panel",
    "move_pattern_points", "set_pattern_point", "insert_pattern_point", "delete_pattern_point",
    "set_edge_curve", "bend_edge", "add_dart", "add_hole", "add_fold", "add_notch", "remove_pattern_item",
    "add_seam", "remove_seam", "flip_seam", "arrangement_points", "arrange_panel", "add_body_guide", "remove_body_guide",
    "list_body_guides", "set_edge_length",
    "list_stitch_styles", "set_seam_stitch", "list_fastener_styles", "add_fastener", "set_fastener",
    "remove_fastener", "add_tack", "remove_tack", "rip_seam", "remove_fray", "pinch", "add_size", "set_size", "remove_size", "place_hardware",
    "pattern_image", "auto_sew", "trace_pattern",
)  # fmt: skip


WRAP_MAX = 0.9 * math.pi  # the widest angle a panel wraps around the body when arranged [rad]


def _r(x: float) -> float:
    return round(float(x), 5)


def _autosew():
    from . import autosew

    return autosew


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


class PatternCommands:
    scene: Any  # what the engine that mixes this in gives it
    sim: Any
    _checkpoint: Any
    _invalidate: Any

    # -- plumbing ------------------------------------------------------------------------
    def _garment(self, garment: str):
        from ..scene.scene import Garment

        obj = self._find(garment)
        if not isinstance(obj, Garment):
            raise _err(f"{garment!r} is not a garment")
        return obj

    def _pattern_edit(self, garment: str, label: str, fn) -> list[str]:
        """Run fn(garment copy, attachments copy, snaps copy) -> warnings; check the result meshes; commit."""
        from ..core.commands import _check_materials
        from . import closures, grading
        from .pattern import build_garment

        old = self._garment(garment)
        g = copy.deepcopy(old)
        att = copy.deepcopy(self.scene.attachments)
        snaps = copy.deepcopy(self.scene.snaps)
        try:
            warns = fn(g, att, snaps) or []
            if g.closures:
                snaps, more = closures.after_edit(g, snaps)
                warns = [*warns, *more]
            grading.after_edit(old, g)  # sizes stay in step (an edit at a non-base size changes only that size)
            _check_trims(g)
            if g.panels:
                gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
                if getattr(g, "frays", None):
                    from .stitching import fray_layout

                    fray_layout(gm, g.panels, g.frays)
            _check_materials(g)
        except E.EditError as e:
            raise _err(str(e)) from None
        except grading.GradingError as e:
            raise _err(str(e)) from None
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise _err(f"the pattern would not make cloth: {e}") from None
        self._checkpoint(label)
        i = self.scene.garments.index(old)
        self.scene.garments[i] = g  # swap, never change in place: the UI thread may be drawing the old one
        self.scene.attachments = att
        self.scene.snaps = snaps
        self._invalidate()
        return warns

    def _panel_result(self, garment: str, panel: str | None, warns: list[str]) -> dict:
        out: dict[str, Any] = {"garment": garment, "warnings": warns}
        if panel is not None:
            g = self._garment(garment)
            names = [p.name for p in g.panels]
            if panel in names:
                out["panel"] = _describe_panel(g, g.panels[names.index(panel)])
        return out

    # -- reading -------------------------------------------------------------------------
    def describe_pattern(self, garment: str) -> dict:
        """The garment's flat pattern: every panel (outline points, edges with lengths and what they are
        sewn to, curves, darts, holes, fold lines, notches, fabric, where it sits in the 2D window and in 3D)
        and every seam with its edge lengths and a check (matched, gathered, twisted?). Lengths in metres."""
        g = self._garment(garment)
        return {
            "garment": g.name,
            "resolution": g.resolution,
            "panels": [_describe_panel(g, p) for p in g.panels],
            "seams": E.seam_report(g),
            "tacks": [{"a": t.a, "b": t.b} for t in g.tacks],
            "fasteners": [_describe_fastener(f) for f in g.fasteners],
            "frays": [dataclasses.asdict(f) for f in getattr(g, "frays", None) or ()],
            "grading": _grading().describe(g),
        }

    # -- panels --------------------------------------------------------------------------
    def add_panel(self, garment: str, name: str, outline: list | None = None, shape: str = "rectangle",
                  size: list[float] | None = None, sides: int = 6, layout: list[float] | None = None,
                  position: list[float] | None = None, rotation: list[float] | None = None,
                  material: str | None = None) -> dict:  # fmt: skip
        """Add a panel to a garment. Give its outline ([[u, v], ...] in metres), or a shape: rectangle,
        ellipse (four Bézier edges) or polygon (``sides``), ``size`` [width, height] (default 0.4 x 0.6).
        layout: where it sits in the 2D window; position / rotation (XYZ degrees): where it starts in 3D.
        material: a fabric from list_materials (default: the garment's first panel's)."""
        from ..scene.scene import Panel

        def fn(g, _att, _snaps):
            if not isinstance(name, str) or not name or ":" in name or name in [p.name for p in g.panels]:
                raise E.EditError(f"{name!r} cannot name a panel: it is empty, has a ':' or is taken")
            curves = None
            if outline is not None:
                pts = [E._uv(q) for q in outline]
                if len(pts) < 3:
                    raise E.EditError("an outline needs at least three points")
            else:
                pts, curves = E.shape_outline(shape, size if size is not None else (0.4, 0.6), sides)
            lay = None if layout is None else E._uv(layout, "layout")  # None: in the row after the others
            mat = material or (g.panels[0].material if g.panels else "cotton")
            g.panels.append(Panel(name, pts, position=tuple(position or (0.0, 0.0, 1.0)),
                                  rotation=tuple(rotation or (90.0, 0.0, 0.0)), material=mat, curves=curves,
                                  layout=lay))  # fmt: skip
            return []

        return self._panel_result(garment, name, self._pattern_edit(garment, f"add panel {name}", fn))

    def remove_panel(self, garment: str, panel: str) -> dict:
        """Remove a panel, with its seams, tacks, pins and snaps."""
        warns = self._pattern_edit(garment, f"remove panel {panel}",
                                   lambda g, att, sn: E.remove_panel(g, panel, att, sn))  # fmt: skip
        return self._panel_result(garment, None, warns)

    def set_panel(self, garment: str, panel: str, name: str | None = None, material: str | None = None,
                  layout: list[float] | None = None, position: list[float] | None = None,
                  rotation: list[float] | None = None, wrap_radius: float | None = None,
                  layer: int | None = None) -> dict:  # fmt: skip
        """Change a panel: rename it (every seam and pin follows), its fabric (see list_materials), where it
        sits in the 2D window (layout), where it starts in 3D (position, rotation in XYZ degrees, wrap_radius
        to roll it around the body), or its layer (0 next to the body, higher outside; -1 = the garment's)."""

        def fn(g, att, sn):
            p = g.panels[E.panel_index(g, panel)]
            if material is not None:
                p.material = material
            if layout is not None:
                p.layout = E._uv(layout, "layout")
            for key, val in (("position", position), ("rotation", rotation)):
                if val is not None:
                    if len(val) != 3 or not all(isinstance(x, int | float) and math.isfinite(x) for x in val):
                        raise E.EditError(f"{key} needs 3 finite numbers")
                    setattr(p, key, tuple(float(x) for x in val))
            if wrap_radius is not None:
                if wrap_radius < 0:
                    raise E.EditError("wrap_radius cannot be negative")
                p.wrap_radius = float(wrap_radius)
            if layer is not None:
                if isinstance(layer, bool) or not isinstance(layer, int) or not -1 <= layer <= 20:
                    raise E.EditError("layer is a whole number 0 to 20, or -1 for the garment's layer")
                p.layer = None if layer < 0 else layer
            if name is not None and name != panel:
                return E.rename_panel(g, panel, name, att, sn)
            return []

        warns = self._pattern_edit(garment, f"edit panel {panel}", fn)
        return self._panel_result(garment, name or panel, warns)

    def set_fabric(self, garment: str, material: str | None = None, stiffness: float | None = None) -> dict:
        """The fabric of a whole garment or cloth sheet, every panel at once (see list_materials), and its ``stiffness``:
        how many times its fabric's own stiffness against bending (1 = as the fabric is, 0.01 to 1000). One undo step."""
        if stiffness is not None and (isinstance(stiffness, bool) or not isinstance(stiffness, int | float) or not 0.01 <= stiffness <= 1000.0):
            raise _err("stiffness is a number from 0.01 to 1000 (1 = as the fabric is)")

        def fn(g, _att, _sn):
            for p in g.panels:
                if material is not None:
                    p.material = material
                if stiffness is not None:
                    p.stiffness = float(stiffness)
            return []

        return self._panel_result(garment, None, self._pattern_edit(garment, f"fabric of {garment}", fn))

    def set_cloth_finish(self, garment: str, solidify: bool | None = None, thickness: float | None = None, offset: float | None = None,
                         rim: bool | None = None, subdivisions: int | None = None, stitches: bool | None = None) -> dict:
        """How final renders draw a garment: ``solidify`` gives the sheet its ``thickness`` in metres (0 = the fabric's own),
        grown to ``offset`` -1 (all inwards) to 1 (all outwards), with a rolled ``rim`` at its hems; ``subdivisions`` (0 to 4)
        smooths it; ``stitches`` draws its topstitching as thread. The simulation stays as it is. One undo step."""
        g = next((g for g in self.scene.garments if g.name == garment), None)
        if g is None:
            raise _err(f"no garment named {garment!r}; garments: {[g.name for g in self.scene.garments]}")
        for word, v, lo, hi in (("thickness", thickness, 0.0, 0.05), ("offset", offset, -1.0, 1.0), ("subdivisions", subdivisions, 0, 4)):
            if v is not None and (isinstance(v, bool) or not isinstance(v, int if word == "subdivisions" else int | float) or not lo <= v <= hi):
                raise _err(f"{word} is a {'whole ' if word == 'subdivisions' else ''}number from {lo} to {hi}, got {v!r}")
        for word, v in (("solidify", solidify), ("rim", rim), ("stitches", stitches)):
            if v is not None and not isinstance(v, bool):
                raise _err(f"{word} is true or false, got {v!r}")
        new = {"solidify": solidify, "solid_thickness": thickness, "solid_offset": offset, "solid_rim": rim,
               "subdivisions": subdivisions, "render_stitches": stitches}  # fmt: skip
        new = {k: v for k, v in new.items() if v is not None and v != getattr(g, k)}
        if new:
            self._checkpoint(f"finish of {garment}")
            for k, v in new.items():
                setattr(g, k, v)
        return {"garment": garment, "solidify": g.solidify, "thickness": g.solid_thickness, "offset": g.solid_offset, "rim": g.solid_rim,
                "subdivisions": g.subdivisions, "stitches": g.render_stitches}  # fmt: skip

    def set_garment_trim(self, garment: str, quilting: float | None = None, binding: str | None = None, binding_width: float | None = None,
                         ring_inner: float | None = None, ring_wire: float | None = None) -> dict:
        """What a tailor adds to a garment, drawn in final renders: ``quilting`` = the width of its stitched channels in metres
        (0.015 to 0.1; 0 takes it out), ``binding`` = the material of a tape folded over every open edge ("none" takes it off)
        and ``binding_width`` in metres (0.004 to 0.04). On chainmail, ``ring_inner`` = the hole of a ring and ``ring_wire`` = how
        thick its wire is, in metres (the hole 4 to 12 times the wire). One undo step."""
        from . import mail
        from . import materials as mats
        from .tailor import free_edges

        g = next((g for g in self.scene.garments if g.name == garment), None)
        if g is None:
            raise _err(f"no garment named {garment!r}; garments: {[g.name for g in self.scene.garments]}")
        if quilting is not None and (isinstance(quilting, bool) or not isinstance(quilting, int | float) or not (quilting == 0 or 0.015 <= quilting <= 0.1)):
            raise _err(f"quilting is a channel width from 0.015 to 0.1 m, or 0 for none, got {quilting!r}")
        if binding is not None and binding != "none" and (binding not in mats.SHEETS or mats.SHEETS[binding].lock):
            raise _err(f"binding is a sheet material or none, got {binding!r}; choose from {sorted(k for k, m in mats.SHEETS.items() if not m.lock)}")
        if binding_width is not None and (isinstance(binding_width, bool) or not isinstance(binding_width, int | float) or not 0.004 <= binding_width <= 0.04):
            raise _err(f"binding_width is a number from 0.004 to 0.04 m, got {binding_width!r}")
        linked = any(mats.sheet(p.material).lock for p in g.panels)
        size = {"inner": mail.INNER, "wire": mail.WIRE, **(g.rings or {})}
        rings = copy.deepcopy(g.rings)
        if ring_inner is not None or ring_wire is not None:
            if not linked:
                raise _err(f"{garment!r} is not chainmail: ring sizes are for the fabrics mail and mail_light")
            for k, v in (("inner", ring_inner), ("wire", ring_wire)):
                if v is not None:
                    if isinstance(v, bool) or not isinstance(v, int | float) or not 0.0003 <= v <= 0.1:
                        raise _err(f"ring_{k} is a size in metres, got {v!r}")
                    size[k] = float(v)
            if not mail.SLIMMEST <= round(size["inner"] / size["wire"], 6) <= mail.WIDEST or size["inner"] < 0.003:
                raise _err(f"a ring's hole is at least 3 mm and {mail.SLIMMEST:g} to {mail.WIDEST:g} times its wire, "
                           f"got {size['inner'] * 1000:.1f} mm on {size['wire'] * 1000:.1f} mm wire")  # fmt: skip
            rings = size
        if quilting and linked:
            raise _err("chainmail can't be quilted")
        quilt, bound = copy.deepcopy(g.quilt), copy.deepcopy(g.bindings)
        if quilting is not None:
            quilt = {**(quilt or {"pattern": "channels"}), "spacing": float(quilting)} if quilting else None
        if binding == "none":
            bound = []
        elif binding is not None or (binding_width is not None and bound):
            wide = float(binding_width or (bound[0]["width"] if bound else 0.012))
            made = binding or bound[0]["material"]
            bound = [{"panel": p, "edge": e, "width": wide, "material": made} for p, e in free_edges(g)]
        if quilt != g.quilt or bound != g.bindings or rings != g.rings:
            self._checkpoint(f"trim of {garment}")
            if quilt and not g.quilt:
                g.subdivisions = max(g.subdivisions, 3)  # fine enough to show the channels
            g.quilt, g.bindings, g.rings = quilt, bound, rings
        return {"garment": garment, "quilting": g.quilt["spacing"] if g.quilt else 0.0, "binding": g.bindings[0]["material"] if g.bindings else "none",
                "binding_width": g.bindings[0]["width"] if g.bindings else 0.0, "subdivisions": g.subdivisions, "rings": size if linked else None}  # fmt: skip

    def list_closures(self, garment: str) -> list[dict]:
        """The buttons and zippers of a garment that can open and close in the shot: name, kind, and when they do."""
        g = next((g for g in self.scene.garments if g.name == garment), None)
        if g is None:
            raise _err(f"no garment named {garment!r}; garments: {[g.name for g in self.scene.garments]}")
        return [{"name": c["name"], "kind": c["kind"], "opens": c.get("opens"), "closes": c.get("closes"), "start": c.get("first", "top")} for c in g.closures]

    def set_closure(self, garment: str, closure: str = "", opens: list[float] | None = None, closes: list[float] | None = None,
                    start: str = "top") -> dict:
        """When a garment's buttons or zipper open and close in the shot: ``opens`` and ``closes`` are [start, end] in seconds,
        one button or tooth after the other from ``start`` (top or bottom; closing runs back the other way). Neither: it
        stays shut. The outfit does not need fitting again. One undo step."""
        from .closures import find, set_times

        try:
            g, c = find(self.scene, garment, closure)
            set_times(copy.deepcopy(self.scene), garment, c["name"], opens, closes, start)  # refuses before anything changes
        except ValueError as e:
            raise _err(str(e)) from None
        self._checkpoint(f"{c['kind']} of {garment}")
        c = set_times(self.scene, garment, c["name"], opens, closes, start)
        self._invalidate()
        return {"garment": garment, "closure": c["name"], "kind": c["kind"], "opens": c["opens"], "closes": c["closes"], "start": c["first"]}

    def duplicate_panel(self, garment: str, panel: str, name: str, mirror: str = "none") -> dict:
        """Copy a panel (seams are not copied). mirror "u" flips it left to right (a left sleeve from a right
        one) and links the copy as its mirror; "v" flips it top to bottom; "none" copies it as it is."""
        if mirror not in ("none", "u", "v"):
            raise _err('mirror is "none", "u" or "v"')

        def fn(g, _att, _sn):
            src = g.panels[E.panel_index(g, panel)]
            if not isinstance(name, str) or not name or ":" in name or name in [p.name for p in g.panels]:
                raise E.EditError(f"{name!r} cannot name a panel: it is empty, has a ':' or is taken")
            p = copy.deepcopy(src)
            p.name = name
            if src.layout is not None:  # placed by hand: put the copy just right of it
                width = max(q[0] for q in src.outline) - min(q[0] for q in src.outline)
                p.layout = (src.layout[0] + width + 0.1, src.layout[1])
            else:
                p.layout = None
            p.mirror = panel if mirror != "none" else ""
            g.panels.append(p)
            for f in [f for f in g.fasteners if f.panel == panel and f.to is None]:  # its rivets come along
                g.fasteners.append(dataclasses.replace(f, name=_fresh_name(g, f.kind), panel=name))
            if mirror != "none":
                E.transform_panel(g, name, [[-1, 0], [0, 1]] if mirror == "u" else [[1, 0], [0, -1]])
                pos = list(p.position)
                pos[0] = -pos[0] if mirror == "u" else pos[0]
                p.position = tuple(pos)
            return []

        return self._panel_result(garment, name, self._pattern_edit(garment, f"duplicate {panel}", fn))

    def transform_panel(self, garment: str, panel: str, rotate: float = 0.0, scale: list[float] | None = None,
                        flip: str = "none") -> dict:  # fmt: skip
        """Turn (degrees, counter-clockwise), scale ([su, sv]) or flip ("u" or "v") a panel's pattern about its
        centre; holes, fold lines and curve handles go with it. Scaling changes the cloth's size."""
        import numpy as np

        if flip not in ("none", "u", "v"):
            raise _err('flip is "none", "u" or "v"')

        def fn(g, _att, _sn):
            p = g.panels[E.panel_index(g, panel)]
            su, sv = E._uv(scale if scale is not None else (1.0, 1.0), "scale")
            if su <= 0 or sv <= 0:
                raise E.EditError("scale must be positive (use flip to mirror)")
            a = math.radians(float(rotate))
            m = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.diag([su, sv])
            if flip != "none":
                m = np.diag([-1.0, 1.0] if flip == "u" else [1.0, -1.0]) @ m
            pts = np.asarray(p.outline, float)
            return E.transform_panel(g, panel, m, tuple(pts.mean(0)))

        return self._panel_result(garment, panel, self._pattern_edit(garment, f"transform {panel}", fn))

    # -- arrangement: where panels start on the body ----------------------------------------
    def _arrangement(self, gap: float):
        from . import arrange as A

        if not (0.0 <= float(gap) <= 0.5):
            raise _err("gap is the start clearance from the body in metres, 0 to 0.5")
        pts, names, warns = A.body_points(self.scene, self.sim)
        if not len(pts):
            raise _err("there is no body to arrange on: add a character, a mesh collider or animated boxes first")
        return A.arrangement_points(A.regions(pts), float(gap)) + A.guide_points(self.scene, float(gap)), names, warns

    def add_body_guide(self, name: str, character: str, start: str, end: str, radius: float, depth: float = 0.0,
                       points: int = 4) -> dict:  # fmt: skip
        """Add a guide of your own to a person's body: a cylinder between two of their joints (``start`` to ``end``, as
        list_body_guides names them), ``radius`` wide and ``depth`` deep [m] (0: round), with ``points`` places around it near each
        end that panels can be put on (arrange_panel). For a bag, a tail, a forearm guard. A guide of the same name is replaced."""
        from . import arrange as A
        from .worn import check_guides

        c = next((c for c in self.scene.characters if c.name == character), None)
        if c is None or A.rest_body(c) is None:
            raise _err(f"{character!r} is not a person made in the app")
        joints = A.rest_joints(c)
        for j in (start, end):
            if j not in joints:
                raise _err(f"{character} has no joint {j!r}; it has: {', '.join(sorted(joints))}")
        if float(np.linalg.norm(joints[start] - joints[end])) < 0.01:
            raise _err("the two joints lie in the same place: a guide needs a length")
        if not isinstance(name, str) or not name.strip() or len(name) > 60:
            raise _err("a guide's name is a text of 1 to 60 letters")
        new = {"name": name.strip(), "character": character, "start": start, "end": end, "radius": float(radius),
               "depth": float(depth or radius), "points": points}
        old = self.scene.body_guides
        self.scene.body_guides = [x for x in old if x["name"] != new["name"]] + [new]
        try:
            check_guides(self.scene)
        except ValueError as e:
            self.scene.body_guides = old
            raise _err(str(e)) from None
        self._checkpoint(f"body guide {new['name']}")
        return {**new, "places": [p["name"] for p in A.guide_points(self.scene) if p["region"] == new["name"]]}

    def remove_body_guide(self, name: str) -> dict:
        """Take a body guide away. Panels already put on it stay where they are."""
        left = [x for x in self.scene.body_guides if x["name"] != name]
        if len(left) == len(self.scene.body_guides):
            raise _err(f"no body guide {name!r}")
        self._checkpoint(f"remove body guide {name}")
        self.scene.body_guides = left
        return {"guides": [x["name"] for x in left]}

    def list_body_guides(self, character: str = "") -> dict:
        """The body guides you added, and with ``character`` that person's joints a guide can go between."""
        from . import arrange as A

        c = next((c for c in self.scene.characters if c.name == character), None)
        if character and (c is None or A.rest_body(c) is None):
            raise _err(f"{character!r} is not a person made in the app")
        return {"guides": [dict(x) for x in self.scene.body_guides if not character or x["character"] == character],
                "joints": sorted(A.rest_joints(c)) if c is not None else []}

    def arrangement_points(self, gap: float = 0.03) -> dict:
        """Where panels can be put on the body before sewing, as Marvelous Designer's arrangement points:
        named points around the torso (front, back, left, right at chest, waist, hip), the neck, and each arm
        and leg (front, back, outside, inside; upper and lower). Each has its position, the way a panel there
        faces (normal), up along the body, and the radius a panel wraps around. ``gap``: start clearance [m]."""
        points, names, warns = self._arrangement(gap)
        return {"body": names, "warnings": warns,
                "points": [{"name": p["name"], "label": p["label"], "region": p["region"],
                            "position": [_r(x) for x in p["position"]], "normal": [_r(x) for x in p["normal"]],
                            "up": [_r(x) for x in p["up"]], "radius": _r(p["radius"])} for p in points]}  # fmt: skip

    def arrange_panel(self, garment: str, panel: str, point: str, wrap: bool = True, offset: float = 0.0,
                      gap: float = 0.03) -> dict:  # fmt: skip
        """Put a panel on the body at an arrangement point (see arrangement_points): its centre on the point,
        facing out from the body, its v running up along the body. ``wrap`` rolls it around the body part
        (default) so sewing only closes short gaps; False keeps it flat, ``gap`` clear of the body.
        ``offset`` slides it up (+) or down along the body [m]. The pattern itself is unchanged (its points
        slide so the middle of its width is at u = 0, where it touches the body). Only where the panel starts
        changes; simulate to sew it."""
        import numpy as np

        from . import arrange as A
        from .pattern import build_garment, euler_from_matrix

        points, _, body_warns = self._arrangement(gap)
        by_name = {p["name"]: p for p in points}
        if point not in by_name:
            raise _err(f"no arrangement point {point!r}; this body has: {', '.join(by_name) or 'none'}")
        pt = by_name[point]

        def fn(g, _att, _sn):
            p = g.panels[E.panel_index(g, panel)]
            warns = list(body_warns)
            cleared = [k for k in ("rings", "spine", "wide", "path") if getattr(p, k, None)]
            if getattr(p, "cone_apex", None) is not None:
                cleared.append("cone_apex")
            for k in cleared:
                setattr(p, k, None)
            if cleared:
                warns.append(f"{panel}: its own laying ({', '.join(cleared)}) was replaced by the arrangement")
            cv = E.recentre_panel(g, panel)
            pos, m, radius = A.placement(pt, cv, bool(wrap), float(offset))
            if wrap:  # never more than half way round, so a front and a back meet at the sides, not overlap
                span = float(np.ptp(np.asarray(p.outline, float)[:, 0]))
                pt2 = pt
                if span > WRAP_MAX * pt["radius"]:
                    grow = span / WRAP_MAX - pt["radius"]
                    pt2 = {**pt, "radius": span / WRAP_MAX, "position": pt["position"] + pt["normal"] * grow}
                pos, m, radius = A.placement(pt2, cv, True, float(offset))
            p.position = tuple(float(x) for x in pos)
            p.rotation = tuple(float(x) for x in euler_from_matrix(m))
            p.wrap_radius = float(radius)
            # does it start touching another panel of the garment? (the solver refuses cloth that intersects)
            mesh = build_garment(g.panels, g.seams, g.resolution, g.tacks)
            i = E.panel_index(g, panel)
            mine = mesh.vertex_panel == i
            if mine.any() and (~mine).any():
                from scipy.spatial import cKDTree

                d, j = cKDTree(mesh.positions[~mine]).query(mesh.positions[mine])
                if float(d.min()) < 0.5 * g.resolution:
                    other = g.panels[int(mesh.vertex_panel[~mine][j[int(d.argmin())]])].name
                    warns.append(f"{panel} starts touching {other}: move one of them (another point, or offset)")
            return warns

        own = next((g for g in self.scene.body_guides if g["name"] == pt["region"]), None)
        people = [c.name for c in self.scene.characters if A.rest_body(c) is not None]
        others = len(self.scene.animated_boxes) + len(self.scene.mesh_colliders) + len(self.scene.characters) - len(people)
        warns = self._pattern_edit(garment, f"arrange {panel} on {point}", fn)
        if own is not None or (len(people) == 1 and not others):  # put on a person: from now on it is part of what they wear
            from .worn import join

            join(self.scene, own["character"] if own is not None else people[0], garment)
        return self._panel_result(garment, panel, warns)

    # -- points --------------------------------------------------------------------------
    def move_pattern_points(self, garment: str, panel: str, points: list[int], offset: list[float]) -> dict:
        """Move outline points of a panel by offset [du, dv] metres (their curve handles move with them)."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"move points of {panel}", lambda g, *_: E.move_points(g, panel, list(points), offset)))

    def set_edge_length(self, garment: str, panel: str, edge: int, length: float, anchor: str = "start") -> dict:
        """Make an edge exactly ``length`` metres long, keeping its start corner, end corner or middle
        (``anchor``) in place; a curved edge keeps its shape and the edges beside it follow."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"length of {panel} edge {edge}", lambda g, *_: E.set_edge_length(g, panel, edge, length, anchor)))

    def set_pattern_point(self, garment: str, panel: str, point: int, uv: list[float]) -> dict:
        """Put one outline point at [u, v] metres exactly."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"move point {panel}:{point}", lambda g, *_: E.set_point(g, panel, point, uv)))

    def insert_pattern_point(self, garment: str, panel: str, edge: int, at: float = 0.5) -> dict:
        """Split an edge with a new outline point at share ``at`` (0 to 1) of its length. The new point is
        point edge + 1; later edges are renumbered and every seam, dart, notch and pin follows them."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"add point to {panel}:{edge}",
            lambda g, att, sn: E.insert_point(g, panel, edge, at, att, sn)))

    def delete_pattern_point(self, garment: str, panel: str, point: int) -> dict:
        """Remove an outline point; its two edges join into one straight edge (refused if both are sewn)."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"delete point {panel}:{point}",
            lambda g, att, sn: E.delete_point(g, panel, point, att, sn)))

    # -- edges ---------------------------------------------------------------------------
    def set_edge_curve(self, garment: str, panel: str, edge: int, c1: list[float] | None = None,
                       c2: list[float] | None = None) -> dict:  # fmt: skip
        """Make an edge a cubic Bézier with control points c1 and c2 ([u, v] metres), or straight (omit both)."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"curve {panel}:{edge}", lambda g, *_: E.set_curve(g, panel, edge, c1, c2)))

    def bend_edge(self, garment: str, panel: str, edge: int, amount: float) -> dict:
        """Bow an edge by ``amount`` metres at its middle: positive outward, negative inward (a scooped neckline)."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"bend {panel}:{edge}", lambda g, *_: E.bend_edge(g, panel, edge, amount)))

    # -- inside the panel ----------------------------------------------------------------
    def add_dart(self, garment: str, panel: str, edge: int, at: float = 0.5, width: float = 0.03,
                 depth: float = 0.1) -> dict:  # fmt: skip
        """Cut a dart into a straight edge: ``width`` metres across where it meets the edge (its middle at share
        ``at``), its tip ``depth`` metres in. Sewing closes it, so the flat panel takes a curve."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"dart on {panel}:{edge}", lambda g, *_: E.add_dart(g, panel, edge, at, width, depth)))

    def add_hole(self, garment: str, panel: str, at: list[float], size: float = 0.01) -> dict:
        """Punch a square hole ``size`` metres across at [u, v] (a belt's hole for a prong, an eyelet)."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"hole in {panel}", lambda g, *_: E.add_hole(g, panel, at, size)))

    def add_fold(self, garment: str, panel: str, start: list[float], end: list[float], angle: float = 180.0,
                 end_angle: float | None = None) -> dict:  # fmt: skip
        """Add an internal line from start to end ([u, v]) that the mesh follows, resting folded by ``angle``
        degrees (the part left of the line turns towards the panel's front; 0 is a plain internal line).
        end_angle: the fold's angle at its end, running evenly from ``angle`` at the start (a fold that
        fades out, a collar that opens); omit for the same angle all along."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"fold line on {panel}", lambda g, *_: E.add_fold(g, panel, start, end, angle, end_angle)))

    def add_notch(self, garment: str, panel: str, edge: int, at: float = 0.5) -> dict:
        """Mark a notch at share ``at`` of an edge, to line seams up by (it does not change the cloth)."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"notch on {panel}:{edge}", lambda g, *_: E.add_notch(g, panel, edge, at)))

    def remove_pattern_item(self, garment: str, panel: str, what: str, index: int) -> dict:
        """Remove one dart, hole, fold line, notch or inner dart of a panel: what is darts, holes, folds,
        notches or inner_darts; index counts from 0 as describe_pattern lists them."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"remove {what} of {panel}", lambda g, *_: E.remove_item(g, panel, what, index)))

    # -- seams ---------------------------------------------------------------------------
    def add_seam(self, garment: str, a: str, a_edge: int, b: str, b_edge: int, reverse: bool = True) -> dict:
        """Sew edge a_edge of panel a to edge b_edge of panel b. reverse (usual for two panels facing each
        other) joins the start of edge a to the end of edge b. Edges of different lengths gather."""
        warns = self._pattern_edit(garment, f"sew {a}:{a_edge} to {b}:{b_edge}",
                                   lambda g, *_: E.add_seam(g, a, a_edge, b, b_edge, reverse))  # fmt: skip
        out = self._panel_result(garment, None, warns)
        out["seams"] = E.seam_report(self._garment(garment))
        return out

    def remove_seam(self, garment: str, index: int) -> dict:
        """Remove seam number ``index`` (as describe_pattern lists them)."""

        def fn(g, *_):
            if not isinstance(index, int) or not 0 <= index < len(g.seams):
                raise E.EditError(f"the garment has {len(g.seams)} seams; there is no seam {index!r}")
            del g.seams[index]
            return []

        out = self._panel_result(garment, None, self._pattern_edit(garment, f"remove seam {index}", fn))
        out["seams"] = E.seam_report(self._garment(garment))
        return out

    def rip_seam(self, garment: str, index: int, fray: bool = True, fray_length: float = 0.006,
                 start: float | None = None, end: float | None = None) -> dict:  # fmt: skip
        """Rip seam number ``index`` open (Seam Rip tool). With ``start``/``end`` (shares 0..1 of the seam along
        its first edge) only that stretch is unpicked and the rest stays sewn; without, the whole seam goes.
        With ``fray`` the ripped edges keep loose threads where its stitches were (``fray_length`` m past the
        edge; drawn and rendered, the cloth is unchanged). Undo sews it again."""
        from ..scene.scene import Fray
        from .pattern import check_open

        def fn(g, *_):
            if not isinstance(index, int) or not 0 <= index < len(g.seams):
                raise E.EditError(f"the garment has {len(g.seams)} seams; there is no seam {index!r}")
            if fray and not 0 < float(fray_length) <= 0.05:
                raise E.EditError("fray_length is in metres, more than 0 and at most 0.05")
            s = g.seams[index]
            whole = start is None and end is None
            lo, hi = (0.0, 1.0) if whole else (float(0.0 if start is None else start), float(1.0 if end is None else end))
            try:
                check_open([(lo, hi)], f"seam {index}")
            except ValueError as e:
                raise E.EditError(str(e)) from None
            ranges = _union([*(s.open or ()), (lo, hi)])
            if ranges == [(0.0, 1.0)]:
                g.seams.pop(index)  # open all along: the seam is gone
            else:
                s.open = ranges
            if fray:
                st = copy.deepcopy(s.stitch)
                blo, bhi = (1.0 - hi, 1.0 - lo) if s.reverse else (lo, hi)
                g.frays = [*g.frays, Fray(s.a, s.a_edge, lo, hi, stitch=st, length=float(fray_length)),
                           Fray(s.b, s.b_edge, blo, bhi, stitch=copy.deepcopy(st), length=float(fray_length))]  # fmt: skip
            return []

        what = f"rip seam {index}" + ("" if start is None and end is None else f" {start or 0:.2f}-{1 if end is None else end:.2f}")
        out = self._panel_result(garment, None, self._pattern_edit(garment, what, fn))
        out["seams"] = E.seam_report(self._garment(garment))
        out["frays"] = [dataclasses.asdict(f) for f in self._garment(garment).frays]
        return out

    def remove_fray(self, garment: str, index: int | None = None) -> dict:
        """Tidy loose threads away: fray number ``index`` (as describe_pattern lists them), or all of them."""

        def fn(g, *_):
            if index is None:
                g.frays = []
            elif not isinstance(index, int) or not 0 <= index < len(g.frays):
                raise E.EditError(f"the garment has {len(g.frays)} frayed edges; there is no fray {index!r}")
            else:
                g.frays = [f for i, f in enumerate(g.frays) if i != index]
            return []

        out = self._panel_result(garment, None, self._pattern_edit(garment, "tidy frays", fn))
        out["frays"] = [dataclasses.asdict(f) for f in self._garment(garment).frays]
        return out

    def pinch(self, garment: str, points: list[str], stiffness: float | None = None) -> dict:
        """Pinch the cloth along a brush stroke: each point ("panel@u,v" in pattern metres, or "panel:edge:k")
        is caught to the next, gathering the cloth between them into a tuck. Before the run starts they are
        tacks; during a run they are snaps that shut now (ZOZO), and the run is simulated again up to the
        current frame with them in it. A whole stroke is one undo step."""
        from ..scene.scene import Snap, Tack

        pts = [str(p) for p in points or ()]
        if len(pts) < 2:
            raise _err("a pinch needs at least two points")
        pairs = [(a, b) for a, b in zip(pts, pts[1:], strict=False) if a != b]
        if not pairs:
            raise _err("a pinch needs two different points")
        frame = self.frame_now()
        if frame:
            from .groups import plan

            cp = plan(self.scene)
            grp = cp.group_of(garment)
            if (grp.backend if grp else cp.backends[0]) != "zozo":
                raise _err("a pinch during a run is a snap, and snaps are solved on ZOZO only: go to frame 0 to "
                           "pinch with tacks before the run, or switch the cloth backend to zozo")  # fmt: skip
        if frame == 0:
            def fn(g, *_):
                kw = {} if stiffness is None else {"stiffness": float(stiffness)}
                g.tacks = [*g.tacks, *(Tack(a, b, **kw) for a, b in pairs)]
                return []

            out = self._panel_result(garment, None, self._pattern_edit(garment, f"pinch {garment}", fn))
            out.update(kind="tacks", added=len(pairs), frame=0)
            return out
        from .pattern import build_garment, resolve_point

        g = self._garment(garment)
        gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
        try:
            for p in {*pts}:
                resolve_point(gm, g.panels, p)
        except (ValueError, KeyError) as e:
            raise _err(str(e)) from None
        now = frame / self.scene.settings.fps
        taken = set(self.scene.object_names())
        snaps, k = [], 0
        for a, b in pairs:
            while f"{garment}_pinch{k}" in taken:
                k += 1
            name = f"{garment}_pinch{k}"
            taken.add(name)
            kw = {} if stiffness is None else {"stiffness": float(stiffness)}
            snaps.append(Snap(name, garment, a, garment, b, engage_time=now, **kw))
        self._checkpoint(f"pinch {garment}")
        for sn in snaps:
            self.scene.add(sn)
        self._invalidate()
        self._run_again(frame, "with the pinch")
        warns: list[str] = []
        return {"garment": garment, "kind": "snaps", "added": len(snaps), "snaps": [s.name for s in snaps],
                "frame": frame, "warnings": warns}

    # -- hardware from fields ----------------------------------------------------------------------
    def place_hardware(self, garment: str, where: str, node: str, attach: str = "back", name: str = "",
                       at: list[float] | None = None, stiffness: float | None = None, resolution: int = 96) -> dict:  # fmt: skip
        """Put a piece of hardware modeled as a field (a buckle, a badge, a clasp: node ``node``, see
        field_to_hardware) on the garment at point ``where`` ("panel@u,v" or "panel:edge:k"): its ``attach`` side
        (back, front, top, bottom, left, right, centre) sits on the cloth there (``at``, world; default the
        point's start position) and the cloth is pinned to it (``stiffness`` N/m, omit for a hard pin), so it
        rides on the garment. One undo step."""
        from ..core.commands import _check_materials, hardware_piece
        from ..core import nodegraph as G
        from ..fields.hardware import to_hardware
        from ..fields.model import FieldError, FieldModel
        from ..scene.scene import Attachment
        from .pattern import build_garment, resolve_point

        g = self._garment(garment)
        graph = self.scene.graph or {"nodes": {}}
        if node not in graph["nodes"]:
            raise _err(f"no node {node!r}; field_to_hardware() lists the field nodes")
        try:
            gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
            v = resolve_point(gm, g.panels, where)
        except (ValueError, KeyError, IndexError) as e:
            raise _err(str(e)) from None
        pos = gm.positions[v] if at is None else at
        if len(pos) != 3:
            raise _err("at is a world point [x, y, z]")
        try:
            f = G.Graph(graph).evaluate(node).get("field")
        except G.GraphError as e:
            raise _err(str(e)) from None
        if not isinstance(f, FieldModel):
            raise _err(f"node {node!r} does not output a field")
        try:
            hw = to_hardware(f, resolution=int(resolution), attach=attach)
        except FieldError as e:
            raise _err(str(e)) from None
        taken = set(self.scene.object_names()) | set(graph["nodes"])
        name = str(name) if name else next(f"{node}_{k}" for k in range(1, 10_000) if f"{node}_{k}" not in taken)
        if name in taken:
            raise _err(f"{name!r} is already taken; give a name")
        piece = hardware_piece(hw, name, [float(x) for x in pos])
        try:
            _check_materials(piece)
        except ValueError as e:
            raise _err(str(e)) from None
        self._checkpoint(f"place {name} on {garment}")
        self.scene.add(piece)
        self.scene.attachments.append(Attachment(garment, where, name, None if stiffness is None else float(stiffness)))
        self._invalidate()
        return {"name": name, "garment": garment, "where": where, "position": [float(x) for x in pos],
                "material": hw.material, "looks": list(hw.looks), "triangles": len(hw.triangles),
                "collision_triangles": len(hw.collision_triangles), "notes": list(hw.notes)}

    # -- grading (sizes) ---------------------------------------------------------------------------
    def add_size(self, garment: str, name: str, scale: list[float] | None = None, copy: str | None = None,
                 base: str = "M") -> dict:  # fmt: skip
        """Grade the pattern: add size ``name`` as a copy of ``copy`` (default the size cut now) scaled by ``scale``
        [su, sv] about each panel's centre (e.g. [1.04, 1.02] one size up). The first size added makes the present
        cut the base size ``base``. Then set_size switches; moving points at a size changes only that size, at
        the base size every size moves along."""
        out = self._panel_result(garment, None, self._pattern_edit(
            garment, f"add size {name}", lambda g, *_: _grading().add_size(g, name, scale, copy, base)))
        out["grading"] = _grading().describe(self._garment(garment))
        return out

    def set_size(self, garment: str, name: str) -> dict:
        """Cut every panel of the garment in size ``name`` (the cloth is meshed and simulated in that size)."""
        out = self._panel_result(garment, None, self._pattern_edit(
            garment, f"size {name}", lambda g, *_: _grading().set_size(g, name)))
        out["grading"] = _grading().describe(self._garment(garment))
        return out

    def remove_size(self, garment: str, name: str) -> dict:
        """Remove a size (not the base). With only the base left the garment is ungraded again."""
        out = self._panel_result(garment, None, self._pattern_edit(
            garment, f"remove size {name}", lambda g, *_: _grading().remove_size(g, name)))
        out["grading"] = _grading().describe(self._garment(garment))
        return out

    # -- C4: see the pattern, sew it, trace it from a picture ----------------------------------
    def pattern_image(self, garment: str, width: int = 1024, path: str | None = None,
                      suggestions: bool = False) -> dict:  # fmt: skip
        """Look at a garment's flat pattern: a picture of its panels as the 2D pattern window lays them out,
        every edge numbered, seams in one colour on both edges (S0, S1, ...), a 10 cm grid. suggestions:
        also draw auto_sew's proposed seams dashed (?0, ?1, ...). width: pixels (at most 1568).
        Returns {image, width, height, caption, garment}."""
        from . import pattern_image as PI

        g = self._garment(garment)
        sug = None
        if suggestions:
            try:
                sug = [x.as_dict() for x in _autosew().suggest(g)[0]]
            except (ValueError, IndexError) as e:
                raise _err(f"could not read the pattern: {e}") from None
        out = PI.render(g, width=width, path=path, suggestions=sug)
        if sug is not None:
            out["suggestions"] = sug
        return out

    def auto_sew(self, garment: str, apply: bool = False, min_score: float = 0.0, limit: int | None = None,
                 max_ratio: float = 1.6) -> dict:  # fmt: skip
        """Find which edges to sew: every free edge is paired with the one across from it where the panels sit
        around the body (arrange them first), facing it, with a matching length (a longer one gathers, up to
        max_ratio). Returns {suggestions: [{a, a_edge, b, b_edge, reverse, score 0..1, gap, lengths, why}],
        notes}, best first. apply: also sew those with score >= min_score, as one undo step."""
        from . import autosew

        if not isinstance(max_ratio, (int, float)) or not 1.0 <= max_ratio <= 4.0:
            raise _err("max_ratio must be a number from 1 to 4")
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
            raise _err("limit must be a whole number, at least 1")
        if not isinstance(min_score, (int, float)) or isinstance(min_score, bool):
            raise _err("min_score must be a number (scores run 0 to 1)")
        try:
            sug, notes = autosew.suggest(self._garment(garment), float(max_ratio), limit)
        except (ValueError, IndexError) as e:
            raise _err(f"could not read the pattern: {e}") from None
        out: dict[str, Any] = {"garment": garment, "suggestions": [x.as_dict() for x in sug], "notes": notes}
        if apply:
            pick = [x for x in sug if x.score >= float(min_score)]
            if not pick:
                out["added"] = 0
                out["warnings"] = ["no suggestion reached min_score: nothing sewn"]
                return out

            def fn(g, *_):
                warns = []
                for x in pick:
                    warns += E.add_seam(g, x.a, x.a_edge, x.b, x.b_edge, x.reverse)
                return warns

            out["warnings"] = self._pattern_edit(garment, f"auto sew {len(pick)} seams", fn)
            out["added"] = len(pick)
            out["seams"] = E.seam_report(self._garment(garment))
        return out

    def trace_pattern(self, garment: str, image: str, width: float = 1.0, name: str = "traced",
                      threshold: float | None = None, detail: float = 0.003, min_area: float = 0.002,
                      material: str | None = None, max_pieces: int = 32) -> dict:  # fmt: skip
        """Image to pattern: trace every piece in a picture (a scanned or photographed pattern sheet, a garment
        laid flat, a drawing) into panels, with straight and curved edges cut at the corners. width: the
        picture's real width in metres (sets the scale). The background is the colour round the border.
        threshold: 0..1 colour difference that counts as a piece (default: picked from the picture). detail:
        how closely edges follow the outline (m). Panels are named name1, name2, ... (largest first) and laid
        out as in the picture; the garment is made if it does not exist. No AI: an agent can then rename them,
        auto_sew and arrange_panel. Returns {garment, panels, warnings}."""
        from . import trace as TR

        for v, what, lo_, hi_ in ((width, "width", 1e-3, 20.0), (detail, "detail", 1e-4, 0.1),
                                  (min_area, "min_area", 0.0, 10.0)):  # fmt: skip
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not lo_ <= v <= hi_:
                raise _err(f"{what} must be a number from {lo_} to {hi_}")
        if threshold is not None and not (isinstance(threshold, (int, float)) and 0.0 < threshold < 1.8):
            raise _err("threshold must be a colour difference between 0 and 1.8, or left out")
        if not isinstance(name, str) or not name or ":" in name:
            raise _err("name must be some text without ':'")
        if not isinstance(image, str) or "\0" in image:
            raise _err("image must be the path of a picture file")
        if not isinstance(max_pieces, int) or isinstance(max_pieces, bool) or not 1 <= max_pieces <= 256:
            raise _err("max_pieces must be a whole number from 1 to 256")
        try:
            pieces, notes = TR.trace(TR.load_rgb(image), float(width), threshold, float(detail), float(min_area))
        except TR.TraceError as e:
            raise _err(str(e)) from None
        if len(pieces) > max_pieces:
            notes.append(f"kept the {max_pieces} largest of {len(pieces)} pieces")
            pieces = pieces[:max_pieces]
        from ..scene.scene import Garment

        try:
            existing = self.scene.find(garment)
        except KeyError:
            existing = None
        if existing is not None and not isinstance(existing, Garment):
            raise _err(f"{garment!r} is not a garment")
        names: list[str] = []
        if existing is None:  # a new garment with every piece: one step, and nothing made if it is refused
            names = [f"{name}{k + 1}" for k in range(len(pieces))]
            self.create_object("garment", garment, panels=[{
                "name": nm, "outline": [list(q) for q in pc.outline], "curves": [list(c) for c in pc.curves] or None,
                "layout": list(pc.centre), "position": [0.0, 0.0, 1.0], "rotation": [90.0, 0.0, 0.0],
                **({"material": material} if material else {})} for nm, pc in zip(names, pieces, strict=True)])  # fmt: skip
            warns = list(notes)
        else:

            def fn(g, *_):
                from ..scene.scene import Panel

                taken = {p.name for p in g.panels}
                k = 1
                mat = material or (g.panels[0].material if g.panels else "cotton")
                # in the 2D window, keep the picture's arrangement but start right of the panels already there
                shift = np.zeros(2)
                if g.panels:
                    lay = E.layouts(g)
                    right = max(float((PT.outline_polygon(p.outline, p.curves)[:, 0]).max()) + lay[p.name][0]
                                for p in g.panels)  # fmt: skip
                    left = min(pc.centre[0] - pc.size[0] / 2 for pc in pieces)
                    shift[0] = right + 0.1 - left
                for pc in pieces:
                    while f"{name}{k}" in taken:
                        k += 1
                    nm = f"{name}{k}"
                    taken.add(nm)
                    names.append(nm)
                    g.panels.append(Panel(nm, list(pc.outline), position=(0.0, 0.0, 1.0), rotation=(90.0, 0.0, 0.0),
                                          material=mat, curves=list(pc.curves) or None,
                                          layout=tuple(round(float(x), 5) for x in np.asarray(pc.centre) + shift)))  # fmt: skip
                return []

            warns = list(notes) + self._pattern_edit(garment, f"trace {len(pieces)} panels from a picture", fn)
        g = self._garment(garment)
        by = {p.name: p for p in g.panels}
        return {"garment": garment, "warnings": warns,
                "panels": [_describe_panel(g, by[n]) for n in names if n in by]}  # fmt: skip

    def flip_seam(self, garment: str, index: int) -> dict:
        """Turn a seam's direction around (fixes a twisted seam: describe_pattern marks those "twisted?")."""

        def fn(g, *_):
            if not isinstance(index, int) or not 0 <= index < len(g.seams):
                raise E.EditError(f"the garment has {len(g.seams)} seams; there is no seam {index!r}")
            g.seams[index].reverse = not g.seams[index].reverse
            return []

        out = self._panel_result(garment, None, self._pattern_edit(garment, f"flip seam {index}", fn))
        out["seams"] = E.seam_report(self._garment(garment))
        return out

    # -- tacks ---------------------------------------------------------------------------------
    def add_tack(self, garment: str, a: str, b: str, stiffness: float | None = None) -> dict:
        """Stitch point ``a`` of the garment to point ``b`` ("panel:edge:k": point k along an outline edge from
        its start corner, negative from its end): sewing pulls them together and they stay joined (a cuff
        turned back, a corner caught up). Returns the tacks."""
        from ..scene.scene import Tack

        def fn(g, *_):
            if a == b:
                raise E.EditError("a tack joins two different points")
            kw = {} if stiffness is None else {"stiffness": float(stiffness)}
            g.tacks.append(Tack(str(a), str(b), **kw))
            return []

        out = self._panel_result(garment, None, self._pattern_edit(garment, f"tack {a} to {b}", fn))
        out["tacks"] = [{"a": t.a, "b": t.b} for t in self._garment(garment).tacks]
        return out

    def remove_tack(self, garment: str, index: int) -> dict:
        """Remove tack number ``index`` (as describe_pattern lists them)."""

        def fn(g, *_):
            if not isinstance(index, int) or not 0 <= index < len(g.tacks):
                raise E.EditError(f"the garment has {len(g.tacks)} tacks; there is no tack {index!r}")
            del g.tacks[index]
            return []

        out = self._panel_result(garment, None, self._pattern_edit(garment, f"remove tack {index}", fn))
        out["tacks"] = [{"a": t.a, "b": t.b} for t in self._garment(garment).tacks]
        return out

    # -- stitches and fasteners ----------------------------------------------------------------
    def list_stitch_styles(self) -> dict:
        """The stitch styles a seam can show (thread, heavy thread, twine, leather cord, sinew, wire, chain,
        glow thread): each with its kind, diameter, colour, stitch length (spacing), pattern and inset in metres."""
        from .stitching import PATTERNS, list_stitch_styles

        return {"styles": list_stitch_styles(), "patterns": list(PATTERNS)}

    def set_seam_stitch(self, garment: str, index: int, style: str | None = "thread", color: list[float] | None = None,
                        diameter: float | None = None, spacing: float | None = None, pattern: str | None = None,
                        inset: float | None = None, gap: float | None = None,
                        emission: float | None = None) -> dict:  # fmt: skip
        """Show seam number ``index`` as real stitching: ``style`` from list_stitch_styles, with optional
        overrides (colour [r, g, b] 0..1 linear, diameter, spacing = stitch length, inset from the edge and the
        lacing gap in metres, pattern, glow emission). style None or "none" makes it a plain, unseen seam.
        A lacing gap holds the two edges that far apart when sewn."""
        over = {k: v for k, v in (("color", color), ("diameter", diameter), ("spacing", spacing),
                                  ("pattern", pattern), ("inset", inset), ("gap", gap),
                                  ("emission", emission)) if v is not None}  # fmt: skip
        plain = style in (None, "", "none")
        if plain and over:
            raise _err("a plain seam (style none) takes no stitch settings")

        def fn(g, *_):
            if not isinstance(index, int) or not 0 <= index < len(g.seams):
                raise E.EditError(f"the garment has {len(g.seams)} seams; there is no seam {index!r}")
            g.seams[index].stitch = None if plain else {"style": style, **over}
            return []

        label = f"stitch seam {index}" if not plain else f"plain seam {index}"
        out = self._panel_result(garment, None, self._pattern_edit(garment, label, fn))
        out["seams"] = E.seam_report(self._garment(garment))
        return out

    def list_fastener_styles(self) -> dict:
        """The fastener styles (brass/copper/steel rivets, grommets, studs, spikes): kind, diameter, height,
        colour, metal and shape. A grommet punches a hole a cord can lace through."""
        from .stitching import DEFAULT_FASTENER, FASTENER_KINDS, list_fastener_styles

        return {"styles": list_fastener_styles(), "kinds": list(FASTENER_KINDS), "defaults": dict(DEFAULT_FASTENER)}

    def add_fastener(self, garment: str, panel: str, at: list[float], kind: str = "rivet", style: str = "",
                     diameter: float = 0.0, color: list[float] | None = None, to: list | None = None,
                     name: str | None = None) -> dict:  # fmt: skip
        """Put a rivet, grommet, stud or spike on ``panel`` at pattern point ``at`` [u, v] (m). ``style`` from
        list_fastener_styles ("" = the kind's default); diameter (m) and colour override it. A rivet with
        ``to`` [panel, u, v] joins a second layer there. Returns the fastener's name."""
        from ..scene.scene import Fastener

        def fn(g, *_):
            E.panel_index(g, panel)
            nm = name or _fresh_name(g, kind)
            if not isinstance(nm, str) or not nm or nm in [f.name for f in g.fasteners]:
                raise E.EditError(f"{nm!r} cannot name a fastener: it is empty or taken")
            u, v = E._uv(at, "at")
            g.fasteners.append(Fastener(nm, kind, panel, u, v, style or "", float(diameter or 0.0),
                                        _rgb(color), _to(to)))  # fmt: skip
            fn.name = nm
            return _outside(g, g.fasteners[-1])

        out = self._panel_result(garment, panel, self._pattern_edit(garment, f"add {kind} on {panel}", fn))
        out["fastener"] = _describe_fastener(self._fastener(garment, fn.name))
        return out

    def set_fastener(self, garment: str, name: str, at: list[float] | None = None, panel: str | None = None,
                     kind: str | None = None, style: str | None = None, diameter: float | None = None,
                     color: list[float] | None = None, to: list | None = None, new_name: str | None = None) -> dict:  # fmt: skip
        """Move or change a fastener: ``at`` [u, v] on its panel (or on ``panel``), kind, style, diameter,
        colour, the second layer ``to`` ([] removes it) or its name."""

        def fn(g, *_):
            f = _find_fastener(g, name)
            if panel is not None:
                E.panel_index(g, panel)
                f.panel = panel
            if at is not None:
                f.u, f.v = E._uv(at, "at")
            if kind is not None:
                f.kind = kind
                if style is None and f.style:
                    f.style = ""  # the old kind's style would not fit
            if style is not None:
                f.style = style
            if diameter is not None:
                f.diameter = float(diameter)
            if color is not None:
                f.color = _rgb(color)
            if to is not None:
                f.to = _to(to) if len(to) else None
            if new_name is not None:
                if not new_name or new_name in [q.name for q in g.fasteners if q is not f]:
                    raise E.EditError(f"{new_name!r} cannot name a fastener: it is empty or taken")
                for c in g.closures:
                    c["fasteners"] = [new_name if n == f.name else n for n in c.get("fasteners", [])]
                    to_of = (c.get("held") or {}).get("fasteners", {})
                    if f.name in to_of:
                        to_of[new_name] = to_of.pop(f.name)
                f.name = new_name
            return _outside(g, f)

        warns = self._pattern_edit(garment, f"edit fastener {name}", fn)
        out = self._panel_result(garment, None, warns)
        out["fastener"] = _describe_fastener(self._fastener(garment, new_name or name))
        return out

    def remove_fastener(self, garment: str, name: str) -> dict:
        """Take fastener ``name`` off the garment."""

        def fn(g, *_):
            f = _find_fastener(g, name)
            g.fasteners.remove(f)
            return []

        out = self._panel_result(garment, None, self._pattern_edit(garment, f"remove fastener {name}", fn))
        out["fasteners"] = [_describe_fastener(f) for f in self._garment(garment).fasteners]
        return out

    def _fastener(self, garment: str, name: str):
        return _find_fastener(self._garment(garment), name)


def _find_fastener(g, name: str):
    for f in g.fasteners:
        if f.name == name:
            return f
    have = ", ".join(f.name for f in g.fasteners) or "none"
    raise E.EditError(f"garment {g.name!r} has no fastener {name!r} (it has: {have})")


def _fresh_name(g, kind: str) -> str:
    taken = {f.name for f in g.fasteners}
    i = 1
    while f"{kind}_{i}" in taken:
        i += 1
    return f"{kind}_{i}"


def _rgb(c):
    if c is None:
        return None
    try:
        return tuple(float(x) for x in c)
    except TypeError:
        raise E.EditError("color is three numbers 0..1") from None


def _to(t):
    if t is None:
        return None
    if not isinstance(t, (list, tuple)) or len(t) != 3:
        raise E.EditError("to is [panel, u, v]: the point on a second layer a rivet joins")
    return (str(t[0]), float(t[1]), float(t[2]))


def _outside(g, f) -> list[str]:
    """A warning when a fastener sits off its panel's cloth (it then clamps to the nearest edge)."""
    import numpy as np

    from .pattern import _inside, outline_polygon

    out = []
    for pn, u, v in [(f.panel, f.u, f.v)] + ([tuple(f.to)] if f.to is not None else []):
        p = g.panels[E.panel_index(g, pn)]
        if not _inside(np.array([[u, v]]), outline_polygon(p.outline, p.curves))[0]:
            out.append(f"fastener {f.name!r} sits off panel {pn!r} at ({u:.3f}, {v:.3f}): it goes to the nearest edge")
    return out


def _union(ranges) -> list[tuple[float, float]]:
    """Overlapping or touching (start, end) stretches merged, in order."""
    out: list[list[float]] = []
    for a, b in sorted((float(a), float(b)) for a, b in ranges):
        if out and a <= out[-1][1] + 1e-9:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(round(a, 6), round(b, 6)) for a, b in out]


def _grading():
    from . import grading

    return grading


def _check_trims(g) -> None:
    from .stitching import check_fastener, resolve_stitch

    for i, s in enumerate(g.seams):
        try:
            resolve_stitch(s.stitch)
        except ValueError as e:
            raise E.EditError(f"seam {i}: {e}") from None
    for f in g.fasteners:
        try:
            check_fastener(f, g.panels)
        except ValueError as e:
            raise E.EditError(str(e)) from None


def _describe_fastener(f) -> dict:
    from .stitching import fastener_style

    st = fastener_style(f)
    return {"name": f.name, "kind": f.kind, "panel": f.panel, "at": [_r(f.u), _r(f.v)], "style": st.name,
            "diameter": _r(st.diameter), "color": [_r(c) for c in st.color], "metal": st.metal,
            "to": None if f.to is None else [f.to[0], _r(f.to[1]), _r(f.to[2])]}  # fmt: skip


def _describe_panel(g, p) -> dict:
    from .pattern import polygon_area

    lengths = E.edge_lengths(p)
    curved = {int(r[0]) for r in p.curves or ()}
    sewn: dict[int, list[str]] = {}
    for i, s in enumerate(g.seams):
        if s.a == p.name:
            sewn.setdefault(s.a_edge, []).append(f"seam {i}: {s.b}:{s.b_edge}")
        if s.b == p.name:
            sewn.setdefault(s.b_edge, []).append(f"seam {i}: {s.a}:{s.a_edge}")
    return {
        "name": p.name,
        "material": p.material,
        "stiffness": _r(p.stiffness),
        "outline": [[_r(u), _r(v)] for u, v in p.outline],
        "edges": [{"index": i, "length": _r(L), "curved": i in curved, "sewn": sewn.get(i, [])}
                  for i, L in enumerate(lengths)],  # fmt: skip
        "area": _r(abs(polygon_area(p.outline))),
        "curves": [[_r(x) for x in r] for r in p.curves or ()],
        "darts": [[_r(x) for x in r] for r in p.darts or ()],
        "holes": [[_r(x) for x in r] for r in p.holes or ()],
        "folds": [[_r(x) for x in r] for r in p.folds or ()],
        "notches": [[_r(x) for x in r] for r in p.notches or ()],
        "inner_darts": [[_r(x) for x in r] for r in getattr(p, "inner_darts", None) or ()],
        "layout": [_r(x) for x in E.layouts(g)[p.name]],
        "mirror": p.mirror,
        "layer": getattr(p, "layer", None),
        "position": [_r(x) for x in p.position],
        "rotation": [_r(x) for x in p.rotation],
        "wrap_radius": _r(p.wrap_radius),
    }
