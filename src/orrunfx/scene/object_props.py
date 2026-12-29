# SPDX-License-Identifier: GPL-3.0-or-later
"""Every object's small settings (bible v3 section 6, plan B6): the property schema the Lens draws its trays from.

Blender keeps dozens of per-object settings (relations, collections, instancing, motion paths, visibility and ray
visibility, viewport display, delta transforms, locks, custom properties). Orrastra gives each a home, fitted to our
UI rather than copied (owner 2026-12-20): one schema, grouped in TRAYS that the Lens shows as tabs, so nothing is
hand-built and nothing is left without a home. ``blender`` names the RNA property each one answers, which keeps
docs/BLENDER_OBJECT_PROPS.md (the inventory diff) honest.

Storage: ``graph["props"][object name] = {key: value}``, only values that differ from the default (absent = the
default), so a scene that changes nothing stores nothing. Custom
properties live under the ``custom`` key as {name: number | text}. What
acts on each is named in ``effect``: renders (render/object_settings.py), the viewport, or nothing yet ("stored").
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field

TRAYS = ("OBJECT", "TRANSFORM", "VISIBILITY", "DISPLAY", "CUSTOM")  # the common trays, in tab order
TRAY_TITLES = {"OBJECT": "Object", "TRANSFORM": "Transform", "VISIBILITY": "Visibility", "DISPLAY": "Viewport display",
               "CUSTOM": "Custom properties"}
ROTATION_MODES = ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX", "QUATERNION", "AXIS_ANGLE")


class PropError(ValueError):
    pass


@dataclass(frozen=True)
class PropDef:
    key: str
    label: str
    tray: str
    section: str
    kind: str  # bool | int | float | vec3 | bvec3 | enum | text | colour | matrix | stages | constraints
    default: object
    blender: str  # the Blender RNA property it answers (Object.<name>), for the inventory diff
    help: str = ""
    lo: float = -1e9
    hi: float = 1e9
    unit: str = ""
    options: tuple = ()
    decimals: int = 2
    step: float = 1.0
    most: int = 256  # characters of a text
    effect: str = "stored"  # what acts on it; "stored": nothing yet
    names: tuple = ()  # what a list shows for its options (default: in title case)
    off: str = ""  # shown in place of the lowest number
    usual: tuple | None = None  # the range its slider covers; None: a plain number box
    hidden: bool = False  # no row in the sidebar: a command writes it (attach_object)

    def check(self, v):
        """The value in its stored form, or PropError."""
        k = self.kind
        try:
            if k == "bool":
                if not isinstance(v, bool):
                    raise TypeError
                return v
            if k == "int":
                if isinstance(v, bool) or int(v) != v:
                    raise TypeError
                v = int(v)
            elif k == "float":
                if isinstance(v, bool):
                    raise TypeError
                v = float(v)
                if not math.isfinite(v):
                    raise PropError(f"{self.key}: must be a finite number")
            elif k in ("vec3", "colour"):
                n = 3 if k == "vec3" else 4
                v = [float(x) for x in v]
                if len(v) != n or any(isinstance(x, bool) for x in v):
                    raise TypeError
                if not all(math.isfinite(x) for x in v):
                    raise PropError(f"{self.key}: must be finite numbers")
                if k == "colour" and any(not 0.0 <= x <= 1.0 for x in v):
                    raise PropError(f"{self.key}: color channels are 0..1")
                return v
            elif k == "bvec3":
                v = [bool(x) for x in v] if all(isinstance(x, bool) for x in v) else None
                if v is None or len(v) != 3:
                    raise TypeError
                return v
            elif k == "matrix":
                return _matrix(v, self.key)
            elif k == "stages":
                return _stages(v, self.key)
            elif k == "constraints":
                from ..core import constraints as CN

                try:
                    return CN.check(v)
                except CN.ConstraintError as e:
                    raise PropError(str(e)) from None
            elif k == "enum":
                if v not in self.options:
                    raise PropError(f"{self.key} must be one of {self.options}; got {v!r}")
                return v
            elif k == "text":
                if not isinstance(v, str) or len(v) > self.most:
                    raise TypeError
                return v
        except (TypeError, ValueError) as e:
            if isinstance(e, PropError):
                raise
            raise PropError(f"{self.key}: not a {k} value: {v!r}") from None
        if not self.lo <= v <= self.hi:
            raise PropError(f"{self.key} must be within {self.lo:g}..{self.hi:g}; got {v!r}")
        return v


def _matrix(v, what: str) -> list[float]:
    """A 4x4 matrix as 16 numbers by rows ([] = none: it changes nothing)."""
    v = [float(x) for x in v]
    if len(v) not in (0, 16) or not all(math.isfinite(x) and abs(x) < 1e9 for x in v):
        raise PropError(f"{what}: a matrix is 16 finite numbers, by rows")
    if v and v[12:] != [0.0, 0.0, 0.0, 1.0]:
        raise PropError(f"{what}: the last row of the matrix is 0, 0, 0, 1")
    return v


STAGE = {"frame", "parent", "parent_type", "parent_part", "parent_takes", "parent_inverse"}
MOST_STAGES = 256


def _stages(v, what: str) -> list[dict]:
    """What an object is attached to from some frames on, in the order of the frames."""
    if not isinstance(v, (list, tuple)) or len(v) > MOST_STAGES or not all(isinstance(r, dict) for r in v):
        raise PropError(f"{what}: a list of at most {MOST_STAGES} changes")
    out = []
    for r in v:
        if set(r) - STAGE or "frame" not in r:
            raise PropError(f"{what}: each change has a frame and may have {sorted(STAGE - {'frame'})}")
        f = r["frame"]
        if isinstance(f, bool) or not isinstance(f, (int, float)) or not math.isfinite(f) or abs(f) > 1e6:
            raise PropError(f"{what}: a change's frame is a number")
        kept = {k: COMMON_BY_KEY[k].check(x) for k, x in r.items() if k != "frame"}
        out.append({"frame": f, **{k: x for k, x in kept.items() if x != COMMON_BY_KEY[k].default}})
    out.sort(key=lambda r: r["frame"])
    if len({r["frame"] for r in out}) != len(out):
        raise PropError(f"{what}: one change a frame")
    return out


def _p(key, label, tray, section, kind, default, blender, **kw) -> PropDef:
    return PropDef(key, label, tray, section, kind, default, blender, **kw)


COMMON: tuple[PropDef, ...] = (
    # OBJECT: relations, sets, instancing, motion paths
    _p("parent", "Parent", "OBJECT", "Relations", "text", "", "parent", help="The object this one moves with",
       effect="the scene: Object > Attach (core/attach.py)"),
    _p("parent_type", "Parent Type", "OBJECT", "Relations", "enum", "OBJECT", "parent_type", options=("OBJECT", "BONE", "VERTEX"),
       effect="the scene", help="The whole object, one joint of a character, or 1 or 3 points of a shape's mesh"),
    _p("parent_part", "Part", "OBJECT", "Relations", "text", "", "parent_bone", effect="the scene",
       help="The joint (hand.L), or the points' numbers (12, 40, 77)"),
    _p("parent_takes", "Follows", "OBJECT", "Relations", "bvec3", [True, True, True], "constraints[Child Of].use_location_x",
       effect="the scene", help="Which of the parent's place, turn and scale it takes"),
    _p("parent_inverse", "Offset", "OBJECT", "Relations", "matrix", [], "matrix_parent_inverse", effect="the scene", hidden=True),
    _p("parent_later", "Later Changes", "OBJECT", "Relations", "stages", [], "constraints[Child Of].influence", effect="the scene", hidden=True),
    _p("constraints", "Constraints", "OBJECT", "Constraints", "constraints", [], "constraints", hidden=True,
       effect="the scene: Track To, Follow Path, Lag and the others (core/constraints.py)"),
    _p("pass_index", "Pass Index", "OBJECT", "Relations", "int", 0, "pass_index", lo=0, hi=32767,
       help="A number for compositing masks (object index pass)"),
    _p("sets", "Collections", "OBJECT", "Collections", "text", "", "users_collection", most=1024, effect="the viewport and renders",
       help="The groups it is in, with commas (Blender's collections)"),
    _p("layer", "Layer", "OBJECT", "Collections", "text", "", "users_collection",
       help="The composition layer that holds this object's opinions"),
    _p("instancing", "Instancing", "OBJECT", "Instancing", "enum", "NONE", "instance_type",
       options=("NONE", "POINTS", "BRICKS", "COLLECTION"),
       help="Copies of other objects on this one's points or field bricks"),
    _p("instance_collection", "Instance Collection", "OBJECT", "Instancing", "text", "", "instance_collection"),
    _p("instance_scale", "Scale By Face", "OBJECT", "Instancing", "bool", False, "use_instance_faces_scale"),
    _p("motion_path", "Show Motion Path", "OBJECT", "Motion Paths", "bool", False, "motion_path",
       effect="the viewport"),
    _p("motion_path_range", "Range", "OBJECT", "Motion Paths", "enum", "SCENE", "animation_visualization.motion_path.range",
       options=("SCENE", "KEYS", "MANUAL")),
    _p("motion_path_start", "Start", "OBJECT", "Motion Paths", "int", 1, "animation_visualization.motion_path.frame_start",
       lo=-1048574, hi=1048574),
    _p("motion_path_end", "End", "OBJECT", "Motion Paths", "int", 250, "animation_visualization.motion_path.frame_end",
       lo=-1048574, hi=1048574),
    _p("motion_path_step", "Step", "OBJECT", "Motion Paths", "int", 1, "animation_visualization.motion_path.frame_step",
       lo=1, hi=100),
    # TRANSFORM: rotation mode, delta transforms, locks (the type's own position etc. stay in its data tray)
    _p("rotation_mode", "Rotation Mode", "TRANSFORM", "Rotation", "enum", "XYZ", "rotation_mode",
       options=ROTATION_MODES),
    _p("delta_location", "Delta Location", "TRANSFORM", "Delta Transform", "vec3", [0.0, 0.0, 0.0], "delta_location",
       unit="m"),
    _p("delta_rotation", "Delta Rotation", "TRANSFORM", "Delta Transform", "vec3", [0.0, 0.0, 0.0],
       "delta_rotation_euler", unit="°"),
    _p("delta_scale", "Delta Scale", "TRANSFORM", "Delta Transform", "vec3", [1.0, 1.0, 1.0], "delta_scale"),
    _p("lock_location", "Lock Location", "TRANSFORM", "Transform Locks", "bvec3", [False, False, False], "lock_location"),
    _p("lock_rotation", "Lock Rotation", "TRANSFORM", "Transform Locks", "bvec3", [False, False, False], "lock_rotation"),
    _p("lock_scale", "Lock Scale", "TRANSFORM", "Transform Locks", "bvec3", [False, False, False], "lock_scale"),
    # VISIBILITY: the chips (viewport, render, selectable) and ray visibility
    _p("show_viewport", "Viewports", "VISIBILITY", "Visibility", "bool", True, "hide_viewport", effect="the viewport"),
    _p("show_render", "Renders", "VISIBILITY", "Visibility", "bool", True, "hide_render", effect="renders"),
    _p("selectable", "Selectable", "VISIBILITY", "Visibility", "bool", True, "hide_select", effect="picking in the view"),
    _p("ray_camera", "Camera", "VISIBILITY", "Ray Visibility", "bool", True, "visible_camera", effect="renders"),
    _p("ray_diffuse", "Diffuse", "VISIBILITY", "Ray Visibility", "bool", True, "visible_diffuse", effect="renders"),
    _p("ray_glossy", "Glossy", "VISIBILITY", "Ray Visibility", "bool", True, "visible_glossy", effect="renders"),
    _p("ray_transmission", "Transmission", "VISIBILITY", "Ray Visibility", "bool", True, "visible_transmission",
       effect="renders"),
    _p("ray_volume", "Volume Scatter", "VISIBILITY", "Ray Visibility", "bool", True, "visible_volume_scatter",
       effect="renders"),
    _p("ray_shadow", "Shadow", "VISIBILITY", "Ray Visibility", "bool", True, "visible_shadow", effect="renders"),
    _p("holdout", "Holdout", "VISIBILITY", "Mask", "bool", False, "is_holdout", effect="renders"),
    _p("shadow_catcher", "Shadow Catcher", "VISIBILITY", "Mask", "bool", False, "is_shadow_catcher", effect="renders"),
    _p("lit_by", "Light Linking", "VISIBILITY", "Light Linking", "text", "", "light_linking.receiver_collection", effect="renders",
       help="Names of the lamps that light it, with commas. Empty: all of them. Start with 'not' for all but these"),
    _p("shadows_from", "Shadow Linking", "VISIBILITY", "Light Linking", "text", "", "light_linking.blocker_collection", effect="renders",
       help="Names of the lamps it throws a shadow from, written the same way"),
    _p("motion_blur", "Motion Blur", "VISIBILITY", "Motion Blur", "bool", True, "cycles.use_motion_blur", effect="renders",
       help="Off: it stays sharp in a render with motion blur"),
    _p("held_frames", "Stepped Animation", "VISIBILITY", "Motion Blur", "int", 1, "none", lo=1, hi=1000, effect="renders and the viewport",
       help="A new pose every so many frames, as in drawn film: 2 is on twos. The simulation runs on underneath. 1: every frame"),
    _p("held_from", "Counted from Frame", "VISIBILITY", "Motion Blur", "int", 0, "none", lo=0, hi=1048574, effect="renders and the viewport"),
    # DISPLAY: viewport display
    _p("show_name", "Name", "DISPLAY", "Viewport Display", "bool", False, "show_name", effect="the viewport"),
    _p("show_axes", "Axes", "DISPLAY", "Viewport Display", "bool", False, "show_axis", effect="the viewport"),
    _p("show_wire", "Wireframe", "DISPLAY", "Viewport Display", "bool", False, "show_wire", effect="the viewport"),
    _p("show_bounds", "Bounds", "DISPLAY", "Viewport Display", "bool", False, "show_bounds", effect="the viewport"),
    _p("show_in_front", "In Front", "DISPLAY", "Viewport Display", "bool", False, "show_in_front", effect="the viewport"),
    _p("display_as", "Display As", "DISPLAY", "Viewport Display", "enum", "TEXTURED", "display_type",
       options=("TEXTURED", "SOLID", "WIRE", "BOUNDS"), effect="the viewport"),
    _p("bounds_type", "Bounds Shape", "DISPLAY", "Viewport Display", "enum", "BOX", "display_bounds_type",
       options=("BOX", "SPHERE", "CYLINDER", "CONE", "CAPSULE")),
    _p("colour", "Color", "DISPLAY", "Viewport Display", "colour", [1.0, 1.0, 1.0, 1.0], "color", effect="the Color view; its look in renders is in its Look section"),
)
CUSTOM_KEY = "custom"  # custom properties: {name: number | text}
COMMON_BY_KEY = {p.key: p for p in COMMON}


# what a camera and a lamp have; a shape has what renders do with it too, and the rest reach only what is simulated so far
PLACED = ("parent", "parent_type", "parent_part", "parent_takes", "parent_inverse", "parent_later", "constraints", "sets", "selectable")
SHAPE = (*PLACED, *(p.key for p in COMMON if p.section in ("Ray Visibility", "Mask", "Light Linking")))


def props_for(kind: str) -> tuple[PropDef, ...]:
    """Every common setting an object of this kind has."""
    some = SHAPE if kind == "shape" else PLACED if kind in ("camera", "light") else None
    return COMMON if some is None else tuple(COMMON_BY_KEY[k] for k in some)


def defaults(kind: str) -> dict:
    return {p.key: (list(p.default) if isinstance(p.default, list) else p.default) for p in props_for(kind)}


def stored(graph: dict, name: str) -> dict:
    return dict((graph.get("props") or {}).get(name) or {})


def resolved(graph: dict, name: str, kind: str) -> dict:
    """Every setting's value (stored, else its default) and the custom properties."""
    out = defaults(kind)
    s = stored(graph, name)
    out.update({k: v for k, v in s.items() if k in out})
    out[CUSTOM_KEY] = dict(s.get(CUSTOM_KEY) or {})
    return out


def changed(graph: dict, name: str) -> list[str]:
    s = stored(graph, name)
    return sorted(k for k in s if k != CUSTOM_KEY) + ([CUSTOM_KEY] if s.get(CUSTOM_KEY) else [])


def apply(graph: dict, name: str, kind: str, values: dict) -> dict:
    """Set settings on ``graph`` in place (checked; a value equal to its default is dropped, None resets it);
    returns the object's stored settings."""
    by_key = {p.key: p for p in props_for(kind)}
    cur = stored(graph, name)
    for k, v in values.items():
        if k == CUSTOM_KEY:
            if v is None:
                cur.pop(CUSTOM_KEY, None)
                continue
            if not isinstance(v, dict):
                raise PropError("custom properties are a {name: number or text} map")
            custom = dict(cur.get(CUSTOM_KEY) or {})
            for cn, cv in v.items():
                if not isinstance(cn, str) or not cn or len(cn) > 64:
                    raise PropError(f"custom property names are text up to 64 characters; got {cn!r}")
                if cv is None:
                    custom.pop(cn, None)
                elif isinstance(cv, bool) or not isinstance(cv, (int, float, str)) \
                        or (isinstance(cv, float) and not math.isfinite(cv)):
                    raise PropError(f"custom property {cn!r} must be a finite number or text")
                else:
                    custom[cn] = cv
            if custom:
                cur[CUSTOM_KEY] = custom
            else:
                cur.pop(CUSTOM_KEY, None)
            continue
        p = by_key.get(k)
        if p is None:
            raise PropError(f"{name!r} has no setting {k!r}; valid: {sorted(by_key)} or {CUSTOM_KEY!r}")
        if v is None:
            cur.pop(k, None)
            continue
        v = p.check(v)
        if v == p.default:
            cur.pop(k, None)
        else:
            cur[k] = v
    props = dict(graph.get("props") or {})
    if cur:
        props[name] = cur
    else:
        props.pop(name, None)
    if props:
        graph["props"] = props
    else:
        graph.pop("props", None)
    return cur


@dataclass
class Tray:
    """One tab of the Lens: its sections, each a list of settings."""

    key: str
    title: str
    sections: dict[str, list[PropDef]] = field(default_factory=dict)


def trays(kind: str) -> list[Tray]:
    out: dict[str, Tray] = {t: Tray(t, TRAY_TITLES[t]) for t in TRAYS}
    for p in props_for(kind):
        if p.hidden:
            continue
        out[p.tray].sections.setdefault(p.section, []).append(p)
    return list(out.values())


__all__ = ["COMMON", "CUSTOM_KEY", "PropDef", "PropError", "TRAYS", "Tray", "apply", "changed", "defaults",
           "props_for", "resolved", "stored", "trays"]
