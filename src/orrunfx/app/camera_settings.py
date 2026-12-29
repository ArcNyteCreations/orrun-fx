# SPDX-License-Identifier: GPL-3.0-or-later
"""A picked camera's settings in the sidebar, in the boxes and the order of Blender's Camera tab. The settings live in the chain of
nodes that makes the camera (core/camera_commands.py ``chain_of``); a box may hold settings of more than one of them."""

from __future__ import annotations

from PySide6.QtWidgets import QGridLayout, QPushButton

from ..core import nodegraph as G
from ..core import view_options as VO
from ..core.camera_commands import chain_of
from .lens_trays import PropRow
from .option_form import prop_of
from .widgets import PropPanel

FISHEYE = ("fisheye", "fisheye_equisolid", "fisheye_polynomial")
# (box, open at first, ((node type, "setting setting ..."), ...))
BOXES = (
    ("Transform", True, (("camera_body", "position aim target angles roll"),)),
    ("Lens", True, (("camera_lens", "kind focal lens_unit angle ortho_scale fisheye_mm fisheye_fov fisheye_poly latitude_min latitude_max longitude_min "
                                    "longitude_max cylinder_min cylinder_max code"), ("camera_body", "shift_x shift_y near far"))),
    ("Depth of Field", True, (("camera_focus", "on object focus point nearer"),)),
    ("Aperture", True, (("camera_focus", "fstop blades blade_rotation blade_curvature blur_ratio bokeh"),)),
    ("Camera", True, (("camera_body", "sensor sensor_width sensor_height sensor_fit exposure"),)),
    ("Format", True, (("camera_output", "width height take"),)),
    ("Rack Focus", False, (("camera_focus", "pull to_on to_distance to_object to_point start length ease delay"),)),
    ("Motion Blur", False, (("camera_body", "own_shutter shutter_angle shutter_at shutter_curve"),)),
    ("Rolling Shutter", False, (("camera_body", "rolling rolling_share"),)),
    ("Lens Effects", False, (("camera_lens", "squeeze tilt tilt_roll k1 k2 k3 uneven_x uneven_y decentre_x decentre_y distortion_map fringe fringe_depth "
                                             "natural_dark cats_eye breathing"),)),
)  # fmt: skip
VIEW_FIRST = ("body_size", "limits", "sensor", "names", "surround")  # Blender's order in Viewport Display
INSIDE = {"Aperture": "Depth of Field", "Rolling Shutter": "Motion Blur"}  # Blender's subpanels: the box each is in
# a setting that only counts with another one: {(node type, setting): (the other one, the values it counts with)}
ONLY = {
    ("camera_body", "target"): ("aim", ("at a point",)), ("camera_body", "angles"): ("aim", ("by angles",)),
    ("camera_body", "sensor_width"): ("sensor", ("custom",)), ("camera_body", "sensor_height"): ("sensor", ("custom",)),
    ("camera_lens", "lens_unit"): ("kind", ("perspective",)), ("camera_lens", "ortho_scale"): ("kind", ("orthographic",)),
    ("camera_lens", "fisheye_mm"): ("kind", ("fisheye_equisolid",)), ("camera_lens", "fisheye_fov"): ("kind", FISHEYE),
    ("camera_lens", "fisheye_poly"): ("kind", ("fisheye_polynomial",)), ("camera_lens", "code"): ("kind", ("custom",)),
    **{("camera_lens", k): ("kind", ("equirectangular",)) for k in ("latitude_min", "latitude_max", "longitude_min", "longitude_max")},
    **{("camera_lens", k): ("kind", ("cylindrical",)) for k in ("cylinder_min", "cylinder_max")},
    ("camera_focus", "focus"): ("on", ("distance",)), ("camera_focus", "object"): ("on", ("object",)), ("camera_focus", "point"): ("on", ("point",)),
    ("camera_focus", "to_distance"): ("to_on", ("distance",)), ("camera_focus", "to_object"): ("to_on", ("object",)),
    ("camera_focus", "to_point"): ("to_on", ("point",)),
}  # fmt: skip


def counts(kind: str, key: str, params: dict) -> bool:
    """Whether a setting does anything with the others as they are."""
    if kind == "camera_lens" and key in ("focal", "angle"):
        return params["kind"] == "perspective" and params["lens_unit"] == ("millimetres" if key == "focal" else "angle")
    other, values = ONLY.get((kind, key), ("", ()))
    return not other or params[other] in values


def fill(win, camera: str) -> None:
    """Add the boxes of a camera to the sidebar: Blender's, then one for each other part it has (rig, move, shake ...)."""
    from .main_window import NODE_OWNER

    nodes = {k: win.engine.get_node(k) for k in chain_of(win.engine.scene.graph, camera)}
    by_type = {n["type"]: k for k, n in nodes.items()}

    def rows(panel: PropPanel, node: str, keys) -> None:
        n = nodes[node]
        t = G.type_for(n)
        win._rows(panel, n["type"], NODE_OWNER + node, win._values_now(node, n["params"]), [k for k in keys if counts(n["type"], k, n["params"])], t.params)

    made: dict[str, PropPanel] = {}
    for title, is_open, parts in BOXES:
        if title == "Depth of Field" and "camera_focus" not in by_type:
            panel = PropPanel(title)
            b = QPushButton("Add Depth of Field")
            b.setObjectName("cameraAddFocus")
            b.setToolTip("Blur what is nearer or farther than the focus. Without it everything is sharp")
            b.clicked.connect(lambda: win.send("direct_camera", camera=camera, shot=[{"do": "focus"}]))
            panel.body_layout.addWidget(b)
            win.params_layout.addWidget(panel)
            continue
        have = [(by_type[kind], keys.split()) for kind, keys in parts if kind in by_type]
        if not have:
            continue
        panel = made[title] = PropPanel(title, is_open, inner=title in INSIDE)
        for i, (node, keys) in enumerate(have):
            held = i > 0 and NODE_OWNER + node not in win._with_presets
            if held:  # one Presets button a box: the second node's comes on a box of its own
                win._with_presets.add(NODE_OWNER + node)
            rows(panel, node, keys)
            if held:
                win._with_presets.discard(NODE_OWNER + node)
        items = [it for i in range(panel.body_layout.count()) if (it := panel.body_layout.itemAt(i)) is not None]
        grids = [g for it in items if isinstance(g := it.layout(), QGridLayout)]
        wide = max(name.sizeHint().width() for g in grids for r in range(g.rowCount()) if (name := g.itemAtPosition(r, 0)) is not None)
        for g in grids:  # the fields of two nodes stand in one column
            g.setColumnMinimumWidth(0, wide)
        if title in INSIDE:
            made[INSIDE[title]].body_layout.addWidget(panel)
        else:
            win.params_layout.addWidget(panel)
    shown = {kind for _, _, parts in BOXES for kind, _ in parts}
    for k, n in nodes.items():
        if n["type"] not in shown and n["params"]:
            t = G.type_for(n)
            panel = PropPanel(t.label.removeprefix("Camera "))
            rows(panel, k, t.params)
            win.params_layout.addWidget(panel)
    display(win)


def display(win) -> None:
    """Blender's Background Images, Safe Areas and Viewport Display boxes: what the view shows while it looks through a camera."""
    values = VO.of(win.engine.scene)
    boxes: dict[str, PropPanel] = {}
    for group in VO.ON_CAMERA:
        keys = sorted((k for k, o in VO.OPTIONS.items() if o.group == group), key=lambda k: VIEW_FIRST.index(k) if k in VIEW_FIRST else 0)
        boxes[group] = box = PropPanel(group, any(values[k] != VO.OPTIONS[k].default for k in keys), inner=group not in ("Background Images", "Safe Areas", "Viewport Display"))
        rows = [PropRow(prop_of(k, VO.OPTIONS[k]), values[k], values[k] != VO.OPTIONS[k].default, "camera",
                        lambda k, v: win.send("set_view_settings", settings={k: VO.OPTIONS[k].default if v is None else v})) for k in keys]
        wide = max((r.label.sizeHint().width() for r in rows if r.p.kind != "bool"), default=0)
        for r in rows:
            o = VO.OPTIONS[r.p.key]
            r.setToolTip(o.spec.help or o.spec.label)
            r.label.setFixedWidth(wide)
            r.label.setVisible(r.p.kind != "bool")
            box.body_layout.addWidget(r)
    for group in VO.ON_CAMERA:
        if boxes[group].inner:
            boxes["Viewport Display"].body_layout.addWidget(boxes[group])
        else:
            win.params_layout.addWidget(boxes[group])


__all__ = ["BOXES", "counts", "fill"]
