# SPDX-License-Identifier: GPL-3.0-or-later
"""The sidebar's Transform for a shape: its name, location, rotation and scale, as Blender's Object tab has them. A keyed
one shows its edge in the key colour, and an edit keys it at the frame on screen."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy

from ..core import scene_objects as SO
from ..core.commands import CommandError
from ..scene import object_props as OP
from .theme import TOKENS
from .widgets import PropPanel

ROWS = (("location", "Location", " m", 0.01, 4, "Where its center is"),
        ("rotation", "Rotation", " °", 1.0, 2, "How it is turned, about X, then Y, then Z"),
        ("scale", "Scale", "", 0.01, 4, "How much bigger or smaller than its own size"))

RAY_TIPS = {"ray_camera": "Off: renders don't show it, but its shadow and reflection stay", "ray_diffuse": "Off: its color and light don't reach matte things around it",
            "ray_glossy": "Off: reflections leave it out", "ray_transmission": "Off: it isn't seen through glass", "ray_volume": "Off: fog and smoke don't get its light",
            "ray_shadow": "Off: it throws no shadow", "holdout": "A hole in the picture where it is, for putting it over another picture",
            "shadow_catcher": "Only the shadow on it shows, for putting the picture over film"}  # fmt: skip
OP_RAYS = tuple(k for k in RAY_TIPS if k.startswith("ray_"))


def fill(win, key: str, under=None) -> str | None:
    """Add the title, the Transform and the Look sections of a shape to the sidebar. Returns the node that holds the shape's own
    settings, or None when it has no place of its own (points, a curve set). ``under(base)`` adds what comes after
    Visibility: the shape's own settings."""
    try:
        at = win.engine.object_place(key, float(win.slider.value()))
    except CommandError:
        return None
    nodes = win.engine.scene.graph["nodes"]
    from ..core import nodegraph as G
    from .main_window import shape_word

    made = nodes[_made_by(win, key, at["base"])]
    win._title_row(win.shape_icon(at["base"]), "text", win.ops.label(key), shape_word(G.type_for(made).label, made))
    from . import move_view

    panel = PropPanel("Transform")
    grid = QGridLayout()
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(2)
    grid.setColumnStretch(1, 1)
    row = 0
    for what, word, unit, step, places, tip in ROWS:
        one = what == "scale" and at["even"]
        for i in range(1 if one else 3):
            lab = QLabel(word if one else f"{word} {'XYZ'[i]}" if i == 0 else "XYZ"[i])
            lab.setObjectName("fieldLabel")
            lab.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            lab.setToolTip(tip)
            grid.addWidget(lab, row, 0)
            field = _field(win, key, what, None if one else i, at, unit, step, places, tip)
            grid.addWidget(field, row, 1)
            grid.addWidget(_key_button(win, key, what, None if one else i, field), row, 2)
            row += 1
        grid.setRowMinimumHeight(row, 6)
        row += 1
    for i, n in enumerate(_dimensions(win, key, at)):
        lab = QLabel(f"Dimensions {'XYZ'[i]}" if i == 0 else "XYZ"[i])
        lab.setObjectName("fieldLabel")
        grid.addWidget(lab, row, 0)
        grid.addWidget(_dimension(win, key, at, i, n), row, 1)
        row += 1
    panel.body_layout.addLayout(grid)
    b = QPushButton("Insert Keyframe")
    b.setToolTip("I: key its location, rotation and scale at the frame on screen; move on, change it and key again to animate it")
    b.clicked.connect(lambda: win.ops.key())
    pair = QHBoxLayout()  # side by side: the shape's own size stays in sight under them
    pair.addWidget(b, 1)
    move = move_view.section(win, key) if move_view.carrier(win, key) else None
    if move is None:
        pair.addWidget(move_view.start_button(win), 1)
    panel.body_layout.addLayout(pair)
    win.params_layout.addWidget(panel)
    if move is not None:
        win.params_layout.addWidget(move)
    from . import attach_panel, constraint_panel, look_panel, modifier_panel
    from .object_tabs import put

    # Blender's tabs: the object's own (Relations, Visibility and the shape itself), then Modifiers, Physics, Constraints and Material
    solid = any(s.type == "field" for s in G.type_for(nodes[at["base"]]).outputs)
    if (rel := attach_panel.panel(win, key)) is not None:
        win.params_layout.addWidget(rel)
    win.params_layout.addWidget(_visibility(win, key))
    if under is not None:
        under(at["base"])
    if solid and not win.ops.is_picture(key) and not win.ops.is_empty(key) and (mods := modifier_panel.panel(win, key)) is not None:
        win.params_layout.addWidget(put(mods, "MODIFIERS"))
    if solid:
        win.params_layout.addWidget(put(_physics(win, key), "PHYSICS"))
    if (rel := constraint_panel.panel(win, key)) is not None:
        win.params_layout.addWidget(put(rel, "CONSTRAINTS"))
    if not win.ops.is_empty(key):
        win.params_layout.addWidget(put(look_panel.panel(win, key, None), "MATERIAL"))
    return at["base"]


def _made_by(win, key: str, base: str) -> str:
    """The node that says what an object is: the shape it starts from, or the last step that made other geometry of it (Instance on Points)."""
    from ..core import nodegraph as G

    nodes, end = win.engine.scene.graph["nodes"], win.ops.end(key)
    if G.type_for(nodes[base]).category == "field":
        return base
    return next((k for k in win.engine._chain(end) if k in nodes and nodes[k]["type"] != "transform_geometry"), base)


def _dimensions(win, key: str, at: dict) -> list[float]:
    """How big the object is along its own X, Y and Z, its scale counted in; [] when that can't be told."""
    e, frame = win.engine, float(win.slider.value())
    turned = any(abs(r) > 1e-6 for r in at["rotation"])  # then: its first shape's own size, scaled
    try:
        nodes, end = e.scene.graph["nodes"], win.ops.end(key)
        own = next((k for k in e._chain(end) if nodes[k]["params"].get("applied")), at["base"])  # what was applied is part of its size
        f = e.field(own if turned else end, frame)
        lo, hi = f.size_box() if f is not None else e.object_box(key, frame)
        if turned and f is None:
            return []
        size = [(b - a) * (abs(k) if turned else 1.0) for a, b, k in zip(lo, hi, at["scale"], strict=True)]
    except (CommandError, ValueError, KeyError):
        return []
    return [float(x) for x in size] if all(0.0 <= x < 1e5 for x in size) and max(size) > 0 else []


def _dimension(win, key: str, at: dict, i: int, size: float):
    """One of the Dimensions: typing it scales the object to that size, as in Blender."""
    from .main_window import ScrubSpinBox

    grows = win.engine.stretch_axes(key, i) if at["even"] else [i]
    one_side = len(grows) < 3
    s = ScrubSpinBox()
    s.setDecimals(4)
    s.setRange(1e-4, 1e5)
    s.setSingleStep(0.01)
    s.setSuffix(" m")
    s.setValue(size)
    s.setButtonSymbols(ScrubSpinBox.ButtonSymbols.NoButtons)
    s.setAlignment(Qt.AlignmentFlag.AlignCenter)
    s.setMinimumWidth(60)
    s.setEnabled(size > 0)
    s.setToolTip("How big it is now. A change scales the object" + (", all three together" if not one_side else f", {' and '.join('XYZ'[k] for k in sorted(grows))} together" if len(grows) > 1 else ""))
    s.setAccessibleName(f"dimensions {'XYZ'[i]}")
    was = s.value()

    def commit() -> None:
        nonlocal was
        if s.value() == was or was <= 0:
            return
        times, was = s.value() / was, s.value()
        if at["even"] and one_side:
            win._graph_edit("transform_object", object=key, frame=float(win.slider.value()), scale=[times if j in grows else 1.0 for j in range(3)])
            return
        new = float(at["scale"][0]) * times if at["even"] else [float(v) * (times if j == i else 1.0) for j, v in enumerate(at["scale"])]
        win._graph_edit("place_object", object=key, frame=float(win.slider.value()), scale=new)

    s.editingFinished.connect(commit)
    return s


def _visibility(win, key: str) -> PropPanel:
    """Blender's Visibility: whether it can be picked, and where it shows."""
    graph = win.engine.scene.graph
    rec, props = SO.records(graph).get(key, {}), (graph.get("props") or {}).get(key) or {}
    panel = PropPanel("Visibility", open_=rec.get("view", True) is False or rec.get("render", True) is False or bool(props))
    for word, on, tip, do in (
            ("Selectable", props.get("selectable", True) is not False, "Off: clicks and boxes in the view pass it by; the list still selects it",
             lambda v: win.send("set_object_props", name=key, values={"selectable": v})),
            ("Show in Viewports", rec.get("view", True), "Whether the view draws it", lambda v: win.send("show_object", object=key, view=v)),
            ("Show in Renders", rec.get("render", True), "Whether renders draw it", lambda v: win.send("show_object", object=key, render=v))):
        tick = QCheckBox(word)
        tick.setToolTip(tip)
        tick.setChecked(bool(on))
        tick.clicked.connect(lambda v, do=do: do(bool(v)))
        panel.body_layout.addWidget(tick)
    for word, keys in (("Ray Visibility", OP_RAYS), ("Mask", ("holdout", "shadow_catcher"))):
        changed = any(k in props for k in keys)
        rays = PropPanel(word, open_=changed, inner=True)
        for k in keys:
            spec = OP.COMMON_BY_KEY[k]
            tick = QCheckBox(spec.label)
            tick.setToolTip(RAY_TIPS[k])
            tick.setChecked(bool(props.get(k, spec.default)))
            tick.clicked.connect(lambda v, k=k: win.send("set_object_props", name=key, values={k: bool(v)}))
            rays.body_layout.addWidget(tick)
        panel.body_layout.addWidget(rays)
    return panel


def _simulated(scene) -> bool:
    return any(getattr(scene, k, None) for k in ("rigid_boxes", "breakables", "garments", "straps", "liquid_bodies", "gas_domains", "mpm_bodies", "hair"))


def _physics(win, key: str) -> PropPanel:
    """The Collides switch, and how much a shape that collides grips."""
    from .main_window import ScrubSpinBox

    mu = SO.records(win.engine.scene.graph).get(key, {}).get("collides")
    panel = PropPanel("Physics")
    tick = QCheckBox("Collision")
    tick.setChecked(mu is not None)
    tick.setToolTip("Cloth, liquid, smoke and rigid boxes stop at it instead of passing through.\n"
                    "Rigid boxes meet a keyed shape where it is at the first frame")
    tick.clicked.connect(lambda on: win.ops.collides(key, bool(on)))
    grid = QGridLayout()
    grid.setSpacing(4)
    makes = (win.act_field_physical, win.act_field_water, win.field_mpm_menu.menuAction(), win.field_smoke_menu.menuAction(), win.act_field_pour, win.act_field_drain)
    for i, act in enumerate(makes):  # what it can become, as Blender's Physics tab starts
        b = QPushButton(act.text())
        b.setToolTip(act.toolTip())
        b.setEnabled(act.isEnabled())
        b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        if (menu := act.menu()) is not None:
            b.clicked.connect(lambda _=False, m=menu, b=b: m.popup(b.mapToGlobal(b.rect().bottomLeft())))
        else:
            b.clicked.connect(lambda _=False, a=act: a.trigger())
        grid.addWidget(b, i // 2, i % 2)
    panel.body_layout.addLayout(grid)
    panel.body_layout.addWidget(tick)
    win._collides = tick
    if mu is None and _simulated(win.engine.scene):
        off = QLabel("Cloth, liquid and rigid boxes pass through it while this is off")
        off.setObjectName("faint")
        off.setWordWrap(True)
        panel.body_layout.addWidget(off)
    if mu is None:  # how much it grips counts only with it on
        return panel
    line = QHBoxLayout()
    lab = QLabel("Friction")
    lab.setObjectName("fieldLabel")
    line.addWidget(lab)
    s = ScrubSpinBox()
    s.setRange(0.0, 2.0)
    s.setDecimals(2)
    s.setSingleStep(0.01)
    s.setValue(mu)
    s.setButtonSymbols(ScrubSpinBox.ButtonSymbols.NoButtons)
    s.setAlignment(Qt.AlignmentFlag.AlignCenter)
    s.setAccessibleName("Friction")
    s.setToolTip("How much it grips what lies on it: 0 is ice, 1 is rubber")
    s.editingFinished.connect(lambda: win.ops.collides(key, True, s.value()) if abs(s.value() - mu) > 1e-9 else None)
    line.addWidget(s, 1)
    panel.body_layout.addLayout(line)
    return panel


def _key_button(win, key: str, what: str, i: int | None, field):
    """The diamond beside a place field, as beside every other setting: a click keys it, and on a key takes the key out."""
    from ..core.object_commands import KEYED, is_place
    from .main_window import KEY_COLOURS, KeyButton

    param, nodes = KEYED[what][0], win.engine.scene.graph["nodes"]
    step = next((k for k in win.engine._chain(win.ops.end(key)) if is_place(nodes[k]) and param in nodes[k]["params"]), None)
    many = step is not None and isinstance(nodes[step]["params"][param], (list, tuple))
    chan = f"{param}.{'xyz'[i or 0]}" if many else param
    state, frame = win._chan_state(step, chan) if step is not None else "none", win.slider.value()
    colour = TOKENS["state.cached"] if state == "expression" else KEY_COLOURS.get(state)
    b = KeyButton(state, str(colour or TOKENS["text.faint"]))
    b.setToolTip({"keyed": f"Delete this key on frame {frame}", "expression": "Driven by an expression"}.get(state, f"Key the {what} on frame {frame}"))
    b.setAccessibleName(f"key {field.accessibleName()}")
    if state == "keyed":
        b.clicked.connect(lambda: win._anim_edit("delete_keyframe", step, chan, frame=float(frame)))
    elif state != "expression":
        b.clicked.connect(lambda: win.ops.key(what))
    if colour:
        field.setStyleSheet(f"QDoubleSpinBox {{ border-left: 3px solid {colour}; }}")
    return b


def _field(win, key: str, what: str, i: int | None, at: dict, unit: str, step: float, places: int, tip: str):
    from .main_window import ScrubSpinBox

    s = ScrubSpinBox()
    s.setDecimals(places)
    s.setRange(1e-4 if what == "scale" and at["even"] else -1e5, 1e5)
    s.setSingleStep(step)
    s.setSuffix(unit)
    s.setValue(float(at[what][i or 0]))
    s.setButtonSymbols(ScrubSpinBox.ButtonSymbols.NoButtons)
    s.setAlignment(Qt.AlignmentFlag.AlignCenter)
    s.setMinimumWidth(60)
    s.setToolTip(f"{tip}\nDrag to scrub (Shift = fine)" + ("\nKeyed: a change is keyed at this frame" if what in at["keyed"] else ""))
    s.setAccessibleName(what + ("" if i is None else f" {'XYZ'[i]}"))
    axis = None if i is None else "xyz"[i]
    was = win._sent.get((key, what, axis), s.value()) if win.pending else s.value()  # as the field rounds it: leaving it alone changes nothing

    def commit() -> None:
        nonlocal was
        if s.value() == was:
            return
        was = s.value()
        try:
            now = at if win.pending else win.engine.object_place(key, float(win.slider.value()))  # (the panel may be a step behind)
        except CommandError:  # it was deleted meanwhile
            win.notice(f"{win.ops.label(key)} no longer exists")
            return
        new = float(s.value()) if i is None else win.typed_over(key, what, now[what], i, s.value())
        win._graph_edit("place_object", object=key, frame=float(win.slider.value()), **{what: new})

    s.editingFinished.connect(commit)
    win.show_sent(s, key, what, axis)
    win.setting_fields.track_spin(s, None, s.accessibleName().capitalize(), 1.0 if what == "scale" else 0.0)
    win._lens_spins = getattr(win, "_lens_spins", {})
    win._lens_spins[(key, what, axis)] = s
    return s


__all__ = ["fill"]
