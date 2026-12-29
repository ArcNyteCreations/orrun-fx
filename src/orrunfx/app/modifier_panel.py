# SPDX-License-Identifier: GPL-3.0-or-later
"""The sidebar's Modifiers of a field shape, first to last, as Blender lists them: each a box that folds, with a switch, a menu
to move or duplicate it, and a remove button."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PySide6.QtWidgets import QCheckBox, QLabel, QMenu, QPushButton, QToolButton, QWidget

from ..core import nodegraph as G
from ..core.commands import CommandError
from .constraint_panel import _tool
from .widgets import PropPanel

BEVEL = ("chamfer", "round")  # the filters that are a Bevel
# the settings of a node as its modifier calls them, where the node does more than the modifier: (label, tip)
WORDS = {
    "Array": {"step": ("Offset", "From one copy to the next")},
    "Bevel": {"filter": ("Profile", "Flat: a straight cut. Round: a smooth arc"), "radius": ("Width", "How wide the bevel is along each face"),
              "angle": ("Limit Angle", "Edges that turn by less than this stay sharp (0: every edge; a box's turn by 90)")},
    "Smooth": {"radius": ("Width", "How far the smoothing reaches"), "steps": ("Repeat", "How many times it is smoothed")},
    "Boolean": {"mode": ("Operation", "What happens to the shape where the other one is"), "seam": ("Seam", "How the two meet")},
}  # fmt: skip


def panel(win, key: str) -> PropPanel | None:
    """Modifiers of an object; None for something that can have none."""
    try:
        got = win.engine.object_modifiers(key)["modifiers"]
    except CommandError:
        return None
    out = PropPanel("Modifiers")
    out.setAccessibleName("Modifiers")
    add = QPushButton("Add Modifier")
    add.setToolTip("Array, bevel, mirror, hollow, bend and more, without changing the shape itself")
    add.clicked.connect(lambda: win.ops.popup(lambda menu: win.ops.fill_modifiers(menu, key)))
    out.body_layout.addWidget(add)
    size = _size(win, key) if got else 1.0
    for i, m in enumerate(got):
        out.body_layout.addWidget(_one(win, key, m, i + 1 < len(got) and got[i + 1]["can_move_up"], size))
    return out


def _size(win, key: str) -> float:
    """The shortest side of the shape the modifiers start from: what their lengths go by."""
    try:
        f = win.engine.field(win.engine._chain(win.ops.end(key))[-1], float(win.slider.value()))
        lo, hi = f.size_box()
        size = float(np.min(np.asarray(hi) - np.asarray(lo)))
    except (CommandError, ValueError, AttributeError):
        return 1.0
    return size if 0 < size < 1e5 else 1.0


def used(node: dict) -> list[str]:
    """The settings of a modifier that do something the way it is set, in the node's order."""
    p, off = node["params"], set()
    if node["type"] == "field_array":
        off = {"length"} if p["fit"] == "count" else {"count"}
    elif node["type"] == "field_simple_deform":
        off = {"angle" if p["mode"] in ("taper", "stretch") else "factor"} | (set() if p["mode"] == "bend" else {"toward"})
    elif node["type"] == "field_filter":
        off = {"cell"} | (set() if p["filter"].startswith("chamfer") else {"angle"}) | (set() if p["filter"] in ("smooth", "laplacian", "gaussian") else {"steps"})
        off |= {"filter"} if p["filter"] == "smooth" else set()
    elif node["type"] == "field_boolean":
        off = ({"radius"} if p["seam"] == "sharp" else set()) | ({"steps"} if p["seam"] not in ("columns", "stairs") else set())
    return [k for k in G.type_for(node).params if k not in off or k in (node.get("anim") or {})]


def _specs(node: dict, label: str, size: float) -> dict:
    """The node's settings in the modifier's own words, with sliders that fit the shape."""
    out = {}
    for k, spec in G.type_for(node).params.items():
        if (word := WORDS.get(label, {}).get(k)) is not None:
            spec = replace(spec, label=word[0], help=word[1])
        if label == "Bevel" and k == "filter":
            spec = replace(spec, choices=BEVEL)
        if spec.unit == "m" and not spec.vector and spec.soft_min >= 0:
            spec = replace(spec, soft_max=min(0.5 * size, spec.max))
        out[k] = spec
    return out


def _one(win, key: str, m: dict, later: bool, size: float) -> QWidget:
    from .main_window import NODE_OWNER
    from .setting_fields import mark

    node, name = win.engine.get_node(m["node"]), m["label"]
    act = lambda command, **kw: win._graph_edit(command, object=key, modifier=m["node"], **kw)  # noqa: E731
    box = PropPanel(name, keep=f"modifier {m['node']}")
    box.setObjectName(f"modifier_{m['node']}")
    if m["objects"]:
        box.body_layout.addWidget(QLabel("Object: " + ", ".join(m["objects"])))
    win._with_presets.add(NODE_OWNER + m["node"])  # no Presets button: the line is the modifier's own
    win._rows(box, node["type"], NODE_OWNER + m["node"], win._values_now(m["node"], node["params"]), used(node), _specs(node, name, size))
    for lab in box.body.findChildren(QLabel, "fieldLabel"):
        mark(lab, False)  # it starts with settings that fit the shape: none of them is a change
    on = QCheckBox()
    on.setChecked(m["on"])
    on.setAccessibleName(f"{name} On")
    on.setToolTip("Off: it does nothing for now")
    on.clicked.connect(lambda yes: act("turn_modifier", on=bool(yes)))
    box.add_to_header(on)
    more = QToolButton()
    more.setText("⋯")
    more.setToolTip("Move or duplicate it")
    more.setAccessibleName(f"{name} Menu")
    more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    menu = QMenu(more)
    for word, able, do in (("Move Up", m["can_move_up"], lambda: act("move_modifier", by=-1)), ("Move Down", later, lambda: act("move_modifier", by=1)),
                           ("Duplicate", not m["objects"], lambda: act("duplicate_modifier"))):  # fmt: skip
        menu.addAction(word, do).setEnabled(bool(able))
    more.setMenu(menu)
    box.add_to_header(more)
    gone = _tool("×", f"Remove {name}", lambda: act("remove_modifier"))
    box.add_to_header(gone)
    for b in (more, gone):
        b.setObjectName("icon")
        b.setFixedWidth(24)
    return box


__all__ = ["panel"]
