# SPDX-License-Identifier: GPL-3.0-or-later
"""The Lens of a subnet (node networks N3): its name, the settings promoted onto it in their groups, and what
you can do with it (go in, unpack, package as an asset; save or put back an asset being edited).

A promoted setting is the inner node's own field: changing it here changes that node (one undo step, like any
setting). Drag a setting's name from a node's Lens onto the subnet (in the Graph, or onto the path bar inside
it) to promote it; right-click a promoted name to move it to a group, rename it or take it off.
"""

from __future__ import annotations

import dataclasses

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMenu, QPushButton

from ..core import nets as NETS
from ..core import nodegraph as G
from .widgets import PropPanel


def fill(mw, net: str) -> None:
    from .main_window import NODE_OWNER

    graph = mw.engine.scene.graph
    rec = NETS.nets(graph).get(net)
    if rec is None:
        return
    held = sorted(NETS.inside(graph, net))
    asset = rec.get("asset")
    mw._title_row("nodetree", "text", rec.get("label", net), "Asset being edited" if asset else "Subnet")
    about = QLabel(f"Holds {len(held)} node{'s' if len(held) != 1 else ''}. Enter (or a double-click) goes in, "
                   "U comes back up. Drag a setting's name from a node's Lens onto the subnet to show it here.")
    about.setObjectName("faint")
    about.setWordWrap(True)
    mw.params_layout.addWidget(about)

    name = PropPanel("Subnet")
    row = QHBoxLayout()
    lab = QLabel("Name")
    lab.setObjectName("fieldLabel")
    row.addWidget(lab)
    ed = QLineEdit(rec.get("label", net))
    ed.setObjectName("subnetName")
    ed.setMaxLength(80)

    def rename() -> None:
        text = ed.text().strip()
        if text and text != rec.get("label"):
            mw._graph_edit("set_subnet", net=net, label=text)

    ed.editingFinished.connect(rename)
    row.addWidget(ed, 1)
    name.body_layout.addLayout(row)
    acts = QHBoxLayout()
    go = QPushButton("Go inside")
    go.setObjectName("subnetEnter")
    go.clicked.connect(lambda _=False: mw.node_view.enter(net))
    acts.addWidget(go)
    if asset:
        v = asset.get("version", 1)
        save = QPushButton(f"Save as v{v + 1}")
        save.setObjectName("assetSave")
        save.setToolTip(f"This node uses {asset.get('label', 'the asset')} v{v + 1}; other nodes keep v{v}")
        save.clicked.connect(lambda _=False: mw._graph_edit("finish_asset_edit", net=net, save=True))
        back = QPushButton("Put back")
        back.setObjectName("assetPutBack")
        back.setToolTip(f"Undo every change made inside: the node goes back to v{v} as it was")
        back.clicked.connect(lambda _=False: mw._graph_edit("finish_asset_edit", net=net, save=False))
        acts.addWidget(save)
        acts.addWidget(back)
    else:
        unpack = QPushButton("Unpack")
        unpack.setObjectName("subnetUnpack")
        unpack.setToolTip("Its nodes go back to this level; promoted settings stay on their nodes")
        unpack.clicked.connect(lambda _=False: mw._graph_edit("explode_subnet", net=net))
        pack = QPushButton("Package as asset…")
        pack.setObjectName("subnetPackage")
        pack.setToolTip("One reusable node with these promoted settings, saved to the asset library")
        pack.clicked.connect(lambda _=False: mw.package_asset([net]))
        acts.addWidget(unpack)
        acts.addWidget(pack)
    name.body_layout.addLayout(acts)
    mw.params_layout.addWidget(name)

    params = rec.get("params", [])
    groups: dict[str, list[dict]] = {}
    for p in params:
        groups.setdefault(p.get("group") or "Settings", []).append(p)
    g = G.Graph(graph)
    for title, items in groups.items():
        panel = PropPanel(title)
        for p in items:
            node, _, param = p["target"].partition(".")
            if node not in graph["nodes"]:
                continue
            t = g.type_of(node)
            spec = dataclasses.replace(t.params[param], label=p.get("label") or t.params[param].label)
            values = mw._values_now(node, graph["nodes"][node]["params"])
            mw._rows(panel, graph["nodes"][node]["type"], NODE_OWNER + node, {param: values[param]}, [param],
                     {param: spec})
        labs = panel.findChildren(QLabel, "fieldLabel")
        widest = max((lab.sizeHint().width() for lab in labs), default=0)
        for lab in labs:  # each promoted setting is its own row grid: line their fields up
            lab.setMinimumWidth(widest)
        for lab in labs:
            item = next((p for p in items if p.get("label") and lab.text().startswith(p["label"])), None)
            if item is not None:
                lab.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                lab.customContextMenuRequested.connect(
                    lambda at, lab=lab, item=item: _menu(mw, net, item, list(groups)).popup(lab.mapToGlobal(at)))
                lab.setToolTip(f"{item['target']} · right-click to group, rename or take it off")
        mw.params_layout.addWidget(panel)
    if not params:
        none = QLabel("No settings shown here yet: drag a setting's name from an inner node's Lens onto this "
                      "subnet, or onto the path bar while you are inside it.")
        none.setObjectName("faint")
        none.setWordWrap(True)
        mw.params_layout.addWidget(none)
    mw.params_layout.addStretch(1)


def _menu(mw, net: str, item: dict, groups: list[str]) -> QMenu:
    m = QMenu(mw)
    m.setObjectName("promotedMenu")
    to = m.addMenu("Move to group")
    for g in groups:
        if g != (item.get("group") or "Settings"):
            to.addAction(g, lambda g=g: mw._graph_edit("set_promoted", net=net, name=item["name"],
                                                       group="" if g == "Settings" else g))

    def new_group() -> None:
        text, ok = QInputDialog.getText(mw, "New group", "Group heading for this setting:")
        if ok and text.strip():
            mw._graph_edit("set_promoted", net=net, name=item["name"], group=text.strip()[:60])

    to.addAction("New group…", new_group)

    def rename() -> None:
        text, ok = QInputDialog.getText(mw, "Rename setting", "Label on the subnet:", text=item.get("label", ""))
        if ok and text.strip():
            mw._graph_edit("set_promoted", net=net, name=item["name"], label=text.strip()[:60])

    m.addAction("Rename…", rename)
    m.addAction("Take off the subnet", lambda: mw._graph_edit("unpromote_param", net=net, name=item["name"]))
    return m
