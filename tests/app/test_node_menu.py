# SPDX-License-Identifier: GPL-3.0-or-later
"""The Node Editor's Add menu: every node is in it once, sorted as Blender sorts them, and found by Blender's and Houdini's names."""

from collections import Counter

import pytest
from PySide6.QtWidgets import QApplication

from orrunfx.app import node_menu as M
from orrunfx.core.nodegraph import NODE_TYPES

pytestmark = pytest.mark.ui


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_every_node_type_is_in_the_menu_once():
    from orrunfx.core import zones as Z

    listed = Counter(k for _, subs in M.MENU for _, kinds in subs for k in kinds.split())
    assert not [k for k, n in listed.items() if n > 1]
    made = {"__subnet__", *(f"__zone_{z}__" for z in Z.KINDS)}
    kinds = {t for t in NODE_TYPES if not t.startswith("asset.")}  # (assets other tests made stay known to this process)
    assert set(listed) == kinds | made
    assert set(M.ALIASES) <= set(NODE_TYPES)


def _hits(m, text: str) -> list[str]:
    m.search.setText(text)
    return [a.text().split("   ·")[0].removesuffix("   ↵") for a in m.actions() if a.isVisible() and "   ·  " in a.text()]


@pytest.mark.parametrize("typed, first", [("scatter obj", "Scatter Objects"), ("climate", "Climate"), ("mountain", "Point Noise"), ("cube", "Box"),
                                          ("box", "Box"), ("curve to mesh", "Curve to Mesh"), ("wrangle", "Point Code"), ("math", "Math")])  # fmt: skip
def test_a_search_puts_the_node_meant_first(app, typed, first):
    from orrunfx.app.node_editor import NodeView

    v = NodeView()
    v.node_types = {k: t.to_dict() for k, t in NODE_TYPES.items()}
    assert _hits(v.add_menu(), typed)[0] == first
