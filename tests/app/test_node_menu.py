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
    from orrunfx.coupling.force_presets import FORCE_PRESETS

    listed = Counter(k for _, subs in M.MENU for _, kinds in subs for k in kinds.split())
    assert not [k for k, n in listed.items() if n > 1]
    made = {"__subnet__", "__add_garment__", *(f"__zone_{z}__" for z in Z.KINDS), *(f"__force_{f}__" for f in FORCE_PRESETS)}
    kinds = {t for t in NODE_TYPES if not t.startswith("asset.")}  # (assets other tests made stay known to this process)
    assert set(listed) == kinds | made
    assert set(M.ALIASES) <= set(NODE_TYPES) | made


def _hits(m, text: str) -> list[str]:
    m.search.setText(text)
    return [a.text().split("   ·")[0].removesuffix("   ↵") for a in m.actions() if a.isVisible() and "   ·  " in a.text()]


@pytest.mark.parametrize("typed, first", [("scatter obj", "Scatter Objects"), ("wind", "Wind"), ("turbulence", "Turbulence"), ("climate", "Climate"), ("mountain", "Point Noise"), ("cube", "Cube"), ("hole", "Boolean"), ("chamfer", "Fillet Edges"), ("noise", "Noise Texture"),
                                          ("box", "Cube"), ("curve to mesh", "Curve to Mesh"), ("wrangle", "Point Code"), ("math", "Math")])  # fmt: skip
def test_a_search_puts_the_node_meant_first(app, typed, first):
    from orrunfx.app.node_editor import NodeView

    v = NodeView()
    v.node_types = {k: t.to_dict() for k, t in NODE_TYPES.items()}
    assert _hits(v.add_menu(), typed)[0] == first


def test_a_search_lists_few_rows_and_the_crafts_last(app):
    from orrunfx.app import node_menu
    from orrunfx.app.node_editor import MOST_HITS, NodeView

    v = NodeView()
    v.node_types = {k: t.to_dict() for k, t in NODE_TYPES.items()}
    m = v.add_menu()
    hits = _hits(m, "e")
    assert len(hits) == MOST_HITS
    assert any("keep typing" in a.text() for a in m.actions() if a.isVisible())
    _hits(m, "noise")
    groups = [a.text().split("   ·  ")[1].split(" ›")[0].strip() for a in m.actions() if a.isVisible() and "   ·  " in a.text()]
    craft = [any(g.startswith(c) for c in node_menu.CRAFTS) for g in groups]
    assert craft == sorted(craft) and not craft[0]
