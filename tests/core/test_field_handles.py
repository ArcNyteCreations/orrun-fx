# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport handles on field shapes: sizes in the shape's own turned frame (docs/FIELD_MODELING.md, F4)."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import handles as H
from orrunfx.core.commands import Engine
from orrunfx.core.nodegraph import NODE_TYPES


def _p(t: str, **over) -> dict:
    return {**NODE_TYPES[t].defaults, **over}


def test_every_field_shape_handle_reads_and_drags_its_own_parameters():
    for t, specs in H.HANDLES.items():
        if not t.startswith("field_"):
            continue
        p = _p(t)
        for s in specs:
            assert all(k in p for k in (*s.params, *s.origin)), (t, s.name)
            d = H.describe(s, p)
            for part in d["parts"]:
                new = H.drag(s, p, part, by=5.0 if s.kind == "rotate" else [0.01, 0.02, 0.03])
                assert set(new) <= set(s.params), (t, s.name, part)


def test_a_turned_box_grows_along_its_own_axis():
    s = H.spec("field_box", "size")
    p = _p("field_box", size=[1.0, 0.4, 0.2], rotation=[0.0, 0.0, 90.0], center=[1.0, 0.0, 0.0])
    d = H.describe(s, p)
    assert np.allclose(d["faces"]["+x"], [1.0, 0.5, 0.0], atol=1e-9)  # local x now points along world y
    out = H.drag(s, p, "+x", to=[1.3, 0.8, 0.0])  # the sideways part of the drag is ignored
    assert np.allclose(out["size"], [1.6, 0.4, 0.2]) and np.allclose(out["center"], [1.0, 0.0, 0.0])


def test_lengths_follow_the_shape_and_start_where_they_should():
    s = H.spec("field_cylinder", "height")
    p = _p("field_cylinder", rotation=[90.0, 0.0, 0.0], height=1.0)  # local z turned onto world -y
    assert np.allclose(H.describe(s, p)["tip"], [0.0, -0.5, 0.0], atol=1e-9)
    assert H.drag(s, p, "tip", to=[0.0, -1.0, 0.3])["height"] == pytest.approx(2.0)
    top = H.spec("field_cone", "top_radius")
    d = H.describe(top, _p("field_cone", height=1.0, top_radius=0.1))
    assert np.allclose(d["origin"], [0, 0, 0.5]) and np.allclose(d["tip"], [0.1, 0, 0.5])
    tube = H.spec("field_torus", "minor_radius")
    assert np.allclose(H.describe(tube, _p("field_torus"))["origin"], [0.4, 0, 0])  # on the ring, not the centre
    plane = H.spec("field_half_space", "offset")
    assert H.drag(plane, _p("field_half_space"), "tip", to=[0, 0, -0.25])["offset"] == pytest.approx(-0.25)
    with pytest.raises(H.HandleError):
        H.drag(s, p, "nope", by=[0, 0, 0])


def test_dragging_a_handle_reshapes_the_field():
    e = Engine()
    e.create_node("field_box", "b", {"size": [0.4, 0.4, 0.4], "rotation": [0.0, 0.0, 45.0]})
    names = [h["name"] for h in e.get_handles("b")["handles"]]
    assert names == ["center", "rotation", "size", "corner_radius"]
    e.move_handle("b", "size", "+x", by=[0.1 * np.sqrt(0.5), 0.1 * np.sqrt(0.5), 0.0])  # 0.1 along the turned x
    assert np.allclose(e.get_node("b")["params"]["size"], [0.6, 0.4, 0.4])
    from orrunfx.core import nodegraph as G

    f = G.Graph(e.scene.graph).evaluate("b")["field"]
    tip = 0.3 * np.array([np.sqrt(0.5), np.sqrt(0.5), 0.0])  # the +x face, 0.3 out along the turned axis
    assert abs(f.distance(tip[None])[0]) < 1e-9


def test_fillet_dots_sit_where_the_rounding_starts_and_drag_down_the_side():
    s = H.spec("field_box", "corner_radius")
    p = _p("field_box", size=[1.0, 0.4, 0.2], corner_radius=0.05)
    d = H.describe(s, p)
    assert np.allclose(d["origin"], [0.0, 0.2, 0.1]) and np.allclose(d["tip"], [0.0, 0.2, 0.05])
    assert H.drag(s, p, "tip", to=[0.3, 0.2, 0.02])["corner_radius"] == pytest.approx(0.08)
    rim = H.spec("field_cylinder", "edge_radius")
    d = H.describe(rim, _p("field_cylinder", radius=0.25, height=1.0, edge_radius=0.02))
    assert np.allclose(d["tip"], [0.25, 0.0, 0.48])
