# SPDX-License-Identifier: GPL-3.0-or-later
"""P4 (docs/plans/field-painter.md gate G5): brush paint follows edits upstream (a part moved, turned, resized)
and a Character Body's poses, with no re-bake and no UVs."""

import json

import numpy as np
import pytest

pytest.importorskip("slangpy")


@pytest.fixture(scope="module")
def vk():
    from orrunfx.paint.gpu import gpu

    try:
        return gpu()
    except Exception as e:  # noqa: BLE001 - no Vulkan device at all
        pytest.skip(str(e))


def _painted(e, node):
    from orrunfx.core.import_nodes import store_of
    from orrunfx.paint.surface import BrickSamples

    s = BrickSamples([(store_of(e.field(node)), np.eye(3, 4))])
    a = s.base()["albedo"]
    return s.positions, (a[:, 0] > 0.3) & (a[:, 1] < 0.1)


def _iou(P_want, P, hit, cell):
    """IoU of the painted texels and the texels nearest the expected painted points (same texel layout)."""
    from scipy.spatial import cKDTree

    tree = cKDTree(P)
    d, j = tree.query(P_want)
    want = np.zeros(len(P), bool)
    want[j[d < 1.5 * cell]] = True
    return (want & hit).sum() / max((want | hit).sum(), 1)


def _region_iou(P_want, P, hit, cell):
    """IoU when the texel layouts differ (the same area at another texel density): a texel is wanted when a wanted
    point lies within the wanted cloud's own spacing of it."""
    from scipy.spatial import cKDTree

    tree = cKDTree(P_want)
    gap = np.percentile(tree.query(P_want, k=2)[0][:, 1], 95)
    want = tree.query(P)[0] <= max(0.75 * gap, 0.1 * cell)
    return (want & hit).sum() / max((want | hit).sum(), 1)


def test_mirrored_strokes_follow_a_moved_part(vk):
    """Both copies of a mirrored stroke go with the part (the mirror plane belongs to the shape)."""
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_box", "hull", {"size": [0.08, 0.06, 0.04]})
    e.create_node("field_transform", "place", {})
    e.connect("hull", "field", "place", "field")
    e.paint_stroke("place", [[0.02, -0.01, 0.02], [0.02, 0.01, 0.02]], 0.006, color=[0.9, 0.02, 0.02], mirror="x")
    paint = e.paint_layers("place")["node"]
    P0, hit0 = _painted(e, paint)
    assert (P0[hit0][:, 0] < 0).sum() > 30 and (P0[hit0][:, 0] > 0).sum() > 30
    e.set_node_param("place", "translate", [0.05, 0.0, 0.0])
    P1, hit1 = _painted(e, paint)
    assert _iou(P0[hit0] + [0.05, 0.0, 0.0], P1, hit1, 0.002) >= 0.95


def test_paint_follows_a_moved_turned_and_resized_part(vk):
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_box", "hull", {"size": [0.08, 0.06, 0.04]})
    e.create_node("field_transform", "place", {})
    e.connect("hull", "field", "place", "field")
    e.set_node_flag("place", "display")
    e.paint_stroke("place", [[-0.025, -0.01, 0.02], [0.025, 0.01, 0.02]], 0.006, color=[0.9, 0.02, 0.02])
    paint = e.paint_layers("place")["node"]
    P0, hit0 = _painted(e, paint)
    assert hit0.sum() > 100
    cell = 0.002
    # move and turn the part: the paint goes with it
    e.set_node_param("place", "translate", [0.05, 0.0, 0.01])
    e.set_node_param("place", "rotate", [0.0, 0.0, 30.0])
    P1, hit1 = _painted(e, paint)
    from orrunfx.fields.core import sdf

    Rz = sdf.rotation_matrix([0.0, 0.0, 30.0])
    want = P0[hit0] @ Rz.T + [0.05, 0.0, 0.01]
    assert _iou(want, P1, hit1, cell) >= 0.95
    # scale it: the paint grows with it
    e.set_node_param("place", "translate", [0.0, 0.0, 0.0])
    e.set_node_param("place", "rotate", [0.0, 0.0, 0.0])
    e.set_node_param("place", "scale", 1.5)
    P3, hit3 = _painted(e, paint)
    assert _region_iou(P0[hit0] * 1.5, P3, hit3, 1.5 * cell) >= 0.95
    e.set_node_param("place", "scale", 1.0)
    # resize the box (twice as long in x): the stroke's layout stretches with it
    e.set_node_param("place", "translate", [0.0, 0.0, 0.0])
    e.set_node_param("place", "rotate", [0.0, 0.0, 0.0])
    e.set_node_param("hull", "size", [0.16, 0.06, 0.04])
    P2, hit2 = _painted(e, paint)
    want = P0[hit0] * [2.0, 1.0, 1.0]
    from scipy.spatial import cKDTree

    d, _j = cKDTree(want).query(P2[hit2])
    assert np.median(d) < 2 * cell and (P2[hit2][:, 0].max() > 0.04)


def test_paint_on_a_body_stays_put_when_it_is_posed(vk):
    from orrunfx.core import native

    if not native.has("SculptStroke"):
        pytest.skip("Character Bodies need the compiled core")
    from orrunfx.core.commands import Engine
    from orrunfx.core.sculpt_nodes import body_of
    from orrunfx.sculpt.body import Frames

    e = Engine()
    e.create_node("character_body", "arm", {"template": "arm"})
    e.set_node_flag("arm", "display")
    b = body_of(e.field("arm"))
    sk = b.state.ch.skeleton
    elbow = b.state.world[sk.index("lowerarm01.L")][:3, 3]
    wrist = b.state.world[sk.index("wrist.L")][:3, 3]
    mid = 0.5 * (elbow + wrist)
    f = e.field("arm")
    g = f.gradient(mid[None])[0] if hasattr(f, "gradient") else np.array([0.0, -1.0, 0.0])
    on = mid - float(f.distance(mid[None])[0]) * g / max(np.linalg.norm(g), 1e-9)
    e.paint_stroke("arm", [on.tolist()], 0.015, color=[0.9, 0.02, 0.02])
    paint = e.paint_layers("arm")["node"]
    P0, hit0 = _painted(e, paint)
    assert hit0.sum() > 50
    e.set_node_param("arm", "pose", json.dumps({"lowerarm01.L": [0, 90, 0]}))
    P1, hit1 = _painted(e, paint)
    lay = e.paint_layers("arm")["layers"][0]
    frames = Frames.from_dict(json.loads(lay["frames"]))
    st = body_of(e.field("arm")).state
    want = frames.map(st, P0[hit0], to_rest=False)
    c = frames.map(st, on[None], to_rest=False)[0]
    assert np.linalg.norm(c - on) > 0.05  # the forearm did move
    # texel counts differ between poses (the tiles are laid out again), so compare the spot's place and size:
    # its centre where the rest frames carry the stroke, its reach the brush's
    assert np.linalg.norm(P1[hit1].mean(0) - want.mean(0)) < 0.15 * 0.015
    r0, r1 = (np.linalg.norm(P - c0, axis=1).max() for P, c0 in ((P0[hit0], on), (P1[hit1], c)))
    assert abs(r1 - r0) < 0.2 * r0, (r0, r1)
