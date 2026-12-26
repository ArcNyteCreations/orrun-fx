# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint on bricks P1 (orrunfx.paint): texel samples on the zero set, SDF bakes, the Slang stack against
the paint core's numpy stack, grooves (brushed / turned marks) and their aniso tiles, named-feature masks, projection,
and the scene paint commands (one undo step each, paint redone when the shape upstream changes)."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("slangpy")

R = 0.05


class _Sphere:
    def bounds(self):
        return np.full(3, -0.06), np.full(3, 0.06)

    def distance(self, p):
        return np.linalg.norm(p, axis=1) - R

    def gradient(self, p):
        return p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)

    def lipschitz(self):
        return 1.0


@pytest.fixture(scope="module")
def vk():
    from orrunfx.paint.gpu import gpu

    try:
        return gpu()
    except Exception as e:  # noqa: BLE001 - no Vulkan device at all (hosted Windows; Linux CI has lavapipe)
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def sphere(vk):
    from orrunfx.paint.surface import BrickSamples, ensure_layout
    from orrunfx.unified.bricks import BrickStore

    st = BrickStore.from_distance(_Sphere().distance, _Sphere().bounds(), 0.003)
    ensure_layout(st, _Sphere())
    return st, BrickSamples([(st, np.eye(3, 4))])


def test_texels_sit_on_the_zero_set(sphere):
    st, s = sphere
    assert len(s) == st.levels[0].ntiles * 64
    r = np.linalg.norm(s.positions, axis=1)
    assert np.abs(r - R).max() < 0.05 * st.cell
    assert ((s.normals * s.positions / r[:, None]).sum(1) > 0.99).all()


def test_sdf_bakes_match_the_splat_bakes_ranges(sphere):
    _st, s = sphere
    b = s.bakes(["curvature", "ao", "cavity", "thickness"])
    want = np.tanh(2.0 / R * 0.01 * 0.5)  # splatchar: tanh(div n * edge_width / 2), div n = 2 / r on a sphere
    assert abs(np.median(b["curvature"]) - want) < 0.03
    assert b["ao"].min() > 0.99 and b["thickness"].min() > 0.99 and b["cavity"].max() < 0.01


@pytest.mark.parametrize("name", ["painted_metal_worn", "rust", "dust", "skin_base", "brushed_aluminium",
                                  "turned_steel", "milled_aluminium", "weld_bead"])
def test_slang_stack_matches_the_numpy_stack(sphere, name):
    from orrunfx.paint.core.layers import Layer, Mask
    from orrunfx.paint.core.smart import smart_material_layers

    from orrunfx.paint import stack as S

    _st, s = sphere
    layers = smart_material_layers(name) + [
        Layer("blob", opacity=0.7, channels={"albedo": {"value": [0.1, 0.4, 0.8]}, "roughness": {"value": 0.9}},
              blend={"albedo": "overlay"},
              masks=[Mask("region", {"center": [0, 0, R], "radius": 0.02, "falloff": 0.01}),
                     Mask("height", {"axis": [0, 0, 1]}, op="max", contrast=0.5),
                     Mask("strokes", {"dabs": [[0.0, -R, 0.0, 0.015, 0.3, 0.8]]}, op="add"),
                     Mask("region", {"min": [R * 0.3, -R, -R], "max": [R, R, R], "falloff": 0.005}, op="max")])]
    g, r = S.evaluate(s, layers), S.evaluate_reference(s, layers)
    for c in S.CHANNELS:
        if c in r:
            d = np.abs(np.asarray(g[c]) - np.asarray(r[c]))
            if c == "tangent":  # an axis: the sign is free (blends that meet at 90 degrees pick either)
                d = np.minimum(d, np.abs(np.asarray(g[c]) + np.asarray(r[c])))
            assert d.max() < 2e-3, c


def test_turned_marks_run_round_the_axis_and_survive_the_tiles(sphere):
    from orrunfx.paint.core.smart import smart_material_layers

    from orrunfx.paint import stack as S
    from orrunfx.paint.surface import BrickSamples

    st, s = sphere
    ch = S.evaluate(s, smart_material_layers("turned_steel"))
    p = s.positions
    circ = np.cross([0.0, 0.0, 1.0], p)
    circ /= np.maximum(np.linalg.norm(circ, axis=1, keepdims=True), 1e-12)
    ok = np.linalg.norm(p[:, :2], axis=1) > 0.2 * R
    assert np.abs((ch["tangent"] * circ).sum(1))[ok].min() > 0.99
    assert np.allclose(ch["anisotropy"], 0.6) and np.allclose(ch["metal"], 1.0)
    back = BrickSamples([(s.write(ch)[0], np.eye(3, 4))]).base()  # f16 aniso tiles read back
    assert np.abs(back["anisotropy"] - 0.6).max() < 0.01
    # texels a renderer reads: their tile's facing axis is the normal's main axis (others are tile corners whose
    # nearest surface faces elsewhere, where lifting along the facing axis can't be exact)
    f = np.concatenate([np.repeat(pt.f, pt.r * pt.r) for pt in s.parts])
    read = np.argmax(np.abs(s.normals), 1) == f // 2
    dots = np.abs((back["tangent"] * ch["tangent"]).sum(1))[read]
    assert np.median(dots) > 0.99999 and np.percentile(dots, 1) > 0.99


def test_feature_masks_follow_named_faces_and_edges(vk):
    from orrunfx.core.commands import Engine
    from orrunfx.core.import_nodes import store_of
    from orrunfx.paint.surface import BrickSamples

    e = Engine()
    e.create_node("field_box", "hull", {"size": [0.1, 0.06, 0.04]})
    red = {"albedo": {"value": [0.8, 0.02, 0.02]}}
    e.paint_add_layer("hull", {"name": "top", "channels": red, "masks": [{"kind": "feature", "params":
                                                                          {"name": "hull.+z", "width": 0.003}}]})
    st = store_of(e.field("hull_paint"))
    s = BrickSamples([(st, np.eye(3, 4))])
    a = s.base()["albedo"]
    top = (s.positions[:, 2] > 0.019) & (np.abs(s.positions[:, 0]) < 0.045) & (np.abs(s.positions[:, 1]) < 0.025)
    side = np.abs(s.positions[:, 2]) < 0.01
    assert (a[top, 0] > 0.5).mean() > 0.95 and (a[side, 0] > 0.5).mean() < 0.02
    # upstream change: a taller hull, the paint follows its top face
    e.set_node_param("hull", "size", [0.1, 0.06, 0.08])
    s = BrickSamples([(store_of(e.field("hull_paint")), np.eye(3, 4))])
    a = s.base()["albedo"]
    top = (s.positions[:, 2] > 0.039) & (np.abs(s.positions[:, 0]) < 0.045) & (np.abs(s.positions[:, 1]) < 0.025)
    assert (a[top, 0] > 0.5).mean() > 0.95


def test_paint_commands_are_one_undo_step_each_and_refuse_bad_input(vk):
    from orrunfx.core.commands import CommandError, Engine

    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": 0.05})
    r = e.paint_smart_material("ball", "brushed_aluminium", grooves={"axis": [0, 1, 0]})
    assert r["node"] == "ball_paint" and e.paint_layers("ball")["layers"][0]["channels"]["tangent"]["grooves"][
        "axis"] == [0, 1, 0]
    e.paint_stroke("ball", [[-0.03, 0, 0.05], [0.03, 0, 0.05]], 0.01, color=[0.1, 0.2, 0.9])
    r = e.paint_stroke("ball", [[0, -0.03, 0.05], [0, 0.03, 0.05]], 0.01, layer=1)
    assert r["dabs"] == 25 and len(e.paint_layers("ball_paint")["layers"]) == 2
    assert e.paint_layers("ball")["layers"][1]["kind"] == "paint"  # strokes go into a paint layer
    assert len(e.paint_layers("ball")["layers"][1]["strokes"]) == 2
    e.undo()
    assert len(e.paint_layers("ball")["layers"][1]["strokes"]) == 1
    for bad in (lambda: e.paint_add_layer("ball", {"channels": {"glow": {"value": 1}}}),
                lambda: e.paint_add_mask("ball", 0, {"kind": "sparkle"}),
                lambda: e.paint_stroke("ball", [[0, 0, 0]], 0.01),
                lambda: e.paint_smart_material("ball", "chrome_unicorn"),
                lambda: e.paint_remove_layer("ball", 7),
                lambda: e.paint_project_image("ball", "/no/such.png", {"position": [0, -1, 0]})):
        with pytest.raises(CommandError):
            bad()


def test_projected_image_lands_on_what_the_camera_sees(tmp_path, sphere):
    from PySide6.QtGui import QColor, QImage

    from orrunfx.paint import node as PN

    st, s = sphere
    q = QImage(8, 8, QImage.Format.Format_RGBA8888)
    q.fill(QColor(255, 0, 0, 255))
    q.save(str(tmp_path / "red.png"))
    spec = {"image": str(tmp_path / "red.png"), "camera": {"position": [0, -0.5, 0], "target": [0, 0, 0], "fov": 30}}
    rgba = s.project(spec)
    front = s.positions[:, 1] < -0.02
    back = s.positions[:, 1] > 0.0
    assert (rgba[front, 3] > 0.99).mean() > 0.95 and rgba[back, 3].max() == 0.0
    assert np.allclose(rgba[front & (rgba[:, 3] > 0.99), :3], [1, 0, 0], atol=1e-3)
    layers = PN.parse([{"channels": {"albedo": {"projection": spec}}, "masks": [{"kind": "projection",
                                                                                   "params": spec}]}])
    from orrunfx.paint.stack import evaluate

    a = evaluate(s, layers, projections=PN.projections_of(s, layers))["albedo"]
    assert a[front].mean(0)[0] > 0.59 and abs(a[back].mean(0)[0] - a[back].mean(0)[1]) < 1e-6


def test_engine_mixins_share_no_private_method():
    """Two mixins of Engine with the same private method name: the MRO silently picks one (paint's _stack once
    broke sculpt_layers)."""
    from orrunfx.core.commands import Engine

    seen: dict[str, str] = {}
    clash = []
    for base in Engine.__mro__[1:]:
        if base is object:
            continue
        for name, v in vars(base).items():
            if name.startswith("_") and not name.startswith("__") and callable(v):
                if name in seen and seen[name] != base.__name__:
                    clash.append((name, seen[name], base.__name__))
                seen.setdefault(name, base.__name__)
    assert not clash, clash


def test_bad_grooves_and_paint_values_are_refused(sphere):
    from orrunfx.paint.core.layers import Layer, Mask
    from orrunfx.paint.core.noise import groove_spec

    from orrunfx.paint import stack as S

    for bad in ({"centre": [0.1, 0.2]}, {"axis": [0, 0, 0]}, {"axis": [1, "x", 0]}, {"pitch": float("nan")}):
        with pytest.raises(ValueError):
            groove_spec(bad)
    _st, s = sphere
    ly = Layer("p", channels={"roughness": {"value": 1.0}}, masks=[Mask("paint", values=np.ones(10))])
    with pytest.raises(S.StackError):
        S.evaluate(s, [ly])


def test_final_renders_take_the_painted_tiles(vk):
    from orrunfx.core.commands import Engine
    from orrunfx.render.orrun import shot_from_engine

    e = Engine()
    e.create_node("field_box", "crate", {"size": [0.05, 0.05, 0.05]})
    e.paint_smart_material("crate", "brushed_aluminium")
    e.set_node_flag("crate_paint", "display", True)
    (f,) = shot_from_engine(e).fields
    assert f.parts and f.store is None  # its own tiles (colour, aniso), not a fresh untextured bake


def test_final_renders_draw_an_assembly_import_part_by_part():
    """A multi-part import (an assembly: no bricks of its own) is drawn from its referenced stores."""
    pytest.importorskip("orrunrender")
    from orrunfx.core.commands import Engine
    from orrunfx.render.orrun import brickset_from_store, shot_from_engine

    e = Engine()
    e.field_import(str(Path(__file__).parents[1] / "data" / "unified" / "golden-bricks" / "assembly"), name="asm")
    e.set_node_flag("asm", "display", True)
    (f,) = shot_from_engine(e).fields
    assert f.parts and len(f.parts) == 2
    for st, _m in f.parts:
        assert brickset_from_store(st, tiles=True).levels
