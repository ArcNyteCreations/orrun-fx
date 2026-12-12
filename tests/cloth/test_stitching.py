"""Visible stitching (thread, twine, cord, wire, chain) and fasteners (rivets, grommets, studs, spikes)."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.cloth import stitching as S
from orrunfx.cloth.pattern import build_garment
from orrunfx.scene.scene import Fastener, Garment, Panel, Seam, garment_from_dict


def two_panels(stitch=None, fasteners=(), h=0.02):
    """Front and back squares 30 cm apart, sewn up the sides."""
    sq = [(0.0, 0.0), (0.3, 0.0), (0.3, 0.4), (0.0, 0.4)]
    a = Panel("front", sq, position=(-0.15, 0.1, 1.0), rotation=(90.0, 0.0, 0.0))
    b = Panel("back", sq, position=(-0.15, -0.1, 1.0), rotation=(90.0, 0.0, 0.0))
    seams = [Seam("front", 1, "back", 1, stitch=stitch), Seam("front", 3, "back", 3)]
    gm = build_garment([a, b], seams, h, fasteners=fasteners)
    return [a, b], seams, gm


def test_presets_resolve_and_list():
    names = {d["name"] for d in S.list_stitch_styles()}
    assert {"thread", "twine", "leather_cord", "sinew", "wire", "chain"} <= names
    for n in names:
        assert S.resolve_stitch({"style": n}).name == n
    assert {d["kind"] for d in S.list_fastener_styles()} == set(S.FASTENER_KINDS)
    assert S.resolve_stitch(None) is None


def test_overrides_apply_and_bad_values_refused():
    st = S.resolve_stitch({"style": "leather_cord", "color": [0.1, 0.2, 0.3], "diameter": 0.005, "pattern": "cross"})
    assert st.color == (0.1, 0.2, 0.3) and st.diameter == 0.005 and st.pattern == "cross"
    for bad in ({"style": "rope?"}, {"style": "thread", "pattern": "knot"}, {"style": "thread", "color": (2, 0, 0)},
                {"style": "thread", "diameter": 0}, {"style": "thread", "wobble": 1}, "thread"):  # fmt: skip
        with pytest.raises(ValueError):
            S.resolve_stitch(bad)


@pytest.mark.parametrize("pattern", S.PATTERNS)
def test_every_pattern_lays_threads_over_and_under(pattern):
    panels, seams, gm = two_panels({"style": "twine", "pattern": pattern, "spacing": 0.02})
    runs = S.stitch_layout(gm, panels, seams)
    assert runs and all(r.seam == 0 for r in runs)
    curves = S.stitch_curves(runs, gm.positions, thickness=0.001)
    for r, c in zip(runs, curves, strict=True):
        assert c.shape == (len(r.over), 3) and np.isfinite(c).all()
    assert any((r.over > 0).any() for r in runs) and any((r.over < 0).any() for r in runs)


def test_holes_sit_inset_from_the_edge_and_spaced():
    panels, seams, gm = two_panels({"style": "thread", "spacing": 0.01, "inset": 0.005})
    runs = S.stitch_layout(gm, panels, seams)
    r = runs[0]  # saddle: one thread on panel a, holes along front edge 1 (u = 0.3)
    uv = np.einsum("nk,nkd->nd", r.anchors.w, gm.rest[r.anchors.tri])
    assert np.allclose(uv[:, 0], 0.3 - 0.005, atol=1e-6)
    assert np.allclose(np.diff(uv[:, 1]), 0.01, atol=1e-6)
    assert len(uv) == 40


def test_stitches_lift_off_the_outer_and_inner_face():
    panels, seams, gm = two_panels({"style": "leather_cord", "pattern": "saddle"})
    runs = S.stitch_layout(gm, panels, seams)
    x = gm.positions
    p, n, _ = runs[0].anchors.frame(x)
    c = S.stitch_curves(runs, x, thickness=0.002)[0]
    lift = np.sum((c - p) * n, axis=1)
    want = 0.001 + 0.0015
    assert np.allclose(np.abs(lift), want) and np.allclose(np.sign(lift), runs[0].over)
    # outer face points away from the garment's middle: the front panel's normals point +y
    assert (n[:, 1] > 0.9).all()


def test_stitches_follow_the_moving_cloth():
    panels, seams, gm = two_panels({"style": "wire"})
    runs = S.stitch_layout(gm, panels, seams)
    a = S.stitch_curves(runs, gm.positions)
    b = S.stitch_curves(runs, gm.positions + [0.0, 0.0, 0.5])
    assert all(np.allclose(q - p, [0, 0, 0.5]) for p, q in zip(a, b, strict=True))


def test_fasteners_check_and_build():
    f = Fastener("r1", "rivet", "front", 0.1, 0.2)
    panels, seams, gm = two_panels(fasteners=[f])
    places = S.fastener_layout(gm, panels, [f])
    (pts, tris), = S.fastener_meshes(places, gm.positions, thickness=0.001)
    assert tris.max() < len(pts) and np.isfinite(pts).all()
    st = places[0].style
    centre = np.einsum("k,kd->d", places[0].anchors.w[0], gm.positions[places[0].anchors.tri[0]])
    assert np.linalg.norm(pts - centre, axis=1).max() <= 0.5 * st.diameter + st.height + 1e-3
    for bad in (Fastener("x", "bolt", "front"), Fastener("x", "rivet", "nope"), Fastener("x", "stud", "front", style="unknown"),
                Fastener("x", "stud", "front", to=("back", 0.1, 0.1)), Fastener("x", "rivet", "front", diameter=0.5)):  # fmt: skip
        with pytest.raises(ValueError):
            S.check_fastener(bad, panels)


@pytest.mark.parametrize("style", sorted(S.FASTENER_STYLES))
def test_every_fastener_shape_is_a_closed_small_mesh(style):
    st = S.FASTENER_STYLES[style]
    v, f = S.fastener_shape(st, st.kind)
    assert f.min() >= 0 and f.max() < len(v)
    assert v[:, 2].min() >= -1e-12 and v[:, 2].max() <= st.height + 1e-12
    # every edge is shared by two triangles (closed), so a renderer sees a solid
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    assert (counts == 2).all()


def test_grommet_punches_a_hole_and_rivet_joins_two_layers():
    plain = two_panels()[2]
    g = Fastener("g", "grommet", "front", 0.15, 0.2)
    r = Fastener("r", "rivet", "front", 0.05, 0.3, to=("back", 0.05, 0.3))
    panels, seams, gm = two_panels(fasteners=[g, r])
    # the grommet's hole: no triangle of the front covers its middle
    front = gm.triangles[gm.tri_panel == 0]
    assert not any(S._in_tri(gm.rest[t], np.array([0.15, 0.2])) for t in front)
    assert len(gm.seam_pairs) == len(plain.seam_pairs) + 1
    a, b = gm.seam_pairs[-1]
    assert gm.vertex_panel[a] != gm.vertex_panel[b]
    assert np.linalg.norm(gm.rest[a] - [0.05, 0.3]) < 0.02 and np.linalg.norm(gm.rest[b] - [0.05, 0.3]) < 0.02


def test_scene_round_trip():
    g = garment_from_dict({
        "name": "vest",
        "panels": [{"name": "a", "outline": [[0, 0], [1, 0], [1, 1]]}],
        "seams": [{"a": "a", "a_edge": 0, "b": "a", "b_edge": 1, "stitch": {"style": "twine", "color": [1, 0, 0]}}],
        "fasteners": [{"name": "r", "kind": "rivet", "panel": "a", "u": 0.5, "v": 0.2, "color": [1, 1, 0]}],
    })
    assert g.seams[0].stitch["style"] == "twine"
    assert isinstance(g.fasteners[0], Fastener) and g.fasteners[0].color == (1, 1, 0)


def test_usd_export_has_cloth_stitches_and_fasteners(tmp_path):
    from orrunfx.core.cache import CacheRecorder
    from orrunfx.scene.scene import Scene

    sq = [(0.0, 0.0), (0.3, 0.0), (0.3, 0.4), (0.0, 0.4)]
    g = Garment("vest", [Panel("front", sq, position=(-0.15, 0.1, 1.0), rotation=(90.0, 0.0, 0.0)),
                         Panel("back", sq, position=(-0.15, -0.1, 1.0), rotation=(90.0, 0.0, 0.0))],
                [Seam("front", 1, "back", 1, stitch={"style": "leather_cord", "color": (0.5, 0.1, 0.1)}),
                 Seam("front", 3, "back", 3, stitch={"style": "glow_thread"})],
                fasteners=[Fastener("r 1", "rivet", "front", 0.1, 0.2), Fastener("g", "grommet", "back", 0.15, 0.3)])  # fmt: skip
    scene = Scene()
    scene.garments.append(g)
    gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)

    class Cloth:
        objects = {"vest": {}}
        frame = 0

        def positions(self, n):
            return gm.positions + [0.0, 0.0, 0.01 * self.frame]

        def triangles(self, n):
            return gm.triangles

    cloth = Cloth()
    sim = type("Sim", (), {"scene": scene, "frame": 0, "solvers": {"cloth": cloth}})()
    rec = CacheRecorder()
    for f in range(3):
        sim.frame = cloth.frame = f
        rec.record(sim)
    path = tmp_path / "vest.usda"
    rec.write_usda(path, scene)
    text = path.read_text()
    assert 'def Xform "vest"' in text and 'def BasisCurves "stitch_000"' in text and 'def Mesh "fastener_r_1"' in text
    assert 'string kind = "cord"' in text and "emission = 4" in text and 'string metal = "brass"' in text
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    curves = [UsdGeom.BasisCurves(p) for p in stage.Traverse() if p.IsA(UsdGeom.BasisCurves)]
    assert curves and all(len(c.GetPointsAttr().Get(2)) == sum(c.GetCurveVertexCountsAttr().Get()) for c in curves)
    cloth_pts = UsdGeom.Mesh(stage.GetPrimAtPath("/World/vest/geo")).GetPointsAttr()
    assert np.allclose(np.array(cloth_pts.Get(2)) - np.array(cloth_pts.Get(0)), [0, 0, 0.02], atol=1e-5)
    c0, c2 = (np.array(curves[0].GetPointsAttr().Get(t)) for t in (0, 2))
    assert np.allclose(c2 - c0, [0, 0, 0.02], atol=1e-5)  # the stitches move with the cloth
    rivet = UsdGeom.Mesh(stage.GetPrimAtPath("/World/vest/fastener_r_1"))
    assert len(rivet.GetPointsAttr().Get(1)) > 10


@pytest.mark.zozo
@pytest.mark.slow
def test_rivets_hold_a_layer_on_zozo():
    """A loose patch riveted to a hung panel stays on it; without the rivets it falls away."""
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import Attachment, Scene
    from orrunfx.solvers import cloth_zozo as Z

    if not Z.available()[0]:
        pytest.skip("ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")

    def drop(rivets: bool) -> float:
        s = Scene()
        s.settings.cloth_backend = "zozo"
        big = Panel("panel", [(0, 0), (0.2, 0), (0.2, 0.2), (0, 0.2)], position=(-0.1, 0.0, 1.0), rotation=(90, 0, 0))
        patch = Panel("patch", [(0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1)], position=(-0.05, 0.006, 1.05),
                      rotation=(90, 0, 0), material="leather")  # fmt: skip
        fas = [Fastener("r1", "rivet", "patch", 0.02, 0.08, to=("panel", 0.07, 0.13)),
               Fastener("r2", "rivet", "patch", 0.08, 0.08, to=("panel", 0.13, 0.13)),
               Fastener("g", "grommet", "panel", 0.1, 0.05)] if rivets else []  # fmt: skip
        s.garments.append(Garment("g", [big, patch], [], resolution=0.015, fasteners=fas))
        s.attachments += [Attachment("g", f"panel:2:{k}", "world") for k in (0, 3, 6, 9, -1)]
        sim = Simulation(s)
        try:
            c = sim.solvers["cloth"]
            o = c.objects["g"]
            a, b = o["panel_ranges"]["patch"]
            sim.step(24)
            x = c._x[o["start"] : o["start"] + o["count"]]
            return float(x[a:b, 2].mean())
        finally:
            sim.close()

    held, loose = drop(True), drop(False)
    assert held > 1.0, held  # still up on the panel (it started at 1.05 to 1.15)
    assert loose < held - 0.1, (held, loose)
