"""Layer order: higher layers start clear of the lower ones under them."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.cloth.layers import (
    _too_close,
    LAYER_CLEARANCE,
    box_obstacle,
    check_layers,
    closest_on_triangles,
    stack_layers,
    vertex_layers,
)
from orrunfx.cloth.pattern import build_garment
from orrunfx.scene.scene import Garment, Panel, Scene


def tube(radius, z0=0.9, z1=1.3, h=0.02, arc=(0.0, 2 * np.pi), centre=(0.0, 0.0)):
    """A grid sheet rolled into (part of) a vertical tube: positions, triangles, angle per vertex."""
    a0, a1 = arc
    full = np.isclose(a1 - a0, 2 * np.pi)
    nu = max(int(np.ceil(radius * (a1 - a0) / h)), 3)
    nv = max(int(np.ceil((z1 - z0) / h)), 1)
    cols = nu if full else nu + 1
    ang = a0 + (a1 - a0) * np.arange(cols) / nu
    z = np.linspace(z0, z1, nv + 1)
    A, Z = np.meshgrid(ang, z)
    x = np.column_stack([centre[0] + radius * np.cos(A.ravel()), centre[1] + radius * np.sin(A.ravel()), Z.ravel()])
    tris = []
    for j in range(nv):
        for i in range(nu):
            i1 = (i + 1) % cols
            a, b, c, d = j * cols + i, j * cols + i1, (j + 1) * cols + i, (j + 1) * cols + i1
            tris += [(a, b, d), (a, d, c)]
    return x, np.array(tris), A.ravel()


def sheet(name, x, tris, layer, h=0.02, offset=0.0):
    return {"name": name, "positions": x, "triangles": tris, "layers": np.full(len(x), layer), "resolution": h,
            "offset": offset}  # fmt: skip


def radial(x, centre=(0.0, 0.0)):
    return np.hypot(x[:, 0] - centre[0], x[:, 1] - centre[1])


def test_one_layer_is_left_where_it_was():
    x, t, _ = tube(0.15)
    y, u, _ = tube(0.13)
    before = (x.copy(), y.copy())
    moved = stack_layers([sheet("shirt", x, t, 0), sheet("vest", y, u, 0)])
    assert moved == {"shirt": 0.0, "vest": 0.0}
    assert np.array_equal(x, before[0]) and np.array_equal(y, before[1])


def test_an_outer_layer_placed_inside_is_pushed_out_clear_of_the_inner_one():
    x, t, _ = tube(0.15)
    y, u, _ = tube(0.13)  # the coat was placed inside the shirt
    x0 = x.copy()
    moved = stack_layers([sheet("shirt", x, t, 0), sheet("coat", y, u, 1)])
    assert np.array_equal(x, x0), "the inner layer stays put"
    assert radial(y).min() >= 0.15 + LAYER_CLEARANCE - 1e-9
    assert moved["coat"] == pytest.approx(0.02 + LAYER_CLEARANCE, abs=2e-3)
    assert np.allclose(y[:, 2], tube(0.13)[0][:, 2]), "pushed straight out, not up or down"


def test_a_layer_already_clear_is_not_moved():
    x, t, _ = tube(0.15)
    y, u, _ = tube(0.18)
    y0 = y.copy()
    assert stack_layers([sheet("shirt", x, t, 0), sheet("coat", y, u, 1)])["coat"] == 0.0
    assert np.array_equal(y, y0)


def test_a_dent_is_pushed_out_and_its_neighbours_follow_smoothly():
    x, t, _ = tube(0.15)
    y, u, ang = tube(0.17)
    dent = (np.abs(ang - np.pi) < 0.25) & (np.abs(y[:, 2] - 1.1) < 0.05)
    y[dent, :2] *= 0.145 / 0.17  # a patch poked in through the shirt
    edges0 = np.linalg.norm(y[u[:, 0]] - y[u[:, 1]], axis=1)
    stack_layers([sheet("shirt", x, t, 0), sheet("coat", y, u, 1)])
    assert radial(y).min() >= 0.15 + LAYER_CLEARANCE - 1e-9
    # the far side of the coat, well clear of the dent, is untouched
    far = np.abs(ang) < 0.5
    assert np.allclose(radial(y)[far], 0.17)
    # no spike: edges change by a fraction of the push, not the whole of it
    edges1 = np.linalg.norm(y[u[:, 0]] - y[u[:, 1]], axis=1)
    assert np.max(np.abs(edges1 - edges0)) < 0.01


def test_a_lower_layer_on_the_front_does_not_push_the_back():
    x, t, _ = tube(0.15, arc=(-0.6, 0.6))  # a bib on the front (+x) only
    y, u, ang = tube(0.14)
    stack_layers([sheet("bib", x, t, 0), sheet("coat", y, u, 1)])
    r = radial(y)
    front = np.cos(ang) > np.cos(0.45)
    back = np.cos(ang) < 0
    assert r[front].min() >= 0.15 + LAYER_CLEARANCE - 1e-9
    assert np.allclose(r[back], 0.14), "the back has nothing under it"


def test_three_layers_stack_in_order_and_offsets_add_up():
    x, t, _ = tube(0.15)
    y, u, _ = tube(0.15)
    z, w, _ = tube(0.15)
    stack_layers([sheet("coat", z, w, 2, offset=0.003), sheet("shirt", x, t, 0, offset=0.001),
                  sheet("vest", y, u, 1, offset=0.002)])  # fmt: skip
    assert np.allclose(radial(x), 0.15)
    assert radial(y).min() >= 0.15 + 0.001 + 0.002 + LAYER_CLEARANCE - 1e-9
    assert radial(z).min() >= radial(y).max() + 0.002 + 0.003 + LAYER_CLEARANCE - 1e-6


def test_layers_are_measured_out_from_the_body():
    # a box body off the origin: "out" is away from its surface, not from the garments' middle axis
    body = box_obstacle((0.3, 0.0, 1.1), (0.10, 0.08, 0.3))
    x, t, _ = tube(0.15, centre=(0.3, 0.0))
    y, u, _ = tube(0.13, centre=(0.3, 0.0))
    stack_layers([sheet("shirt", x, t, 0), sheet("coat", y, u, 1)], [body])
    inner = closest_on_triangles(x, *body)
    outer = closest_on_triangles(y, *body)
    assert np.linalg.norm(y - outer, axis=1).min() >= np.linalg.norm(x - inner, axis=1).min()
    assert radial(y, (0.3, 0.0)).min() >= 0.15


def test_closest_point_on_a_box():
    pts, tris = box_obstacle((0, 0, 0), (1, 2, 3))
    q = np.array([[5.0, 0.5, 0.5], [0.2, -9.0, 0.1], [4.0, 4.0, 4.0], [0.0, 0.0, 3.5]])
    got = closest_on_triangles(q, pts, tris)
    assert np.allclose(got, [[1, 0.5, 0.5], [0.2, -2, 0.1], [1, 2, 3], [0, 0, 3]])


def test_a_panel_can_sit_on_a_higher_layer_than_its_garment():
    sq = [(0.0, 0.0), (0.1, 0.0), (0.1, 0.1), (0.0, 0.1)]
    g = Garment("shirt", panels=[Panel("front", sq), Panel("pocket", sq, position=(0.0, 0.0, 0.01), layer=1)])
    gm = build_garment(g.panels, g.seams, 0.03)
    lay = vertex_layers(g, gm.vertex_panel)
    assert set(lay[gm.vertex_panel == 0]) == {0} and set(lay[gm.vertex_panel == 1]) == {1}


@pytest.mark.parametrize(
    "garment, msg",
    [
        (Garment("g", layer=1.5), "whole number"),
        (Garment("g", panels=[Panel("p", [(0, 0), (1, 0), (0, 1)], layer="top")]), "whole number"),
        (Garment("g", contact_offset=-0.001), "contact_offset"),
        (Garment("g", contact_offset=0.5), "contact_offset"),
    ],
)
def test_bad_layer_settings_are_refused(garment, msg):
    with pytest.raises(ValueError, match=msg):
        check_layers([garment])


def test_layers_survive_a_save():
    sq = [(0.0, 0.0), (0.1, 0.0), (0.1, 0.1), (0.0, 0.1)]
    s = Scene()
    s.garments.append(Garment("coat", panels=[Panel("p", sq, layer=2)], layer=1, contact_offset=0.002))
    back = Scene.from_dict(s.to_dict())
    g = back.garments[0]
    assert (g.layer, g.contact_offset, g.panels[0].layer) == (1, 0.002, 2)


# -- in the solvers -------------------------------------------------------------------------
def _tube_garment(name, r, layer=0, offset=0.0, z0=0.85, height=0.3, res=0.03):
    """One panel rolled round a vertical axis, its side edges (3 cm apart) sewn together."""
    from orrunfx.scene.scene import Seam

    w = np.pi * r - 0.015
    p = Panel(name, [(-w, 0.0), (w, 0.0), (w, height), (-w, height)], position=(0.0, -r, z0), rotation=(90, 0, 0),
              wrap_radius=r)  # fmt: skip
    return Garment(name, [p], [Seam(name, 1, name, 3)], resolution=res, sew_time=0.3, layer=layer,
                   contact_offset=offset)  # fmt: skip


def _body_scene(backend, coat_layer=1, shirt_offset=0.0):
    from orrunfx.scene.scene import MeshCollider

    s = Scene()
    s.settings.cloth_backend = backend
    s.settings.gravity = (0.0, 0.0, 0.0)
    pts, tris = box_obstacle((0.0, 0.0, 1.0), (0.10, 0.08, 0.35))
    s.add(MeshCollider("body", points=[tuple(map(float, x)) for x in pts], triangles=[tuple(map(int, x)) for x in tris]))
    s.garments.append(_tube_garment("shirt", 0.16, offset=shirt_offset))
    s.garments.append(_tube_garment("coat", 0.15, layer=coat_layer))  # placed inside the shirt
    return s


def _outside(c, inner, outer):
    """Signed distance of the outer vertices over the inner layer from its surface, + outward (from the axis).

    A vertex more than 1.5 cm from the inner layer (beyond its hem) is not over it and is left out.
    """
    xi, xo = c.positions(inner), c.positions(outer)
    q = closest_on_triangles(xo, xi, np.asarray(c.objects[inner]["triangles"]))
    over = np.linalg.norm(xo - q, axis=1) < 0.015
    out = q[:, :2] / np.linalg.norm(q[:, :2], axis=1)[:, None]
    return np.einsum("ij,ij->i", (xo - q)[over, :2], out[over])


def test_vbd_starts_the_outer_layer_outside():
    from orrunfx.core.simulation import Simulation

    sim = Simulation(_body_scene("vbd"))
    try:
        c = sim.solvers["cloth"]
        assert c.layer_push["coat"] > 0.01 and c.layer_push["shirt"] == 0.0
        assert _outside(c, "shirt", "coat").min() > LAYER_CLEARANCE * 0.9
    finally:
        sim.close()


@pytest.mark.zozo
@pytest.mark.slow
def test_zozo_keeps_a_coat_placed_inside_a_shirt_outside_it():
    from orrunfx.core.simulation import Simulation
    from orrunfx.solvers import cloth_zozo as Z

    if not Z.available()[0]:
        pytest.skip("ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")
    sim = Simulation(_body_scene("zozo"))
    try:
        c = sim.solvers["cloth"]
        assert _outside(c, "shirt", "coat").min() > LAYER_CLEARANCE * 0.9
        sim.step(24)  # 1 s: the coat, pushed out past its cut size, pulls in onto the shirt and stops there
        out = _outside(c, "shirt", "coat")
        assert len(out) > 0.8 * c.objects["coat"]["count"]
        assert out.min() > 0.0, "never inside the shirt"
        assert np.median(out) < 0.004, "it settled onto the shirt"
    finally:
        sim.close()


@pytest.mark.zozo
@pytest.mark.slow
def test_zozo_contact_offset_keeps_layers_apart_by_their_thickness():
    from orrunfx.core.simulation import Simulation
    from orrunfx.solvers import cloth_zozo as Z

    if not Z.available()[0]:
        pytest.skip("ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")
    gaps = []
    for offset in (0.0, 0.005):
        sim = Simulation(_body_scene("zozo", shirt_offset=offset))
        try:
            sim.step(24)
            gaps.append(float(np.median(_outside(sim.solvers["cloth"], "shirt", "coat"))))
        finally:
            sim.close()
    assert gaps[1] > gaps[0] + 0.004, gaps


# -- a thin top over a lumpy bodysuit with a cut-out ------------------------------------------
BODY_R = 0.12
LUMPS = [(0.0, 1.00), (2.1, 1.12), (3.6, 0.95)]  # (angle, z) of 1.5 cm lumps
HOLE = (-np.pi / 2, 1.05, 0.07)  # angle, z, size of the bodysuit's square cut-out


def _body_radius(a, z):
    r = np.full(np.shape(a), BODY_R)
    for ab, zb in LUMPS:
        da = np.angle(np.exp(1j * (a - ab))) * BODY_R
        r = r + 0.015 * np.exp(-(da**2 + (z - zb) ** 2) / (2 * 0.03**2))
    return r


def _lumpy_body(nu=96, nv=50, z0=0.80, z1=1.30):
    a = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    A, Zg = np.meshgrid(a, np.linspace(z0, z1, nv + 1))
    r = _body_radius(A, Zg)
    pts = np.column_stack([(r * np.cos(A)).ravel(), (r * np.sin(A)).ravel(), Zg.ravel()])
    tris = []
    for j in range(nv):
        for i in range(nu):
            i1 = (i + 1) % nu
            p, q, s, t = j * nu + i, j * nu + i1, (j + 1) * nu + i, (j + 1) * nu + i1
            tris += [(p, q, t), (p, t, s)]
    bot, top = len(pts), len(pts) + 1
    tris += [(bot, (i + 1) % nu, i) for i in range(nu)] + [(top, nv * nu + i, nv * nu + (i + 1) % nu) for i in range(nu)]
    return np.vstack([pts, [[0, 0, z0], [0, 0, z1]]]), np.array(tris)


@pytest.mark.zozo
@pytest.mark.slow
def test_zozo_silk_lies_flush_on_a_lumpy_bodysuit_and_onto_the_skin_through_its_cut_out():
    """Layers only set the start: a silk top (layer 1) over a tight bodysuit (layer 0) on a lumpy body takes
    the lumps, rests one contact gap off the suit, and drops toward the skin where the suit is cut away."""
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import MeshCollider, Seam
    from orrunfx.solvers import cloth_zozo as Z

    if not Z.available()[0]:
        pytest.skip("ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")

    def tube(name, r, z0, height, layer, offset, material, holes=None):
        w = np.pi * r - 0.015  # u = 0 faces -y (angle -pi/2), where the cut-out is
        p = Panel(name, [(-w, 0.0), (w, 0.0), (w, height), (-w, height)], position=(0.0, -r, z0),
                  rotation=(90, 0, 0), wrap_radius=r, material=material, holes=holes)  # fmt: skip
        shrink = BODY_R / r * (0.97 if layer == 0 else 1.0)  # both cut to the body, the suit a little tight
        return Garment(name, [p], [Seam(name, 1, name, 3)], resolution=0.015, sew_time=0.5, layer=layer,
                       contact_offset=offset, shrink_weft=shrink)  # fmt: skip

    suit_off, silk_off = 0.0015, 0.0008
    s = Scene()
    s.settings.cloth_backend = "zozo"
    pts, tris = _lumpy_body()
    s.add(MeshCollider("body", points=[tuple(map(float, x)) for x in pts], triangles=[tuple(map(int, x)) for x in tris]))
    s.garments.append(tube("suit", 0.145, 0.88, 0.34, 0, suit_off, "spandex", holes=[(0.0, HOLE[1] - 0.88, HOLE[2])]))
    s.garments.append(tube("silk", 0.155, 0.90, 0.30, 1, silk_off, "silk"))
    sim = Simulation(s)
    try:
        sim.step(36)  # 1.5 s: sewn and shrunk onto the body by 0.5 s, then settled
        c = sim.solvers["cloth"]
        silk, suit = c.positions("silk"), c.positions("suit")
        d_suit = np.linalg.norm(silk - closest_on_triangles(silk, suit, np.asarray(c.triangles("suit"))), axis=1)
        d_skin = np.linalg.norm(silk - closest_on_triangles(silk, pts, tris), axis=1)
    finally:
        sim.close()
    a, z = np.arctan2(silk[:, 1], silk[:, 0]), silk[:, 2]
    r_over = np.hypot(silk[:, 0], silk[:, 1]) - _body_radius(a, z)
    mid = (z > 0.93) & (z < 1.17)
    lump = mid & (_body_radius(a, z) > BODY_R + 0.008)
    hole_u = np.angle(np.exp(1j * (a - HOLE[0]))) * BODY_R
    in_hole = mid & (np.abs(hole_u) < HOLE[2] / 2 - 0.015) & (np.abs(z - HOLE[1]) < HOLE[2] / 2 - 0.015)
    on_suit = mid & ~lump & (d_suit < 0.01)
    assert lump.sum() > 20 and in_hole.sum() > 5 and on_suit.sum() > 200
    gap = min(1.0e-3, 0.25 * 0.015)  # ZOZO's contact gap at this resolution (cloth_zozo sets it)
    flush = suit_off + silk_off + gap + 0.0007  # the two layers' thickness and the contact gap
    # over the lumps it sits on the suit as flush as anywhere, and takes the lumps' full height
    assert np.percentile(d_suit[lump], 90) < flush, np.percentile(d_suit[lump], 90)
    assert abs(np.median(r_over[lump]) - np.median(r_over[on_suit])) < 0.001
    # in the cut-out it is off the suit and drops toward the skin, well below where it rides over the suit
    assert d_suit[in_hole].min() > 0.01
    assert np.median(d_skin[in_hole]) < np.median(r_over[on_suit]) - 0.0015, (np.median(d_skin[in_hole]), np.median(r_over[on_suit]))
    assert d_skin[mid].min() > 0.0005, "never through the skin"


@pytest.mark.parametrize("beside", [0.33, 0.29])  # well clear, and so near that its inner side is within reach of the belt
def test_a_belt_goes_round_the_folds_of_draped_cloth(beside):
    """The coat hangs in deep folds; a belt cut to the body starts inside them. It is laid round them, flat, and the coat stays put."""
    from orrunfx.cloth.layers import lay_over
    from orrunfx.solvers.skin_folds import folded_over

    coat, ct, ang = tube(0.17)
    coat[:, :2] *= (1.0 + 0.2 * np.sin(9 * ang))[:, None]
    arm, at, _ = tube(0.05, centre=(beside, 0.0))  # a sleeve beside it
    belt, bt, turn = tube(0.18, 1.08, 1.12, h=0.013)
    body = tube(0.14)[:2]
    was = coat.copy()
    sheets = [dict(name=n, positions=x, triangles=t, layers=np.full(len(x), k), resolution=0.02, offset=0.0, worn=n != "belt")
              for k, (n, x, t) in enumerate((("coat", coat, ct), ("sleeve", arm, at), ("belt", belt, bt)))]  # fmt: skip

    def cut():
        n = np.cumsum([0, len(coat), len(arm)])
        near = np.arange(len(coat) + len(arm) + len(belt)) >= n[2]
        return folded_over(np.concatenate([coat, arm, belt]), np.concatenate([ct, at + n[1], bt + n[2]]), near).any()

    assert cut()
    push = lay_over(sheets, [body])
    assert not cut() and np.array_equal(coat, was) and 0.02 < push["belt"] < 0.05
    far = np.linalg.norm(belt[:, :2], axis=1)
    assert far.max() < 0.23  # round the folds, not round the sleeve
    assert np.ptp(far[np.abs(turn - turn[5]) < 1e-9]) < 1e-6  # its two edges stay one above the other


def test_a_belt_is_laid_no_closer_than_the_solver_starts_from():
    """Clear of the coat, but nearer than the coat's own thickness: it moves out until there is room."""
    from orrunfx.cloth.layers import CLOSE, closest_on_triangles, lay_over

    coat, ct, _ = tube(0.17)
    belt, bt, _ = tube(0.172, 1.0, 1.25, h=0.013)  # (taller than a band, so it is not wrapped)
    sheets = [dict(name=n, positions=x, triangles=t, layers=np.full(len(x), k), resolution=0.02, offset=0.003 * (n == "coat"), worn=n == "coat")
              for k, (n, x, t) in enumerate((("coat", coat, ct), ("belt", belt, bt)))]  # fmt: skip
    lay_over(sheets, [])
    assert np.linalg.norm(belt - closest_on_triangles(belt, coat, ct), axis=1).min() >= 0.003 + CLOSE - 1e-9


def test_a_refused_start_says_what_runs_through_what():
    from types import SimpleNamespace as N

    from orrunfx.solvers import cloth_zozo

    solver = next(c for c in vars(cloth_zozo).values() if isinstance(c, type) and hasattr(c, "_nearest_pairs"))
    flat = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    up = np.array([[0.2, 0.2, -0.5], [0.3, 0.2, 0.5], [0.2, 0.3, 0.5]])
    t = np.array([[0, 1, 2]])
    meshes = {"shirt": N(positions=flat, triangles=t), "belt": N(positions=up, triangles=t), "scarf": N(positions=flat + [0, 0, 2.0], triangles=t)}
    garments = [N(name=n, contact_offset=0.0) for n in meshes]
    said = solver._nearest_pairs(N(_carried=lambda g, m: [], bodies={}), garments, meshes)
    assert said.startswith("shirt runs through belt (2 triangles) at (") and "scarf runs" not in said and "itself" not in said


def test_one_garment_never_starts_nearer_to_itself_than_it_is_thick():
    """What moves out over an armpit can come nearer to itself than it is thick, and no solver starts from that."""
    from orrunfx.cloth.layers import CLOSE, _part

    a = np.array([[0, 0, 0], [0.03, 0, 0], [0, 0.03, 0]], float)
    tris = np.array([[0, 1, 2], [3, 4, 5]])
    for over in ((0.0, 0.0, 0.004), (0.008, 0.007, 0.002)):  # points over points, and a corner over a face
        x = np.concatenate([a, a + over])
        sheet = {"positions": x, "triangles": tris, "offset": 0.003}
        assert _part(sheet)
        assert any(not _part(sheet) for _ in range(20))
        assert np.ptp(x[:, 2]) > 0.006 + 0.9 * CLOSE
    # cut into pieces finer than it is thick, and pushed together a little: back to as far apart as in the pattern, no further
    strip = np.array([[0, 0, 0], [0.03, 0, 0], [0, 0.0064, 0], [0.03, 0.0064, 0]], float)
    y = strip * (1.0, 0.9, 1.0)
    sheet = {"positions": y, "triangles": np.array([[0, 1, 1 + 1], [1, 3, 2]]), "offset": 0.003, "rest": strip}
    for _ in range(20):
        _part(sheet)
    assert 0.0062 < np.ptp(y[:, 1]) < 0.0066


def test_a_belt_passes_under_a_sleeve_that_hangs_in_its_way():
    """Where a sleeve touches the hip at the belt's height, the belt starts lower and stays tight, not wide enough to go round the arm."""
    from orrunfx.cloth.layers import lay_over

    coat, ct, _ = tube(0.17)
    arm, at, _ = tube(0.05, 1.05, 1.5, centre=(0.21, 0.0))  # against the hip
    belt, bt, _ = tube(0.172, 1.08, 1.12, h=0.013)
    sheets = [dict(name=n, positions=x, triangles=t, layers=np.full(len(x), k), resolution=0.02, offset=0.0, worn=n != "belt")
              for k, (n, x, t) in enumerate((("coat", coat, ct), ("sleeve", arm, at), ("belt", belt, bt)))]  # fmt: skip
    push = lay_over(sheets, [])
    assert belt[:, 2].max() < 1.05 and belt[:, 2].min() > 0.95
    assert np.linalg.norm(belt[:, :2], axis=1).max() < 0.19
    assert push["belt"] >= 1.08 - belt[:, 2].min() - 1e-9  # what it carries goes down with it: a buckle left behind is run through


def test_an_edge_crossing_close_over_an_edge_is_found_away_from_its_middle():
    """A long side of a stretched sleeve ran 2 mm over a fold of the shirt under it, and the solver refused to start."""
    ridge = np.array([[-0.5, -0.03, -0.04], [-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, -0.03, -0.04]])
    over = np.array([[0.1, -0.02, 0.002], [0.1, 0.08, 0.002], [0.16, 0.08, 0.05]])
    sheets = [
        {"name": "shirt", "positions": ridge, "triangles": np.array([[0, 1, 2], [0, 2, 3]]), "offset": 0.0, "worn": True},
        {"name": "coat", "positions": over, "triangles": np.array([[0, 1, 2]]), "offset": 0.003},
    ]
    assert _too_close(sheets, np.array([0, 4, 7]))[4:].tolist() == [True, True, False]


def test_a_sleeve_is_drawn_in_to_its_arm_where_a_fold_stands_into_it():
    """A fold of wide trousers at the hip pokes through the sleeve beside it. Away from the body is away from the arm in the sleeve too:
    pushed that way it only goes deeper onto the fold."""
    from orrunfx.cloth.layers import lay_over
    from orrunfx.solvers.skin_folds import folded_over

    z = np.linspace(1.08, 1.2, 9)
    fold = np.array([[x, y, h] for h in z for x, y in ((0.15, -0.02), (0.205, 0.0), (0.15, 0.02))])
    ft = np.array([t for i in range(8) for a in (3 * i, 3 * i + 1) for t in ([a, a + 1, a + 3], [a + 1, a + 4, a + 3])])
    arm = tube(0.02, 1.0, 1.3, h=0.01, centre=(0.25, 0.0))[:2]

    def start(cores):
        x, t, _ = tube(0.05, 1.0, 1.3, centre=(0.25, 0.0))
        line = np.column_stack([np.full(len(x), 0.25), np.zeros(len(x)), x[:, 2]])
        sheets = [dict(name="trousers", positions=fold, triangles=ft, layers=np.zeros(len(fold)), resolution=0.02, offset=0.0, worn=True),
                  dict(name="coat", positions=x, triangles=t, layers=np.ones(len(x)), resolution=0.02, offset=0.0, cores=line if cores else None)]  # fmt: skip
        lay_over(sheets, [tube(0.14)[:2], arm])
        n = len(fold)
        cut = folded_over(np.concatenate([fold, x]), np.concatenate([ft, t + n]), np.arange(n + len(x)) >= n).any()
        return cut, np.linalg.norm((x - line)[:, :2], axis=1)

    assert start(False)[0]
    cut, r = start(True)
    assert not cut and r.max() < 0.0501 and r.min() > 0.02  # clear of the fold, and still round the arm


def test_a_sleeve_is_drawn_in_no_further_than_the_sleeve_under_it():
    """The same fold, and a quilted sleeve on the arm: the mail over it goes between the two."""
    from orrunfx.cloth.layers import CLOSE, closest_on_triangles, lay_over
    from orrunfx.solvers.skin_folds import folded_over

    z = np.linspace(1.08, 1.2, 9)
    fold = np.array([[x, y, h] for h in z for x, y in ((0.13, -0.05), (0.204, 0.0), (0.13, 0.05))])
    ft = np.array([t for i in range(8) for a in (3 * i, 3 * i + 1) for t in ([a, a + 1, a + 3], [a + 1, a + 4, a + 3])])
    under, ut, _ = tube(0.035, 1.0, 1.3, h=0.01, centre=(0.25, 0.0))
    x, t, _ = tube(0.065, 1.0, 1.3, h=0.01, centre=(0.25, 0.0))

    def line(p):
        return np.column_stack([np.full(len(p), 0.25), np.zeros(len(p)), p[:, 2]])

    sheets = [dict(name=n, positions=p, triangles=k, layers=np.full(len(p), i), resolution=0.01, offset=0.001, worn=n != "mail", cores=c)
              for i, (n, p, k, c) in enumerate((("fold", fold, ft, None), ("quilt", under, ut, line(under)), ("mail", x, t, line(x))))]  # fmt: skip
    lay_over(sheets, [tube(0.12)[:2], tube(0.02, 1.0, 1.3, h=0.01, centre=(0.25, 0.0))[:2]])
    at = np.cumsum([0, len(fold), len(under)])
    assert not folded_over(np.concatenate([fold, under, x]), np.concatenate([ft, ut + at[1], t + at[2]]), np.arange(at[2] + len(x)) >= at[2]).any()
    r = np.linalg.norm((x - line(x))[:, :2], axis=1)
    assert r.min() > 0.035 and np.linalg.norm(x - closest_on_triangles(x, under, ut), axis=1).min() >= 0.002 + CLOSE - 1e-9
