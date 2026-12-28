# SPDX-License-Identifier: GPL-3.0-or-later
"""What Field to Physical tells the simulations about an assembly (docs/plans/parts-tab.md, gate 7)."""

import numpy as np
import pytest
from test_parts import R, side  # noqa: F401 - the fixture

from orrunfx.assembly.physical import bolt_force


def area(P, T) -> float:
    return 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1).sum()


def test_panels_ribs_bolts_and_hinge_are_handed_over_as_they_are(side):  # noqa: F811
    e, n, a, b, hatch = side
    e.parts_set(n, [a], {"t": 0.006})
    e.parts_open(n, hatch, 30)
    got = e.field_to_physical(n, prefix="")
    sheets = {m.name: m for m in e.scene.metal_sheets}
    assert set(sheets) == {a, b, hatch} and got["skipped"] == []
    assert sheets[a].thickness == 0.006 and sheets[b].thickness == 0.005 and sheets[a].material == "steel"
    assert not any(m.weld_points for m in sheets.values())
    P, T = np.asarray(sheets[a].points) + sheets[a].position, np.asarray(sheets[a].triangles)
    assert np.allclose(np.linalg.norm(P[:, 1:], axis=1), R - 0.003, atol=2e-4), "half way through the panel"
    for m in sheets.values():  # no triangle cuts across the curve
        Q = (np.asarray(m.points) + m.position)[np.asarray(m.triangles)].mean(1)
        assert np.linalg.norm(Q[:, 1:], axis=1).min() > R - 0.005
    wide, high = 0.6 - 0.004, R * np.radians(40) - 0.004  # from seam to seam, less the gap
    assert area(P, T) == pytest.approx(wide * high * (R - 0.003) / R, rel=0.02)
    assert {x.name for x in e.scene.breakables} == {r["id"] for r in e.parts_list(n)["ribs"]}
    rib = next(x for x in e.scene.breakables if x.name == "r1")
    V, T = np.asarray(rib.points), np.asarray(rib.triangles)
    volume = np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() / 6
    r = next(x for x in e.parts_list(n)["ribs"] if x["id"] == "r1")
    assert volume == pytest.approx(r["w"] * r["depth"] * np.linalg.norm(np.subtract(r["a"], r["b"])), rel=0.06)
    bolts = [vars(j) for j in e.scene.joints if j.kind == "bolt"]
    model = {x["id"]: x for x in e.parts_list(n)["bolts"]}
    assert {j["name"].split("+")[0] for j in bolts} == set(model)
    for j in bolts:
        x = model[j["name"].split("+")[0]]
        assert [j["a"], j["b"]] == [x["holds"][0], j["b"]] and j["b"] in x["holds"][1:]
        assert np.linalg.norm(np.subtract(j["point"], x["at"])) < 1e-3 and j["break_force"] == bolt_force(x["size"])
        assert j["diameter"] == pytest.approx(0.001 * float(x["size"][1:]))
    (hinge,) = [j for j in got["waiting"] if j["kind"] == "hinge"]
    assert hinge["a"] == hatch and (hinge["lower"], hinge["upper"]) == (-30.0, 80.0) and abs(hinge["axis"][0]) == pytest.approx(1.0)
    assert any("not in the scene yet" in t for t in got["notes"])
    assert not {j.name for j in e.scene.joints} & {j["name"] for j in got["waiting"]}


def test_an_m6_bolt_is_as_strong_as_the_standard_says():
    assert bolt_force("M6") == pytest.approx(16_100, rel=0.01)  # N, ISO 898-1, class 8.8


@pytest.mark.usefixtures("vulkan")
def test_the_panels_hang_on_their_bolts(side):  # noqa: F811
    e, n, a, b, hatch = side
    e.field_to_physical(n, prefix="")
    e.step(3)
    m = e.sim.solvers["metal"]
    for name in (a, b):  # (the hatch has a hinge, which holds nothing yet)
        moved = np.linalg.norm(m.positions(name) - m.start_x[m._points(name)], axis=1)
        assert np.median(moved) < 1e-3, name
    assert not any(j.get("broken") for j in e.list_joints())
