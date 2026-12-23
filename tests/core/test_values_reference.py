# SPDX-License-Identifier: GPL-3.0-or-later
"""Value nodes give what Blender 5.3.1's nodes give (tests/data/values, made with real Blender)."""

import json
from pathlib import Path

import numpy as np
import pytest
from orrunfx_nodebench import card  # noqa: F401  (a fixture)

from orrunfx.core import value_ops as O
from orrunfx.core import values as V

DATA = json.loads((Path(__file__).parents[1] / "data" / "values" / "blender_nodes.json").read_text())
ENV = {"in_" + k: np.array(v, np.float32).reshape(-1, 3) for k, v in DATA["inputs"].items()}
N = len(ENV["in_a"])
a, b, c, d = (V.attr("in_" + k, 3) for k in "abcd")
q, r = V.from_euler(a), V.from_euler(b)
M = V.combine_transform(a, r, c)
_cells = [x[k] for x in (a, b, c, d) for k in range(3)] + [a.x, b.y, c.z, d.x]
F = V.Matrix.cells([[_cells[col * 4 + row] for col in range(4)] for row in range(4)])  # Blender's sockets go down the columns
_IA, _IB, _IC = O.whole(a.x * 10.0), O.whole(b.x * 4.0), O.whole(c.x * 9.0)


def _noise(dim, kind, colour):
    at = V.coords(a * (1.5 if colour else 2.0), b.x * (1.5 if colour else 2.0), dim)
    if colour:
        return V.noise(at, dim, "fbm", True, True, 3.0, 0.5, 2.0)
    return V.noise(at, dim, kind, False, False, 2.6, 0.6, 2.1, 0.3, 1.4, 0.4)


def _voronoi(dim, feature, part):
    part = {"color": "colour"}.get(part, part)
    return O.voronoi(a, b.x, dim, feature, "euclidean", True, part, 1.7, 1.4, 0.6, 2.2, 0.7, 0.5, 0.9)


def _brick():
    return O.brick(a, 2.0, c, d, V.vec(0.1, 0.2, 0.3), 0.05, 0.4, 0.1, 0.5, 0.25, 0.4, 2, 0.7, 3)


def ours(name: str):
    kind, _, rest = name.partition(".")
    p = rest.split(".")
    if kind == "math":
        return O.maths(rest, a.x, b.x, c.x)
    if kind == "vector":
        return O.vector_math(rest, a, b, c, c.x)
    if kind == "integer":
        return O.integer_math(rest, a.x * 10.0, b.x * 4.0, c.x * 9.0)
    if kind == "whole":
        return O.whole(a.x, rest)
    if kind == "blend":
        return O.blend(rest, c, d, a.y)
    if kind == "combine":
        return O.COLOUR_MODES[rest][0](c)
    if kind == "separate":
        return O.COLOUR_MODES[p[0]][1](c)["xyz".index(p[1])]
    if kind == "range":
        return O.map_range(a.x, -1.0, 2.0, 3.0, -1.0, rest, 5.0, False)
    if kind == "range3":
        return O.map_range(a, b, c, d, a, rest, V.vec(4.0, 5.0, 0.0), True)
    if kind == "noise":
        return _noise(int(p[0]), p[1], p[1] == "colour")
    if kind == "white":
        return O.white_noise(a, b.x, int(p[0]), p[1] == "colour")
    if kind == "voronoi" and p[0] == "metric":
        return O.voronoi(a, 0.0, 3, "f1", p[1], False, "distance", 2.0, 0.0, 0.5, 2.0, 1.0, 0.7, 1.0)
    if kind == "voronoi":
        return _voronoi(int(p[0]), p[1], p[2])
    if kind == "gabor":
        return O.gabor(a, int(p[0]), 1.3, 2.0, 0.6, 0.7, V.vec(0.3, 0.5, 0.8))[("value", "phase", "intensity").index(p[1])]
    if kind == "brick":
        return _brick()[rest == "factor"]
    if kind == "checker":
        return O.checker(a, 3.0)
    if kind == "gradient":
        return O.gradient(d, rest)
    if kind == "magic":
        return O.magic(a, 1.5, int(rest), 1.2)
    if kind == "wave":
        return O.wave(a, p[0], p[1], {"sin": "sine", "saw": "saw", "tri": "triangle"}[p[2]], 0.7, 1.5, 2.0, 1.2, 0.4, 0.5)
    if kind == "radial":
        sides, rnd, norm, out = float(p[0] + "." + p[1]), float(p[2] + "." + p[3]), p[4] == "1", int(p[5])
        return O.radial_tiling(a, sides, rnd, norm)[out]
    if kind == "rotate":
        return O.vector_rotate(a, b, c, d.x) if rest == "axis" else O.vector_rotate(a, b, euler=c, invert_=True)
    if kind == "ramp":
        return O.ramp([(0.1, (0.9, 0.1, 0.0)), (0.4, (0.0, 0.8, 0.3)), (0.55, (0.2, 0.2, 1.0)), (0.9, (1.0, 0.9, 0.7))], d.x, rest)
    if kind == "curve":
        return O.curve([(0, 0), (0.3, 0.8), (0.6, 0.2), (1, 1)], d.x)
    if kind == "turn":
        if p[0] == "align":
            return O.align(q, b, c.x, "z", "auto") if p[1] == "part" else O.align(q, b, 1.0, p[1], p[2])
        if p[0] == "axes":
            return O.axes_to_rotation(a, b, p[1][0], p[1][1])
        if p[0] == "to_quat":
            return q["wxyz".index(p[1])]
        return {"euler": lambda: q, "axis_angle": lambda: V.axis_angle(a, b.x), "to_euler": lambda: V.euler_of(V.q3x3(q)),
                "to_axis": lambda: V.to_axis_angle(q)[0], "to_angle": lambda: V.to_axis_angle(q)[1],
                "from_quat": lambda: V.f("normalize", V.quat(c.x, *a)), "invert": lambda: V.qinv(q), "global": lambda: V.qmul(r, q),
                "local": lambda: V.qmul(q, r), "vector": lambda: V.rotate(q, b), "mix": lambda: V.slerp(q, r, c.x)}[rest]()  # fmt: skip
    if kind == "matrix":
        move, turn, scale = V.separate_transform(M)
        return {"point": lambda: V.transform_point(M, b), "direction": lambda: V.transform_direction(M, b),
                "project": lambda: V.project_point(F, b), "determinant": lambda: V.determinant(F),
                "inverse_point": lambda: V.transform_point(V.inverse(M)[0], b), "transpose_project": lambda: V.project_point(V.transpose(F), b),
                "multiply_point": lambda: V.project_point(V.matmul(M, F), b), "move": lambda: move, "turn": lambda: turn,
                "scale": lambda: scale, "svd_s": lambda: V.svd(M)[1]}[rest]()  # fmt: skip
    raise KeyError(name)


def reference(name):
    return np.array([np.nan if x is None else x for x in DATA["results"][name]], float).reshape(N, -1)


def difference(name, got):
    """How far off each place is, relative to the size of numbers above 1; places where Blender has no number don't count."""
    want = reference(name)
    got = np.asarray(got, float).reshape(N, -1)
    if want.shape[1] == 4:  # q and -q are one rotation
        got = got * np.where((got * want).sum(1) < 0, -1, 1)[:, None]
    return np.where(np.isfinite(want), np.abs(got - want) / np.maximum(1, np.abs(want)), 0)


@pytest.mark.parametrize("name", list(DATA["results"]))
def test_like_blender(name):
    got = V.evaluate([ours(name)], N, ENV)[0]
    off = difference(name, got).max(1)
    assert off.max() < 1e-4, f"{(off >= 1e-4).sum()} of {N} differ, e.g. at {int(off.argmax())}: {off.max():.3g}"


FAMILIES = sorted({n.partition(".")[0] for n in DATA["results"]})


@pytest.mark.parametrize("family", FAMILIES)
def test_card_like_blender(family, card):  # noqa: F811
    """The same formulas on the graphics card."""
    at_pole = ("radial.2.0.0.35.0.2", "radial.2.0.0.35.1.2")  # tan(90 degrees): Blender's number is a rounding error
    names = [n for n in DATA["results"] if n.partition(".")[0] == family and n not in at_pole]
    t, params = V.program({f"o{k}": ours(n) for k, n in enumerate(names)}, {k: 3 for k in ENV})
    cols_in = {k: (card.upload(v.copy()), 3, "f") for k, v in ENV.items()}
    cols_out = {k: (card.blank(N * s), s, "f") for k, s in t.writes.items()}
    card.program(N, [(t, params, {"time": 0.0, "frame": 0.0, "dt": 0.0}, None)], cols_in, cols_out, N)
    wrong, near = [], 6e-4  # cards may round arcsine, sine and atan2 that far off
    for k, name in enumerate(names):
        buf, s, _f = cols_out[f"o{k}"]
        off = difference(name, card.fetch(buf, N * s, np.float32))
        if name.endswith(".wrap"):  # exactly at the top end a card's division may land on either end of the range
            got = card.fetch(buf, N * s, np.float32).reshape(N, -1)
            top = ENV["in_b"][:, :s]
            off = np.where((ENV["in_a"][:, :s] == top) & (np.abs(got - top) < near), 0, off)
        off = off.max(1)
        if not off.max() < near:
            wrong.append(f"{name}: {(~(off < near)).sum()} of {N}, {off.max():.3g} at {int(off.argmax())}")
    assert not wrong, "\n".join(wrong)


CYCLES = json.loads((Path(__file__).parents[1] / "data" / "values" / "cycles_values.json").read_text())


def _cycles(name):
    c, x = V.attr("in_a", 3).as_("colour"), V.attr("in_a", 3).x
    return {"blackbody": lambda: O.blackbody(x * 13000.0 + 500.0), "wavelength": lambda: O.wavelength(x * 440.0 + 360.0),
            "hue": lambda: O.hue_saturation(c, 0.8, 1.4, 0.7, 0.6), "bright": lambda: O.brightness_contrast(c, 0.15, 0.6),
            "gamma": lambda: O.gamma(c, 2.3), "invert": lambda: O.invert(c, 0.7)}[name]()  # fmt: skip


@pytest.mark.parametrize("name", list(CYCLES["results"]))
def test_colour_nodes_like_cycles(name):
    """The colour nodes Blender has only in materials."""
    at = np.array(CYCLES["in"], np.float32).reshape(-1, 3)
    got = np.asarray(V.evaluate([_cycles(name)], len(at), {"in_a": at})[0], float)
    want = np.array(CYCLES["results"][name]).reshape(-1, 3)
    off = np.abs(got - want) / np.maximum(1.0, np.abs(want))
    # (Blender works its XYZ matrix out from the colour config, ours is the published one)
    assert off.max() < (3e-4 if name == "wavelength" else 1e-4), f"at {int(off.max(1).argmax())}: {off.max():.3g}"


def test_the_parts_of_a_matrix_make_it_again():
    """U and V are only fixed up to a sign, so they are held to what they mean."""
    u, s, v = V.svd(M)
    get = lambda m: np.stack([V.evaluate([V.to(r, 4) if r.size == 4 else r], N, ENV)[0] for r in m.rows[:3]], 1)[..., :3]  # noqa: E731
    U_, V_, S_, M_ = get(u), get(v), V.evaluate([s], N, ENV)[0], get(M)
    assert np.abs(np.einsum("nij,nj,nkj->nik", U_, S_, V_) - M_).max() < 1e-4
    for R in (U_, V_):
        assert np.abs(np.einsum("nji,njk->nik", R, R) - np.eye(3)).max() < 1e-4
