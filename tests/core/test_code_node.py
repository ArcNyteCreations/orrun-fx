# SPDX-License-Identifier: GPL-3.0-or-later
"""Code as a value: the same text gives the same numbers as Point Code, which has its own GPU and NumPy sides."""

import numpy as np
import pytest

from orrunfx.core import pointprog as PP
from orrunfx.core import values as V
from orrunfx.core.geometry import Geometry
from tests.core.test_values_reference import card  # noqa: F401  (a fixture)
from tests.orrunfx_nodebench import close, cook, read

TEXTS = (
    "out = noise(@P * $a) * 0.5 + 0.5",
    "x = @P.x\ny = 2\nif x > 0.2: y = x ** 3\nelif x > 0 and @P.y < 0: y = -x\nelse: x = 5\nout = vec(x, y, $b)",
    "c = @Cd\nc.g *= $a\nc.b = 1 - c.r\nout = c",
    "out = fbm(@P / 0.5, $c, 4) + rand(index, 3)",
    "n = normalize(@N + 0.2 * curl(@P))\nout = where(dot(n, @N) > 0.9, n, rotate(n, vec(0, 0, 1), 30))",
    "out = fit(length(@P), 0, 2, $a, $b) + smoothstep(0, 1, @mass) + temperature(4000).x",
)


@pytest.fixture(scope="module")
def geo():
    r = np.random.default_rng(3)
    g = Geometry.from_points(r.uniform(-1, 1, (300, 3)).astype(np.float32))
    n = r.normal(size=(300, 3))
    g.set_attrib("point", "N", (n / np.linalg.norm(n, axis=1)[:, None]).astype(np.float32))
    g.set_attrib("point", "Cd", r.random((300, 3)).astype(np.float32))
    g.set_attrib("point", "mass", r.random(300).astype(np.float32))
    return g


@pytest.mark.parametrize("text", TEXTS)
def test_the_same_numbers_as_point_code(geo, text):
    knobs = {"a": 1.7, "b": -0.4, "c": 0.3, "d": 0.0}
    have = {"P": geo.P, **{k: geo.attrib("point", k) for k in ("N", "Cd", "mass")}}
    p = PP.parse(text.replace("out", "@out"))
    t = PP.lower(p, {k: 1 if v.ndim == 1 else v.shape[1] for k, v in have.items()}, dict.fromkeys(p.params, 1))
    arrays = {k: np.asarray(v, np.float32) for k, v in have.items()}
    want = PP.run_numpy(t, len(geo.P), arrays, {k: (knobs[k],) for k in p.params}, {"index": np.arange(300), "count": 300})["out"]
    got = cook("value_code", code=text, **knobs)["value"]
    close(read(geo, got).reshape(300, -1), np.asarray(want).reshape(300, -1), 1e-5)


def test_three_results_and_wired_vectors(geo):
    out = cook("value_code", {"a": V.attr("Cd", 3, "colour")}, code="out = $a.r\nout2 = $a * 2\nif out > 0.5: out3 = 1" .replace("if", "out3 = 0\nif"))
    cd = geo.attrib("point", "Cd")
    close(read(geo, out["value"]), cd[:, 0], 1e-6)
    close(read(geo, out["second"]), cd * 2, 1e-6)
    close(read(geo, out["third"]), cd[:, 0] > 0.5, 1e-6)


def test_a_slider_changes_no_program():
    texts = [V.program({"x": cook("value_code", a=a)["value"]}, {"P": 3})[0].body for a in (1.0, 2.0)]
    assert texts[0] == texts[1]


@pytest.mark.parametrize("text, says", [
    ("@Cd = vec(1)", "can't change @Cd"), ("x = 1", "has to set out"), ("out = time", "Time node"), ("out = open('x')", "no function"),
    ("out = 1 +", "line 1"), ("import os\nout = 1", "ifs")])  # fmt: skip
def test_what_is_wrong_is_said(text, says):
    with pytest.raises(Exception, match=says):
        cook("value_code", code=text)


def test_the_same_on_the_graphics_card(geo, card):  # noqa: F811
    """The texts above and a function that runs four times over, in one program."""
    step = cook("function_input", name="x")
    step = step["value"] if isinstance(step, dict) else step
    again = cook("function_repeat", {"function": step * 1.5 + 0.1, "start": V.attr("mass", 1)}, times=4, name="x")
    again = again["value"] if isinstance(again, dict) else again
    vals = {f"o{k}": cook("value_code", code=t, a=1.7, b=-0.4, c=0.3)["value"] for k, t in enumerate(TEXTS)} | {"again": again}
    t, params = V.program(vals, {"P": 3, "N": 3, "Cd": 3, "mass": 1})
    have = {k: np.ascontiguousarray(geo.attrib("point", k), np.float32).copy() for k in ("P", "N", "Cd", "mass")}
    ins = {k: (card.upload(v), 1 if v.ndim == 1 else 3, "f") for k, v in have.items()}
    outs = {k: (card.blank(300 * s), s, "f") for k, s in t.writes.items()}
    card.program(300, [(t, params, {"time": 0.0, "frame": 0.0, "dt": 0.0}, None)], ins, outs, 300)
    for k, v in vals.items():
        buf, s, _f = outs[k]
        close(card.fetch(buf, 300 * s, np.float32).reshape(300, -1), read(geo, v).reshape(300, -1), 6e-4, k)
