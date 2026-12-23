# SPDX-License-Identifier: GPL-3.0-or-later
"""Functions, lists and bundles (docs/VALUES.md)."""

import numpy as np
import pytest
from orrunfx_nodebench import close, cook, num, read

from orrunfx.core import values as V
from orrunfx.core.geometry import Geometry, GeometryError
from orrunfx.core.nodegraph import GraphError

A, I = (V.attr(f"in:{k}", 1, "number", 0.0) for k in "ai")


def points(n=5):
    g = Geometry.from_points(np.c_[np.arange(n), np.zeros((n, 2))])
    g.set_attrib("point", "x", np.arange(n, dtype=float))
    return g


def test_a_function_is_used_with_other_inputs():
    a, b = (cook("function_input", name=k)["value"] for k in ("a", "b"))
    f = a * a + b
    got = cook("function_use", {"function": f, "a": num("x"), "b": V.const(1.0)}, names="a b")["value"]
    close(read(points(), got), np.arange(5.0) ** 2 + 1)
    swapped = cook("function_use", {"function": f, "a": num("x"), "b": V.const(3.0)}, names="b a")["value"]
    close(read(points(), swapped), np.arange(5.0) + 9)
    close(read(points(), f), np.zeros(5))
    given = cook("function_input", {"unwired": V.const(7.0)}, name="a")["value"]
    close(read(points(), given), np.full(5, 7.0))
    with pytest.raises(GraphError):
        cook("function_input", name="not a name")


def test_a_function_in_a_function():
    inner = cook("function_use", {"function": A * 2.0, "a": A + 1.0}, names="a")["value"]
    close(read(points(), cook("function_use", {"function": inner, "a": num("x")}, names="a")["value"]), (np.arange(5.0) + 1) * 2)


def test_a_function_repeats():
    got = cook("function_repeat", {"function": A * 0.5 + I, "start": num("x")}, times=4)["value"]
    want = np.arange(5.0)
    for i in range(4):
        want = want * 0.5 + i
    close(read(points(), got), want)
    assert cook("function_repeat", {"function": A, "start": V.const(2.0)}, times=0)["value"] is not None
    with pytest.raises(GraphError, match="too big"):
        cook("function_repeat", {"function": sum((V.f("sin", A * float(k)) for k in range(200)), A), "start": V.const(1.0)}, times=256)


def test_lists():
    g = cook("list_make", {"value": A * A}, count=6)["list"]
    close(g.read("point", "value"), np.arange(6.0) ** 2)
    assert [V.constant(v)[0] for v in cook("list_count", {"geometry": g}).values()] == [6, 0, 0, 0, 0]
    item = cook("near_index", {"target": g, "value": num("value"), "index": V.const(3.0, "integer")})["value"]
    close(read(points(1), item), [9.0])
    parts = cook("list_filter", {"geometry": g, "where": num("value") > 5.0})
    close(parts["kept"].read("point", "value"), [9, 16, 25])
    close(parts["rest"].read("point", "value"), [0, 1, 4])
    down = cook("shape_sort", {"geometry": g, "by": num("value")}, down=True)["geometry"]
    close(down.read("point", "value"), np.arange(6.0)[::-1] ** 2)


def test_a_list_of_wires():
    g = cook("list_of", {"values": [V.const(2.0, "integer"), V.const(5.0, "integer")]})["list"]
    assert list(g.read("point", "value")) == [2, 5] and g.read("point", "value").dtype.kind == "i"
    v = cook("list_of", {"values": [V.const((1.0, 2.0, 3.0), "vector"), V.const(4.0)]})["list"]
    close(v.read("point", "value"), [[1, 2, 3], [4, 4, 4]])
    t = cook("list_of", {"texts": ["a", "b"]})["list"]
    assert list(t.read("point", "value")) == ["a", "b"]
    both = cook("list_of", {"lists": [g, g]})["list"]
    assert list(both.read("point", "value")) == [2, 5, 2, 5]
    close(np.asarray(both.P)[:, 0], np.arange(4))
    with pytest.raises(GraphError, match="point to point"):
        cook("list_of", {"values": [num("x")]})


def test_bundles_carry_anything():
    g = points()
    b = cook("bundle_put", {"value": V.const(2.0)}, name="size")["bundle"]
    b = cook("bundle_put", {"bundle": b, "geometry": g}, name="car/wheel")["bundle"]
    b = cook("bundle_put", {"bundle": b, "text": "red"}, name="car/paint")["bundle"]
    got = cook("bundle_take", {"bundle": b}, name="car/wheel")
    assert got["geometry"] is g and got["value"] is None and V.constant(got["exists"]) == (1.0,)
    assert cook("bundle_take", {"bundle": b}, name="car/paint")["text"] == "red"
    assert V.constant(cook("bundle_take", {"bundle": b}, name="door")["exists"]) == (0.0,)
    names = lambda x, **p: list(cook("bundle_names", {"bundle": x}, **p)["list"].read("point", "name"))  # noqa: E731
    assert names(b) == ["size", "car", "car/wheel", "car/paint"] and names(b, deep=False) == ["size", "car"]
    assert names(b, kind="text") == ["car/paint"] and names(b, like="car/w*") == ["car/wheel"]
    out = cook("bundle_take", {"bundle": b}, name="car/wheel", remove=True)["bundle"]
    assert names(out) == ["size", "car", "car/paint"] and len(names(b)) == 4  # (the first one is as it was)
    other = cook("bundle_put", {"value": V.const(9.0), "text": "x"}, name="size")["bundle"]
    joined = cook("bundle_join", {"bundles": [b, other]})["bundle"]
    assert V.constant(cook("bundle_take", {"bundle": joined}, name="size")["value"]) == (2.0,)
    assert names(other) == ["size", "size/value", "size/text"]
    with pytest.raises(GeometryError, match="name the thing"):
        cook("bundle_put", {"text": "x"}, name="a//b")
