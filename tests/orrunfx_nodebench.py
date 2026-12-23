# SPDX-License-Identifier: GPL-3.0-or-later
"""Cook one node by itself on geometry and values, for tests that hold it against Blender's answers."""

import numpy as np
import pytest

from orrunfx.core import value_use as U
from orrunfx.core import values as V
from orrunfx.core.nodegraph import Ctx, node_type


def cook(kind: str, inputs: dict | None = None, /, frame: float = 0.0, **params):
    """The outputs of a node by name; inputs that aren't given are unwired and settings are the defaults."""
    t = node_type(kind)
    given = {s.name: [] if s.multi else None for s in t.inputs} | (inputs or {})
    unknown = (set(given) - {s.name for s in t.inputs}) | (set(params) - set(t.params))
    assert not unknown, f"{kind} has no {unknown}"
    return t.cook(Ctx("node", frame), given, {**t.defaults, **params})


def read(g, value, cls: str = "point"):
    """The numbers of a value on a geometry."""
    return U.Here(g, cls, Ctx("test")).read(value)[0]


def close(a, b, tol=1e-4, what=""):
    a, b = np.asarray(a, float), np.asarray(b, float)
    np.testing.assert_allclose(a.reshape(b.shape), b, atol=tol, rtol=tol, err_msg=what)


num = lambda name: V.attr(name, 1)  # noqa: E731
vec = lambda name: V.attr(name, 3, "vector")  # noqa: E731


@pytest.fixture(scope="module")
def card():
    import os

    old = os.environ.get("ORRUNFX_POINTS")
    os.environ["ORRUNFX_POINTS"] = "gpu"
    from orrunfx.core import gpupoints

    dev = gpupoints.gpu()
    if old is None:
        del os.environ["ORRUNFX_POINTS"]
    else:
        os.environ["ORRUNFX_POINTS"] = old
    if dev is None:
        pytest.skip("no Vulkan device")
    return dev
