# SPDX-License-Identifier: GPL-3.0-or-later
"""Boolean combine modes from hg_sdf (columns, stairs, pipe, engrave, groove, tongue): the numpy recipe, the
compiled core and the Warp program agree, every mode stays 1-Lipschitz (tracing never overshoots), and the seam is as
wide as its radius (docs/plans/modeling-build.md part D, acceptance 3 and 4)."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import native
from orrunfx.unified import sdf_native as S

MODES = ("columns", "stairs", "pipe", "engrave", "groove", "tongue")
R = 0.03


def _recipe(kind: str, blend: str, steps: int = 4):
    from orrunfx.fields.core.recipe import Recipe

    nodes = {"a": {"kind": "box", "size": [0.3, 0.3, 0.1]},
             "b": {"kind": "cylinder", "radius": 0.06, "height": 0.3, "transform": {"translate": [0.03, 0.0, 0.05]}},
             "c": {"kind": kind, "children": ["a", "b"], "blend": blend, "radius": R, "steps": steps}}  # fmt: skip
    return Recipe(name="c", nodes=nodes, root="c")


def _grid(n=32, half=0.18):
    ax = np.linspace(-half, half, n)
    return np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)


@pytest.mark.parametrize("kind", ["union", "intersect", "subtract"])
@pytest.mark.parametrize("blend", MODES)
def test_numpy_core_and_warp_agree(kind, blend):
    r = _recipe(kind, blend, 3)
    p = _grid()
    want = r.distance(p)
    if native.has("brick_build"):
        prog = S.compile_model(r)
        assert prog is not None
        got = native._core.sdf_eval(prog, p)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)
    wp = pytest.importorskip("warp")
    wp.config.quiet = True
    from orrunfx.fields.core.gpu import GpuField

    gpu = GpuField(r, "cpu").distance(p)
    np.testing.assert_allclose(gpu, want, rtol=0, atol=1e-5)  # float32 on the device


@pytest.mark.parametrize("kind", ["union", "subtract"])
@pytest.mark.parametrize("blend", MODES)
def test_modes_stay_1_lipschitz(kind, blend):
    r = _recipe(kind, blend, 4)
    p = _grid(40)
    h = 0.36 / 39
    d = r.distance(p).reshape(40, 40, 40)
    for ax in range(3):
        slope = np.abs(np.diff(d, axis=ax)) / h
        assert slope.max() <= 1.05, f"{kind} {blend}: slope {slope.max():.3f}"


def test_columns_and_stairs_make_steps_across_the_radius():
    """Along the box top's diagonal into the cylinder, the stairs seam's height changes in ``steps`` steps."""
    for blend in ("stairs", "columns"):
        r = _recipe("union", blend, 4)
        x = np.linspace(-0.06, -0.03 + 0.005, 400)  # from beside the seam into the cylinder's side
        heights = []
        for xi in x:
            z = np.linspace(0.05, 0.05 + 2 * R, 400)
            d = r.distance(np.c_[np.full_like(z, xi + 0.0), np.zeros_like(z), z])
            heights.append(z[np.argmax(d > 0)] if (d > 0).any() else z[-1])
        jumps = np.abs(np.diff(heights))
        assert (jumps > R / 16).sum() >= 2, f"{blend}: the seam has no steps"


def test_seam_width_follows_the_radius():
    """A pipe seam is a tube of the radius along the line where the two surfaces meet."""
    r = _recipe("union", "pipe")
    # the box top (z = 0.05) meets the cylinder side (|xy - c| = 0.06) on a circle; at its far side x = -0.03
    z = np.linspace(0.05, 0.05 + 2 * R, 2000)
    xs = -0.03 - 0.06 * np.ones_like(z) * 0 - 0.0  # on the cylinder's -x side, x = 0.03 - 0.06
    d = r.distance(np.c_[xs - 1e-6, np.zeros_like(z), z])
    top = z[np.argmax(d > 0)]
    assert abs((top - 0.05) - R) <= 0.15 * R  # the tube reaches up about one radius along the cylinder wall
