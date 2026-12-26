# SPDX-License-Identifier: GPL-3.0-or-later
"""Compiled splat levels (native/orrunfx-core/src/splatlod.rs): ties, NaN, the inputs it doesn't take, and its speed.
Its answers on ordinary and degenerate shapes: test_native_reference.py."""

from __future__ import annotations

import time

import numpy as np
import pytest
from orrunfx_testing import check_speed

from native_cases import splats
from orrunfx.core import native
from orrunfx.core.lod import PointLOD, native_splat_levels, splat_levels, splat_radius


def test_an_exact_tie_goes_to_the_smaller_value():
    q = np.zeros((4, 3), np.float32)
    t = {"scale": np.full((4, 3), 0.1, np.float32), "rot": np.tile(np.float32([1, 0, 0, 0]), (4, 1)),
         "color": np.ones((4, 3), np.float16), "opacity": np.full(4, 0.5, np.float32),
         "material": np.int32([7, 3, 7, 3]), "shell": np.uint8([1, 0, 0, 1])}
    a = splat_levels(PointLOD.build(q, splat_radius(t["scale"]), 4096), q, t)
    assert a[-1]["material"][0] == 3 and a[-1]["shell"][0] == 0


@pytest.mark.parametrize("change", ["float64", "rgba", "grey"])
def test_other_inputs_go_through_numpy(monkeypatch, change):
    p, at = splats(3000, seed=2)
    if change == "float64":
        at["scale"] = at["scale"].astype(np.float64)
    elif change == "rgba":
        at["color"] = np.concatenate([at["color"], at["color"][:, :1]], 1)
    else:
        at["color"] = at["color"][:, 0]
    lod = PointLOD.build(p, splat_radius(at["scale"]), 4096)
    called = []
    monkeypatch.setattr(native, "splat_levels", lambda *a, **k: called.append(1))
    assert not native_splat_levels(p, at)
    assert len(splat_levels(lod, p, at)) == len(lod.levels)
    assert not called


def test_nan_opacity_stays_in_its_own_nodes():
    p, at = splats(5000, seed=5)
    at["opacity"][17] = np.nan  # a part without opacity (SplatStore fills NaN)
    lod = PointLOD.build(p, splat_radius(at["scale"]), 4096)
    for lv, got in zip(lod.levels, splat_levels(lod, p, at), strict=True):
        first = np.arange(5000) if lv.first is None else lv.first
        assert np.flatnonzero(np.isnan(got["opacity"])).tolist() == \
            [np.searchsorted(first, np.flatnonzero(lod.order == 17)[0], "right") - 1]


@pytest.mark.serial
def test_speed():
    p, at = splats(400_000, seed=4)
    lod = PointLOD.build(p, splat_radius(at["scale"]))
    splat_levels(lod, p, at)
    t = time.perf_counter()
    splat_levels(lod, p, at)
    fast = time.perf_counter() - t
    check_speed(fast < 0.5, f"splat levels of 400k splats took {fast:.2f} s (gate 0.5 s)")
