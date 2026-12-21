# SPDX-License-Identifier: GPL-3.0-or-later
"""Surface heat of models for the Heatmap view (docs/plans/sim-heat-map.md): thermal.py is numpy only."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orrunfx import thermal as T  # noqa: E402
from orrunfx_testing import assert_fast  # noqa: E402


def fire_volume(hot: float = 700.0, voxel: float = 0.1):
    """One leaf (8^3 voxels) whose x < 4 half is ``hot`` K above ambient, the other half ambient."""
    temp = np.zeros((1, 8, 8, 8), np.float32)
    temp[0, :4] = hot
    return {"tiles": np.zeros((1, 3), np.int32), "voxel_size": voxel, "translation": (0.0, 0.0, 0.0),
            "ambient": T.AMBIENT, "temperature": temp}


def test_gas_lookup_reads_the_right_voxel_and_zero_outside():
    g = T.GasLookup.from_volume(fire_volume())
    p = np.array([[0.1, 0.3, 0.3], [0.7, 0.3, 0.3], [5.0, 5.0, 5.0], [-1.0, 0, 0]])
    assert np.allclose(g.at(p), [700.0, 0.0, 0.0, 0.0])
    assert T.GasLookup.from_volume(None) is None
    assert T.GasLookup.from_volume({"tiles": np.zeros((0, 3)), "temperature": None}) is None


def test_sample_relaxes_to_gas_without_overshoot():
    g = T.GasLookup.from_volume(fire_volume())
    st = T.ThermalState()
    pts = np.array([[0.1, 0.3, 0.3]], np.float32)
    st.step(0.0, {"b": ("rigid", pts)}, g)
    last = T.AMBIENT
    for k in range(1, 800):
        t = st.step(k * 0.5, {"b": ("rigid", pts)}, g)["b"][1][0]
        assert last - 1e-3 <= t <= T.AMBIENT + 700.0 + 1e-3  # monotone, never past the gas
        last = t
    assert abs(last - (T.AMBIENT + 700.0)) < 0.01 * 700.0  # within 1% after many time constants


def test_cold_gas_cools_and_far_models_stay_at_ambient():
    g = T.GasLookup.from_volume(fire_volume(hot=-60.0))
    st = T.ThermalState()
    near, far = np.array([[0.1, 0.3, 0.3]], np.float32), np.array([[0.7, 0.3, 0.3]], np.float32)
    for k in range(200):
        out = st.step(k * 0.5, {"n": ("cloth", near), "f": ("cloth", far)}, g)
    assert out["n"][1][0] < T.AMBIENT - 30.0
    assert out["f"][1][0] == np.float32(T.AMBIENT)


def test_box_is_hotter_on_the_fire_side():
    g = T.GasLookup.from_volume(fire_volume())
    pts = T.box_samples((0.45, 0.3, 0.3), (0, 0, 0, 1), (0.05, 0.05, 0.05))
    assert pts.shape == (150, 3) and np.allclose(pts.min(0), [0.4, 0.25, 0.25]) and np.allclose(pts.max(0), [0.5, 0.35, 0.35])
    st = T.ThermalState()
    for k in range(60):
        out = st.step(k * 0.5, {"b": ("rigid", pts)}, g)
    p, t = out["b"]
    assert t[p[:, 0] < 0.42].mean() > t[p[:, 0] > 0.48].mean() + 100.0  # the face towards the fire is much hotter
    assert t[p[:, 0] > 0.48].mean() < T.AMBIENT + 5.0


def test_hot_liquid_heats_what_it_touches_and_scrubbing_resets():
    st = T.ThermalState()
    pts = np.array([[0.0, 0.0, 0.0], [5.0, 0, 0]], np.float32)
    liquid = (np.array([[0.0, 0.0, 0.01]]), np.array([1500.0]), 0.05)
    for k in range(40):
        out = st.step(float(k), {"m": ("rigid", pts)}, None, liquid)
    t = out["m"][1]
    assert t[0] > 1400.0 and t[1] == np.float32(T.AMBIENT)
    out = st.step(0.0, {"m": ("rigid", pts)}, None)  # time went backwards: start again from ambient
    assert np.allclose(out["m"][1], T.AMBIENT)


def test_vertex_values_nearest_and_identity():
    s = np.array([[0, 0, 0], [1, 0, 0]], np.float32)
    v = np.array([10.0, 20.0], np.float32)
    assert np.array_equal(T.vertex_values(s, s, v), v)
    assert np.array_equal(T.vertex_values(np.array([[0.2, 0, 0], [0.9, 0, 0]], np.float32), s, v), v)


def test_thin_keeps_the_same_points():
    p = np.arange(30, dtype=np.float32).reshape(10, 3)
    assert len(T.thin(p, 4)) == 4 and np.array_equal(T.thin(p, 4), T.thin(p, 4))


def test_step_is_fast_for_20k_samples():
    g = T.GasLookup.from_volume(fire_volume())
    pts = np.random.default_rng(0).random((T.MAX_SAMPLES, 3)).astype(np.float32)
    st = T.ThermalState()
    st.step(0.0, {"c": ("character", pts)}, g)
    t0 = time.perf_counter()
    st.step(0.04, {"c": ("character", pts)}, g)
    assert_fast(time.perf_counter() - t0, 0.25, "a 20k-sample thermal step")


def test_snapshot_carries_model_temperatures_next_to_a_fire():
    """snapshot._thermal: a box beside hot gas gets samples and temperatures; no heat source, nothing is made."""
    import types

    import pytest

    pytest.importorskip("warp")
    from orrunfx.core import snapshot as S

    box = types.SimpleNamespace(name="crate", half_extents=(0.05, 0.05, 0.05))
    engine = types.SimpleNamespace(scene=types.SimpleNamespace(rigid_boxes=[box]))
    sim = types.SimpleNamespace(solvers={})
    snap = S.Snapshot(1, 0.0, bodies=np.array([[0.45, 0.3, 0.3, 0, 0, 0, 1.0]]), gas_volume=fire_volume(),
                      gas_points=np.array([[0.1, 0.3, 0.3], [0.7, 0.3, 0.3]], np.float32))
    for k in range(120):
        snap.time = 0.5 * k
        S._thermal(engine, snap, sim, False)
    pts, t = snap.thermal["rigid:crate"]
    assert len(pts) == len(t) == 150 and t.max() > T.AMBIENT + 100.0 and t.min() < T.AMBIENT + 5.0
    assert np.allclose(snap.gas_temp, [T.AMBIENT + 700.0, T.AMBIENT])
    cold = S.Snapshot(1, 0.0, bodies=snap.bodies)
    S._thermal(engine, cold, sim, False)
    assert cold.thermal == {} and "_thermal_state" not in engine.__dict__
