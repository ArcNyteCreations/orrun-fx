# SPDX-License-Identifier: GPL-3.0-or-later
"""Gamma phase 7: the view modes Wire, X-ray, Heatmap and Color (view_modes.py), and the Rendered hook.

A mode is on the right leg and in the Z menu only because it draws in both the GPU and the software viewport
(goldens: tests/golden test_view_mode_still_frame, test_gpu_view_mode_still_frame). Its colours never look
like the chrome's signal cyan or latch amber, in either appearance."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app import theme as T  # noqa: E402
from orrunfx.app import view_modes as VM  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_ramp_is_viridis_and_the_shader_has_the_same_stops():
    assert np.allclose(VM.ramp(0), VM.VIRIDIS[0]) and np.allclose(VM.ramp(1), VM.VIRIDIS[-1])
    assert np.allclose(VM.ramp([-1, 2]), [VM.VIRIDIS[0], VM.VIRIDIS[-1]])  # clamped
    lum = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in VM.ramp(np.linspace(0, 1, 50))]
    assert all(b > a for a, b in zip(lum, lum[1:], strict=False))  # lightness only rises: readable in grey too
    src = VM.ramp_glsl()
    assert src.count("vec3(") == len(VM.VIRIDIS) and "heat_ramp" in src


@pytest.mark.parametrize("appearance", ["dark", "light"])
def test_no_view_mode_colour_looks_like_signal_cyan_or_latch_amber(appearance):
    tokens = T.build_tokens("stage", appearance=appearance)
    colours = [VM.ramp(t) for t in np.linspace(0, 1, 41)]
    colours += [np.array(VM.object_colour(k, i, by, tokens)) for k in VM.SOLVER_TOKEN for i in range(12)
                for by in VM.COLOR_BY]
    colours += [np.array(VM.wire_colour(tokens)), np.array(VM.nodata_colour(tokens))]
    worst = min(VM.signal_distance(c, tokens) for c in colours)
    assert worst >= VM.MIN_DISTANCE - 1e-6, worst


def test_color_by_object_tells_neighbours_apart_and_by_solver_does_not():
    shades = [VM.object_colour("rigid", i) for i in range(8)]
    assert min(VM.distance(a, b) for i, a in enumerate(shades) for b in shades[i + 1:]) > 0.04
    assert len({VM.object_colour("rigid", i, "solver") for i in range(8)}) == 1


def test_heat_values_and_range_come_from_the_frame():
    from orrunfx.app.snapshot import Snapshot

    speeds = np.r_[np.linspace(0, 2, 99), 50.0]  # one runaway particle
    flow = {"cell": 0.1, "cells": np.arange(300).reshape(100, 3), "velocity": np.c_[speeds, np.zeros((100, 2))]}
    snap = Snapshot(0, 0.0, liquid_surfaces={"water": None}, flows={"water": flow, "sand": flow}, gas_points=np.zeros((4, 3)),
                    gas_density=np.array([0.1, 0.2, 0.3, 0.4]), gas_heat=np.array([0, 0.5, 1, 1]))
    v = VM.heat_values(snap, "speed")
    assert set(v) == {"particles"}
    lo, hi = VM.heat_range(v)
    assert lo == 0 and 2 <= hi < 50  # the 99th percentile: one outlier does not flatten the ramp
    assert set(VM.heat_values(snap, "heat")) == {"gas"} and set(VM.heat_values(snap, "smoke")) == {"gas"}
    assert VM.heat_range(VM.heat_values(Snapshot(0, 0.0), "heat")) is None
    hot = Snapshot(0, 0.0, temps=np.array([800.0, 300.0]), gas_temp=np.array([1000.0]),
                   thermal={"rigid:a": (np.zeros((2, 3)), np.array([293.15, 573.15]))})
    t = VM.heat_values(hot, "temperature")
    assert set(t) == {"particles", "gas", "model:rigid:a"} and np.allclose(t["model:rigid:a"], [20.0, 300.0])
    assert VM.heat_range(VM.heat_values(Snapshot(0, 0.0), "temperature")) is None


def test_software_viewport_draws_every_mode_and_keeps_options(app):
    from orrunfx.app.viewport import Viewport

    vp = Viewport()
    try:
        for m in VM.MODES:
            vp.set_shading(m)
            assert vp.shading == m
            vp.grab()
        vp.set_heat("heat")
        vp.set_color_by("solver")
        assert (vp.heat_quantity, vp.color_by) == ("heat", "solver")
        with pytest.raises(ValueError):
            vp.set_heat("pressure")  # not sent by the solvers yet
    finally:
        vp.deleteLater()


class _FakeRenderer:
    def __init__(self):
        self.calls = []

    def start(self, viewport):
        self.calls.append("start")

    def stop(self, viewport):
        self.calls.append("stop")


@pytest.fixture(autouse=True)
def _no_renderer():
    """Start each test with no renderer registered (a Vulkan main window elsewhere registers Rendered)."""
    before = VM.renderer()
    VM.register_renderer(None)
    yield
    VM.register_renderer(before)


def test_rendered_is_offered_only_once_orrun_render_registers(app):
    from orrunfx.app.main_window import SHADINGS, shadings
    from orrunfx.app.viewport import Viewport

    assert "rendered" not in [k for k, *_ in shadings()]
    vp = Viewport()
    try:
        with pytest.raises(ValueError):
            vp.set_shading("rendered")
        r = _FakeRenderer()
        VM.register_renderer(r)
        assert [k for k, *_ in shadings()][-1] == "rendered"
        vp.set_shading("rendered")
        vp.set_shading("solid")
        assert r.calls == ["start", "stop"]
    finally:
        VM.register_renderer(None)
        vp.deleteLater()
    # the two lists agree: every leg mode is one the viewports know
    assert [k for k, *_ in SHADINGS] + ["rendered"] == list(Viewport.SHADINGS)


def test_leg_z_menu_and_heat_scale_in_the_stage_window(app):
    """One window (the container can't tear down several in one process): the leg has a button and a folded
    icon per mode and still fits at 1366 x 768, the Z menu has the options, the heat scale shows only in Heatmap."""
    from orrunfx.app.icons import available
    from orrunfx.app.main_window import SHADINGS, MainWindow

    win = MainWindow(layout="stage")
    VM.register_renderer(None)  # the Vulkan view registers Rendered; this test adds it below itself
    win.show()
    app.processEvents()
    try:
        win.resize(1366, 768)
        for _ in range(5):
            app.processEvents()
        st = win.stage
        assert list(st.view_buttons) == [k for k, *_ in SHADINGS]
        assert all(b.glyph in available() for b in st.view_buttons.values())
        assert all(b.toolTip() and b.accessibleName() for b in st.view_buttons.values())
        assert not st.hud_right.geometry().intersects(st.main_l.leg.geometry())
        assert not st.heat_scale.isVisible()
        st.view_buttons["heatmap"].click()
        app.processEvents()
        assert win.viewport.shading == "heatmap" and st.heat_scale.isVisible()
        win.set_heat("smoke")
        assert win.viewport.heat_quantity == "smoke" and st.heat_scale.word == "Smoke"
        labels = [a.text() for a in win.shading_menu().actions()]
        assert "Heatmap Options" in labels and "Color Options" in labels
        win.set_color_by("solver")
        assert win.viewport.shading == "color" and not st.heat_scale.isVisible()
        assert st.heat_scale in st.focus_order() or st.heat_scale.isHidden()
        VM.register_renderer(_FakeRenderer())  # Orrastra Render arriving after the window: the leg gains Rendered
        try:
            assert list(st.view_buttons)[-1] == "rendered"
            st.view_buttons["rendered"].click()
            assert win.viewport.shading == "rendered"
        finally:
            VM.register_renderer(None)
        assert "rendered" not in st.view_buttons and win.viewport.shading == "lit"
        win.resize(1920, 1080)
        for _ in range(5):
            app.processEvents()
        assert all(b.isVisible() for b in st.view_buttons.values())
    finally:
        win.close()
        T.use_theme("classic")
