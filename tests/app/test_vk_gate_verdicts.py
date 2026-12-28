# SPDX-License-Identifier: GPL-3.0-or-later
"""The vk-viewport gate's verdicts (tests/app/vk_gate.py), checked on the CPU from recorded reports."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("vk_gate", Path(__file__).with_name("vk_gate.py"))
assert _spec is not None and _spec.loader is not None
vk_gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vk_gate)

BUDGET = 0.6


def _report(inline: float, warm: float) -> dict:
    # numbers from run 50097579312 (issue 514): in-frame panels 1.272 ms while another GPU job ran, warm 0.06 ms
    view = {"scene_ms": 2.1, "panels_warm_ms": warm}
    return {
        "present_mode": "swapchain",
        "click": {"ok": True},
        "solid": dict(view),
        "lit": dict(view),
        "rendered": dict(view, panels_inline_ms=inline),
        "film_preview": {"spp": 64},
        "native_windows": {"ok": True, "stray": []},
    }


def test_panels_in_frame_under_contention_only_warns(capsys):
    gates = vk_gate._gates(_report(inline=1.272, warm=0.057), BUDGET)
    assert all(gates.values()), gates
    assert "::warning::vk-viewport: panels in frame 1.272 ms" in capsys.readouterr().out


def test_panels_over_budget_when_composed_warm_fails():
    gates = vk_gate._gates(_report(inline=0.4, warm=0.9), BUDGET)
    assert gates["panels_budget"] is False
    assert all(v for k, v in gates.items() if k != "panels_budget")


def test_a_view_that_errored_is_left_out_of_the_panels_gate():
    rep = _report(inline=0.4, warm=0.05)
    rep["lit"] = {"error": "no device"}
    assert vk_gate._gates(rep, BUDGET)["panels_budget"] is True


def test_a_stray_native_window_fails_the_gate():
    rep = _report(inline=0.4, warm=0.05)
    rep["native_windows"] = {"ok": False, "stray": ["PanelL:stageMainL"]}
    assert vk_gate._gates(rep, BUDGET)["native_windows"] is False
