# SPDX-License-Identifier: GPL-3.0-or-later
"""The gas looks agree everywhere they are drawn: the viewport and Rendered (orrunrender.volume.GAS_LOOKS) and the
Blender export (render/blender_pyro.py, which runs inside Blender with bpy alone and keeps its own copy)."""

import ast
from pathlib import Path

import pytest


def test_blender_export_uses_the_same_looks_as_the_app():
    volume = pytest.importorskip("orrunrender.volume")
    src = Path(__file__).parents[2] / "src" / "orrunfx" / "render" / "blender_pyro.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    looks = next(ast.literal_eval(n.value) for n in tree.body
                 if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "LOOKS" for t in n.targets))
    assert looks == volume.GAS_LOOKS


def test_soot_glows_the_same_everywhere():
    """The Blender export's and the fire gates' copies of the soot constants are the renderers'."""
    volume = pytest.importorskip("orrunrender.volume")
    src = Path(__file__).parents[2] / "src" / "orrunfx" / "render" / "blender_pyro.py"
    names = next([e.id for e in n.targets[0].elts] and dict(zip([e.id for e in n.targets[0].elts], ast.literal_eval(n.value)))
                 for n in ast.parse(src.read_text(encoding="utf-8")).body
                 if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Tuple) and n.targets[0].elts[0].id == "SOOT_K")
    for k in ("SOOT_K", "SOOT_WHITE_K", "FIRE_EXPOSURE"):
        assert names[k] == getattr(volume, k), k
    gate = pytest.importorskip("orrunfx.gas.fire_gate")
    assert (gate.SOOT_K, gate.LUM_K) == (names["SOOT_K"], names["LUM_K"])
    view = pytest.importorskip("orrunfx.app.vk.gas_volume")
    assert view.FIRE_EXPOSURE == volume.FIRE_EXPOSURE
