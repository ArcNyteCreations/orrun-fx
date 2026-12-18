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
