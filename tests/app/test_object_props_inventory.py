# SPDX-License-Identifier: GPL-3.0-or-later
"""The Blender inventory diff (docs/BLENDER_OBJECT_PROPS.md) lists every Blender property the object settings
schema answers, so the doc never drifts from the code (bible v3 section 6)."""

from pathlib import Path

from orrunfx.scene import object_props as OP

DOC = Path(__file__).resolve().parents[2] / "docs" / "BLENDER_OBJECT_PROPS.md"


def test_every_schema_setting_is_in_the_inventory():
    text = DOC.read_text(encoding="utf-8")
    for p in OP.COMMON:
        assert f"`{p.blender}`" in text, p.blender
        assert f"(`{p.key}`" in text, p.key
