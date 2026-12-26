# SPDX-License-Identifier: GPL-3.0-or-later
"""Which gas engine a domain runs on: new domains run on the Slang simkit, files saved before format 11 keep the
Warp engine they were made with until their Gas Domain node is upgraded (docs/SCENE_FORMAT.md)."""

from __future__ import annotations


import pytest

from orrunfx.core.commands import Engine



def _vulkan_or_skip():
    from orrunfx.core import vulkan_backend

    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan device (hardware or lavapipe)")


def test_new_domains_run_on_simkit():
    e = Engine()
    e.create_object(kind="gas_domain", name="air", lo=[0, 0, 0], hi=[1, 1, 1])
    assert [d.engine for d in e.scene.gas_domains] == ["simkit"]
