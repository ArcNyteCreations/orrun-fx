# SPDX-License-Identifier: GPL-3.0-or-later
"""Fuzz the command API: random, extreme and malformed arguments to every command.

Contract: a command either succeeds or raises CommandError with a message. It
never raises anything else, and a refused command changes nothing.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from datetime import timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from orrunfx_strategies import SIM_RUNNING, assert_scene_valid, command_call

from orrunfx_testing import examples
from orrunfx.components import fetch
from orrunfx.core.commands import CommandError, Engine, InternalError


@pytest.fixture(autouse=True, scope="module")
def _offline():
    """No command here reaches the internet: a slow site held one example for three minutes (ui-stress, 2026-12-27)."""
    def refused(*_a, **_k):
        raise urllib.error.URLError("no internet in this test")

    with pytest.MonkeyPatch.context() as m:
        m.setattr(urllib.request, "urlopen", refused)
        m.setattr(fetch, "_sleep", lambda *_a: None)  # its waits between tries
        yield


def _fresh(preset: str | None) -> Engine:
    e = Engine()
    e.set_settings(device="cpu")
    if preset:
        e.new_scene(preset, spacing=0.1, device="cpu")
    return e


# deadline: one example (a scene and up to six calls) is well under a second; one that runs for minutes fails
# here with its arguments printed, instead of the whole test hitting the 10-minute limit with no trace (the
# Windows queue runs of 2026-12-16, "worker crashed")
@settings(max_examples=examples(400), deadline=timedelta(seconds=60))
@given(preset=st.sampled_from([None, "fluid_tank_gate", "heavy_splash"]), data=st.data())
def test_any_command_with_any_arguments(preset, data):
    e = _fresh(preset)
    for _ in range(data.draw(st.integers(1, 6))):
        name, kw = data.draw(command_call(e, allow_files=False), label="call")
        if name in SIM_RUNNING and e.sim is None:
            continue  # simulation runs are fuzzed separately (slow)
        before, history = e.scene.to_dict(), e.get_history()
        try:
            getattr(e, name)(**kw)
        except CommandError as err:
            assert not isinstance(err, InternalError), f"{name} crashed: {err}"
            assert str(err), "an error needs a message"
            assert e.scene.to_dict() == before, f"refused {name} changed the scene"
            assert e.get_history() == history, f"refused {name} left an undo step"
        assert_scene_valid(e)


def test_render_final_without_orrun_render_is_a_plain_error(monkeypatch):
    """Found by the fuzz above on a machine without the renderer package: it crashed with ModuleNotFoundError."""
    import importlib.util

    find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "orrunrender" else find(n, *a))
    with pytest.raises(CommandError, match="orrunrender"):
        Engine().render_final()
