# SPDX-License-Identifier: GPL-3.0-or-later
"""The command API as plain Python functions, for trusted scripts in the app's own Python.

    from orrunfx import api
    api.new_scene("fluid_tank_gate", spacing=0.08)
    api.step(24)
    print(api.sim_health()["verdict"])

The names and signatures are exactly those an agent calls inside ``run_script`` (code mode), so a script an agent
wrote runs here unchanged (prefixed with ``api.``, or after ``from orrunfx.api import *``). Calls go to the
orrun-fx app's open scene when the app is running with its live link on, otherwise to a private headless scene;
``use(engine)`` picks one. Unlike run_script there is no sandbox and no single undo step: this is your own
Python, with the same trust as any script you run. ``api.pyi`` beside this file holds the typed stubs (generated
by ``python -m orrunfx.agent.codemode --write``).
"""

from __future__ import annotations

from typing import Any

_ENGINE: Any = None


def use(engine: Any = None, mode: str = "auto") -> Any:
    """Send calls to ``engine`` (an Engine), or to the app's scene / a headless one (mode auto, live, headless)."""
    global _ENGINE
    if engine is None:
        from .mcp.live import AutoEngine

        engine = AutoEngine(mode)
    _ENGINE = engine
    return engine


def engine() -> Any:
    """The engine calls go to (chosen on first use)."""
    return _ENGINE if _ENGINE is not None else use()


def __getattr__(name: str):
    from .core.commands import COMMANDS

    if name == "__all__":  # from orrunfx.api import *
        return [*COMMANDS, "use", "engine"]
    if name not in COMMANDS:
        raise AttributeError(f"orrunfx.api has no command {name!r} (search_api or api_docs find commands)")
    return getattr(engine(), name)


def __dir__() -> list[str]:
    from .core.commands import COMMANDS

    return sorted([*COMMANDS, "use", "engine"])
