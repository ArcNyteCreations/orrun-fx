# SPDX-License-Identifier: GPL-3.0-or-later
"""The command API is frozen within a major version (core/api.py, docs/UPGRADE_PATH.md "Promises" 3).

Compares every command in COMMANDS with tests/data/api/commands.json: a command or an argument that
disappears, or an argument that becomes required, fails unless API_VERSION's major number moved (and the
snapshot was refreshed with it). New commands and new optional arguments pass; record them at a minor bump:

    python tests/agent/test_api_freeze.py --update      # then bump API_VERSION's minor number
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

SNAPSHOT = Path(__file__).resolve().parents[1] / "data" / "api" / "commands.json"


def current() -> dict:
    from orrunfx.core.api import API_VERSION
    from orrunfx.core.commands import COMMANDS, Engine

    cmds = {}
    for name in COMMANDS:
        sig = inspect.signature(getattr(Engine, name))
        args = {}
        for p in list(sig.parameters.values())[1:]:  # not self
            if p.kind is p.VAR_KEYWORD:
                args["**"] = "optional"
            elif p.kind is not p.VAR_POSITIONAL:
                args[p.name] = "required" if p.default is p.empty else "optional"
        cmds[name] = args
    return {"api": API_VERSION, "commands": cmds}


def test_no_command_or_argument_disappears_within_a_major_version():
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    now = current()
    if now["api"].split(".")[0] != snap["api"].split(".")[0]:
        return  # a new major version may break; the snapshot is refreshed with it
    from orrunfx.core.api import DEPRECATED

    broken = []
    for name, args in snap["commands"].items():
        if name not in now["commands"]:
            broken.append(f"{name}: removed (deprecate it first: core/api.py DEPRECATED)")
            continue
        for arg, how in args.items():
            got = now["commands"][name].get(arg)
            if got is None:
                broken.append(f"{name}({arg}): argument removed or renamed")
            elif how == "optional" and got == "required":
                broken.append(f"{name}({arg}): argument became required")
        for arg, how in now["commands"][name].items():
            if arg not in args and how == "required":
                broken.append(f"{name}({arg}): new required argument (make it optional)")
    assert not broken, "command API changed within major version " + now["api"] + ":\n  " + "\n  ".join(broken)
    for name, d in DEPRECATED.items():
        assert name in now["commands"] and set(d) == {"since", "use", "removed_in"}, name


def test_the_snapshot_matches_the_api_major_version():
    """New commands and optional arguments need no snapshot change (they break nobody); refresh it at each
    minor bump so the floor rises."""
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert snap["api"].split(".")[0] == current()["api"].split(".")[0], "new API major version: refresh the snapshot"


def test_api_info_reports_the_versions():
    from orrunfx import __version__
    from orrunfx.core.api import API_VERSION
    from orrunfx.core.commands import Engine
    from orrunfx.scene.fileformat import FORMAT_VERSION

    info = Engine().api_info()
    assert info["app"] == __version__ and info["api"] == API_VERSION and info["scene_format"] == FORMAT_VERSION
    assert info["deprecated"] == {} or all("use" in d for d in info["deprecated"].values())


def test_a_deprecated_tool_says_what_replaces_it(monkeypatch):
    from orrunfx.agent import reference
    from orrunfx.core import api

    monkeypatch.setitem(api.DEPRECATED, "list_presets", {"since": "0.2.0", "use": "describe_presets",
                                                         "removed_in": "0.4.0"})
    ref = reference()
    assert "## Deprecated tools" in ref and "use describe_presets instead" in ref
    import asyncio

    from orrunfx.mcp.server import create_server

    tools = {t.name: t for t in asyncio.run(create_server(groups=["scene"]).list_tools())}
    assert tools["list_presets"].description.startswith("DEPRECATED since orrun-fx 0.2.0")
    assert not tools["describe_presets"].description.startswith("DEPRECATED")


if __name__ == "__main__" and sys.argv[1:] == ["--update"]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(current(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {SNAPSHOT}")
