# SPDX-License-Identifier: GPL-3.0-or-later
"""orrunfx-skill: print the agent skill or install it where agents look for skills.

    orrunfx-skill print                 the whole SKILL.md
    orrunfx-skill install               into Claude's and Hermes' user skill folders (Hermes: $HERMES_HOME,
                                        else %LOCALAPPDATA%\\hermes on Windows, else ~/.hermes)
    orrunfx-skill install --dir PATH    into PATH/orrastra/ (SKILL.md, and playbook.md beside it)
    orrunfx-skill playbook              the field playbook: how to model for film, with a worked example
    orrunfx-skill mcp-config [--hermes] the MCP server entry to paste into a client's config
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from . import NAME, OLD_NAME, playbook_md, skill_md

def _windows() -> bool:
    return sys.platform == "win32"


def hermes_home() -> Path:
    """Where Hermes Agent keeps its config and skills: $HERMES_HOME, else %LOCALAPPDATA%\\hermes on Windows
    (found on a real install), else ~/.hermes."""
    if os.environ.get("HERMES_HOME"):
        return Path(os.environ["HERMES_HOME"])
    if _windows() and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "hermes"
    return Path.home() / ".hermes"


def targets() -> dict[str, Path]:
    return {"claude": Path.home() / ".claude" / "skills", "hermes": hermes_home() / "skills"}


AGENTS = ("claude", "hermes")


def _remove_old(folder: Path) -> None:
    """Take away the skill an older version installed under the app's old name, so agents don't load both. Only the file
    we wrote goes; the folder stays if anything else is in it."""
    f = folder / "SKILL.md"
    if f.is_file() and f.read_text(encoding="utf-8", errors="replace").startswith(f"---\nname: {OLD_NAME}\n"):
        f.unlink()
        if not any(folder.iterdir()):
            folder.rmdir()


def install(dirs: list[Path]) -> list[Path]:
    written = []
    for d in dirs:
        path = d / NAME / "SKILL.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(skill_md(), encoding="utf-8")
        (path.parent / "playbook.md").write_text(playbook_md(), encoding="utf-8")
        written.append(path)
        _remove_old(d / OLD_NAME)
    return written


def server_entry(code_mode: bool = False) -> dict:
    """How an MCP client starts the server here: the installed app's console helper (orrunfx-mcp.exe beside
    orrunfx.exe), the orrunfx-mcp script, or this Python. ``code_mode`` adds --code-mode."""
    extra = ["--code-mode"] if code_mode else []
    if getattr(sys, "frozen", False):  # the installed app: orrunfx.exe is windowed, its console twin serves MCP
        exe = Path(sys.executable).with_name("orrunfx-mcp.exe" if _windows() else "orrunfx-mcp")
        return {"command": str(exe), "args": extra}
    exe = shutil.which("orrunfx-mcp")
    if exe:
        return {"command": Path(exe).as_posix(), "args": extra}
    return {"command": Path(sys.executable).as_posix(), "args": ["-m", "orrunfx.mcp", *extra]}


def mcp_config(code_mode: bool = False) -> dict:
    """Claude Desktop / Claude Code style JSON."""
    return {"mcpServers": {"orrastra": server_entry(code_mode)}}


def claude_code_command(code_mode: bool = False) -> str:
    """The `claude mcp add` line for Claude Code."""
    e = server_entry(code_mode)
    parts = [e["command"], *e["args"]]
    return "claude mcp add orrastra -- " + " ".join(f'"{x}"' if " " in x else x for x in parts)


def hermes_config(code_mode: bool = False) -> str:
    """The block to put under ``mcp_servers:`` in Hermes' config.yaml. A long step can take a while on the
    CPU, so the tool timeout is generous."""
    e = server_entry(code_mode)
    args = ", ".join(json.dumps(a) for a in e["args"])
    return ("mcp_servers:\n"
            "  orrastra:\n"
            f"    command: {json.dumps(e['command'])}\n"
            f"    args: [{args}]\n"
            "    timeout: 600\n"
            "    connect_timeout: 120\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="orrunfx-skill", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("print")
    sub.add_parser("playbook")
    i = sub.add_parser("install")
    i.add_argument("--dir", type=Path, action="append", help="skills folder (repeatable)")
    i.add_argument("--only", choices=AGENTS, action="append", help="install for these agents only")
    c = sub.add_parser("mcp-config")
    c.add_argument("--hermes", action="store_true", help=f"YAML for Hermes ({hermes_home() / 'config.yaml'})")
    c.add_argument("--claude-code", action="store_true", help="the `claude mcp add` command line")
    c.add_argument("--code-mode", action="store_true", help="serve code mode (search_api, api_docs, run_script)")
    a = p.parse_args(argv)
    if a.cmd == "print":
        sys.stdout.write(skill_md())
    elif a.cmd == "playbook":
        sys.stdout.write(playbook_md())
    elif a.cmd == "mcp-config":
        if a.hermes:
            print(hermes_config(a.code_mode), end="")
        elif a.claude_code:
            print(claude_code_command(a.code_mode))
        else:
            print(json.dumps(mcp_config(a.code_mode), indent=2))
        print(f"(take out an older {OLD_NAME!r} entry, or the tools load twice)", file=sys.stderr)
    else:
        t = targets()
        dirs = a.dir or [t[k] for k in (a.only or AGENTS)]
        for path in install(dirs):
            print(f"installed {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
