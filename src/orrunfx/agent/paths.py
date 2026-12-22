# SPDX-License-Identifier: GPL-3.0-or-later
"""Where an agent may read and write files (review 2026-12-13, SEC-11).

Agent calls reach every command, and many take a file or folder. Without a limit, a confused or prompt-injected
agent could have the app write a scene over ``~/.ssh/authorized_keys``, a shell start-up file, a Windows Startup
folder or a macOS LaunchAgent. Agents are refused paths through hidden folders or files (``.ssh``, ``.config``,
``.bashrc``...), the system's own folders, the Windows AppData tree and ``~/Library``; everything else (project
folders, Documents, temp) stays open, so the same tools keep working. The artist's own clicks are not checked:
this runs only on agent calls (the MCP server's tools and the app's live link, extra tools included).

Every text argument that looks like a path is checked (it has a slash or starts with ``~``), and every item of a
list argument, whatever the argument is called: commands name their files many ways (``path``, ``out_png``,
``dry``, ``assembly``...). Free text (expressions, descriptions, notes) is left alone.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path, PurePath
from typing import Any

# arguments that hold free text, never a path ("F/.5" is an expression, not a hidden file)
TEXT_ARGS = frozenset({"expression", "description", "note", "text", "instruct", "help", "label", "new_name",
                       "prompt", "message", "caption", "title", "name"})
# free text of one command only (a script's code is checked call by call inside the script, not as a path)
COMMAND_TEXT_ARGS = {"run_script": frozenset({"code", "label"}), "search_api": frozenset({"query"}),
                     # words about an asset, never opened as files ("CC-BY 4.0 https://...", a link to a site)
                     "library_search": frozenset({"words"}),
                     "library_save": frozenset({"about", "licence", "source"}),
                     "library_edit": frozenset({"about", "licence", "source"})}
_SYSTEM = ("/etc", "/bin", "/sbin", "/usr", "/boot", "/lib", "/lib64", "/proc", "/sys", "/dev", "/var/spool",
           "/private/etc", "/private/var", "/library", "/system")
_WINDOWS = ("windows", "program files", "program files (x86)", "programdata", "appdata")
_FOLD = sys.platform in ("win32", "darwin")  # case-insensitive file systems


class AgentPathError(ValueError):
    pass


def _looks_like_path(s: str) -> bool:
    return "/" in s or "\\" in s or s.startswith("~")


def _hidden(parts) -> str | None:
    return next((x for x in parts if x.startswith(".") and x not in (".", "..")), None)


def refusal(value: Any) -> str | None:
    """Why an agent may not use this path, or None when it may."""
    if not isinstance(value, str | os.PathLike) or not str(value).strip():
        return None
    raw = str(value)
    p = Path(os.path.expanduser(raw))
    if not p.is_absolute():  # judged as written: the folder the app runs from is not the agent's doing
        parts = PurePath(raw).parts
        if ".." in parts:
            return "it climbs out of the working folder with '..'"
        h = _hidden(parts)
        return f"it goes through the hidden '{h}'" if h else None
    try:
        p = p.resolve(strict=False)  # through symlinks and "..": judge where the file really goes
    except (OSError, RuntimeError):
        return "it can't be resolved"
    try:  # inside the temp folder only hidden folders count (on Windows the temp folder sits under AppData)
        rel = p.relative_to(Path(tempfile.gettempdir()).resolve())
        h = _hidden(rel.parts)
        return f"it goes through the hidden '{h}'" if h else None
    except ValueError:
        pass
    h = _hidden(PurePath(p).parts[1:])
    if h:
        return f"it goes through the hidden '{h}'"
    s = p.as_posix().lower() if _FOLD else p.as_posix()
    roots = [r for r in _SYSTEM if _FOLD or r not in ("/library", "/system")] + (["/Library", "/System"] if not _FOLD else [])
    if any(s == r or s.startswith(r + "/") for r in roots):
        return "it is inside a system folder"
    if sys.platform == "win32" and any(part.lower() in _WINDOWS for part in PurePath(p).parts):
        return "it is inside a Windows system or AppData folder"
    lib = (Path.home().resolve().as_posix() + "/Library").lower()
    if sys.platform == "darwin" and (s == lib or s.startswith(lib + "/")):
        return "it is inside ~/Library (where macOS starts programs from)"
    return None


def _values(value: Any):
    if isinstance(value, str | os.PathLike):
        yield value
    elif isinstance(value, list | tuple):
        for v in value:
            yield from _values(v)


def check_args(name: str, args: dict) -> None:
    """Raise AgentPathError when an agent call names a file or folder agents may not use."""
    own = COMMAND_TEXT_ARGS.get(name, frozenset())
    for key, value in (args or {}).items():
        if key in TEXT_ARGS or key in own:
            continue
        for v in _values(value):
            if _looks_like_path(str(v)):
                why = refusal(v)
                if why:
                    raise AgentPathError(f"{name}: agents may not use the path {str(v)!r}: {why}. Use a project "
                                         "folder, Documents or a temp folder; the artist can still pick any folder.")
