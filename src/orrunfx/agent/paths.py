# SPDX-License-Identifier: GPL-3.0-or-later
"""Where an agent may read and write files (review 2026-12-13, SEC-11).

Agent calls reach every command, and many take a file or folder. Without a limit, a confused or prompt-injected
agent could have the app write a scene over ``~/.ssh/authorized_keys``, a shell start-up file or a Windows Startup
folder. Agents are refused paths through hidden folders or files (``.ssh``, ``.config``, ``.bashrc``...), the
system's own folders, and the Windows AppData tree; everything else (project folders, Documents, temp) stays open,
so the same tools keep working. The artist's own clicks are not checked here: this runs only on agent calls
(the MCP server's tools and the app's live link).
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path, PurePath
from typing import Any

# argument names that carry a file or folder (every command's signature, 2026-12-13)
PATH_ARGS = frozenset({"path", "folder", "cache_path", "data_dir", "frames_file", "out", "out_dir", "out_json",
                       "out_obj", "out_png", "out_spec", "output", "save_dir", "user_file"})
_SYSTEM = ("/etc", "/bin", "/sbin", "/usr", "/boot", "/lib", "/lib64", "/proc", "/sys", "/dev", "/var/spool",
           "/Library", "/System")
_WINDOWS = ("windows", "program files", "program files (x86)", "programdata", "appdata")


class AgentPathError(ValueError):
    pass


def refusal(value: Any) -> str | None:
    """Why an agent may not use this path, or None when it may."""
    if not isinstance(value, str | os.PathLike) or not str(value).strip():
        return None
    p = Path(os.path.expandvars(os.path.expanduser(str(value))))
    try:
        p = p.resolve(strict=False)  # through symlinks and "..": judge where the file really goes
    except (OSError, RuntimeError):
        return "it can't be resolved"
    try:  # inside the temp folder only hidden folders count (on Windows the temp folder sits under AppData)
        rel = p.relative_to(Path(tempfile.gettempdir()).resolve())
        hidden = next((x for x in rel.parts if x.startswith(".") and x not in (".", "..")), None)
        return f"it goes through the hidden '{hidden}'" if hidden else None
    except ValueError:
        pass
    parts = PurePath(p).parts
    for part in parts[1:]:
        if part.startswith(".") and part not in (".", ".."):
            return f"it goes through the hidden '{part}'"
        if part.lower() in _WINDOWS:
            return f"it is inside the system folder '{part}'"
    s = p.as_posix()
    if any(s == root or s.startswith(root + "/") for root in _SYSTEM):
        return "it is inside a system folder"
    return None


def check_args(name: str, args: dict) -> None:
    """Raise AgentPathError when an agent call names a file or folder agents may not use."""
    for key, value in (args or {}).items():
        if key in PATH_ARGS:
            why = refusal(value)
            if why:
                raise AgentPathError(f"{name}: agents may not use the path {str(value)!r}: {why}. Use a project "
                                     "folder, Documents or a temp folder; the artist can still pick any folder.")
