"""PreToolUse hook: pipe noisy commands (tests, builds, CI logs) through trim_output.py.

The full log is kept on disk and its path is printed, so nothing is lost; the agent only
reads failures, the summary and the tail. Turn off for one session with
ORRUNFX_AGENT_FULL_OUTPUT=1, or for one command by putting "#full" in it.
See docs/AGENT_WORKFLOW.md.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from pathlib import Path

NOISY = re.compile(
    r"(^|[\s;&|(])("
    r"pytest|python[0-9.]*\s+-m\s+pytest|"
    r"cargo\s+(test|build|clippy|check)|maturin\s+(develop|build)|"
    r"pip[0-9.]*\s+install|python[0-9.]*\s+-m\s+pip\s+install|uv\s+(pip\s+install|sync)|"
    r"npm\s+(ci|install|test|run)|"
    r"gh\s+run\s+view\b[^|]*--log(-failed)?|"
    r"make|cmake\s+--build|ninja"
    r")\b"
)
# Already filtered or deliberately interactive: leave alone.
SKIP = re.compile(r"^\s*(grep|rg|git|echo|cat|sed|ls|find|head|tail)\b|#\s*full\b|trim_output\.py|\|\s*(head|tail|grep|wc|less|jq)\b|(^|[^0-9&>])>>?\s*[^&\s>]")


def wrap(command: str, trimmer: str) -> str | None:
    if not NOISY.search(command) or SKIP.search(command):
        return None
    py = "python"
    return (
        "( set -o pipefail; { "
        + command
        + "\n} 2>&1 | "
        + py
        + " "
        + shlex.quote(trimmer)
        + " )"
    )


def main() -> int:
    if os.environ.get("ORRUNFX_AGENT_FULL_OUTPUT") == "1":
        return 0
    try:
        data = json.load(sys.stdin)
    except ValueError:
        return 0
    tool_input = data.get("tool_input") or {}
    command = tool_input.get("command")
    if not isinstance(command, str) or tool_input.get("run_in_background"):
        return 0
    # forward slashes: the command runs in bash (Git Bash on Windows), where backslashes are escapes
    trimmer = Path(__file__).resolve().with_name("trim_output.py").as_posix()
    new = wrap(command, trimmer)
    if new is None:
        return 0
    updated = dict(tool_input, command=new)
    json.dump(
        {"hookSpecificOutput": {"hookEventName": "PreToolUse", "updatedInput": updated}},
        sys.stdout,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
