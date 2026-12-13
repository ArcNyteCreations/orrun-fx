"""Shorten command output for coding agents, keeping everything that matters.

Reads stdin, saves the full text to a log file, and prints: the first lines, every line
that looks like a failure or warning (with a little context), and the last lines.
Short output passes through unchanged. Used by trim_bash.py; see docs/AGENT_WORKFLOW.md.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
import time

HEAD = 15
TAIL = 60
MAX_HITS = 120
KEEP_IF_SHORTER = 150
INTERESTING = re.compile(
    r"(FAIL|ERROR|Error|error\[|Traceback|AssertionError|assert |panicked|"
    r"warning title=|::error|::warning|Exception|SyntaxError|ImportError|"
    r"ModuleNotFoundError|exit code|Killed|Timeout|TIMEOUT|short test summary|"
    r"^E\s|^>\s|passed|failed)"
)


def trim(lines: list[str]) -> tuple[list[str], int]:
    if len(lines) <= KEEP_IF_SHORTER:
        return lines, 0
    keep: set[int] = set(range(HEAD)) | set(range(len(lines) - TAIL, len(lines)))
    hits = 0
    for i, line in enumerate(lines):
        if hits >= MAX_HITS:
            break
        if INTERESTING.search(line) and i not in keep:
            keep.update(range(max(0, i - 2), min(len(lines), i + 3)))
            hits += 1
    out: list[str] = []
    last = -1
    for i in sorted(keep):
        if i != last + 1:
            out.append(f"... [{i - last - 1} lines cut] ...")
        out.append(lines[i])
        last = i
    return out, len(lines) - len(keep)


def main() -> int:
    text = sys.stdin.read()
    lines = text.splitlines()
    out, cut = trim(lines)
    if cut:
        log_dir = os.path.join(tempfile.gettempdir(), "orrunfx-agent-logs")
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}.log")
        with open(path, "w", encoding="utf-8", errors="replace") as fh:
            fh.write(text)
        out.append(f"[trimmed {cut} of {len(lines)} lines; full log: {path} (grep it, or add #full to the command)]")
    sys.stdout.write("\n".join(out) + ("\n" if out else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
