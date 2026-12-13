"""Stop hook: write this session's token totals to a shared ledger, one JSON file per session.

Where: $ORRUNFX_LEDGER_DIR, else /mnt/project-files/agent-ledger if /mnt/project-files exists
(cloud project threads), else nothing. Report: python .claude/hooks/ledger.py --report [DIR]
See docs/AGENT_WORKFLOW.md.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

FIELDS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


def ledger_dir() -> Path | None:
    env = os.environ.get("ORRUNFX_LEDGER_DIR")
    if env:
        return Path(env)
    if Path("/mnt/project-files").is_dir():
        return Path("/mnt/project-files/agent-ledger")
    return None


def tally(transcript: Path) -> dict:
    tot = {k: 0 for k in FIELDS}
    turns = images = tool_calls = 0
    models: dict[str, int] = {}
    seen: set[str] = set()
    with transcript.open(encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            msg = row.get("message") or {}
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "tool_use":
                        tool_calls += 1
                    inner = block.get("content")
                    if block.get("type") == "image":
                        images += 1
                    elif isinstance(inner, list):
                        images += sum(1 for b in inner if isinstance(b, dict) and b.get("type") == "image")
            usage = msg.get("usage")
            if row.get("type") != "assistant" or not isinstance(usage, dict):
                continue
            mid = msg.get("id") or row.get("uuid") or str(turns)
            if mid in seen:  # one API reply can be split over several transcript rows
                continue
            seen.add(mid)
            turns += 1
            for k in FIELDS:
                tot[k] += int(usage.get(k) or 0)
            model = msg.get("model") or "?"
            models[model] = models.get(model, 0) + 1
    tot["total_tokens"] = sum(tot[k] for k in FIELDS)
    tot.update(api_calls=turns, tool_calls=tool_calls, images=images, models=models)
    return tot


def branch(cwd: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", cwd, "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def record() -> int:
    try:
        data = json.load(sys.stdin)
    except ValueError:
        return 0
    out = ledger_dir()
    path = Path(data.get("transcript_path") or "")
    if out is None or not path.is_file():
        return 0
    cwd = data.get("cwd") or os.getcwd()
    row = {
        "session_id": data.get("session_id"),
        "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "branch": branch(cwd),
        "label": os.environ.get("ORRUNFX_LEDGER_LABEL", ""),
        **tally(path),
    }
    try:
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{row['session_id'] or 'unknown'}.json").write_text(json.dumps(row, indent=1))
    except OSError:
        pass
    return 0


def report(directory: Path) -> int:
    rows = []
    for f in sorted(directory.glob("*.json")):
        try:
            rows.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            continue
    rows.sort(key=lambda r: r.get("total_tokens", 0), reverse=True)
    print(f"{'tokens':>12} {'cache%':>6} {'calls':>6} {'imgs':>5}  branch / label")
    for r in rows:
        tot = r.get("total_tokens", 0) or 1
        cache = 100 * r.get("cache_read_input_tokens", 0) / tot
        print(f"{r.get('total_tokens', 0):>12,} {cache:>5.0f}% {r.get('api_calls', 0):>6} {r.get('images', 0):>5}"
              f"  {r.get('branch', '')} {r.get('label', '')}")
    print(f"{sum(r.get('total_tokens', 0) for r in rows):>12,} total over {len(rows)} sessions")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--report":
        d = Path(sys.argv[2]) if len(sys.argv) > 2 else ledger_dir()
        sys.exit(report(d) if d else 1)
    sys.exit(record())
