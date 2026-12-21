"""Build the portable handoff bundle ORRUN_FX_HANDOFF.md.

Usage: python scripts/handoff_bundle.py [OUT]   (default: ORRUN_FX_HANDOFF.md in the repo root, not committed)

Concatenates START_HERE, STATE, ARCHIVE and docs/handoff/memory/*.md (INDEX first) so one file can be pasted into a
project that has no repo access. Also fails if the text mentions things that must stay out of the handoff.
"""
from __future__ import annotations

import datetime as dt
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "docs" / "handoff"
FORBIDDEN = re.compile(r"cmsg_|claude\.ai/artifact|@gmail|femfatal|\.cc4|C:\\Users", re.I)


def build() -> str:
    parts = [f"# Orrun FX portable handoff bundle ({dt.date.today().isoformat()})\n",
             "Built by `scripts/handoff_bundle.py` from docs/handoff/. Order: START_HERE, STATE, ARCHIVE, memory notes.\n"]
    files = [H / "START_HERE.md", H / "STATE.md", H / "ARCHIVE.md", H / "memory" / "INDEX.md"]
    files += sorted(p for p in (H / "memory").glob("*.md") if p.name != "INDEX.md")
    for p in files:
        parts.append(f"\n\n<!-- {p.relative_to(ROOT).as_posix()} -->\n" + p.read_text(encoding="utf-8").strip() + "\n")
    return "".join(parts)


def main() -> int:
    text = build()
    bad = sorted({m.group(0) for m in FORBIDDEN.finditer(text)})
    if bad:
        print("forbidden text in handoff:", bad)
        return 1
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "ORRUN_FX_HANDOFF.md"
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text) // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
