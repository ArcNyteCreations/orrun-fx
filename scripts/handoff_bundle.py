"""Build the portable handoff bundle.

Usage: python scripts/handoff_bundle.py [OUTDIR]   (default: repo root, files not committed)

Writes two files:
- ORRUN_FX_HANDOFF.md: the small index (docs/handoff/BUNDLE_INDEX.md), the only file a new session reads first.
- ORRUN_FX_HANDOFF_FULL.md: START_HERE, STATE, ARCHIVE and docs/handoff/memory/*.md in one file (archive, ~60k tokens).
Fails if the text mentions things that must stay out of the handoff.
"""
from __future__ import annotations

import datetime as dt
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "docs" / "handoff"
FORBIDDEN = re.compile(r"cmsg_|claude\.ai/artifact|@gmail|femfatal|\.cc4|C:\\Users", re.I)


def build_full() -> str:
    parts = [f"# Orrun FX portable handoff bundle, FULL ({dt.date.today().isoformat()})\n",
             "Archive copy. A new session reads ORRUN_FX_HANDOFF.md (the index) first. Order: START_HERE, STATE, ARCHIVE, memory notes.\n"]
    files = [H / "START_HERE.md", H / "STATE.md", H / "MOVING_DAY.md", H / "ARCHIVE.md", H / "memory" / "INDEX.md"]
    files += sorted(p for p in (H / "memory").glob("*.md") if p.name != "INDEX.md")
    for p in files:
        parts.append(f"\n\n<!-- {p.relative_to(ROOT).as_posix()} -->\n" + p.read_text(encoding="utf-8").strip() + "\n")
    return "".join(parts)


def build_index() -> str:
    return (H / "BUNDLE_INDEX.md").read_text(encoding="utf-8")


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    out.mkdir(parents=True, exist_ok=True)
    for name, text in (("ORRUN_FX_HANDOFF.md", build_index()), ("ORRUN_FX_HANDOFF_FULL.md", build_full())):
        bad = sorted({m.group(0) for m in FORBIDDEN.finditer(text)})
        if bad:
            print(f"forbidden text in {name}:", bad)
            return 1
        (out / name).write_text(text, encoding="utf-8")
        print(f"wrote {out / name} ({len(text) // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
