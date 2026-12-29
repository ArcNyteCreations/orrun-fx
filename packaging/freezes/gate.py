"""Fails when the window stopped for too long: python gate.py OUT/steps.jsonl... --worst SECONDS. Every step over it is named, the
longest first; what caused it is in stalls.jsonl beside it (python rep.py OUT/stalls.jsonl SECONDS).

With FZ_TWICE=1 everything ran twice and only the second round counts: software drawing keeps no compiled programs on disk, so there
the first use of each look is the driver compiling, which a PC with a graphics card has done before it is needed."""
import argparse
import json
import sys

ap = argparse.ArgumentParser()
ap.add_argument("steps", nargs="+")
ap.add_argument("--worst", type=float, required=True)
a = ap.parse_args()
rows = [r for f in a.steps for r in map(json.loads, open(f, encoding="utf-8")) if not r["label"].startswith("first: ")]
if not rows:
    sys.exit("no steps were run")
bad = sorted((r for r in rows if r["worst"] > a.worst or r["timeout"]), key=lambda r: -r["worst"])
for r in sorted(rows, key=lambda r: -r["worst"])[:15]:
    print(f"{r['worst']:7.2f} s  {r['label']}{'  (never finished)' if r['timeout'] else ''}")
if bad:
    sys.exit(f"{len(bad)} of {len(rows)} steps stopped the window for more than {a.worst:g} s (or never finished)")
print(f"{len(rows)} steps, none over {a.worst:g} s")
