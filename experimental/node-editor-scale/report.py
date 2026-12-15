# SPDX-License-Identifier: GPL-3.0-or-later
"""Markdown tables from bench.py's report.json files: shipped vs fixed, per size and zoom level.

    python experimental/node-editor-scale/report.py shipped.json fixed.json > report.md
"""

from __future__ import annotations

import json
import sys

BAR = 16.7  # 60 fps


def cell(z: dict | None, op: str) -> str:
    if not z or "skipped" in z:
        return "skipped"
    s = z[op]
    mark = "" if s["p95"] <= BAR else (" ⚠" if s["median"] <= BAR else " ✗")
    return f"{s['median']:.1f} / {s['p95']:.1f}{mark}"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    reps = [json.load(open(p)) for p in sys.argv[1:]]
    out = []
    for r in reps:
        out.append(f"- **{r['label']}**: Qt platform `{r['platform']}`, {r['os']}, {r['cpu']}, {r['cores']} cores, "
                   f"PySide6 {r['pyside6']}, fixes: {', '.join(r['fixes']) or 'none'}")
    out.append("")
    out.append(f"Frame times in ms, median / p95 of {reps[0]['frames']} frames (event + synchronous repaint). "
               f"⚠ = p95 over {BAR} ms, ✗ = median over {BAR} ms.")
    sizes = sorted({int(s) for r in reps for s in r["sizes"]})
    for n in sizes:
        out.append(f"\n### {n:,} nodes\n")
        hdr = "| level (scale, nodes/wires on screen) | op | " + " | ".join(r["label"] for r in reps) + " |"
        out.append(hdr)
        out.append("|" + "---|" * (2 + len(reps)))
        zs = [r["sizes"].get(str(n), {}).get("zooms", {}) for r in reps]
        for level in ("far_min", "far", "mid", "near"):
            seen = next((z[level] for z in zs if level in z and "scale" in z[level]), None)
            tag = f"{level} ({seen['scale']}, {seen['visible_nodes']}/{seen['visible_wires']})" if seen else level
            for op in ("pan", "zoom", "drag1", "drag200"):
                out.append(f"| {tag} | {op} | " + " | ".join(cell(z.get(level), op) for z in zs) + " |")
                tag = ""
            out.append(f"|  | click (press + release) | " + " | ".join(
                "skipped" if "skipped" in z.get(level, {"skipped": 1}) else
                f"{z[level]['press_ms'] + z[level]['release_ms']:.0f}" for z in zs) + " |")
        rows = [("open (set_graph + status + 1st frame)", lambda s: f"{s['open']['total_ms'] / 1000:.1f} s"),
                ("edit (whole scene rebuilt)", lambda s: f"{s['edit_rebuild_ms'] / 1000:.1f} s"),
                ("cross to far", lambda s: f"{s['lod_switch_ms'].get('far', float('nan')):.0f} ms"),
                ("cross to near", lambda s: f"{s['lod_switch_ms']['near']:.0f} ms" if "near" in s["lod_switch_ms"]
                 else "skipped"),
                ("memory after open / after frames", lambda s: f"+{s['rss_open_mb']:.0f} / +{s['rss_after_mb']:.0f} MB")]
        for name, f in rows:
            out.append(f"| {name} |  | " + " | ".join(f(r["sizes"][str(n)]) if str(n) in r["sizes"] else "" for r in reps)
                       + " |")
    fn = [r for r in reps if r.get("fit_near_ms")]
    if fn:
        out.append("\n### near level neighbour scan alone (`_fit_near`), ms\n")
        keys = sorted({int(k) for r in fn for k in r["fit_near_ms"]})
        out.append("| nodes | " + " | ".join(r["label"] for r in fn) + " |")
        out.append("|" + "---|" * (1 + len(fn)))
        for k in keys:
            out.append(f"| {k:,} | " + " | ".join(str(r["fit_near_ms"].get(str(k), "")) for r in fn) + " |")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
