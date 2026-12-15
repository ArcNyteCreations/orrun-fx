"""report.json (+ cold.json, qt.json) -> markdown tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _f(x, fmt="{:.2f}"):
    return "-" if x is None else fmt.format(x)


def markdown(rep: dict, cold: dict | None = None, qt: dict | None = None) -> str:
    L = [f"# Slang / Vulkan RT / OptiX vs Warp: brick, hair and triangle tracing ({rep.get('when', '')})", "",
         f"Platform {rep.get('platform')}, Python {rep.get('python')}, Warp {rep.get('warp')}, "
         f"SlangPy {rep.get('slangpy')}, warp-optix {rep.get('warp_optix')}.", "",
         "Same rays for every backend. Primary = one ray per pixel; bounce = one incoherent ray from each primary "
         "hit. Speed-up is against Warp on the same rays. Match columns compare each ray with Warp's result.", ""]
    for s in rep.get("scenes", []):
        L += [f"## {s['scene']}", "", s.get("note", ""), "",
              "| backend | primary Mrays/s | x Warp | bounce Mrays/s | x Warp | first launch s | hit mismatch | "
              "id mismatch | t rel p99 | normal deg p99 | FLIP |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in s["results"]:
            if "error" in r:
                L.append(f"| {r['backend']} | FAILED: {r['error'][:120]} |||||||||| ")
                continue
            p, b = r["primary"], r["bounce"]
            m = r.get("primary_match", {})
            L.append(f"| {r['backend']} | {p['mrays_s']:.1f} | {_f(p.get('speedup'))} | {b['mrays_s']:.1f} | "
                     f"{_f(b.get('speedup'))} | {p['first_s']:.2f} | {_f(m.get('hit_mismatch'), '{:.1e}')} | "
                     f"{_f(m.get('id_mismatch'), '{:.1e}')} | {_f(m.get('dt_rel_p99'), '{:.1e}')} | "
                     f"{_f(m.get('normal_deg_p99'), '{:.3f}')} | {_f(m.get('flip'), '{:.4f}')} |")
        wf = [(r["backend"], r["wrong_fibre_vs_f64"]) for r in s["results"] if "wrong_fibre_vs_f64" in r]
        if wf:
            L += ["", "Wrong first hit (t off by > 1e-4, or phantom/missed fibre) against a float64 brute-force check on sampled rays: "
                  + ", ".join(f"{k} {v:.1%}" for k, v in wf)]
        if s.get("image"):
            L += ["", f"Image `{s['image']}` (left to right): {', '.join(s['image_order'])}"]
        L.append("")
    if rep.get("overhead"):
        L += ["## Host cost of one tiny launch (us)", "", "| | us |", "|---|---|"]
        L += [f"| {k} | {v:.1f} |" if isinstance(v, float) else f"| {k} | {v} |" for k, v in rep["overhead"].items()]
        L.append("")
    if cold:
        L += ["## Compile time (fresh caches = cold; same caches again = warm)", "",
              "| backend | cold s | warm s | note |", "|---|---|---|---|"]
        for k, v in cold.items():
            L.append(f"| {k} | {_f(v.get('cold_s'))} | {_f(v.get('warm_s'))} | {v.get('error', '')[:150]} |")
        L.append("")
    if qt:
        L += ["## Qt embedding on Windows (1280x720 FR1 frame, inline ray queries + shade)", "", "```",
              json.dumps(qt, indent=1), "```", ""]
    if rep.get("errors"):
        L += ["## Errors", ""] + [f"- {e}" for e in rep["errors"]] + [""]
    return "\n".join(L)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    rep = json.loads((d / "report.json").read_text())
    cold = json.loads((d / "cold.json").read_text()) if (d / "cold.json").exists() else None
    qt = json.loads((d / "qt.json").read_text()) if (d / "qt.json").exists() else None
    (d / "report.md").write_text(markdown(rep, cold, qt))
    print((d / "report.md").read_text())
