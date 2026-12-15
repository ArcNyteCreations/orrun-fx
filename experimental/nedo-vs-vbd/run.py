# SPDX-License-Identifier: GPL-3.0-or-later
"""Run one group of head-to-head cases, each in its own process (a crash or NaN in one never takes the rest), then
write report.md. ``python run.py GROUP --out DIR``; groups: smoke, cantilever, garments, hood, repeat."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# (case, backend, NeDO iterations or None, extra args)
GROUPS = {
    "smoke": [("cantilever1", "nedo", 15, [])],
    "cantilever": [(c, b, it, []) for c in ("cantilever1", "cantilever10", "cantilever100")
                   for b, it in (("vbd", None), ("nedo", 5), ("nedo", 15), ("nedo", 30))],
    "garments": [(c, b, it, []) for c in ("tunic", "layers", "layers_fast")
                 for b, it in (("vbd", None), ("nedo", 5), ("nedo", 15))] + [("buckles", "nedo", 15, [])],
    "hood": [("hood1", b, it, ["--seed", "0"]) for b, it in (("vbd", None), ("nedo", 15))]
    + [("hood2", b, it, ["--seed", str(s)]) for s in range(4) for b, it in (("vbd", None), ("nedo", 15))],
    "repeat": [(c, b, it, ["--repeat", "--save", f"{c}-{b}-{k}.npy"]) for c in ("cantilever1", "tunic", "hood2")
               for b, it in (("vbd", None), ("nedo", 15)) for k in (0, 1)],
}
TIMEOUT = int(os.environ.get("CASE_TIMEOUT", "1500"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=sorted(GROUPS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = out / f"{a.group}.jsonl"
    for case, backend, iters, extra in GROUPS[a.group]:
        env = dict(os.environ)
        if iters:
            env["NEDO_ITERS"] = str(iters)
        extra = [str(out / x) if x.endswith(".npy") else x for x in extra]
        cmd = [sys.executable, str(HERE / "bench.py"), case, "--backend", backend, "--out", str(results), *extra]
        print("::group::" + " ".join(cmd[2:]), flush=True)
        try:
            p = subprocess.run(cmd, env=env, timeout=TIMEOUT, capture_output=True, text=True)
            tail = (p.stdout + p.stderr).splitlines()
            print("\n".join(line for line in tail if not line.startswith("Module "))[-6000:], flush=True)
            if p.returncode:
                with results.open("a") as fh:
                    fh.write(json.dumps({"case": case, "backend": backend, "nedo_iters": iters, "status": "crash",
                                         "failure": f"exit {p.returncode}: " + " | ".join(tail[-4:])}) + "\n")
        except subprocess.TimeoutExpired:
            with results.open("a") as fh:
                fh.write(json.dumps({"case": case, "backend": backend, "nedo_iters": iters, "status": "timeout",
                                     "failure": f"over {TIMEOUT} s"}) + "\n")
        print("::endgroup::", flush=True)
    rows = [json.loads(line) for line in results.read_text().splitlines() if line.strip()]
    lines = [f"## NeDO vs VBD: {a.group}", "", "| case | backend | it | status | ms/frame (med) | result | stretch | "
             "self/layer isect | body mm | note |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        fin = r.get("final") or {}
        res = ""
        if "tip_drop_mm" in r:
            res = f"tip {r['tip_drop_mm']:.1f} vs {r['elastica_mm']:.1f} mm ({'pass' if r.get('gate_pass') else 'FAIL'})"
        elif "through" in r:
            res = f"through {r['through']:.2%} < {r['limit']:.0%}? {'pass' if r.get('gate_pass') else 'FAIL'}"
        st = max((fin.get("stretch") or {}).values(), default=float("nan"))
        lines.append("| {} | {} | {} | {} | {} | {} | {:.2%} | {}/{} | {} | {} |".format(
            r["case"] + (f" s{r['seed']}" if r.get("seed") else ""), r["backend"], r.get("nedo_iters") or "",
            r["status"], f"{r['timing']['frame_ms_median']:.1f}" if r.get("timing") else "", res, st,
            fin.get("isect_self_edges", ""), fin.get("isect_layer_edges", ""),
            f"{fin.get('body_max_mm', float('nan')):.1f}" if fin else "", (r.get("failure") or "")[:120]))
    if a.group == "repeat":
        lines += ["", "Repeat runs (repeatable mode), final cloth positions:"]
        for c in ("cantilever1", "tunic", "hood2"):
            for b in ("vbd", "nedo"):
                f0, f1 = out / f"{c}-{b}-0.npy", out / f"{c}-{b}-1.npy"
                if f0.exists() and f1.exists():
                    x0, x1 = np.load(f0), np.load(f1)
                    same = bool(np.array_equal(x0, x1))
                    lines.append(f"- {c} {b}: bit-identical {same}, max diff {float(np.abs(x0 - x1).max()) * 1000:.4f} mm")
    rep = "\n".join(lines) + "\n"
    (out / f"{a.group}.md").write_text(rep)
    print(rep)
    print("RESULTS_JSONL_BEGIN")
    for r in rows:
        r.pop("traceback", None)
        print(json.dumps(r))
    print("RESULTS_JSONL_END")


if __name__ == "__main__":
    main()
