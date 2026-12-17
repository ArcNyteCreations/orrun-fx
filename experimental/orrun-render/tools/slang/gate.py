"""The Slang renderer's gates on the 4090 report (bench.py's report.json): fails the job when one breaks. Vulkan only
(the shipped target); D3D12 numbers are printed, not gated.
- quality: tests/test_slang.py's FR1-FR3 and film cases pass on this GPU (same seed as the retired Warp renderer's
  frozen pictures: mean within 2e-3, tie pixels under 0.5%, 2% with the light tree)
- speed: the 10k-instance 1080p scene and the 1080p film skin ball stay within their budgets (the 4090 numbers when
  Warp retired, plus headroom for a busy pod: SPEED_BUDGET_MS); the FR8 groom and FR9 finger are reported
- compile: cold compile of the whole renderer to its first frame < 60 s
- ntc: the neural texture tier on the helmet-map store (bench.py ntc; NTC_GATE, from run 49743631358 with headroom):
  quality over half-resolution tiles and absolute floors, bytes a texel, FLIP against full tiles (FR1 and film),
  1080p speed against full tiles, the plain-loop decoder renders, the bake's time
- fr7 (when the report has it): orrunrender.bench.fr7.gate, the FR7 hero and finger macro bars"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# ms per sample per pixel at 1920x1080 on an RTX 4090 (runs 49488278766 and 49663426236: 8.7 and 116 ms) x 1.5
SPEED_BUDGET_MS = {"instanced_10000_1080p": 13.0, "film_skin_ball_1080p": 175.0}
# neural texture tier, helmet store (run 49743631358 on a RunPod 4090: colour 43.8 / 47.2 dB at texel centres / between
# them, normal 42.1 / 45.2, half-res tiles 35.8 / 38.4 and 35.5 / 38.2; normal error 0.68 deg; 0.99 B/texel with the
# MLP; FLIP 0.031 overview, 0.040 close-up; 1.26x full tiles' ms/spp with cooperative vectors, 1.64x plain; bake 141 s)
NTC_GATE = {"min_db": {"colour": 41.0, "normal": 39.0}, "over_half_res_db": 5.0, "normal_deg_mean": 1.0,
            "bytes_per_texel": 1.0, "flip": 0.06, "speed_ratio": 1.5, "bake_s": 450.0}


def ntc_gate(rows) -> list[str]:
    bad = []
    g = NTC_GATE
    if not isinstance(rows, list) or not rows:
        return [f"ntc: no result ({rows})"]
    for row in rows:
        k = row.get("store")
        if row.get("error"):
            bad.append(f"ntc {k}: {row['error']}")
            continue
        # at texel centres and between them (a bake that learned the centres alone drew a grid: run 49740552263)
        for where in ("", "_between"):
            nq, hq = row.get(f"neural{where}") or {}, row.get(f"half_res{where}") or {}
            for ch, floor in g["min_db"].items():
                db = nq.get(f"psnr_{ch}")
                if db is None or db < floor:
                    bad.append(f"ntc {k}{where}: {ch} {db} dB (floor {floor})")
            for ch, db in nq.items():
                if ch.startswith("psnr_") and hq.get(ch) is not None and db < hq[ch] + g["over_half_res_db"]:
                    bad.append(f"ntc {k}{where}: {ch} {db} dB, half-res tiles {hq[ch]} (+{g['over_half_res_db']} wanted)")
            if (nq.get("normal_deg_mean") or 99) > g["normal_deg_mean"]:
                bad.append(f"ntc {k}{where}: normal error {nq.get('normal_deg_mean')} deg (budget {g['normal_deg_mean']})")
        bpt = (row.get("bytes_per_texel") or {}).get("neural")
        if bpt is None or bpt > g["bytes_per_texel"]:
            bad.append(f"ntc {k}: {bpt} bytes a texel (budget {g['bytes_per_texel']})")
        for mode in ("fr1", "film", "closeup"):
            f = row.get(f"{mode}_flip")
            if f is None or f > g["flip"] or row.get(f"{mode}_neural_ntc_mode", 0) == 0:
                bad.append(f"ntc {k}: {mode} FLIP {f} against full tiles (budget {g['flip']}) "
                           f"{row.get(f'{mode}_neural_error', '')} {row.get('flip_missing', '') if f is None else ''}")
        full, coop = row.get("speed_full_ms_per_spp"), row.get("speed_neural_coopvec_ms_per_spp")
        if full is None or coop is None or coop > g["speed_ratio"] * full:
            bad.append(f"ntc {k}: 1080p {coop} ms/spp neural against {full} full (budget {g['speed_ratio']}x)")
        if row.get("speed_neural_plain_ms_per_spp") is None:
            bad.append(f"ntc {k}: plain-loop decoder {row.get('speed_neural_plain_error')}")
        if (row.get("bake_s") or 1e9) > g["bake_s"]:
            bad.append(f"ntc {k}: bake {row.get('bake_s')} s (budget {g['bake_s']})")
    return bad


def main() -> int:
    rep = json.loads(Path(sys.argv[1]).read_text())
    bad = []
    frozen = (rep.get("flip") or {}).get("frozen") or {}
    if "flip" in rep and (frozen.get("returncode") != 0 or not frozen.get("passed")):
        bad.append(f"quality: frozen-picture checks {frozen.get('summary') or frozen.get('error') or rep.get('flip')}"
                   f" failed {frozen.get('failed')}")
    speeds = {r.get("case"): r for r in rep.get("speed") or [] if isinstance(r, dict)}
    film = rep.get("film") or {}
    if "film" in rep:
        speeds["film_skin_ball_1080p"] = film.get("speed") or {"error": film.get("error")}
    for case, budget in SPEED_BUDGET_MS.items():
        if ("film" if case.startswith("film") else "speed") not in rep:  # section not run (bench --only)
            continue
        ms = (speeds.get(case) or {}).get("vulkan_ms_per_spp")
        if ms is None or ms > budget:
            bad.append(f"speed: {case} {ms} ms/spp (budget {budget})")
    cold = (rep.get("compile", {}).get("vulkan_cold") or {}).get("to_first_frame_s")
    if "compile" in rep and (cold is None or cold >= 60.0):
        bad.append(f"compile: cold {cold} s (>= 60)")
    if "ntc" in rep:
        bad += ntc_gate(rep["ntc"])
    if "fr7" in rep:  # orrunrender.bench.fr7: hero props + scene memory, finger skin and vellus (PRE_RELEASE 2.7)
        from orrunrender.bench.fr7 import gate as fr7_gate

        fr7 = rep["fr7"]
        bad += [f"fr7: {b}" for b in (fr7_gate(fr7) if isinstance(fr7, dict) and "error" not in fr7
                                      else [str(fr7.get("error") if isinstance(fr7, dict) else fr7)])]
    for b in bad:
        print("GATE FAIL", b)
    inst = (speeds.get("instanced_10000_1080p") or {}).get("vulkan_ms_per_spp")
    print("GATES", "FAIL" if bad else "PASS", f"(frozen {frozen.get('passed')} passed, 10k instances {inst and round(inst, 2)}"
          f" ms/spp, cold {cold and round(cold, 1)} s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
