"""The FR1 gates on the 4090 report (bench.py's report.json): fails the job when one breaks. Vulkan only (the
shipped target); D3D12 numbers are printed, not gated.
- quality: Slang's FLIP against the 4096-spp Warp reference stays within Warp's own noise floor (+2%, +1e-4), for
  the FR1-FR3 cases (and the FR6 film cases when bench ran them on CUDA, SLANG_BENCH_FILM_CUDA=1)
  (FR8/FR9 quality rows are in the same FLIP list: strands and the posed finger at Warp's noise floor)
- film: FilmRenderer with the same seed as Warp on CPU: mean within 2e-3, tie pixels under 0.5% (2% with the
  light tree), for meshes, lamps, skin SSS + tiles, volume and spectral
- speed: >= 3x Warp samples/s on the 10k-instance 1080p scene; FR8 groom >= 5x (the hair measurement: 25-29x on
  hair alone); FR9 posed finger >= 2x
- compile: cold compile of the whole renderer to its first frame < 60 s"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    rep = json.loads(Path(sys.argv[1]).read_text())
    bad = []
    flip = rep.get("flip")
    if not isinstance(flip, list):
        bad.append(f"flip: no rows ({(flip or {}).get('error')})")
        flip = []
    film = rep.get("film") or {}
    if "film" in rep and not film.get("flip"):
        bad.append(f"film: no rows ({film.get('error')})")
    for row in film.get("flip") or []:  # same seed against Warp on CPU
        mr, ties = row.get("vulkan_same_seed_mean_rel"), row.get("vulkan_same_seed_ties")
        if mr is None or ties is None:
            bad.append(f"film {row.get('case')}: missing ({row.get('vulkan_error') or row.get('error')})")
        elif mr >= 2e-3 or ties >= row["same_seed_tie_max"]:
            bad.append(f"film {row['case']}: same seed mean {mr:.2e} (< 2e-3), ties {ties:.4f} "
                       f"(< {row['same_seed_tie_max']})")
    film_cuda = [r for r in film.get("flip") or [] if "warp_noise_floor" in r]
    for row in flip + film_cuda:
        floor, got = row.get("warp_noise_floor"), row.get("vulkan_vs_ref")
        if floor is None or got is None:
            bad.append(f"flip {row.get('case')}: missing ({row.get('vulkan_error') or row.get('error')})")
        elif got > floor * 1.02 + 1e-4:
            bad.append(f"flip {row['case']}: {got:.5f} > Warp floor {floor:.5f}")
    inst = [r for r in rep.get("speed", []) if r.get("case", "").startswith("instanced")]
    x = inst[0].get("vulkan_x_warp") if inst else None
    if x is None or x < 3.0:
        bad.append(f"speed: 10k instances {x} x Warp (< 3)")
    for prefix, need in (("fr8_groom", 5.0), ("fr9_posed", 2.0)):
        rows = [r for r in rep.get("speed", []) if r.get("case", "").startswith(prefix)]
        xr = rows[0].get("vulkan_x_warp") if rows else None
        if xr is None or xr < need:
            bad.append(f"speed: {prefix} {xr} x Warp (< {need:g})")
    cold = (rep.get("compile", {}).get("vulkan_cold") or {}).get("to_first_frame_s")
    if cold is None or cold >= 60.0:
        bad.append(f"compile: cold {cold} s (>= 60)")
    for b in bad:
        print("GATE FAIL", b)
    print("GATES", "FAIL" if bad else "PASS", f"(instanced {x and round(x, 1)}x, cold {cold and round(cold, 1)} s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
