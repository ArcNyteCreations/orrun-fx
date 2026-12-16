"""Benchmark Orrun Render against Cycles on the same scenes.

    orrunrender-bench --scenes cornell hybrid --res 256 --ref-spp 4096 --seconds 10 --out bench/

For each scene it renders:
1. a converged Cycles image and a converged Orrun Render image (``--ref-spp`` each), and reports how far
   apart they are (mean FLIP, overall brightness and per-channel ratio): target 2;
2. both renderers for the same short wall time (``--seconds``), each scored by relMSE against the
   reference, the mean of the two converged images (their noise is independent, so the mean is twice as
   converged and favours neither renderer): target 3 ("less noise in the same time"). Keep the
   equal-time budget well under the converged runs' time, or the reference's own noise hides the
   difference (the first 4090 run used 10 s against 4096-spp references and was unreadable);
3. throughput (samples per pixel per second) for both.
The furnace scenes are scored against their exact answer: target 1.

Spectral (R2), against Mitsuba 3's spectral renderer as ground truth (target 7):
- the colour chart under daylight (D65) and under tungsten (a 2856 K blackbody): mean and worst
  CIEDE2000 over the 24 patches for Orrun Render's spectral mode, its RGB mode and Cycles (both RGB);
- the Cornell box in spectral mode: FLIP and brightness against Mitsuba.

Subsurface (R3): the B4 skin scene (a head-sized sphere and a thin ear lit from behind) goes through the same
Cycles comparison as above (Cycles' Random Walk subsurface).

Scenes with splats (import/export only) are left out; hair scenes until FR8 runs on Slang.

Writes ``report.json``, ``report.md``, float images (.npy) and side-by-side PNGs to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from .. import metrics as M
from ..slang.film import FilmRenderer
from . import scenes as S


def Renderer(scene, device=None, spectral: bool = False) -> FilmRenderer:  # noqa: N802  (the bench's one renderer)
    """Orrun Render (Slang film mode). ``device`` is unused: the renderer takes the process's render device."""
    return FilmRenderer(scene, spectral=spectral)


def _supported(scene) -> str | None:
    """Why Slang film mode can't render ``scene`` (splats are import/export only; hair until FR8 lands), or None."""
    if scene.gaussians is not None and len(scene.gaussians):
        return "splats (import/export only)"
    if getattr(scene, "strands", None):
        return "strands (FR8 on Slang)"
    return None

# target bars from the design page
SPECTRAL_MAX_MEAN_DE = 1.0
FURNACE_MAX_ERR = 0.005
AGREE_MAX_FLIP = 0.03
NOISE_MAX_RATIO = 2.0 / 3.0
SSS_SPLAT_MAX_DE = 2.0
SKIN_MAX_DE = 1.0  # N1: biophysical skin vs Mitsuba's volumetric path tracer on the same model


def furnace_case(kind: str, albedo: float, res: int, spp: int, device: str | None) -> dict:
    scene = S.furnace(kind, albedo, res, res)
    if kind in ("surfel", "hair"):
        scene.max_bounces = 256  # light trapped inside the surfel shell needs many bounces to come back out
    r = Renderer(scene, device=device)
    img = r.render(spp)
    if albedo == 1.0:
        err = M.furnace_error(img, 1.0)
    else:
        # a convex object shows exactly albedo * sky where it is hit; the same object rendered black
        # gives how much of each pixel sees the sky (1 - coverage), so the exact answer per pixel is
        # sky * (1 - coverage) + albedo * coverage. Error is relative to the object's own light.
        black = Renderer(S.furnace(kind, 0.0, res, res), device=device).render(spp, seed=1).mean(-1)
        cover = 1.0 - black
        expected = black + cover * albedo
        err = abs(float(img.mean(-1).sum() - expected.sum())) / max(float((cover * albedo).sum()), 1e-12)
    return {"scene": f"furnace_{kind}_{albedo}", "error": err, "pass": err <= FURNACE_MAX_ERR,
            "spp": spp, "seconds": r.stats.seconds}


SPP_CAP = {"groom": 4096}  # 20,000 strands of 8 segments: keep the bench inside its time budget


def compare_case(name: str, res: int, ref_spp: int, seconds: float, device: str | None, cycles_device: str,
                 out: Path) -> dict:
    from . import cycles  # noqa: PLC0415  (needs bpy)

    scene = S.SCENES[name](width=res, height=res)
    ref_spp = min(ref_spp, SPP_CAP.get(name, ref_spp))
    ref = cycles.render(scene, spp=ref_spp, device=cycles_device, seed=1)
    r = Renderer(scene, device=device)
    r.render(1)  # compile and warm up outside the timings
    r.reset()
    ours = r.render(ref_spp, seed=1)
    ours_conv_s = r.stats.seconds
    row = {
        "scene": name, "res": res, "ref_spp": ref_spp,
        "cycles_device": ref.device, "orrun_device": r.stats.device,
        "cycles_ref_seconds": ref.seconds, "orrun_ref_seconds": ours_conv_s,
        "cycles_spp_per_s": ref_spp / ref.seconds, "orrun_spp_per_s": ref_spp / ours_conv_s,
        "flip": M.flip(ours, ref.image), "brightness_diff": M.mean_abs_rel(ours, ref.image),
        "channel_ratio": M.channel_ratio(ours, ref.image),
    }
    if seconds > 0:
        both = 0.5 * (ours + ref.image)
        eq_c = cycles.render(scene, spp=1 << 20, device=cycles_device, seed=2, time_limit=seconds)
        r.reset()
        eq_o = r.render_for(seconds, seed=2, chunk=max(1, min(16, int(row["orrun_spp_per_s"] * seconds / 8))))
        row.update(equal_time_seconds=seconds,
                   cycles_equal_time_relmse=M.relmse(eq_c.image, both),
                   orrun_equal_time_relmse=M.relmse(eq_o, both),
                   orrun_equal_time_spp=r.stats.samples,
                   cycles_equal_time_render_seconds=eq_c.seconds)
        row["noise_ratio"] = row["orrun_equal_time_relmse"] / max(row["cycles_equal_time_relmse"], 1e-30)
        np.save(out / f"{name}_equal_time_cycles.npy", eq_c.image)
        np.save(out / f"{name}_equal_time_orrun.npy", eq_o)
    row["agree_pass"] = row["flip"] is not None and row["flip"] <= AGREE_MAX_FLIP
    np.save(out / f"{name}_cycles.npy", ref.image)
    np.save(out / f"{name}_orrun.npy", ours)
    M.write_png(out / f"{name}_orrun_vs_cycles.png", M.to_srgb8(np.concatenate([ours, ref.image], axis=1)))
    return row


def chart_delta_e(img: np.ndarray, ref: np.ndarray, scene) -> np.ndarray:
    """CIEDE2000 per patch; both images take their white level from the reference's white patch."""
    centres = S.chart_patch_centres(scene)
    a, b = M.patch_means(img, centres, 2), M.patch_means(ref, centres, 2)
    white_y = float(b[18] @ [0.2126, 0.7152, 0.0722]) / 0.9  # patch 19 is ~90% white
    return M.delta_e2000(M.srgb_to_lab(a, white_y), M.srgb_to_lab(b, white_y))


def spectral_cases(res: int, spp: int, device: str | None, with_cycles: bool, out: Path) -> list[dict]:
    from . import mitsuba as MB  # noqa: PLC0415

    rows = []
    for light in ("d65", "a"):
        scene = S.chart(width=res * 3 // 2, height=res, light=light)
        ref = MB.render(scene, spp=spp, seed=1)
        rs = Renderer(scene, device=device, spectral=True)
        ours = rs.render(spp, seed=1)
        rgb = Renderer(scene, device=device).render(spp, seed=1)
        row = {"scene": f"chart_{light}", "spp": spp, "mitsuba_variant": ref.variant,
               "orrun_spectral_seconds": rs.stats.seconds, "mitsuba_seconds": ref.seconds}
        for name, img in (("orrun_spectral", ours), ("orrun_rgb", rgb)):
            de = chart_delta_e(img, ref.image, scene)
            row[f"{name}_mean_de"], row[f"{name}_max_de"] = float(de.mean()), float(de.max())
        if with_cycles:
            from . import cycles  # noqa: PLC0415

            cy = cycles.render(scene, spp=spp, seed=1).image
            de = chart_delta_e(cy, ref.image, scene)
            row["cycles_mean_de"], row["cycles_max_de"] = float(de.mean()), float(de.max())
        row["pass"] = row["orrun_spectral_mean_de"] <= SPECTRAL_MAX_MEAN_DE
        M.write_png(out / f"chart_{light}_orrun_vs_mitsuba.png", M.to_srgb8(np.concatenate([ours, ref.image], axis=1)))
        rows.append(row)
    scene = S.cornell(width=res, height=res)
    ref = MB.render(scene, spp=spp, seed=1)
    ours = Renderer(scene, device=device, spectral=True).render(spp, seed=1)
    rows.append({"scene": "cornell_spectral", "spp": spp, "mitsuba_variant": ref.variant,
                 "flip": M.flip(ours, ref.image), "brightness_diff": M.mean_abs_rel(ours, ref.image)})
    return rows


def skin_cases(spp: int, mitsuba_spp: int, device: str | None) -> list[dict]:
    """N1 gate: each skin preset, plus blanched and cyanotic skin, as a flat half-space: our spectral walk
    against Mitsuba 3's volpath on the same absorption and scattering (CIEDE2000, white = the sky)."""
    from dataclasses import replace  # noqa: PLC0415

    from .. import skin as SK  # noqa: PLC0415
    from . import mitsuba as MB  # noqa: PLC0415

    cases = dict(SK.PRESETS)
    cases["fair_blanched"] = replace(SK.PRESETS["fair"], blood=0.001)
    cases["fair_cyanotic"] = replace(SK.PRESETS["fair"], blood=0.02, oxygenation=0.2)
    rows = []
    for name, p in cases.items():
        scene = S.skin_slab(p)
        rs = Renderer(scene, device=device, spectral=True)
        ours = rs.render(spp, seed=1).reshape(-1, 3).mean(0)
        rgb = Renderer(scene, device=device).render(spp, seed=1).reshape(-1, 3).mean(0)
        t0 = time.perf_counter()
        ref = MB.skin_slab(p, spp=mitsuba_spp)
        mt = time.perf_counter() - t0
        lab = M.srgb_to_lab
        row = {"scene": f"skin_{name}", "orrun": ours.tolist(), "mitsuba": ref.tolist(), "orrun_rgb_preview": rgb.tolist(),
               "de": float(M.delta_e2000(lab(ours[None]), lab(ref[None]))[0]),
               "rgb_preview_de": float(M.delta_e2000(lab(rgb[None]), lab(ref[None]))[0]),
               "orrun_seconds": rs.stats.seconds, "mitsuba_seconds": mt}
        row["pass"] = row["de"] <= SKIN_MAX_DE
        rows.append(row)
    return rows


def report_md(report: dict) -> str:
    lines = ["# Orrun Render vs Cycles", "", f"Machine: {report['machine']}", ""]
    lines += ["| Scene | FLIP (target <= 0.03) | Brightness diff | Ours spp/s | Cycles spp/s | Equal-time noise, ours / Cycles (target <= 0.67) |",
              "| --- | --- | --- | --- | --- | --- |"]
    for r in report["compare"]:
        flip = "n/a" if r["flip"] is None else f"{r['flip']:.4f}"
        nr = f"{r['noise_ratio']:.2f}" if "noise_ratio" in r else "not run"
        lines.append(f"| {r['scene']} | {flip} | {100 * r['brightness_diff']:.2f}% | {r['orrun_spp_per_s']:.1f} | "
                     f"{r['cycles_spp_per_s']:.1f} | {nr} |")
    if report.get("spectral"):
        lines += ["", "Spectral, against Mitsuba 3 (CIEDE2000 over the 24 chart patches, mean / worst; target mean <= 1):", "",
                  "| Scene | Orrun spectral | Orrun RGB | Cycles (RGB) |", "| --- | --- | --- | --- |"]
        for r in report["spectral"]:
            if r["scene"].startswith("chart"):
                cyc = f"{r['cycles_mean_de']:.2f} / {r['cycles_max_de']:.2f}" if "cycles_mean_de" in r else "not run"
                lines.append(f"| {r['scene']} | {r['orrun_spectral_mean_de']:.2f} / {r['orrun_spectral_max_de']:.2f} | "
                             f"{r['orrun_rgb_mean_de']:.2f} / {r['orrun_rgb_max_de']:.2f} | {cyc} |")
            else:
                flip = "n/a" if r["flip"] is None else f"{r['flip']:.4f}"
                lines.append(f"| {r['scene']} (FLIP, brightness) | {flip}, {100 * r['brightness_diff']:.2f}% | | |")
    if report.get("skin"):
        lines += ["", "Biophysical skin (N1): flat skin under a white sky, our spectral walk against Mitsuba 3 volpath "
                  "on the same melanin/blood model (CIEDE2000; target <= 1):", "",
                  "| Skin | Orrun spectral | Orrun RGB preview | Orrun s | Mitsuba s |", "| --- | --- | --- | --- | --- |"]
        for r in report["skin"]:
            lines.append(f"| {r['scene']} | {r['de']:.2f} {'pass' if r['pass'] else 'FAIL'} | {r['rgb_preview_de']:.2f} | "
                         f"{r['orrun_seconds']:.1f} | {r['mitsuba_seconds']:.1f} |")
    if report.get("skipped"):
        lines += ["", "Not run: " + "; ".join(report["skipped"])]
    lines += ["", "| Furnace | Error (target <= 0.5%) |", "| --- | --- |"]
    for f in report["furnace"]:
        lines.append(f"| {f['scene']} | {100 * f['error']:.3f}% {'pass' if f['pass'] else 'FAIL'} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="orrunrender-bench", description=__doc__.split("\n")[0])
    ap.add_argument("--scenes", nargs="*", default=["cornell", "skin", "groom", "materials", "lamps"],
                    choices=["cornell", "skin", "groom", "materials", "lamps"])
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--ref-spp", type=int, default=16384)
    ap.add_argument("--seconds", type=float, default=1.0, help="equal-time budget per renderer (0 skips it)")
    ap.add_argument("--furnace-spp", type=int, default=256)
    ap.add_argument("--cycles-device", default="GPU", help="GPU (OptiX first) or CPU")
    ap.add_argument("--no-cycles", action="store_true", help="skip everything that needs Cycles")
    ap.add_argument("--no-spectral", action="store_true", help="skip the Mitsuba 3 spectral checks")
    ap.add_argument("--spectral-spp", type=int, default=4096)
    ap.add_argument("--skin-spp", type=int, default=16384, help="N1 skin slabs, ours (8x8 pixels)")
    ap.add_argument("--skin-mitsuba-spp", type=int, default=65536)
    ap.add_argument("--out", default="bench-out")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"machine": f"{platform.node()} {platform.platform()} py{sys.version.split()[0]}",
              "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "compare": [], "furnace": [],
              "spectral": [], "skipped": []}
    for kind, alb in (("mesh", 0.8), ("mesh", 1.0), ("hair", 1.0), ("metal", 1.0), ("glass", 1.0), ("plastic", 1.0),
                      ("coat", 1.0), ("sheen", 1.0)):
        why = _supported(S.furnace(kind, alb, 8, 8))
        if why:
            report["skipped"].append(f"furnace {kind}: {why}")
            continue
        report["furnace"].append(furnace_case(kind, alb, 64, a.furnace_spp, None))
        print(report["furnace"][-1], flush=True)
    if not a.no_cycles:
        for name in a.scenes:
            why = _supported(S.SCENES[name]())
            if why:
                report["skipped"].append(f"{name}: {why}")
                continue
            report["compare"].append(compare_case(name, a.res, a.ref_spp, a.seconds, None, a.cycles_device, out))
            print(report["compare"][-1], flush=True)
    if not a.no_spectral:
        report["spectral"] = spectral_cases(a.res // 2, a.spectral_spp, None, not a.no_cycles, out)
        for r in report["spectral"]:
            print(r, flush=True)
    if not a.no_spectral:
        report["skin"] = skin_cases(a.skin_spp, a.skin_mitsuba_spp, None)
        for r in report["skin"]:
            print(r, flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    (out / "report.md").write_text(report_md(report))
    print(report_md(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
