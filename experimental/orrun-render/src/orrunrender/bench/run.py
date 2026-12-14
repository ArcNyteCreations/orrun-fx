"""Benchmark Orrun Render against Cycles on the same scenes.

    orrunrender-bench --scenes cornell hybrid --res 256 --ref-spp 4096 --seconds 10 --device cuda --out bench/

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

Subsurface (R3), the B4 skin scene (a head-sized sphere and a thin ear lit from behind):
- the mesh version goes through the same Cycles comparison as above (Cycles' Random Walk subsurface);
- the splat version (closed shells of 2D surfels) is scored against the converged Cycles mesh render by
  mean CIEDE2000 over the skin pixels (target 4: <= 2), for Orrun Render and for Cycles rendering the
  same surfels as disc meshes.

Real time (N0, ``--realtime``): frames per second at 1080p with one path per pixel per frame while the
camera orbits, per-frame FLIP against converged renders of the same views, and how fast a still camera's
accumulated image reaches FLIP 0.05 (``orrunrender.realtime``).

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
from ..render import Renderer
from . import scenes as S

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


SPP_CAP = {"groom": 4096}  # 160,000 hair capsules: keep the bench inside its time budget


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


def skin_mask(res: int, device: str | None) -> np.ndarray:
    """Pixels fully covered by skin in the B4 scene (edges excluded)."""
    from ..scene import Material  # noqa: PLC0415

    scene = S.skin(width=res, height=res, kind="mesh", max_bounces=0)
    scene.materials = [Material((0, 0, 0), (1, 1, 1) if m.subsurface > 0 else (0, 0, 0)) for m in scene.materials]
    scene.environment = (0.0, 0.0, 0.0)
    return Renderer(scene, device=device).render(64, seed=5).mean(-1) > 0.999


def skin_splat_case(res: int, ref_spp: int, device: str | None, with_cycles: bool, out: Path) -> dict:
    ref_path = out / "skin_cycles.npy"
    if not ref_path.exists():
        raise RuntimeError("run the skin compare case first (it renders the Cycles mesh reference)")
    ref = np.load(ref_path)
    mask = skin_mask(res, device)
    lab = lambda img: M.srgb_to_lab(img[mask], 1.0)  # noqa: E731  (display white = 1.0, Standard view)
    scene = S.skin(width=res, height=res, kind="surfel")
    r = Renderer(scene, device=device)
    r.render(1)
    r.reset()
    ours = r.render(ref_spp, seed=1)
    row = {"scene": "skin_splat", "res": res, "ref_spp": ref_spp, "surfels": len(scene.gaussians),
           "skin_pixels": int(mask.sum()), "orrun_seconds": r.stats.seconds,
           "orrun_spp_per_s": ref_spp / r.stats.seconds}
    de = M.delta_e2000(lab(ours), lab(ref))
    row["orrun_mean_de"], row["orrun_p95_de"] = float(de.mean()), float(np.percentile(de, 95))
    mesh_path = out / "skin_orrun.npy"
    if mesh_path.exists():
        de_mesh = M.delta_e2000(lab(np.load(mesh_path)), lab(ref))
        row["orrun_mesh_mean_de"] = float(de_mesh.mean())
    if with_cycles:
        from . import cycles  # noqa: PLC0415

        cy = cycles.render(scene, spp=ref_spp, seed=1)
        de_c = M.delta_e2000(lab(cy.image), lab(ref))
        row["cycles_mean_de"], row["cycles_p95_de"] = float(de_c.mean()), float(np.percentile(de_c, 95))
        row["cycles_seconds"] = cy.seconds
        np.save(out / "skin_splat_cycles.npy", cy.image)
        M.write_png(out / "skin_splat_orrun_vs_cycles_vs_mesh.png",
                    M.to_srgb8(np.concatenate([ours, cy.image, ref], axis=1)))
    row["pass"] = row["orrun_mean_de"] <= SSS_SPLAT_MAX_DE
    np.save(out / "skin_splat_orrun.npy", ours)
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
    if report.get("subsurface"):
        lines += ["", "Subsurface through splats (B4 skin; CIEDE2000 over skin pixels against the converged Cycles mesh "
                  "render, mean / 95th percentile; target mean <= 2):", "",
                  "| Renderer | Splat skin | Mesh skin (noise floor) |", "| --- | --- | --- |"]
        for r in report["subsurface"]:
            mesh = f"{r['orrun_mesh_mean_de']:.2f}" if "orrun_mesh_mean_de" in r else "n/a"
            lines.append(f"| Orrun Render | {r['orrun_mean_de']:.2f} / {r['orrun_p95_de']:.2f} "
                         f"{'pass' if r['pass'] else 'FAIL'} | {mesh} |")
            if "cycles_mean_de" in r:
                lines.append(f"| Cycles (surfels as disc meshes) | {r['cycles_mean_de']:.2f} / {r['cycles_p95_de']:.2f} | 0 (reference) |")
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
    if report.get("realtime_md"):
        lines += ["", "Real time: one path per pixel per frame; +cache = N3 glued cache, +denoise = N6 denoiser:", "",
                  report["realtime_md"]]
    if report.get("realtime_sweep_md"):
        lines += ["", "N6 denoiser settings sweep (moving camera only):", "", report["realtime_sweep_md"]]
    if report.get("chunks"):
        from .chunks import report_md as chunks_md  # noqa: PLC0415

        lines += ["", chunks_md(report["chunks"])]
    lines += ["", "| Furnace | Error (target <= 0.5%) |", "| --- | --- |"]
    for f in report["furnace"]:
        lines.append(f"| {f['scene']} | {100 * f['error']:.3f}% {'pass' if f['pass'] else 'FAIL'} |")
    return "\n".join(lines) + "\n"


# N6: denoiser settings tried beside the default on the bench (filter width grows with resolution)
# N7: denoised rows with more cache-update rays per entry (frame time includes them), each with its cache floor
# N8: defaults are now rays 4, history 8, no feedback, splat smooth read; the rows show what each change does
# N9 rows: rays 1 (fps), the N8 cache (no young paths, no view-weighted entries), a view point per update ray
RT_DENOISE_SWEEP = [(" rays 1", {}, 1, {}), (" N8 cache", {}, 4, {"young_cnt": 0, "view_weighted": False}),
                    (" view point per ray", {}, 4, {"view_weighted": 2})]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="orrunrender-bench", description=__doc__.split("\n")[0])
    ap.add_argument("--scenes", nargs="*", default=["cornell", "hybrid", "skin", "town", "groom", "materials", "lamps"],
                    choices=["cornell", "hybrid", "skin", "town", "groom", "materials", "lamps"])
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--ref-spp", type=int, default=16384)
    ap.add_argument("--seconds", type=float, default=1.0, help="equal-time budget per renderer (0 skips it)")
    ap.add_argument("--furnace-spp", type=int, default=256)
    ap.add_argument("--no-furnace", action="store_true", help="skip the furnace tests (each compiles its own kernel)")
    ap.add_argument("--device", default=None, help="Warp device for Orrun Render (cpu, cuda:0); default: best")
    ap.add_argument("--cycles-device", default="GPU", help="GPU (OptiX first) or CPU")
    ap.add_argument("--no-cycles", action="store_true", help="skip everything that needs Cycles")
    ap.add_argument("--no-spectral", action="store_true", help="skip the Mitsuba 3 spectral checks")
    ap.add_argument("--spectral-spp", type=int, default=4096)
    ap.add_argument("--skin-spp", type=int, default=16384, help="N1 skin slabs, ours (8x8 pixels)")
    ap.add_argument("--skin-mitsuba-spp", type=int, default=65536)
    ap.add_argument("--realtime", action="store_true", help="run the N0 real-time harness (1080p)")
    ap.add_argument("--rt-res", default="1920x1080")
    ap.add_argument("--rt-scenes", nargs="*", default=["skin", "hybrid", "cornell", "lamps", "field_hall"],
                    choices=["skin", "hybrid", "cornell", "lamps", "field_hall"],
                    help="real-time scenes (field_hall: FR5, the viewport from bricks, with and without levels)")
    ap.add_argument("--rt-frames", type=int, default=60)
    ap.add_argument("--rt-converged-spp", type=int, default=1024)
    ap.add_argument("--out", default="bench-out")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"machine": f"{platform.node()} {platform.platform()} py{sys.version.split()[0]}",
              "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "compare": [], "furnace": [],
              "spectral": [], "subsurface": []}
    for kind, alb in (("mesh", 0.8), ("mesh", 1.0), ("gaussian", 0.8), ("gaussian", 1.0), ("surfel", 1.0),
                      ("hair", 1.0), ("metal", 1.0), ("glass", 1.0), ("plastic", 1.0), ("coat", 1.0), ("sheen", 1.0)) \
            if not a.no_furnace else ():
        report["furnace"].append(furnace_case(kind, alb, 64, a.furnace_spp, a.device))
        print(report["furnace"][-1], flush=True)
    if not a.no_cycles:
        for name in a.scenes:
            report["compare"].append(compare_case(name, a.res, a.ref_spp, a.seconds, a.device, a.cycles_device, out))
            print(report["compare"][-1], flush=True)
        if "skin" in a.scenes:
            report["subsurface"].append(skin_splat_case(a.res, a.ref_spp, a.device, True, out))
            print(report["subsurface"][-1], flush=True)
    if not a.no_spectral:
        report["spectral"] = spectral_cases(a.res // 2, a.spectral_spp, a.device, not a.no_cycles, out)
        for r in report["spectral"]:
            print(r, flush=True)
    if not a.no_spectral:
        report["skin"] = skin_cases(a.skin_spp, a.skin_mitsuba_spp, a.device)
        for r in report["skin"]:
            print(r, flush=True)
    if a.realtime:
        from .. import realtime as RT  # noqa: PLC0415

        w, h = (int(v) for v in a.rt_res.lower().split("x"))
        reps, sweep = [], []
        for name in [n for n in a.rt_scenes if n != "field_hall"]:
            refs: dict = {}
            for cache in (False, True):  # N3: the same scene with the glued radiance cache
                reps.append(RT.measure(S.SCENES[name](), name, w, h, frames=a.rt_frames,
                                       converged_spp=a.rt_converged_spp, device=a.device, cache=cache,
                                       refs=refs))
                print(reps[-1].as_dict(), flush=True)
            # N6 denoiser: the default settings, then a small sweep (cheap: same references, no still camera)
            for label, kw, rays, rkw in [("", {}, 4, {})] + RT_DENOISE_SWEEP:
                if rkw.get("view_weighted") == 2 and name not in ("hybrid", "cornell"):
                    continue  # the scenes it was tuned on
                rep = RT.measure(S.SCENES[name](), name, w, h, frames=a.rt_frames, converged_spp=a.rt_converged_spp,
                                 device=a.device, cache=True, refs=refs, denoise=kw or True, label=label,
                                 still_frames=0, scored_frames=3, cache_rays=rays, floor=not label,
                                 renderer_kw=rkw)
                (reps if not label else sweep).append(rep)
                print(rep.as_dict(), flush=True)
        # FR5: the viewport straight from bricks (field_hall: a hero brick prop, 40 instances to 25 m, a mesh figure),
        # with the levels of detail (the viewport's setting) and without them (level 0 everywhere), same references
        refs = {}
        for label, rkw in ((" +lod", {"field_lod": True}), (" level 0", {})) if "field_hall" in a.rt_scenes else ():
            rep = RT.measure(S.SCENES["field_hall"](), "field_hall", w, h, frames=a.rt_frames,
                             converged_spp=a.rt_converged_spp, device=a.device, cache=True, refs=refs, denoise=True,
                             label=label, still_frames=0, scored_frames=3, floor=False, renderer_kw=rkw)
            reps.append(rep)
            print(rep.as_dict(), flush=True)
        report["realtime"] = [r.as_dict() for r in reps]
        report["realtime_sweep"] = [r.as_dict() for r in sweep]
        report["realtime_md"] = RT.report_md(reps)
        report["realtime_sweep_md"] = RT.report_md(sweep)
        from .chunks import chunk_bench  # noqa: PLC0415  (S2: chunk cost per frame, swap vs full rebuild)

        report["chunks"] = chunk_bench(device=a.device, width=w, height=h)
        print(report["chunks"], flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    (out / "report.md").write_text(report_md(report))
    print(report_md(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
