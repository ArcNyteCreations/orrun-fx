"""Neural bricks test (U5, 2026-12-15): neural SDF codes and neural colour tiles vs the U1 store.

    python run.py --out OUT [--device cuda] [--helmet-res 1024] [--quick]

Shape: FR1 'hard' (U0 store) and the SciFi helmet (exact mesh distance). u8 bricks (+ zstd) vs per-brick latent
codes + per-store MLP: bytes/brick, error vs the u8 field, Slang decode cost (rays/s with corners decoded on every
read, plain loops and cooperative vectors; and decode-to-cache corners/s), training time, rebake after an edit.
Colour: NTC-style latents + MLP vs the U1 BC7/BC5/BC4 tiles: bytes/texel, PSNR, decode ns/sample vs BC fetches.
Writes OUT/report.json + OUT/report.md and prints one REPORT_JSON line (the job log is the way results get out).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "slang-measure"), str(HERE.parents[1] / "src")]

import measure as M  # noqa: E402
import scenes as S  # noqa: E402
import shape_nn as N  # noqa: E402
from orrunrender.scene import FieldInstance  # noqa: E402

SHAPE_CONFIGS = [N.Config(1, 4, 16), N.Config(1, 8, 32), N.Config(2, 4, 32), N.Config(2, 8, 32)]


def zstd_bytes(a: np.ndarray, level: int = 19) -> int:
    import zstandard

    return len(zstandard.ZstdCompressor(level=level).compress(np.ascontiguousarray(a).tobytes()))


def log(*a):
    print(*a, flush=True)


def guard(rec: dict, key: str, fn):
    try:
        rec[key] = fn()
    except Exception as e:  # noqa: BLE001
        rec[key] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
        log(f"!! {key}: {type(e).__name__}: {e}")
    return rec[key]


def device_info(device: str) -> dict:
    import slangpy as spy
    import torch

    from slang_neural import make_device

    d = make_device()
    r = {"python": platform.python_version(), "os": platform.platform(), "torch": torch.__version__,
         "torch_device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
         "slangpy": spy.__version__ if hasattr(spy, "__version__") else "?", "vk_adapter": d.info.adapter_name,
         "vk_coopvec": bool(d.has_feature(spy.Feature.cooperative_vector)),
         "vk_coopmat": bool(d.has_feature(spy.Feature.cooperative_matrix))}
    return r


# -- shape ------------------------------------------------------------------------------------------------------------
def helmet_scene(res: int, width: int, device: str):
    import assets as A

    t0 = time.perf_counter()
    bs = A.helmet_store(res, device)
    build_s = time.perf_counter() - t0
    lo = bs.origin
    hi = bs.origin + np.array([1, 1, 1]) * 0  # unused
    lv = bs.levels[0]
    cmin = bs.origin + lv.coord.min(0) * 8 * bs.cell
    cmax = bs.origin + (lv.coord.max(0) + 1) * 8 * bs.cell
    centre = (cmin + cmax) / 2
    diag = np.linalg.norm(cmax - cmin)
    v = np.array([1.3, -1.1, 0.9]) / np.linalg.norm([1.3, -1.1, 0.9])
    eye = centre + v * diag * 1.25
    del lo, hi
    sc = S.Scene("helmet", "field", S.camera_rays(eye, centre, 34.0, width, width, up=(0.0, 1.0, 0.0)),
                 fields=[FieldInstance("helmet", bs, np.eye(3, 4))], note=f"SciFi helmet, res {res}")
    return sc, build_s


def shape_case(name: str, sc, args, configs) -> dict:
    from slang_side import SlangTracer

    import assets as A
    import slang_neural as SN

    bs = sc.fields[0].bricks
    fa = S.field_arrays(sc.fields)
    apron = fa["apron"].reshape(-1, 729).astype(np.float32)
    tgt = np.clip(apron, -bs.band, bs.band)
    n = len(apron)
    step = 2 * bs.band / 255
    rec = {"bricks_L0": n, "bricks_all": int(sum(len(l) for l in bs.levels)), "cell": bs.cell,
           "u8": {"bytes_per_brick": 512, "zstd19_bytes_per_brick_L0": zstd_bytes(bs.levels[0].sdf) / n,
                  "zstd3_bytes_per_brick_L0": zstd_bytes(bs.levels[0].sdf, 3) / n,
                  "f16_apron_bytes_per_brick_runtime": 729 * 2}}
    log(f"[{name}] {n} L0 bricks; u8 zstd-19 {rec['u8']['zstd19_bytes_per_brick_L0']:.1f} B/brick")

    # u8 reference tracer
    u = SlangTracer(sc, "vulkan", "query")
    u.upload(sc.rays)
    u.trace()
    u.sync()
    ou, hu = u.result()
    rec["u8"]["primary"] = M.timed(u, args.min_s)
    eps = 1e-3 * bs.cell
    bounce = S.bounce_rays(sc.rays, ou[:, 0], ou[:, 1:], eps)
    u.upload(bounce)
    u.trace()
    u.sync()
    ob, hb = u.result()
    rec["u8"]["bounce"] = M.timed(u, args.min_s)
    rec["rays"] = {"primary": int(sc.rays.n), "bounce": int(bounce.n), "width": sc.rays.width}
    log(f"[{name}] u8 primary {rec['u8']['primary']['mrays_s']:.0f} Mrays/s, bounce {rec['u8']['bounce']['mrays_s']:.0f}")
    del u

    rec["configs"] = {}
    for cfg in configs:
        c = rec["configs"][cfg.label()] = {"latent_bytes_per_brick": cfg.bytes_per_brick()}
        log(f"[{name}] train {cfg.label()}")
        t = N.train(cfg, apron, bs.band, args.device, seconds=args.train_s, max_steps=args.steps,
                    batch_bricks=args.batch_bricks)
        p = N.decode_np(t)
        mlp_b = t.w1.nbytes + t.w2.nbytes + t.bias.nbytes + t.q.nbytes
        c.update(train_s=t.train_s, steps=t.steps, curve=t.curve[:-1], mlp_bytes=mlp_b,
                 bytes_per_brick_total=cfg.bytes_per_brick() + mlp_b / n,
                 zstd19_bytes_per_brick=(zstd_bytes(t.lat_q) + mlp_b) / n,
                 err=N.errors(p, tgt, step))
        log(f"   {t.train_s:.0f} s, {t.steps} steps, near rms {c['err']['rms_near_cells']:.3f} cells, "
            f"flips {c['err']['sign_flips_near']:.4f}")

        def dec(cv=False, opt=False):
            d = SN.decode_all(t, coopvec=cv, optimal=opt)
            diff = float(np.abs(d.pop("decoded") - p).max())
            return {**d, "max_diff_vs_reference_cells": diff}

        guard(c, "decode_all_plain", lambda: dec())
        guard(c, "decode_all_coopvec", lambda: dec(True))
        guard(c, "decode_all_coopvec_opt", lambda: dec(True, True))

        def trace(cv=False, opt=False):
            r = {}
            tr = SN.NeuralTracer(sc, t, coopvec=cv, optimal=opt)
            tr.upload(sc.rays)
            tr.trace()
            tr.sync()
            o, h = tr.result()
            r["primary"] = M.timed(tr, args.min_s, max_reps=50)
            r["primary_vs_u8"] = M.compare(o, h, ou, hu, sc.rays, (sc.rays.width, sc.rays.height))
            r["primary_slowdown_x"] = rec["u8"]["primary"]["mrays_s"] / r["primary"]["mrays_s"]
            tr.upload(bounce)
            tr.trace()
            tr.sync()
            o, h = tr.result()
            r["bounce"] = M.timed(tr, args.min_s, max_reps=50)
            r["bounce_vs_u8"] = M.compare(o, h, ob, hb, bounce)
            r["bounce_slowdown_x"] = rec["u8"]["bounce"]["mrays_s"] / r["bounce"]["mrays_s"]
            log(f"   trace {tr.name}: primary {r['primary']['mrays_s']:.1f} Mrays/s "
                f"({r['primary_slowdown_x']:.1f}x slower), FLIP {r['primary_vs_u8'].get('flip', -1):.4f}")
            return r

        guard(c, "trace_plain", lambda: trace())
        guard(c, "trace_coopvec", lambda: trace(True))
        guard(c, "trace_coopvec_opt", lambda: trace(True, True))

        # rebake after a local edit: subtract a sphere (radius 6 cells) where the centre ray hits
        def rebake():
            hit = np.flatnonzero(hu >= 0)
            k = hit[len(hit) // 2]
            pc = sc.rays.org[k, :3] + sc.rays.dir[k, :3] * ou[k, 0]
            blo = fa["b_lo"].astype(np.float64)
            new, dirty = A.edit_sphere(tgt, blo, bs.cell, pc, 6 * bs.cell, bs.band)
            before = N.errors(N.decode_np(t, dirty), new[dirty], step)
            r = N.rebake(t, new, dirty, args.device, steps=args.rebake_steps)
            lq = r.pop("lat_q")
            t2 = N.Trained(t.cfg, t.lat_q.copy(), t.q, t.w1, t.w2, t.bias, t.band, t.sat)
            t2.lat_q[dirty] = lq
            after = N.errors(N.decode_np(t2, dirty), new[dirty], step)
            unedited = N.errors(N.decode_np(t, dirty), tgt[dirty], step)
            return {**r, "err_stale_codes": before, "err_after_rebake": after,
                    "err_same_bricks_before_edit": unedited, "full_retrain_s": t.train_s}

        guard(c, "rebake", rebake)
        if "error" not in c["rebake"]:
            log(f"   rebake {c['rebake']['dirty_bricks']} bricks: {c['rebake']['fit_s'] * 1e3:.0f} ms, near rms "
                f"{c['rebake']['err_after_rebake']['rms_near_cells']:.3f} cells")
    return rec


# -- colour -----------------------------------------------------------------------------------------------------------
def colour_case(args) -> dict:
    import assets as A
    import colour_nn as CN
    import ntc_bench as NB
    import slangpy as spy

    if args.quick:
        NB.N_SAMPLES = 1 << 16
    maps = A.helmet_maps()
    size = maps["base"].shape[0]
    mask = CN.uv_mask(size)
    rec = {"size": size, "covered": float(mask.mean())}
    log(f"[colour] {size}^2 maps, {mask.mean() * 100:.0f}% covered")
    for half in (False, True):
        dec, bpt, enc_s = CN.bc_baseline(maps, half)
        rec["bc_half" if half else "bc_full"] = {"bytes_per_texel": bpt, "encode_s_numpy": enc_s,
                                                 **CN.score(maps, dec, mask)}
        log(f"   BC {'half' if half else 'full'}: {bpt} B/texel, base {rec['bc_half' if half else 'bc_full']['psnr_base']:.2f} dB")
    rec["ntc"] = {}
    best = None
    cfgs = [CN.NtcConfig(((4, 16, 4), (8, 16, 4)), name="A run-1 C16b4, long training"),  # 0.625 B/texel
            CN.NtcConfig(((2, 4, 4), (4, 8, 4)), name="B 1/2+1/4"),  # 0.75
            CN.NtcConfig(((2, 4, 4), (4, 8, 4), (8, 16, 4)), name="C 1/2+1/4+1/8"),  # 0.875
            CN.NtcConfig(((2, 8, 2), (4, 8, 4), (8, 16, 4)), name="D 1/2 at 2 bits"),  # 0.875
            CN.NtcConfig(((2, 4, 4), (4, 8, 4), (8, 16, 4)), H=96, name="E = C with H96"),  # 0.875
            CN.NtcConfig(((2, 8, 4), (4, 8, 4), (8, 16, 4)), name="F 1/2 x8 (over budget)")]  # 1.375
    models = {}
    for cfg in cfgs[:1] if args.quick else cfgs:
        dec, info = CN.train_ntc(cfg, maps, mask, args.device, seconds=args.ntc_s, steps=args.ntc_steps)
        models[cfg.label()] = info.pop("model")
        r = rec["ntc"][cfg.label()] = {**info, **CN.score(maps, dec, mask)}
        log(f"   NTC {cfg.label()}: {r['bytes_per_texel']:.3f} B/texel, base {r['psnr_base']:.2f} dB, "
            f"normal {r['psnr_normal']:.2f}, rm {r['psnr_rough_metal']:.2f}, ao {r['psnr_ao']:.2f}, "
            f"{r['train_s']:.0f} s, {r['steps']} steps")
    best = models.get("C 1/2+1/4+1/8") or next(iter(models.values()), None)
    big = models.get("E = C with H96")
    if best is not None:
        guard(rec, "decode_ntc_plain", lambda: NB.neural(best, size, False))
        guard(rec, "decode_ntc_coopvec", lambda: NB.neural(best, size, True))
    if big is not None:
        guard(rec, "decode_ntc_coopvec_H96", lambda: NB.neural(big, size, True))

    def bc_cost():
        from orrunfx.unified import blocks as BL

        enc = [(spy.Format.bc7_unorm, BL.bc7_encode(CN._to_blocks(maps["base"]))),
               (spy.Format.bc5_unorm, BL.bc5_encode(CN._to_blocks(maps["normal"]))),
               (spy.Format.bc5_unorm, BL.bc5_encode(CN._to_blocks(maps["rough_metal"]))),
               (spy.Format.bc4_unorm, BL.bc4_encode(CN._to_blocks(maps["ao"])[..., 0]))]
        return NB.bc(enc, size)

    guard(rec, "decode_bc", bc_cost)
    return rec


# -- report -----------------------------------------------------------------------------------------------------------
def md(report: dict) -> str:
    L = ["# Neural bricks test", "", f"Device: {json.dumps(report.get('device', {}))}", ""]
    for name, rec in report.get("shape", {}).items():
        if "error" in rec:
            L += [f"## Shape {name}: ERROR {rec['error']}", ""]
            continue
        u = rec["u8"]
        L += [f"## Shape: {name} ({rec['bricks_L0']} L0 bricks)", "",
              f"u8: 512 B/brick in memory, zstd-19 {u['zstd19_bytes_per_brick_L0']:.1f} B/brick on disk; "
              f"primary {u['primary']['mrays_s']:.0f} Mrays/s, bounce {u['bounce']['mrays_s']:.0f} Mrays/s.", "",
              "| code | B/brick mem | B/brick zstd | train s | near rms (cells) | p99 | sign flips | rebake ms (bricks) "
              "| primary Mrays/s plain / coopvec / opt | slower x | FLIP vs u8 | hit mismatch |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for lab, c in rec["configs"].items():
            e = c["err"]
            rb = c.get("rebake", {})
            rbs = f"{rb['fit_s'] * 1e3:.0f} ({rb['dirty_bricks']})" if "fit_s" in rb else "-"

            def mr(k):
                return f"{c[k]['primary']['mrays_s']:.1f}" if k in c and "primary" in c[k] else "fail"

            tp = c.get("trace_plain", {})
            best = max((c[k] for k in ("trace_plain", "trace_coopvec", "trace_coopvec_opt") if "primary" in c.get(k, {})),
                       key=lambda r: r["primary"]["mrays_s"], default=None)
            L.append(f"| {lab} | {c['bytes_per_brick_total']:.1f} | {c['zstd19_bytes_per_brick']:.1f} | {c['train_s']:.0f} | "
                     f"{e['rms_near_cells']:.3f} | {e['p99_near_cells']:.3f} | {e['sign_flips_near']:.4f} | {rbs} | "
                     f"{mr('trace_plain')} / {mr('trace_coopvec')} / {mr('trace_coopvec_opt')} | "
                     f"{best['primary_slowdown_x']:.1f} | {tp.get('primary_vs_u8', {}).get('flip', float('nan')):.4f} | "
                     f"{tp.get('primary_vs_u8', {}).get('hit_mismatch', float('nan')):.4f} |" if best else
                     f"| {lab} | {c['bytes_per_brick_total']:.1f} | {c['zstd19_bytes_per_brick']:.1f} | {c['train_s']:.0f} | "
                     f"{e['rms_near_cells']:.3f} | {e['p99_near_cells']:.3f} | {e['sign_flips_near']:.4f} | {rbs} | fail | | | |")
        L.append("")
    col = report.get("colour", {})
    if "bc_full" in col:
        L += ["## Colour / material tiles (SciFi helmet maps, covered texels)", "",
              "| codec | B/texel (8 channels) | base dB | normal dB | normal deg mean | rough/metal dB | AO dB | train s |",
              "|---|---|---|---|---|---|---|---|"]
        for k, r in [("BC full", col["bc_full"]), ("BC half res", col["bc_half"])] + \
                [(f"NTC {k}", v) for k, v in col.get("ntc", {}).items()]:
            L.append(f"| {k} | {r['bytes_per_texel']:.3f} | {r['psnr_base']:.2f} | {r['psnr_normal']:.2f} | "
                     f"{r['normal_deg_mean']:.2f} | {r['psnr_rough_metal']:.2f} | {r['psnr_ao']:.2f} | "
                     f"{r.get('train_s', 0):.0f} |")
        for k in ("decode_ntc_plain", "decode_ntc_coopvec", "decode_ntc_coopvec_H96", "decode_bc"):
            r = col.get(k, {})
            if "coherent" in r:
                L.append(f"\n{k}: coherent {r['coherent']['ns_per_sample']:.3f} ns/sample, hashed "
                         f"{r['hashed']['ns_per_sample']:.3f} ns/sample {r.get('formats', '')}")
            elif r:
                L.append(f"\n{k}: {r.get('error')}")
    return "\n".join(L) + "\n"


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="nb-out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--helmet-res", type=int, default=1024)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--train-s", type=float, default=90.0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-bricks", type=int, default=2048)
    ap.add_argument("--rebake-steps", type=int, default=300)
    ap.add_argument("--ntc-s", type=float, default=330.0)
    ap.add_argument("--ntc-steps", type=int, default=60000)
    ap.add_argument("--min-s", type=float, default=2.0)
    ap.add_argument("--quick", action="store_true", help="tiny sizes for a CPU/lavapipe smoke run")
    ap.add_argument("--only", default="hard,helmet,colour")
    a = ap.parse_args()
    if a.quick:
        a.helmet_res, a.width, a.train_s, a.steps, a.batch_bricks = 128, 48, 8, 200, 256
        a.rebake_steps, a.ntc_s, a.ntc_steps, a.min_s = 20, 8, 30, 0.05
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"args": vars(a)}
    guard(report, "device", lambda: device_info(a.device))
    log(json.dumps(report["device"]))
    configs = SHAPE_CONFIGS[:1] if a.quick else SHAPE_CONFIGS
    report["shape"] = {}
    if "hard" in a.only:
        guard(report["shape"], "fr1_hard", lambda: shape_case("fr1_hard", S.fr1("hard", a.width, a.width), a, configs))
    if "helmet" in a.only:

        def helmet():
            sc, build_s = helmet_scene(a.helmet_res, a.width, a.device)
            r = shape_case("helmet", sc, a, configs)
            r["store_build_s"] = build_s
            return r

        guard(report["shape"], "helmet", helmet)
    (out / "report.json").write_text(json.dumps(jsonable(report), indent=1))
    if "colour" in a.only:
        guard(report, "colour", lambda: colour_case(a))
    report = jsonable(report)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    (out / "report.md").write_text(md(report))
    print("REPORT_JSON " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
