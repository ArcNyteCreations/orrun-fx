"""Run the Slang / Vulkan RT / OptiX vs Warp measurement and write report.json, report.md and images.

    python measure.py --out out --backends warp-optix,slang-vulkan,slang-d3d12,slang-cuda

Every backend traces the same primary and bounce rays as the Warp reference (orrunrender's FR1 traversal).
Reported per scene and ray set: rays/s, speed-up over Warp, per-ray agreement with Warp (hit/miss, t, normal,
which instance/fibre) and FLIP of a Lambert image of the primary hits.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import scenes as S  # noqa: E402


def lambert(out: np.ndarray, w: int, h: int) -> np.ndarray:
    L = np.array([0.5, -0.4, 0.75])
    L /= np.linalg.norm(L)
    c = np.where(out[:, 0] > 0, 0.15 + 0.85 * np.maximum(out[:, 1:] @ L, 0), 0.05)
    return np.repeat(c.reshape(h, w, 1), 3, 2).astype(np.float32)


def compare(o, h, ow, hw, rays, img_wh=None) -> dict:
    a = h >= 0
    b = hw >= 0
    both = a & b
    r = {"hits_ref": int(b.sum()), "hits": int(a.sum()), "hit_mismatch": float(np.mean(a != b)),
         "id_mismatch": float(np.mean(h != hw))}
    if both.any():
        dt = np.abs(o[both, 0] - ow[both, 0]) / np.maximum(ow[both, 0], 1e-9)
        same = both & (h == hw)
        cosang = np.clip(np.sum(o[same, 1:] * ow[same, 1:], 1), -1, 1)
        ang = np.degrees(np.arccos(cosang)) if same.any() else np.zeros(1)
        r.update(dt_rel_p50=float(np.median(dt)), dt_rel_p99=float(np.percentile(dt, 99)),
                 normal_deg_p99=float(np.percentile(ang, 99)), normal_deg_max=float(ang.max()))
    if img_wh is not None:
        from orrunrender import metrics as M

        w, hh = img_wh
        r["flip"] = M.flip(lambert(o, w, hh), lambert(ow, w, hh))
    return r


REPEATS = 5


def timed(tr, min_s: float, max_reps: int = 400) -> dict:
    """First launch (incl. any compile), then REPEATS timed batches; the best batch counts (the 4090 also drives
    the owner's desktop, so the slower batches measure other work), all batches are kept."""
    t0 = time.perf_counter()
    tr.trace()
    tr.sync()
    first = time.perf_counter() - t0
    for _ in range(3):
        tr.trace()
    tr.sync()
    batches = []
    for _ in range(REPEATS):
        reps = 0
        t0 = time.perf_counter()
        while True:
            tr.trace()
            reps += 1
            if reps >= 3 and (reps >= max_reps or time.perf_counter() - t0 > min_s / REPEATS):
                break
        tr.sync()
        batches.append((time.perf_counter() - t0) / reps)
    dt = min(batches)
    return {"first_s": first, "ms": dt * 1e3, "mrays_s": tr.n / dt / 1e6,
            "ms_batches": [b * 1e3 for b in batches], "ms_median": float(np.median(batches)) * 1e3}


def make(backend: str, scene, args):
    if backend == "warp":
        from warp_side import WarpTracer

        return WarpTracer(scene, args.device)
    if backend.startswith("warp-optix"):
        from optix_side import OptixTracer

        return OptixTracer(scene, args.device, hair_mode="curves" if backend.endswith("curves") else "custom")
    _, api, mode = backend.split("-")  # slang-vulkan-rtp / slang-vulkan-rq
    from slang_side import SlangTracer

    return SlangTracer(scene, api, "pipeline" if mode == "rtp" else "query")


def expand(backends: list[str], kind: str) -> list[str]:
    out = []
    for b in backends:
        if b == "warp-optix" and kind == "hair":
            out += ["warp-optix-custom", "warp-optix-curves"]
        elif b.startswith("slang-") and b.count("-") == 1:
            out += [f"{b}-rtp"] + ([] if b == "slang-cuda" else [f"{b}-rq"])  # no ray queries on CUDA
        else:
            out.append(b)
    return out


def brute_hair(scene, rays, idx) -> np.ndarray:
    """float64 brute force: first hit distance of each ray in ``idx`` on any FR8 round cone (-1 = miss), by the
    same exact formula as round_cone_hit evaluated in float64 from the ray's own origin."""
    c0 = scene.cap0.astype(np.float64)
    c1 = scene.cap1.astype(np.float64)
    pa, ra, pb, rb = c0[:, :3], c0[:, 3], c1[:, :3], c1[:, 3]
    ba = pb - pa
    rr = ra - rb
    m0 = (ba * ba).sum(1)
    d2 = m0 - rr * rr
    res = np.full(len(idx), -1.0)
    for j, i in enumerate(idx):
        o = rays.org[i, :3].astype(np.float64)
        d = rays.dir[i, :3].astype(np.float64)
        d = d / np.linalg.norm(d)
        oa = o - pa
        ob = o - pb
        m1 = (ba * oa).sum(1)
        m2 = ba @ d
        m3 = oa @ d
        m5 = (oa * oa).sum(1)
        m6 = ob @ d
        m7 = (ob * ob).sum(1)
        k2 = d2 - m2 * m2
        k1 = d2 * m3 - m1 * m2 + m2 * rr * ra
        k0 = d2 * m5 - m1 * m1 + m1 * rr * ra * 2.0 - m0 * ra * ra
        h = k1 * k1 - k0 * k2
        with np.errstate(invalid="ignore", divide="ignore"):
            t = (-np.sqrt(np.maximum(h, 0)) - k1) / k2
        y = m1 - ra * rr + t * m2
        side = (h >= 0) & (y > 0) & (y < d2) & (t > 0)
        tb = np.where(side, t, np.inf)
        rest = ~((h >= 0) & (y > 0) & (y < d2))  # no side root inside the cone's span: try the end spheres
        for mx, mm, r_ in ((m3, m5, ra), (m6, m7, rb)):
            hs = mx * mx - mm + r_ * r_
            ts = -mx - np.sqrt(np.maximum(hs, 0))
            tb = np.where(rest & (hs > 0) & (ts > 0), np.minimum(tb, ts), tb)
        if np.isfinite(tb.min()):
            res[j] = float(tb.min())
    return res


def wrong_hits(t: np.ndarray, truth: np.ndarray) -> float:
    """Share of rays whose first hit distance is off the float64 truth by more than 1e-4 relative (or that
    hit where the truth misses, or the other way round): hits on the wrong fibre or a phantom/missed fibre."""
    th = truth > 0
    hh = t > 0
    bad = th != hh
    both = th & hh
    bad[both] = np.abs(t[both] - truth[both]) > 1e-4 * truth[both]
    return float(np.mean(bad))


def run(args) -> dict:
    import warp as wp

    wp.init()
    rep = {"when": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "platform": platform.platform(),
           "python": sys.version.split()[0], "warp": wp.__version__, "scenes": [], "errors": []}
    try:
        import slangpy

        rep["slangpy"] = slangpy.__version__ if hasattr(slangpy, "__version__") else "?"
    except Exception as e:  # noqa: BLE001
        rep["slangpy"] = f"import failed: {e}"
    try:
        import warp_optix

        rep["warp_optix"] = warp_optix.__version__
    except Exception as e:  # noqa: BLE001
        rep["warp_optix"] = f"import failed: {e}"
    W, H = args.width, args.height
    builders = {
        "fr1_hard": lambda: S.fr1("hard", W, H),
        "fr1_smooth": lambda: S.fr1("smooth", W, H),
        "instanced": lambda: S.instanced(args.inst_side, W, H),
        "hair": lambda: S.hair(args.strands, args.segs, W, H),
        "tri": lambda: S.triangles(args.tri_u, W, H),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    backends = [b for b in args.backends.split(",") if b]
    for key in args.scenes.split(","):
        sc = builders[key]()
        print(f"== {sc.name}: {sc.note}", flush=True)
        row = {"scene": sc.name, "kind": sc.kind, "note": sc.note, "results": []}
        t0 = time.perf_counter()
        ref = make("warp", sc, args)
        row["warp_build_s"] = time.perf_counter() - t0
        ref.upload(sc.rays)
        ref_t = timed(ref, args.min_s)
        ow, hw = ref.result()
        eps = 1e-5 if sc.kind == "hair" else 1e-4
        bounce = S.bounce_rays(sc.rays, ow[:, 0], ow[:, 1:], eps, sphere=sc.kind == "hair")
        ref.upload(bounce)
        ref_b = timed(ref, args.min_s)
        obw, hbw = ref.result()
        row["results"].append({"backend": "warp", "build_s": row["warp_build_s"], "primary": ref_t, "bounce": ref_b})
        print(f"   warp: primary {ref_t['mrays_s']:.1f} Mrays/s, bounce {ref_b['mrays_s']:.1f} (first {ref_t['first_s']:.1f} s)", flush=True)
        imgs = {"warp": lambert(ow, W, H)}
        brute_idx = None
        if sc.kind == "hair" and args.brute:
            rng = np.random.default_rng(0)
            brute_idx = rng.choice(sc.rays.n, size=min(args.brute, sc.rays.n), replace=False)
            truth = brute_hair(sc, sc.rays, brute_idx)
            row["warp_wrong_fibre"] = wrong_hits(ow[brute_idx, 0], truth)
            row["results"][0]["wrong_fibre_vs_f64"] = row["warp_wrong_fibre"]
        del ref
        for be in expand(backends, sc.kind):
            res = {"backend": be}
            try:
                t0 = time.perf_counter()
                tr = make(be, sc, args)
                res["build_s"] = getattr(tr, "build_s", None)
                res["construct_s"] = time.perf_counter() - t0
                tr.upload(sc.rays)
                res["primary"] = timed(tr, args.min_s)
                o, h = tr.result()
                res["primary_match"] = compare(o, h, ow, hw, sc.rays, (W, H))
                imgs[be] = lambert(o, W, H)
                if brute_idx is not None:
                    res["wrong_fibre_vs_f64"] = wrong_hits(o[brute_idx, 0], truth)
                tr.upload(bounce)
                res["bounce"] = timed(tr, args.min_s)
                o, h = tr.result()
                res["bounce_match"] = compare(o, h, obw, hbw, bounce)
                for k in ("primary", "bounce"):
                    res[k]["speedup"] = res[k]["mrays_s"] / row["results"][0][k]["mrays_s"]
                print(f"   {be}: primary {res['primary']['mrays_s']:.1f} Mrays/s ({res['primary']['speedup']:.2f}x), "
                      f"bounce {res['bounce']['mrays_s']:.1f} ({res['bounce']['speedup']:.2f}x), "
                      f"hit mismatch {res['primary_match']['hit_mismatch']:.2e}, flip {res['primary_match'].get('flip')}",
                      flush=True)
                del tr
            except Exception as e:  # noqa: BLE001
                res["error"] = f"{type(e).__name__}: {e}"
                res["traceback"] = traceback.format_exc()[-3000:]
                rep["errors"].append(f"{sc.name} {be}: {res['error']}")
                print(f"   {be}: FAILED {res['error']}\n{res['traceback']}", flush=True)
            row["results"].append(res)
        if sc.kind in ("field", "hair") and imgs:
            from orrunrender import metrics as M

            strip = np.concatenate(list(imgs.values()), 1)
            M.write_png(out / f"{sc.name}.png", M.to_srgb8(strip))
            row["image"] = f"{sc.name}.png"
            row["image_order"] = list(imgs)
        rep["scenes"].append(row)
        (out / "report.json").write_text(json.dumps(rep, indent=1))
    return rep


def overhead(args) -> dict:
    """Host cost of one tiny launch: Warp wp.launch vs SlangPy (raw encoder path and kernel.dispatch)."""
    import warp as wp

    r = {}

    @wp.kernel
    def noop(a: wp.array(dtype=int)):
        if wp.tid() == 0:
            a[0] = a[0] + 1

    a = wp.zeros(1, dtype=int, device=args.device)
    wp.launch(noop, 64, inputs=[a], device=args.device)
    wp.synchronize_device(args.device)
    n = 2000
    t0 = time.perf_counter()
    for _ in range(n):
        wp.launch(noop, 64, inputs=[a], device=args.device)
    wp.synchronize_device(args.device)
    r["warp_launch_us"] = (time.perf_counter() - t0) / n * 1e6
    for api in ("vulkan", "d3d12", "cuda"):
        try:
            import slangpy as spy

            from slang_side import make_device

            dev = make_device(api)
            k = dev.create_compute_kernel(dev.load_program("rt.slang", ["noop"]))
            # the probe writes g_hit
            buf = dev.create_buffer(element_count=1, struct_size=4,
                                    usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access)
            k.dispatch(thread_count=[64, 1, 1], g_hit=buf)
            dev.wait()
            t0 = time.perf_counter()
            for _ in range(n):
                k.dispatch(thread_count=[64, 1, 1], g_hit=buf)
            dev.wait()
            r[f"slangpy_{api}_dispatch_us"] = (time.perf_counter() - t0) / n * 1e6
            t0 = time.perf_counter()
            enc = dev.create_command_encoder()
            for _ in range(n):
                with enc.begin_compute_pass() as pe:
                    so = pe.bind_pipeline(k.pipeline)
                    spy.ShaderCursor(so).g_hit = buf
                    pe.dispatch([64, 1, 1])
            dev.submit_command_buffer(enc.finish())
            dev.wait()
            r[f"slangpy_{api}_batched_us"] = (time.perf_counter() - t0) / n * 1e6
            del k, buf, dev
        except Exception as e:  # noqa: BLE001
            r[f"slangpy_{api}_error"] = f"{type(e).__name__}: {e}"
    return r


def device_info() -> dict:
    info = {}
    try:
        import slangpy as spy

        from slang_side import DEVICE_TYPES

        for api, t in DEVICE_TYPES.items():
            try:
                d = spy.Device(type=t)
                info[api] = {"adapter": d.info.adapter_name, "api": d.info.api_name,
                             "features": sorted(str(f).split(".")[-1] for f in d.features)}
                del d
            except Exception as e:  # noqa: BLE001
                info[api] = {"error": f"{type(e).__name__}: {e}"}
    except Exception as e:  # noqa: BLE001
        info["error"] = str(e)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="slang-out")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--backends", default="warp-optix,slang-vulkan,slang-d3d12,slang-cuda")
    ap.add_argument("--scenes", default="fr1_hard,fr1_smooth,instanced,hair,tri")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--inst-side", type=int, default=100)
    ap.add_argument("--strands", type=int, default=100_000)
    ap.add_argument("--segs", type=int, default=20)
    ap.add_argument("--tri-u", type=int, default=1000)
    ap.add_argument("--min-s", type=float, default=2.0)
    ap.add_argument("--brute", type=int, default=200)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dinfo = device_info()
    (out / "devices.json").write_text(json.dumps(dinfo, indent=1))
    rep = run(args)
    rep["devices"] = dinfo
    try:
        rep["overhead"] = overhead(args)
    except Exception as e:  # noqa: BLE001
        rep["overhead"] = {"error": str(e)}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    from report import markdown

    (out / "report.md").write_text(markdown(rep))
    print((out / "report.md").read_text())


if __name__ == "__main__":
    main()
