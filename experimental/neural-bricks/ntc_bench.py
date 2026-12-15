"""Neural texture decode vs four hardware BC fetches per shading sample, in Slang on Vulkan."""

from __future__ import annotations

import time

import numpy as np
import slangpy as spy

from slang_neural import BUF, make_device

N_SAMPLES = 1 << 24


def _time(fn, dev, reps=5):
    fn()
    dev.wait()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        dev.wait()
        best = min(best, time.perf_counter() - t0)
    return best


def neural(model, size: int, coopvec: bool, n: int | None = None) -> dict:
    n = n or N_SAMPLES
    cfg = model.cfg
    H, IN = cfg.H, cfg.IN
    gs = sorted(zip(cfg.grids, model.grids), key=lambda x: x[0][0])  # finest first (the PE follows it)
    d = {"NT_IN": IN, "NT_H": H, "NT_COOPVEC": int(coopvec)}
    for i in range(3):
        d[f"NT_C{i}"] = gs[i][0][1] if i < len(gs) else 0
        d[f"NT_D{i}"] = gs[i][0][0] if i < len(gs) else 1
    dev = make_device(d)
    lin = [m for m in model.mlp if hasattr(m, "weight")]
    w1 = np.zeros((H, IN), np.float16)
    w1[:, : cfg.n_feat] = lin[0].weight.detach().cpu().numpy()  # timing only: feature order is not remapped
    w2 = lin[1].weight.detach().cpu().numpy().astype(np.float16)
    w3 = lin[2].weight.detach().cpu().numpy().astype(np.float16)
    b = np.concatenate([lin[0].bias.detach().cpu().numpy(), lin[1].bias.detach().cpu().numpy(),
                        lin[2].bias.detach().cpu().numpy()]).astype(np.float16)
    grids = [g.detach().cpu().numpy()[0].transpose(1, 2, 0).astype(np.float16) for _, g in gs]
    while len(grids) < 3:
        grids.append(np.zeros(4, np.float16))
    mk = lambda a: dev.create_buffer(usage=BUF, data=np.ascontiguousarray(a).ravel())  # noqa: E731
    out = dev.create_buffer(usage=BUF, element_count=n, struct_size=4)
    t0 = time.perf_counter()
    k = dev.create_compute_kernel(dev.load_program("ntc.slang", ["ntc_decode"]))
    compile_s = time.perf_counter() - t0
    res = {"compile_s": compile_s}
    v = {"g_t0": mk(grids[0]), "g_t1": mk(grids[1]), "g_t2": mk(grids[2]), "g_tw1": mk(w1), "g_tw2": mk(w2), "g_tw3": mk(w3), "g_tb": mk(b),
         "g_tout": out, "g_size": size, "g_count": n}
    for coh in (1, 0):
        v["g_coherent"] = coh
        dt = _time(lambda: k.dispatch([65536, n // 65536, 1], vars=v), dev)
        res["coherent" if coh else "hashed"] = {"ms": dt * 1e3, "gsamples_s": n / dt / 1e9, "ns_per_sample": dt / n * 1e9}
    return res


def bc(encoded, size: int, n: int | None = None) -> dict:
    """``encoded``: name -> (format, (blocks, 16|8) uint8) at ``size``; falls back to RGBA8 if BC upload fails."""
    n = n or N_SAMPLES
    dev = make_device({"NT_C0": 4, "NT_D0": 4, "NT_C1": 0, "NT_D1": 1, "NT_C2": 0, "NT_D2": 1, "NT_IN": 16,
                       "NT_H": 16, "NT_COOPVEC": 0})
    texs, fmt_used = [], []
    for fmt, data in encoded:
        try:
            t = dev.create_texture(format=fmt, width=size, height=size, usage=spy.TextureUsage.shader_resource,
                                   data=np.ascontiguousarray(data).reshape(size // 4, -1))
            fmt_used.append(str(fmt))
        except Exception as e:  # noqa: BLE001
            t = dev.create_texture(format=spy.Format.rgba8_unorm, width=size, height=size,
                                   usage=spy.TextureUsage.shader_resource,
                                   data=np.zeros((size, size, 4), np.uint8))
            fmt_used.append(f"rgba8 (BC upload failed: {type(e).__name__}: {str(e)[:80]})")
        texs.append(t)
    samp = dev.create_sampler(min_filter=spy.TextureFilteringMode.linear, mag_filter=spy.TextureFilteringMode.linear)
    out = dev.create_buffer(usage=BUF, element_count=n, struct_size=4)
    k = dev.create_compute_kernel(dev.load_program("ntc.slang", ["bc_fetch"]))
    v = {"g_bc0": texs[0], "g_bc1": texs[1], "g_bc2": texs[2], "g_bc3": texs[3], "g_samp": samp, "g_tout": out,
         "g_count": n, "g_size": size}
    res = {"formats": fmt_used}
    for coh in (1, 0):
        v["g_coherent"] = coh
        dt = _time(lambda: k.dispatch([65536, n // 65536, 1], vars=v), dev)
        res["coherent" if coh else "hashed"] = {"ms": dt * 1e3, "gsamples_s": n / dt / 1e9, "ns_per_sample": dt / n * 1e9}
    return res
