"""The slang-measure brick tracer (inline ray queries, Vulkan) with corners decoded from neural codes.

rt.slang's ``corner()`` switches to ``neural_corner()`` (neural.slang) when NEURAL_CORNER is defined, so the
walk, root finding and normals are the exact FR1 code; only where corner values come from changes. One device
per variant, since sizes and the cooperative-vector switch are compile-time defines.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import slangpy as spy

HERE = Path(__file__).resolve().parent
SM = HERE.parent / "slang-measure"
sys.path[:0] = [str(SM)]

from slang_side import BUF, SlangTracer  # noqa: E402


def make_device(defines: dict | None = None) -> spy.Device:
    opts = spy.SlangCompilerOptions()
    opts.include_paths = [SM, HERE]
    if defines:
        opts.defines = {k: str(v) for k, v in defines.items()}
    return spy.Device(type=spy.DeviceType.vulkan, enable_debug_layers=False, enable_hot_reload=False,
                      compiler_options=opts)


def defines_for(t, coopvec: bool = False, optimal: bool = False) -> dict:
    c = t.cfg
    return {"NEURAL_CORNER": 1, "NB_G": c.G, "NB_C": c.C, "NB_IN": c.IN, "NB_H": c.H,
            "NB_SAT": f"{t.sat:.6f}", "NB_BAND": f"{t.band:.6f}", "NB_COOPVEC": int(coopvec),
            "NB_OPTIMAL": int(optimal)}


def neural_buffers(dev: spy.Device, t, optimal: bool = False) -> dict:
    lat = np.ascontiguousarray(t.lat_q.reshape(len(t.lat_q), -1)).view(np.uint32).ravel()
    w1, w2 = t.w1, t.w2
    if optimal:
        def conv(w):
            n = dev.get_coop_vec_matrix_size(w.shape[0], w.shape[1], spy.CoopVecMatrixLayout.inferencing_optimal,
                                             spy.DataType.float16)
            dst = np.zeros(n // 2, np.float16)
            dev.convert_coop_vec_matrix(dst, np.ascontiguousarray(w), spy.CoopVecMatrixLayout.inferencing_optimal,
                                        spy.CoopVecMatrixLayout.row_major)
            return dst
        w1, w2 = conv(w1), conv(w2)
    return {"g_nlat": dev.create_buffer(usage=BUF, data=lat),
            "g_nq": dev.create_buffer(usage=BUF, data=np.ascontiguousarray(t.q.ravel(), np.float32)),
            "g_nw1": dev.create_buffer(usage=BUF, data=np.ascontiguousarray(w1.ravel(), np.float16)),
            "g_nw2": dev.create_buffer(usage=BUF, data=np.ascontiguousarray(w2.ravel(), np.float16)),
            "g_nbias": dev.create_buffer(usage=BUF, data=np.ascontiguousarray(t.bias, np.float16))}


class NeuralTracer(SlangTracer):
    def __init__(self, scene, t, coopvec: bool = False, optimal: bool = False):
        dev = make_device(defines_for(t, coopvec, optimal))
        self._nb = neural_buffers(dev, t, optimal)
        super().__init__(scene, "vulkan", "query", device=dev)
        self.binds.update(self._nb)
        self.name = f"neural-{t.cfg.label()}-{'coopvec' + ('-opt' if optimal else '') if coopvec else 'plain'}"


def decode_all(t, coopvec: bool = False, optimal: bool = False, reps: int = 5) -> dict:
    """Decode every corner of every brick on the GPU (the 'neural on disk, u8/f16 in VRAM' use): corners/s and
    the decoded apron (to check Slang against decode_np)."""
    dev = make_device(defines_for(t, coopvec, optimal))
    bufs = neural_buffers(dev, t, optimal)
    n = len(t.lat_q)
    total = n * 729
    out = dev.create_buffer(usage=BUF, element_count=total + 1, struct_size=2)
    t0 = time.perf_counter()
    prog = dev.load_program("rt.slang", ["nb_decode_all"])
    k = dev.create_compute_kernel(prog)
    compile_s = time.perf_counter() - t0
    rows = (total + 65535) // 65536

    def run():
        k.dispatch([65536, rows, 1], vars={"g_ndec": out, "g_nbricks": n, **bufs})

    run()
    dev.wait()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        run()
        dev.wait()
        best = min(best, time.perf_counter() - t0)
    dec = out.to_numpy().view(np.float16)[:total].astype(np.float32).reshape(n, 729)
    return {"compile_s": compile_s, "ms": best * 1e3, "gcorners_s": total / best / 1e9,
            "bricks_per_ms": n / best / 1e3, "decoded": dec}
