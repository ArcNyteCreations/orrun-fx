# SPDX-License-Identifier: GPL-3.0-or-later
"""Sims-off-Warp phase 0, gate 1: can a VBD cloth frame's launch storm run on Slang/Vulkan at a few ms of CPU?

    python src/orrunfx/simkit/bench_replay.py [--frames 5] [--scale 1] [--quick] [--json out.json]

The frame is the real one: ``data/tunic_vbd_trace.npz`` is every wp.launch of one frame of the cloth gate scene
(presets.cloth_gate, resolution 0.03, VBD, 48 substeps x 10 iterations x 7 colours: 21,024 launches) recorded
from the shipped solver. It is replayed launch for launch with three stand-in kernels of VBD's shape (the colour
solve, per-vertex passes, small bookkeeping launches; shaders/vbd_shape.slang and their Warp twins below):
"tunic" = that frame, "storm" = the frame tiled to 112k launches (the Hull scene's count). ``--scale`` grows the
vertex count (scale 10 ~ a 10k-vertex garment) without changing the launch count.

Paths measured per frame (median of ``--frames`` after warm-up):
  warp_launch  wp.launch per launch (what ships today)            CPU = enqueue time, frame = to sync
  warp_graph   the same captured once as a CUDA graph, relaunched  (Warp's best case; GPU from CUDA events)
  slangpy      SlangPy command encoder per frame (bind + dispatch per launch), submit (CPU only)
  replay       simkit.vkreplay: recorded once, resubmitted         (GPU from Vulkan timestamps)
  variants     barriers "none" (floor, unordered) and "fused" (projection: only the barriers left after phase 5a
               fuses each colour's passes; results unordered, timing only)

Gate (sims-off-warp VERDICT): replay CPU a few ms/frame (we use <= 5 ms) and replay GPU <= 1.25x warp_graph GPU.
The report goes to stdout as ``REPORT_JSON {...}``. Warp is optional (no CUDA: Slang-only numbers).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):  # run as a script from a checkout
    sys.path.insert(0, str(HERE.parents[1]))

from orrunfx.simkit.vbd_shape import TRACE, Workload, frame_schedule  # noqa: E402

CPU_GATE_MS = 5.0
GPU_GATE = 1.25


def _median(xs):
    return float(statistics.median(xs)) if xs else float("nan")


def run_slang(wl: Workload, sched, frames: int, do_slangpy: bool, device=None, variants=(("compute", False),)):
    import slangpy as spy

    from orrunfx.simkit import device as simdev
    from orrunfx.simkit.vkreplay import Replay

    dev = device or simdev.sim_device()
    bufs = wl.slang_buffers(dev)
    mod = dev.load_module(str(HERE / "shaders" / "vbd_shape.slang"))
    out = {"adapter": dev.info.adapter_name, "launches": len(sched)}
    for i, (barrier, simul) in enumerate(variants):
        fused = barrier == "fused"
        rp = Replay(dev, barrier="compute" if fused else barrier, simultaneous=simul)
        r = _replay(rp, mod, wl, bufs, sched, frames, fused)
        if i == 0:
            out.update(r)
            out["replay_barrier"] = barrier
        else:
            out[f"variant_{barrier}{'_simul' if simul else ''}"] = {k: round(v, 3) if isinstance(v, float) else v
                                                                    for k, v in r.items()
                                                                    if isinstance(v, (float, int))}
        rp.close()

    if do_slangpy:  # SlangPy's own encoder per frame, the cost replay removes (CPU only: a stand-in kernel)
        mb = dev.load_module(str(HERE / "shaders" / "vbd_bound.slang"))
        pipe = dev.create_compute_pipeline(dev.link_program([mb], [mb.entry_point("tiny_bound")]))
        cpu, wall = [], []
        for f in range(max(2, frames // 2) + 1):
            t0 = time.perf_counter()
            enc = dev.create_command_encoder()
            p = enc.begin_compute_pass()
            for kind, n, off in sched:
                c = spy.ShaderCursor(p.bind_pipeline(pipe))
                c["g_aux"] = bufs["aux"]
                c["g_n"] = min(n, wl.n_aux)
                p.dispatch([n, 1, 1])
            p.end()
            dev.submit_command_buffer(enc.finish())
            t1 = time.perf_counter()
            dev.wait()
            t2 = time.perf_counter()
            if f >= 1:
                cpu.append((t1 - t0) * 1e3)
                wall.append((t2 - t0) * 1e3)
        out.update(slangpy_cpu_ms=_median(cpu), slangpy_frame_ms=_median(wall))
    return out


def _colour_barriers(sched) -> list[bool]:
    """PROJECTION ONLY (results are unordered): the barriers left once phase 5a fuses each colour's passes into
    one dispatch: after every colour solve, and before each colour's first pass (closing the rigid block)."""
    kinds = [k for k, _, _ in sched]
    return [k == "solve" or (i + 1 < len(kinds) and kinds[i + 1] == "pass" and k != "pass")
            for i, k in enumerate(kinds)]


def _replay(rp, mod, wl, bufs, sched, frames, fused: bool = False) -> dict:
    ks = {name: rp.kernel(mod, entry) for name, entry in (("solve", "solve"), ("pass", "pass_"), ("tiny", "tiny"))}
    out = {}
    t0 = time.perf_counter()
    rec = rp.record()
    bars = _colour_barriers(sched) if fused else [True] * len(sched)
    for (kind, n, off), bar in zip(sched, bars):
        rec.dispatch(ks[kind], n, wl.push(bufs, n, off), barrier=bar)
    rec.end()
    out["barriers"] = sum(bars) if rp.barrier_mode != "none" else 0
    out["replay_record_ms"] = (time.perf_counter() - t0) * 1e3
    cpu, gpu, wall = [], [], []
    wl.reset_slang(bufs)
    for f in range(frames + 2):
        t0 = time.perf_counter()
        rec.submit(wait=False)
        t1 = time.perf_counter()
        rec.wait()
        t2 = time.perf_counter()
        if f == 0:
            out["replay_state_after_1"] = wl.read_slang(bufs)
        if f >= 2:
            cpu.append((t1 - t0) * 1e3)
            wall.append((t2 - t0) * 1e3)
            gpu.append(rec.gpu_ms())
    out.update(replay_cpu_ms=_median(cpu), replay_gpu_ms=_median(gpu), replay_frame_ms=_median(wall))
    return out


def run_warp(wl: Workload, sched, frames: int, graph_only: bool = False):
    import warp as wp

    from orrunfx.simkit import vbd_shape

    if not wp.is_cuda_available():
        return {"warp": "no CUDA device"}
    wp.init()
    dev = "cuda:0"
    arr = wl.warp_arrays(dev)
    kern = vbd_shape.warp_kernels()
    out = {"warp_device": wp.get_device(dev).name}

    def frame():
        for kind, n, off in sched:
            wp.launch(kern[kind], dim=max(n, 1), inputs=wl.warp_inputs(arr, n, off), device=dev)

    wl.reset_warp(arr)
    frame()  # compile + warm
    wp.synchronize_device(dev)
    if not graph_only:
        cpu, wall = [], []
        for f in range(max(2, frames // 2) + 1):
            t0 = time.perf_counter()
            frame()
            t1 = time.perf_counter()
            wp.synchronize_device(dev)
            t2 = time.perf_counter()
            if f >= 1:
                cpu.append((t1 - t0) * 1e3)
                wall.append((t2 - t0) * 1e3)
        out.update(warp_launch_cpu_ms=_median(cpu), warp_launch_frame_ms=_median(wall))

    wl.reset_warp(arr)
    with wp.ScopedCapture(device=dev) as cap:
        frame()
    graph = cap.graph
    wl.reset_warp(arr)
    cpu, gpu, wall = [], [], []
    e0, e1 = wp.Event(dev, enable_timing=True), wp.Event(dev, enable_timing=True)
    for f in range(frames + 2):
        t0 = time.perf_counter()
        wp.record_event(e0)
        wp.capture_launch(graph)
        wp.record_event(e1)
        t1 = time.perf_counter()
        wp.synchronize_device(dev)
        t2 = time.perf_counter()
        if f == 0:
            out["warp_state_after_1"] = wl.read_warp(arr)
        if f >= 2:
            cpu.append((t1 - t0) * 1e3)
            wall.append((t2 - t0) * 1e3)
            gpu.append(wp.get_event_elapsed_time(e0, e1))
    out.update(warp_graph_cpu_ms=_median(cpu), warp_graph_gpu_ms=_median(gpu), warp_graph_frame_ms=_median(wall))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--scale", default="1", help="vertex-count multipliers, comma list")
    ap.add_argument("--cases", default="tunic,storm")
    ap.add_argument("--quick", action="store_true", help="1/20 of the launches (lavapipe smoke)")
    ap.add_argument("--no-warp", action="store_true")
    ap.add_argument("--no-slangpy", action="store_true", help="skip SlangPy's per-frame encoder (slow on lavapipe)")
    ap.add_argument("--json", default="")
    ap.add_argument("--variants", default="compute,fused,none",
                    help="replay barrier variants measured on the first case (first = the gated one)")
    a = ap.parse_args(argv)
    report = {"cases": []}
    from orrunfx.simkit import device as simdev

    dev = simdev.sim_device()
    for scale in [int(s) for s in a.scale.split(",")]:
        wl = Workload(scale)
        for case in a.cases.split(","):
            sched = frame_schedule(wl, case, quick=a.quick)
            row = {"case": case, "scale": scale, "verts": wl.nv, "colours": wl.ncol}
            vs = [(v.split("+")[0], v.endswith("+simul")) for v in a.variants.split(",")]
            row.update(run_slang(wl, sched, a.frames, not a.no_slangpy, dev, vs))
            if not a.no_warp:
                try:
                    row.update(run_warp(wl, sched, a.frames, graph_only=case == "storm"))
                except ImportError:
                    row["warp"] = "warp not installed"
            ra, wa = row.pop("replay_state_after_1"), row.pop("warp_state_after_1", None)
            if wa is not None:
                row["max_abs_diff_vs_warp"] = float(np.max(np.abs(ra - wa)))
                row["gpu_ratio_vs_warp_graph"] = row["replay_gpu_ms"] / row["warp_graph_gpu_ms"]
            row["gate_cpu"] = row["replay_cpu_ms"] <= CPU_GATE_MS
            row["gate_gpu"] = (row["gpu_ratio_vs_warp_graph"] <= GPU_GATE) if wa is not None else None
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            report["cases"].append(row)
    report["trace"] = str(TRACE.name)
    gates = [r["gate_cpu"] for r in report["cases"]] + [r["gate_gpu"] for r in report["cases"] if r["gate_gpu"] is not None]
    report["pass"] = all(gates)
    print("REPORT_JSON " + json.dumps(report), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
