"""Real device-loss check (Windows, 4090; owner-approved one-off): hang a compute shader past the Windows GPU
timeout (TDR, 2 s) so the driver resets, then check that render_picture drops the lost device and renders the
same picture again on a new one, from the scene's CPU-side brick data. Prints ``DEVICE_LOSS {json}``.
Never run it on lavapipe or Linux: there is no timeout and the hang never ends."""
from __future__ import annotations

import json
import sys
import time

import numpy as np

HANG = """
RWStructuredBuffer<uint> out_buf;
uniform uint seed;
uniform uint count;
[shader("compute")]
[numthreads(64, 1, 1)]
void hang(uint3 tid: SV_DispatchThreadID)
{
    // count * count LCG steps whose result is written, so the compiler can't drop the loop (run 49729561436's
    // "loop until x == 0" was folded away: it returned in 47 ms). count = 0xFFFFFFFF never ends in practice,
    // so the Windows GPU timeout fires.
    uint x = seed + tid.x;
    for (uint i = 0; i < count; i++)
        for (uint j = 0; j < count; j++)
            x = x * 1664525u + 1013904223u;
    out_buf[tid.x] = x;
}
"""


def _gpu_events_since(t: float) -> list:
    """Windows System-log entries for a GPU timeout since ``t``: Display 4101 ("display driver stopped responding
    and has recovered") and nvlddmkm 13/14/153 (NVIDIA engine reset / TDR)."""
    import subprocess

    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t - 5))
    ps = (
        "Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=[datetime]'" + since + "'} -ErrorAction "
        "SilentlyContinue | Where-Object { ($_.ProviderName -eq 'Display' -and $_.Id -eq 4101) -or "
        "($_.ProviderName -eq 'nvlddmkm' -and $_.Id -in 13,14,153) } | "
        "ForEach-Object { '{0} {1} {2}' -f $_.ProviderName, $_.Id, $_.TimeCreated.ToString('s') }"
    )
    try:
        p = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60)
        return [line for line in p.stdout.splitlines() if line.strip()] or [f"none ({p.stderr.strip()[:200]})"]
    except Exception as e:  # noqa: BLE001
        return [f"error: {type(e).__name__}: {e}"[:200]]


def main() -> int:
    if not sys.platform.startswith("win"):
        print('DEVICE_LOSS {"skipped": "Windows only (TDR)"}')
        return 0
    import slangpy as spy
    from orrunrender.bench.field import scene_for, u0_bricks

    import orrunrender.slang as SR

    sc = scene_for("hard", 128, "diffuse", bricks=u0_bricks("hard"))
    r: dict = {}
    a = SR.render_picture(sc, spp=16, api="vulkan")
    _, dev = SR.shared_device("vulkan")
    started = time.time()
    t0 = time.perf_counter()
    try:
        mod = dev.load_module_from_source("hang_mod", HANG)
        prog = dev.link_program([mod], [mod.entry_point("hang")])
        k = dev.create_compute_kernel(prog)
        buf = dev.create_buffer(element_count=64 * 1024, struct_size=4, usage=spy.BufferUsage.unordered_access)
        enc = dev.create_command_encoder()
        with enc.begin_compute_pass() as pe:
            cur = spy.ShaderCursor(pe.bind_pipeline(k.pipeline))
            cur["out_buf"] = buf
            cur["seed"] = 12345
            cur["count"] = 0xFFFFFFFF
            pe.dispatch([64 * 1024, 1, 1])
        dev.submit_command_buffer(enc.finish())
        dev.wait()
        r["hang_returned"] = "no error from wait()"
        try:  # a finished hang writes 65536 LCG values; a killed one leaves zeros or fails to read back
            out = buf.to_numpy().view(np.uint32)
            r["hang_out_nonzero"] = int(np.count_nonzero(out))
        except Exception as e:  # noqa: BLE001
            r["hang_readback_error"] = f"{type(e).__name__}: {e}"[:300]
    except Exception as e:  # noqa: BLE001  (expected: device removed / lost)
        r["hang_error"] = f"{type(e).__name__}: {e}"[:400]
    r["reset_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    try:
        b = SR.render_picture(sc, spp=16, api="vulkan")  # first try hits the lost device, drops it, retries
        r["recovered_s"] = time.perf_counter() - t0
        r["same_image"] = bool(np.array_equal(a, b))
        r["same_device"] = SR.shared_device("vulkan")[1] is dev  # False = render_picture rebuilt it
    except Exception as e:  # noqa: BLE001
        r["recover_error"] = f"{type(e).__name__}: {e}"[:400]
    r["windows_gpu_events"] = _gpu_events_since(started)
    print("DEVICE_LOSS " + json.dumps(r), flush=True)
    return 0 if r.get("same_image") else 1


if __name__ == "__main__":
    sys.exit(main())
