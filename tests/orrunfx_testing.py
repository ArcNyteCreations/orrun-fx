# SPDX-License-Identifier: GPL-3.0-or-later
"""Helpers shared by test modules (imported by name; a conftest.py cannot be, since there are several)."""

from __future__ import annotations

import os
from contextlib import contextmanager

FUZZ_SCALE = float(os.environ.get("ORRUNFX_FUZZ_SCALE", "1"))


def examples(n: int) -> int:
    """Scale a test's Hypothesis example count by ORRUNFX_FUZZ_SCALE."""
    return max(1, int(n * FUZZ_SCALE))


def cuda_device() -> str | None:
    import warp as wp

    wp.init()
    return "cuda:0" if wp.is_cuda_available() else None


# Wall-clock limits fail only where the machine is ours alone: nightly runs and ORRUNFX_STRICT_TIMING=1, on the PC
# or a dev machine. GitHub's hosted runners are shared VMs (2-5x slower at random), so there a slow run is a
# warning even at night: the nightly Windows/Linux jobs were red on speed gates alone (0.45 s vs 0.3 s, issue 259).
# A correctness check never goes through here. tests/cloud/test_ci_health.py rejects raw `assert time...`.
STRICT_TIMING = any(os.environ.get(v, "") not in ("", "0") for v in ("ORRUNFX_STRICT_TIMING", "ORRUNFX_NIGHTLY")) and (
    os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted")


def check_speed(ok: bool, message: str) -> None:
    """A speed/time limit: fails on strict (nightly) runs, warns on pull-request runs."""
    if ok:
        return
    if STRICT_TIMING:
        raise AssertionError(message)
    import warnings

    warnings.warn(f"speed limit missed (fails only nightly): {message}", stacklevel=2)


def assert_fast(seconds: float, limit: float, what: str = "it") -> None:
    check_speed(seconds < limit, f"{what} took {seconds:.2f} s (limit {limit:g} s)")


# CPU vs CUDA tolerance policy (backlog B42; docs/TESTING.md "CPU and GPU agreement"). Every comparison of a
# kernel's output across devices, or against a numpy reference, names its kind instead of picking numbers:
#   exact        integer kernels, index and graph builds, sorts, counts, and "repeatable" mode runs
#   elementwise  float32 per-element maths: CUDA contracts a*b+c into one FMA and uses its own sqrt/exp
#   reduction    sums, norms, dot products and atomics: the order of float additions differs by device
#   solver       a few steps of a simulation that is not chaotic (rigid bodies): about a millimetre
# Chaotic sims (SPH liquid, smoke, cloth contact) diverge particle by particle: compare what a shot depends on
# (volume, water level, where bodies end up), as tests/physics/test_cpu_gpu.py does, never raw arrays.
TOLERANCE: dict[str, tuple[float, float]] = {  # kind -> (rtol, atol)
    "exact": (0.0, 0.0),
    "elementwise": (1e-6, 1e-6),
    "reduction": (1e-4, 1e-5),
    "solver": (0.0, 1e-3),
}


def assert_close(kind: str, actual, expected, what: str = "values") -> None:
    """Assert two arrays agree within the tolerance policy for `kind` (TOLERANCE above)."""
    import numpy as np

    if kind not in TOLERANCE:
        raise ValueError(f"unknown tolerance kind {kind!r}; one of {sorted(TOLERANCE)}")
    a, e = np.asarray(actual), np.asarray(expected)
    if a.shape != e.shape:
        raise AssertionError(f"{what}: shape {a.shape} != {e.shape}")
    rtol, atol = TOLERANCE[kind]
    msg = f"{what} differ beyond the {kind!r} tolerance (rtol={rtol:g}, atol={atol:g})"
    if kind == "exact":
        np.testing.assert_array_equal(a, e, err_msg=msg)
    else:
        np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, err_msg=msg)


def devices() -> list:
    """Parameters for a test that must pass on every device: "cpu" always, "cuda:0" as a `gpu` test (runs with
    --gpu on the 4090 or a pod). Use with `on_device`:

        @pytest.mark.parametrize("device", devices())
        def test_kernel(device):
            device = on_device(device)
    """
    import pytest

    return ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu, id="cuda")]


def on_device(device: str) -> str:
    """`device`, or skip the test when it is CUDA and no CUDA device is present."""
    if device.startswith("cuda") and cuda_device() is None:
        import pytest

        pytest.skip("no CUDA device")
    return device


# Poll timeouts (waiting for a cook, a window to go idle) are not speed limits: they only end a hang. A loaded
# runner may need more, so they scale with ORRUNFX_WAIT_SCALE. UI tests wait through here instead of copying a
# `time.time() < end` loop (tests/test_wait_loops.py rejects new copies).
WAIT_SCALE = float(os.environ.get("ORRUNFX_WAIT_SCALE", "1"))


@contextmanager
def renderer_source():
    """Orrun Render's source on the import path, for its parts that need numpy alone, where it isn't installed.

    Its modules go away again: one left behind makes the renderer count as installed for every later test of that
    worker, and the Rendered view's tests then compile its shaders on the processor for over 20 minutes (12-26 nightly)."""
    import sys
    from importlib.util import find_spec
    from pathlib import Path

    if find_spec("orrunrender") is not None:
        yield
        return
    src = str(Path(__file__).parents[1] / "experimental" / "orrun-render" / "src")
    sys.path.insert(0, src)
    try:
        yield
    finally:
        sys.path.remove(src)
        for name in [m for m in sys.modules if m.partition(".")[0] == "orrunrender"]:
            del sys.modules[name]


def wait_until(cond, timeout: float = 300, *, pump=None, step: float = 0.01, what: str = "") -> None:
    """Call ``pump`` (e.g. ``app.processEvents``) until ``cond()`` is true; fail after ``timeout`` x WAIT_SCALE s.

    ``what`` may be a string or a callable returning one, for a message built when the wait fails."""
    import time

    end = time.monotonic() + timeout * WAIT_SCALE
    while not cond():
        if time.monotonic() >= end:
            detail = what() if callable(what) else what
            raise AssertionError(f"timed out after {timeout * WAIT_SCALE:g} s" + (f": {detail}" if detail else ""))
        if pump is not None:
            pump()
        time.sleep(step)


def look_still(name: str, image) -> "os.PathLike | None":
    """Save a still for the look judges when ``ORRUNFX_LOOK_OUT`` names a folder (the GPU nightly sets it for
    tests marked ``look_still``; .github/workflows/gpu-tests.yml posts them to the "Look check: gpu-nightly"
    issue). ``image`` is an HxWx3/4 uint8 array or a QImage. Returns the path, or None when not collecting."""
    out = os.environ.get("ORRUNFX_LOOK_OUT")
    if not out:
        return None
    from pathlib import Path

    path = Path(out) / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(image, "save"):  # QImage
        image.save(str(path))
    else:  # plain PNG with the standard library (Pillow is not a dev dependency)
        import struct
        import zlib

        import numpy as np

        px = np.ascontiguousarray(image, dtype=np.uint8)
        h, w, c = px.shape
        raw = b"".join(b"\0" + px[y].tobytes() for y in range(h))

        def chunk(kind: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        ihdr = struct.pack(">IIBBBBB", w, h, 8, 6 if c == 4 else 2, 0, 0, 0)
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw))
                         + chunk(b"IEND", b""))
    return path


def still_water(solver, x, v, h: float, mass: float, density: float = 1000.0):
    """Water particles that stay as given, for a hair solver to read (what ``LiquidSolver.liquid_field`` hands it)."""
    from types import SimpleNamespace

    import numpy as np

    from orrunfx.coupling.liquid import CoreLiquid
    from orrunfx.simkit.prims import buffer

    bufs = {k: buffer(solver.sim.dev, 12 * len(a), np.ascontiguousarray(a, np.float32)) for k, a in (("x", x), ("v", v))}
    return CoreLiquid(SimpleNamespace(n=len(x), bufs=bufs), h, mass, density)


def fbx():
    """The "fbx" of a parametrized test that reads one: skipped without the compiled core, which holds the reader."""
    import pytest

    from orrunfx.core import native

    return pytest.param("fbx", marks=pytest.mark.skipif(not native.has("fbx_scene"), reason="needs the compiled core"))
