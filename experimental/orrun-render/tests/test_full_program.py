"""The path tracer with every feature (what the app's live view compiles) draws the same bits as the programs that leave
out what a scene has none of: render_picture's (still=True) and the one the live view's tests use (conftest.trim_view).

On lavapipe the full program takes over five minutes and 6 GB to compile with LLVM's optimiser, so all pictures here are
drawn in a process of their own without it (GALLIVM_PERF=nopt: a third of the time, half the memory; its compiler
recurses deeply, hence the stack)."""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

SCENES = ("glossy", "hair")  # (all of test_slang._still_scenes were compared on 2026-12-22)


def _stack() -> None:
    import resource

    hard = resource.getrlimit(resource.RLIMIT_STACK)[1]
    want = 1 << 30
    resource.setrlimit(resource.RLIMIT_STACK, (want if hard == resource.RLIM_INFINITY else min(want, hard), hard))


@pytest.mark.timeout(1600)  # 190 to 480 s on GitHub's other machines, over 850 s on an AMD EPYC 7763 (2026-12-29)
def test_the_full_program_draws_what_the_smaller_ones_draw():
    pytest.importorskip("slangpy")
    from test_slang import _vulkan_ok

    if not _vulkan_ok():
        pytest.skip("no Vulkan device (install mesa-vulkan-drivers)")
    out = subprocess.run([sys.executable, __file__], env={**os.environ, "GALLIVM_PERF": "nopt"}, capture_output=True,
                         text=True, timeout=1500, preexec_fn=_stack if sys.platform == "linux" else None)
    assert out.returncode == 0 and "all the same" in out.stdout, (out.returncode, out.stdout[-2000:], out.stderr[-4000:])


def main() -> None:
    from conftest import trim_view
    from test_slang import _still_scenes

    from orrunrender.slang import SlangRenderer, make_device
    from orrunrender.slang.realtime import RealtimeFrame

    def live(r) -> np.ndarray:
        rf = RealtimeFrame(r)
        for _ in range(3):
            rf.frame()
        return rf.linear()

    dev, small = make_device("vulkan"), make_device("vulkan")
    scenes = _still_scenes()
    for name in SCENES:
        scene = scenes[name][0]
        with SlangRenderer(scene, device=dev) as full, SlangRenderer(scene, device=small, still=True) as still:
            assert full.kernel is not still.kernel
            a, b = full.render(4, seed=3), still.render(4, seed=3)
            assert np.isfinite(a).all() and a.max() > 0.0 and np.array_equal(a, b), name
        # a view on the device made the full program already: a still draws with that one, nothing more to compile
        assert SlangRenderer(scene, device=dev, still=True).kernel is full.kernel
    scene = scenes["glossy"][0]
    a = live(SlangRenderer(scene, device=dev))
    with pytest.MonkeyPatch.context() as mp:
        trim_view(mp, SlangRenderer)
        r = SlangRenderer(scene, device=small)
        assert r.still_switches()["PT_LIVE"] and not r.still_switches()["PT_SSS"]
        b = live(r)
    assert np.isfinite(a).all() and a.max() > 0.0 and np.array_equal(a, b), "live view"
    print("all the same")


if __name__ == "__main__":
    main()
