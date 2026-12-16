# SPDX-License-Identifier: GPL-3.0-or-later
"""The sims' Vulkan device: same adapter choice as the Slang renderer (``orrunrender.slang.backend.pick``:
hardware Vulkan first, else Mesa lavapipe, ``ORRUNFX_RENDERER`` forces), but a device of its own, made in the
sim worker process (sims run out of process; a renderer device cannot be shared across processes)."""

from __future__ import annotations

import os
from pathlib import Path

SHADERS = Path(__file__).resolve().parent / "shaders"


def include_paths() -> list:
    """simkit's shaders, then the renderer's (brick_read.slang is shared with it, not forked)."""
    import importlib.util

    out = [SHADERS]
    spec = importlib.util.find_spec("orrunrender")
    if spec is not None and spec.submodule_search_locations:
        out.append(Path(next(iter(spec.submodule_search_locations))) / "slang")
    return out
_DEVICE = None


def make_device(luid=None, cache: Path | None = None):
    import slangpy as spy

    opts = spy.SlangCompilerOptions()
    opts.include_paths = include_paths()
    kw = {}
    if luid:
        kw["adapter_luid"] = list(luid)
    if cache is not None:
        kw["shader_cache_path"] = str(cache)
    debug = os.environ.get("ORRUN_GPU_DEBUG") == "1"  # driver validation layers (diagnostics)
    return spy.Device(type=spy.DeviceType.vulkan, enable_debug_layers=debug, enable_hot_reload=False,
                      compiler_options=opts, **kw)


def sim_device():
    """This process's sim device, made once."""
    global _DEVICE
    if _DEVICE is None:
        luid = None
        try:
            from orrunrender.slang import backend
        except ImportError:  # renderer not installed: the driver's default adapter
            backend = None
        if backend is not None:
            b = backend.pick()
            if not b.usable:
                raise RuntimeError(f"no Vulkan device for the sims: {b.reason}")
            luid = b.luid
        _DEVICE = make_device(luid)
    return _DEVICE
