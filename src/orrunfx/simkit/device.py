# SPDX-License-Identifier: GPL-3.0-or-later
"""The sims' Vulkan device: same adapter choice as the Slang renderer (``orrunfx.core.vulkan_backend.pick``:
hardware Vulkan first, else Mesa lavapipe, ``ORRUNFX_RENDERER`` forces), but a device of its own, made in the
sim worker process (sims run out of process; a renderer device cannot be shared across processes)."""

from __future__ import annotations

import os
from pathlib import Path

from ..folders import app_dir

SHADERS = Path(__file__).resolve().parent / "shaders"


def include_paths() -> list:
    """simkit's shaders, then the renderer's (brick_read.slang is shared with it, not forked)."""
    import importlib.util

    out = [SHADERS]
    spec = importlib.util.find_spec("orrunrender")
    if spec is not None and spec.submodule_search_locations:
        out.append(Path(next(iter(spec.submodule_search_locations))) / "slang")
    else:  # a source checkout without Orrastra Render installed (CI test shards): the renderer's own folder
        src = SHADERS.parents[3] / "experimental" / "orrun-render" / "src" / "orrunrender" / "slang"
        if src.is_dir():
            out.append(src)
    return out
_DEVICE = None


def cache_dir() -> Path:
    """Where the sims' compiled shaders and Vulkan pipelines persist between runs (SlangPy's shader cache):
    ``ORRUNFX_SIMKIT_CACHE``, else the user's cache folder, one folder per SlangPy version."""
    import sys

    env = os.environ.get("ORRUNFX_SIMKIT_CACHE")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    try:
        from importlib.metadata import version

        v = version("slangpy")
    except Exception:  # noqa: BLE001 - a frozen app without its metadata
        v = "unknown"
    return app_dir(base) / "simkit-shaders" / v


MODULES = {  # every replay kernel of the kit, compiled by warm()
    "scan.slang": ("scan_tiles", "scan_add"),
    "sort.slang": ("sort_tiles", "sort_scatter"),
    "hashgrid_build.slang": ("hg_clear", "hg_keys", "hg_ranges"),
    "bvh_build.slang": ("bv_reset", "bv_prims", "bv_morton", "bv_topology", "bv_propagate", "bv_finalize"),
}


def warm(rp) -> dict:
    """Compile the kit's kernels into the shader cache (the sim worker calls it once at start, so the first
    sim frame never waits on a compile). Returns seconds per module."""
    import time

    from .prims import Kernels

    out = {}
    for mod, entries in MODULES.items():
        t = time.perf_counter()
        Kernels.get(rp, mod, entries)
        out[mod] = round(time.perf_counter() - t, 3)
    return out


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


def need_sim_device(what: str):
    """The sim device, or a refusal a person can act on. ``what`` needs it, in the plural: "Rigid bodies and breakables"."""
    try:
        return sim_device()
    except Exception as exc:  # no usable GPU driver, whatever it says
        raise RuntimeError(f"{what} need a Vulkan graphics driver, and none works here ({exc}). "
                           "Update the graphics driver, or install 'Mesa software Vulkan' in the Components window.") from None


def sim_device():
    """This process's sim device, made once."""
    global _DEVICE
    if _DEVICE is None:
        luid = None
        from ..core import vulkan_backend

        b = vulkan_backend.pick()
        if not b.usable:
            raise RuntimeError(f"no Vulkan device for the sims: {b.reason}")
        luid = b.luid
        cache = cache_dir()
        try:
            cache.mkdir(parents=True, exist_ok=True)
        except OSError:  # a read-only home: compile every run instead
            cache = None
        _DEVICE = make_device(luid, cache)
    return _DEVICE
