"""Make the real-time view's GPU programs ahead of its first frame, in a process of its own.

SlangPy makes a compute pipeline when it is first bound, and holds Python's lock while the driver compiles it. The
path tracer's takes from many seconds to minutes the first time (a new version, a new driver), so on a window's thread,
or on any thread of the window's process, the window stops answering and Windows offers to close it (the Rendered
crash of 2026-12-21, docs/plans/rendered-first-compile.md). Here a helper process makes the same programs through
the same shader cache, which keeps the compiled pipelines too, so the window's process then only reads them.

``python -m orrunrender.slang.warm [kind] [view] [display]``: kind (:func:`kind_of`) 1 for the neural texture tier's programs,
2 for those that draw ground surfaces, 3 for both.
Prints ``WARM {program: seconds}``."""

from __future__ import annotations

import json
import sys
import time

# every program SlangRenderer and RealtimeFrame bind for a view: (file, entry point, links the neural tier's mode)
PROGRAMS = (("rt.slang", "cache_samples", True), ("rt_update.slang", "cache_update", True),
            ("pt.slang", "pt_main", True), ("pt.slang", "restir_spatial", True),
            *(("post.slang", e, False) for e in ("temporal", "atrous", "clamp_hot", "remod", "display", "blend",
                                                    "still_demod", "still_mix")))


def wants_neural(scene, textures: str = "auto", texture_budget: int | None = None, ntc_settings=None) -> bool:
    """Whether a renderer made with these settings would draw ``scene`` with the neural texture tier's programs.
    Touches no GPU: any thread."""
    from types import SimpleNamespace

    from . import ntc
    from .renderer import SlangRenderer

    if textures == "neural":  # every store that can be (the renderer bakes what has no model yet)
        return any(not ntc.eligible(inst.bricks) for inst in scene.fields)
    pick = SimpleNamespace(_ntc_allowed=lambda: True, dev=None)
    models, _ = SlangRenderer._ntc_pick(pick, scene, textures, texture_budget, ntc_settings, lambda *_: None)
    return bool(models)


def kind_of(scene, *settings) -> int:
    """Which programs a renderer of ``scene`` binds: 1 (:func:`wants_neural` with ``settings``) + 2 (ground surfaces)."""
    return int(wants_neural(scene, *settings)) + 2 * any(inst.bricks.ground is not None for inst in scene.fields)


def colour_key(view: str, display: str) -> tuple[str, str]:
    """The (view, display) a display program is made for: AgX and Standard on sRGB are one program."""
    from .. import ocio

    v = ocio.view_name(view)
    return ("AgX", "sRGB") if v in ("AgX", "Standard") and display == "sRGB" else (v, display)


def warm(dev, kind: int = 0, view: str = "AgX", display: str = "sRGB", tell=None) -> dict[str, float]:
    """Make every pipeline of ``PROGRAMS`` on ``dev`` (and the display pass of an OCIO view); seconds for each. ``tell(k, n)``
    hears how many of them are made."""
    from . import ntc
    from .realtime import ocio_display_program
    from .renderer import GROUND, shared_kernel

    mode = (ntc.mode_for(dev) if int(kind) & 1 else 0) + (GROUND if int(kind) & 2 else 0)
    out = {}
    for k, (file, entry, tiles) in enumerate(PROGRAMS):
        if tell is not None:
            tell(k, len(PROGRAMS))
        t = time.perf_counter()
        shared_kernel(dev, file, [entry], mode if tiles else 0)[1].pipeline  # noqa: B018 - made on first use
        out[entry] = round(time.perf_counter() - t, 3)
    t = time.perf_counter()
    made = ocio_display_program(dev, view, display)
    if made is not None:
        dev.create_compute_kernel(made[0]).pipeline  # noqa: B018
        out["display_ocio"] = round(time.perf_counter() - t, 3)
    return out


def main(argv: list[str] | None = None) -> int:
    from . import backend
    from .renderer import make_device, shader_cache_dir

    argv = list(sys.argv[1:] if argv is None else argv)
    kind = int(argv[0]) if argv and argv[0].isdigit() else 0
    view, display = (argv[1:3] + ["AgX", "sRGB"][len(argv[1:3]):])
    b = backend.pick()
    if not b.usable:
        print(f"no GPU: {b.reason}", file=sys.stderr)
        return 1
    cache = shader_cache_dir()
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    dev = make_device("vulkan", luid=b.luid, cache=cache)
    try:
        print("WARM " + json.dumps(warm(dev, kind, view, display, lambda k, n: print(f"AT {k} {n}", flush=True))), flush=True)
    finally:
        dev.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
