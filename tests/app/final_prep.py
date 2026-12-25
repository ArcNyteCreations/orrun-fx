# SPDX-License-Identifier: GPL-3.0-or-later
"""Where a final render's time goes outside the picture itself (docs/plans/faster-finals.md). Not a pytest file.
slang-render workflow: cmd=tests/app/final_prep.py, app=true, target=moonhome; or ``python tests/app/final_prep.py <out> [case ...]``.

Cases: ``why`` (what the wall's picture spends its time on), a wood (broadleaf, 90 m, as tests/app/plant_shots.py), the destruction wall and the steel plate (as
tests/app/destruction_shots.py). Prints PREP <json>: seconds in each step of every frame, what the scene holds, the functions
that take the longest, and the picture as a VK_SHOT line. PREP_QUICK=1: tiny pictures for a smoke run."""

from __future__ import annotations

import cProfile
import functools
import json
import os
import pstats
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / "scripts")]
import library_pictures as LP  # noqa: E402, F401  (keeps the person's own Library out of this)
from vk_gate import _log_shot  # noqa: E402

QUICK = bool(os.environ.get("PREP_QUICK"))
SPENT: dict[str, float] = {}


def timed(owner, name: str, label: str) -> None:
    f = getattr(owner, name)

    @functools.wraps(f)
    def g(*a, **k):
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            SPENT[label] = SPENT.get(label, 0.0) + time.perf_counter() - t
    setattr(owner, name, g)


def watch() -> None:
    from orrunrender.slang import FilmRenderer
    from orrunrender.slang.renderer import SlangRenderer

    import orrunfx.core.snapshot as S
    import orrunfx.render.orrun as O
    from orrunfx.core.commands import Engine

    for owner, name, label in ((Engine, "step", "step"), (S, "snapshot", "snapshot"), (O, "shot_from_engine", "shot"), (O, "build_scene", "build"),
                               (O, "add_motion", "motion"), (O, "render_scene", "render_scene"), (FilmRenderer, "__init__", "film_init"),
                               (FilmRenderer, "render", "film_render"), (FilmRenderer, "denoised", "denoise"), (O, "write_picture", "write")):
        timed(owner, name, label)
    init = SlangRenderer.__init__

    @functools.wraps(init)
    def told(self, scene, *a, **k):
        init(self, scene, *a, **k)
        SPENT.update({f"film.{x}": v for x, v in self.timings.items()})
        n = [len(m.triangles) for m in scene.meshes]
        SPENT.update(meshes=len(n), triangles=sum(n), copies=sum(len(m.copies) for m in scene.meshes if m.copies is not None),
                     moving=len(getattr(self, "_mo_tris", ())), mb=round(self.nbytes / 1e6), volumes=len(scene.volumes))
    SlangRenderer.__init__ = told

    def close(self) -> None:  # as SlangRenderer.close, one thing at a time
        dev, own, slow = self.__dict__.pop("dev", None), self.__dict__.pop("_own_dev", False), {}
        if dev is None or not own:
            return
        for k in list(self.__dict__):
            t = time.perf_counter()
            self.__dict__.pop(k, None)
            slow[k] = time.perf_counter() - t
        t = time.perf_counter()
        dev.close()
        slow["(device)"] = time.perf_counter() - t
        SPENT["close"] = SPENT.get("close", 0.0) + sum(slow.values())
        print("PREP " + json.dumps({"closing": {k: round(v, 2) for k, v in sorted(slow.items(), key=lambda x: -x[1])[:5]}}), flush=True)
    SlangRenderer.close = close


def render(e, name: str, out: Path, profile: bool = False, **kw) -> dict:
    from PySide6.QtGui import QImage

    SPENT.clear()
    p = cProfile.Profile() if profile else None
    t = time.perf_counter()
    if p:
        p.enable()
    r = e.render_final(output=str(out / f"{name}.png"), **kw)
    if p:
        p.disable()
    row = {"total": time.perf_counter() - t, **SPENT}
    row = {k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}
    if p:
        st = pstats.Stats(p)
        for by in ("tottime", "cumulative"):
            st.sort_stats(by)
            for f in st.fcn_list[:32]:
                _, n, own, cum, _ = st.stats[f]
                print(f"  {name} {by[:3]} {own:8.2f} {cum:8.2f} {n:9d} {Path(f[0]).name}:{f[1]} {f[2]}")
    else:
        print("PREP " + json.dumps({name: row}), flush=True)
        _log_shot(name, QImage(str(r["image"])))
    return row


def wood(out: Path) -> None:
    import plant_shots as PS

    t = time.perf_counter()
    e, node = PS.landscape("broadleaf forest", 40.0 if QUICK else 90.0, 0.3)
    e.geometry(node)
    print(f"PREP wood grown in {time.perf_counter() - t:.1f} s", flush=True)
    PS.stand_in(e, node, 30.0, "partly_cloudy")
    e.set_render_settings(denoise=True)
    e.set_lighting(exposure=4.8)
    small = dict(width=160, height=90, spp=2 if QUICK else 16)
    render(e, "wood_first", out, True, **small)  # (compiles)
    render(e, "wood_again", out, **small)
    render(e, "wood_profile", out, True, **small)
    render(e, "wood_three", out, frames="1-3", **small)  # (three frames in one go: only the first is prepared from scratch)
    if not QUICK:
        render(e, "wood", out, width=1600, height=900, spp=64)


def clip(name: str, frames):
    def run(out: Path) -> None:
        import destruction_shots as DS

        DS.SIZE = (160, 90, 2) if QUICK else (1280, 720, 64)

        def frames_of(e, out, _name, _last, camera, _stills=()):
            w, h, spp = DS.SIZE
            e.set_render_settings(width=w, height=h, spp=spp, denoise=True, motion_blur=True, shutter=0.5, camera=camera)
            for k in frames[:2] if QUICK else frames:
                render(e, f"{name}_{k}", out, frames=str(k))
            render(e, f"{name}_profile", out, True, frames=str(frames[-1] + 1))
            return {}
        DS._clip = frames_of
        getattr(DS, name)(out)
    return run


def why(out: Path) -> None:
    """Frame 3 of the wall traced again with one thing changed at a time, on the same card in the same minute: what the picture's
    own time goes into."""
    import copy

    import destruction_shots as DS
    import orrunfx.render.orrun as O
    from orrunrender.slang import FilmRenderer

    held = []
    was = O.render_scene

    def keep(scene, *a, **k):
        held[:] = [scene]
        return was(scene, *a, **k)

    def third(e, out, *_a, **_k):
        e.set_render_settings(width=1280, height=720, spp=2 if QUICK else 64, denoise=True, motion_blur=True, shutter=0.5, camera=_a[2])
        O.render_scene = keep
        try:
            e.render_final(frames="3", output=str(out / "why.png"))
        finally:
            O.render_scene = was
        return {}

    DS._clip = third
    DS.wall(out)

    def dust(sc):
        sc.volumes = []

    def sharp(sc):
        sc.shutter = 0.0

    def few(sc):
        sc.max_bounces = 2

    for name, change, solid in (("as_it_is", None, True), ("triangle_by_triangle", None, False), ("no_dust", dust, True), ("no_blur", sharp, True),
                                ("no_dust_no_blur", lambda sc: (dust(sc), sharp(sc)), True), ("two_bounces", few, True), ("again", None, True), ("triangle_by_triangle_again", None, False),
                                ("as_it_is_3", None, True), ("triangle_by_triangle_3", None, False)):
        sc = copy.copy(held[0])
        if change:
            change(sc)
        FilmRenderer.solid_pieces = solid
        t = time.perf_counter()
        r = FilmRenderer(sc, "vulkan", passes=True)
        made = time.perf_counter() - t
        r.render(1, seed=1)
        r.image()
        r.reset()
        t = time.perf_counter()
        for _ in range(1 if QUICK else 8):
            r.render(8, _image=False)
        r.image()
        print("PREP " + json.dumps({f"why_{name}": {"init": round(made, 2), "trace": round(time.perf_counter() - t, 2)}}), flush=True)
        r.close()


def plate_twice(out: Path) -> None:
    """The plate's first frames simulated twice, then twice with launches packed anew each time (as before they were made ready
    once): whether two runs of one code agree on this card, to set beside how far the two codes are apart."""
    import destruction_shots as DS
    import numpy as np
    from orrunfx.destruction.crumple import CrumpleSheets

    got = []
    ready = CrumpleSheets._round

    def anew(self, dt):
        self.__dict__.pop("_ready", None)
        return ready(self, dt)

    def run_it(e, *_a, **_k):
        e.build()
        e.step(2)
        core = next(s.core for s in e.sim.solvers.values() if hasattr(getattr(s, "core", None), "tear"))
        got.append((core.topology, len(core.faces), core.x.numpy().copy()))
        return {}

    DS._clip = run_it
    for step in (ready, ready, anew, anew):
        CrumpleSheets._round = step
        DS.plate(out)
    CrumpleSheets._round = ready
    for name, (i, j) in {"ready_ready": (0, 1), "anew_anew": (2, 3), "ready_anew": (0, 2)}.items():
        a, b = got[i], got[j]
        same = a[2].shape == b[2].shape
        print("PREP " + json.dumps({f"plate_{name}": {"changes": [a[0], b[0]], "triangles": [a[1], b[1]],
                                                      "furthest_mm": round(float(np.abs(a[2] - b[2]).max()) * 1000, 4) if same else None}}), flush=True)


CASES = {"plate_twice": plate_twice, "why": why, "wood": wood, "wall": clip("wall", (1, 2, 3, 8, 20, 30)), "plate": clip("plate", (1, 2, 4, 12))}


def main(argv: list[str]) -> int:
    out, bad = Path(argv[0] if argv else "slang-out"), 0
    out.mkdir(parents=True, exist_ok=True)
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])
    watch()
    for name in argv[1:] or CASES:
        try:
            CASES[name](out)
        except Exception:  # noqa: BLE001 - the other cases still run
            traceback.print_exc()
            bad += 1
    del app
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
