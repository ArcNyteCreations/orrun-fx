# SPDX-License-Identifier: GPL-3.0-or-later
"""Start the orrun-fx app:  python -m orrunfx.app [scene.orrun]

The packaged Windows app (orrunfx.exe) runs this too. Options:

  scene               open a scene file (double-clicking a .orrun file passes it here)
  --self-test PATH    build and step the gate scene, open and close the window, write a JSON
                      report to PATH and exit; CI runs this on the installed app
  --version           print the version and exit
  --components        open the setup window (downloads with a progress bar per tool) on its own;
                      with --then-start the app opens too, setup window on top (the installer's last page)
  --install-components IDS
                      download components without a window ("required", "all" or ids joined by
                      commas) and write a JSON report to --report; CI and silent installs use it
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

from .. import __version__


def parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="orrunfx", description="orrun-fx simulation and VFX app")
    p.add_argument("scene", nargs="?", help="scene file to open")
    p.add_argument("--self-test", metavar="PATH", help="run a quick check, write a JSON report and exit")
    p.add_argument("--version", action="store_true", help="print the version and exit")
    p.add_argument("--components", action="store_true", help="open the components setup window")
    p.add_argument("--no-agents", action="store_true",
                   help="do not let agents (orrunfx-mcp) work on this app's scene; they get a private one")
    p.add_argument("--then-start", action="store_true", help="with --components: open the app too, setup on top")
    p.add_argument("--install-components", metavar="IDS", help='"required", "all" or ids joined by commas')
    p.add_argument("--report", metavar="PATH", help="where --install-components writes its JSON report")
    p.add_argument("--shading", metavar="MODE",
                   help='start in this viewport shading: solid, lit, debug or "matcap[:NAME]" (Solid with a matcap, '
                        'cavity and outline: what the AI judges and test captures use)')
    p.add_argument("--zozo-check", metavar="PATH", help=argparse.SUPPRESS)
    return p.parse_args(argv)


ZOZO_LOAD_TIMEOUT = 180.0  # seconds


def zozo_loads(timeout: float = ZOZO_LOAD_TIMEOUT) -> str:
    """Load the installed ZOZO in a child process, so a hang is killed and shows its stack instead of
    freezing this one (a stuck import would hold Python's import lock for every later check)."""
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "zozo.json"
        cmd = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "orrunfx.app"]
        cmd += ["--zozo-check", str(out)]
        try:
            subprocess.run(cmd, timeout=timeout + 30, capture_output=True, check=False)
        except subprocess.TimeoutExpired:
            pass
        stack = Path(str(out) + ".stack")
        if out.exists():
            r = json.loads(out.read_text(encoding="utf-8"))
            if r.get("ok"):
                return r["why"]
            raise RuntimeError(r.get("why") or r.get("error"))
        where = stack.read_text(encoding="utf-8", errors="replace") if stack.exists() else "(no stack written)"
        raise RuntimeError(f"loading ZOZO did not finish in {timeout:.0f} s; it was stuck here:\n{where}")


def zozo_check(report_path: str, timeout: float = ZOZO_LOAD_TIMEOUT) -> int:
    """Child side of zozo_loads: try to load ZOZO; if it hangs, dump every thread's stack and exit."""
    import faulthandler

    stack = open(report_path + ".stack", "w", encoding="utf-8")  # noqa: SIM115 - faulthandler keeps it
    faulthandler.dump_traceback_later(timeout, exit=True, file=stack)
    try:
        from ..solvers import cloth_zozo

        ok, why = cloth_zozo.available()
        report = {"ok": ok, "why": why}
    except BaseException:  # noqa: BLE001 - the parent reports it
        report = {"ok": False, "error": traceback.format_exc()}
    faulthandler.cancel_dump_traceback_later()
    Path(report_path).write_text(json.dumps(report), encoding="utf-8")
    return 0 if report["ok"] else 1


def self_test(report_path: str) -> int:
    """Everything a broken package would trip over: imports, Warp kernels on CPU, Newton, the solvers,
    Qt widgets, icons and the theme. Writes what it found; the exit code says whether it passed."""
    report: dict = {"version": __version__, "python": sys.version.split()[0], "platform": platform.platform(),
                    "frozen": bool(getattr(sys, "frozen", False)), "checks": {}}
    ok = True

    only = [c for c in os.environ.get("ORRUNFX_SELFTEST_ONLY", "").split(",") if c]  # these checks alone (clean-machine test)

    def check(name, fn):
        if only and name not in only:
            return
        nonlocal ok
        t = time.perf_counter()
        try:
            report["checks"][name] = {"ok": True, "result": fn(), "seconds": round(time.perf_counter() - t, 2)}
        except Exception:
            ok = False
            report["checks"][name] = {"ok": False, "error": traceback.format_exc()}

    def warp():
        import warp as wp

        wp.config.quiet = True
        wp.init()
        return {"warp": wp.__version__, "cuda": bool(wp.is_cuda_available()),
                "gpu": str(wp.get_cuda_device()) if wp.is_cuda_available() else None}

    def native_core():
        """The compiled core (native/orrunfx-core) loads and works."""
        import numpy as np

        from ..core import native

        out = native.transform_points(np.ones((4, 3)), np.eye(3), translate=(1.0, 0.0, 0.0))
        assert float(out[0, 0]) == 2.0
        return {"compiled": native.available(), "version": native.version()}

    def skip_without_vulkan(e: RuntimeError) -> dict:
        """Skipped where no Vulkan driver can be had: a dev checkout on a machine with none (the app ships lavapipe),
        or an elevated process, where the loader ignores the bundled lavapipe (CI registers it and checks again)."""
        from ..core.vulkan_backend import ELEVATED

        if "no Vulkan device" in str(e) and (not getattr(sys, "frozen", False) or ELEVATED in str(e)):
            return {"skipped": str(e)}
        raise e

    def tank(device: str):
        """The starter tank (its water and its crate need a Vulkan driver)."""
        from ..core.commands import Engine

        e = Engine()
        e.new_scene(preset="fluid_tank_gate", spacing=0.1, device=device)
        return e

    def simulate():
        from ..simkit.device import sim_device

        try:
            sim_device()
        except RuntimeError as e:
            return skip_without_vulkan(e)
        e = tank("cpu")
        # the clean-machine test plays a starter scene for longer (ORRUNFX_SELFTEST_FRAMES=60)
        stats = e.step(max(1, int(os.environ.get("ORRUNFX_SELFTEST_FRAMES", "2"))))
        return {"frame": stats["frame"], "objects": len(e.scene.object_names())}

    def window():
        from PySide6.QtWidgets import QApplication

        from .main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        w = MainWindow()
        w.show()
        app.processEvents()
        n = len(w.node_view.items_by_id)
        pc = [[c.state, c.text] for c in w.pc_checks()]  # the start screen's "This PC" lines (no-GPU message)
        # which viewport make_viewport chose (VulkanViewport on a GPU or the bundled lavapipe, else GL, else dots)
        # and the Vulkan device it would draw on
        try:
            from ..core import vulkan_backend

            vk = vulkan_backend.pick()
            graphics = {"kind": vk.kind, "adapter": vk.adapter}
        except Exception as e:  # noqa: BLE001 - no SlangPy
            graphics = {"kind": "none", "adapter": "", "error": str(e)}
        viewport = type(w.viewport).__name__
        w.close()
        app.processEvents()
        return {"window": True, "nodes": n, "pc_checks": pc, "viewport": viewport, "graphics": graphics}

    def self_contained():
        """The installed app runs on its own: every loaded module comes from the app folder, not from a Python,
        CUDA toolkit or Blender on the machine (the clean-machine test, docs/handoff/CLEAN_MACHINE_TEST.md)."""
        if not getattr(sys, "frozen", False):
            return {"skipped": "not the installed app"}
        from ..components.store import components_home

        home = Path(sys.executable).resolve().parent
        allowed = (home, components_home().resolve())  # the app folder, and tools the Components window fetched
        outside = sorted({str(Path(f).resolve()) for m in list(sys.modules.values())
                          if isinstance(f := getattr(m, "__file__", None), str) and Path(f).is_absolute()
                          and not any(a in Path(f).resolve().parents for a in allowed)})
        if outside:
            raise RuntimeError(f"modules loaded from outside {home}: {outside[:10]}")
        return {"home": str(home), "modules": len(sys.modules),
                "env": {k: os.environ.get(k) for k in ("PYTHONHOME", "PYTHONPATH", "CUDA_PATH")}}

    def simulate_gpu():
        """The same two frames on the GPU, when there is one (the CPU check above always runs)."""
        import warp as wp

        if not wp.is_cuda_available():
            return {"skipped": "no CUDA device"}
        e = tank("cuda:0")
        stats = e.step(2)
        return {"frame": stats["frame"], "device": str(e.sim.device)}

    def character():
        """The character core (packages/splatchar) builds the stub arm and steps its skin and fat sim
        two frames on the CPU. Skipped when the core is not installed (the app starts needing it in M2)."""
        import importlib.util

        if importlib.util.find_spec("splatchar") is None:
            return {"skipped": "splatchar is not installed"}
        import numpy as np
        from splatchar.flesh.solver import FleshSettings, FleshSolver
        from splatchar.stub import stub_arm

        ch = stub_arm(splats=False)
        sol = FleshSolver(FleshSettings())
        sol.build(ch, "cpu")
        for _ in range(2):
            sol.set_pose(ch.skeleton.bind)
            sol.step_frame()
        drift = float(np.abs(sol.points() - ch.body.points).max())
        if not drift < 1e-4:
            raise RuntimeError(f"the stub arm drifted {drift} m at rest")
        return {"points": len(ch.body.points), "frames": 2, "rest_drift_m": drift}

    def voice_fx():
        """A voice FX chain runs in its own process (orrunfx.exe --voicefx), and pedalboard / Praat never load
        here beside Warp (docs/LICENSING.md)."""
        import numpy as np

        from ..audio.voice import fx

        x = np.sin(np.arange(12000) / 24000 * 2 * np.pi * 140).astype(np.float32)
        # only what this run loads counts: a test process may hold them already from the audio tests
        before = {m for m in ("pedalboard", "parselmouth") if m in sys.modules}
        y = fx.apply(x, 24000, "large_creature")
        loaded = [m for m in ("pedalboard", "parselmouth") if m in sys.modules and m not in before]
        if loaded or not np.isfinite(y).all():
            raise RuntimeError(f"voice FX ran beside Warp ({loaded}) or gave NaN")
        return {"engine": fx.engine(), "isolated": fx.shares_process_with_warp(), "samples": int(y.shape[1])}

    def simkit():
        """The sims' GPU kit (orrunfx.simkit, sims off Warp phase 0): its Vulkan device opens (hardware, else the
        bundled lavapipe), a recorded frame resubmits, and the deterministic scatter is exact."""
        import importlib.util

        if importlib.util.find_spec("slangpy") is None:
            return {"skipped": "slangpy is not installed"}
        from ..simkit import smoke

        try:
            return smoke.run()
        except RuntimeError as e:
            return skip_without_vulkan(e)

    def render():
        """A picture through the app's one off-screen render call (orrunrender.slang.render_picture) on the
        render device the app picks: hardware Vulkan, else the bundled lavapipe. A sphere of bricks under a sun:
        the sphere covers the disc it should and is lit on the sun's side (rc.1: pictures on PCs with no GPU)."""
        import importlib.util

        if importlib.util.find_spec("slangpy") is None or importlib.util.find_spec("orrunrender") is None:
            return {"skipped": "slangpy or orrunrender is not installed"}
        from ..core.vulkan_backend import ELEVATED
        from .vk.render_check import run

        try:
            return run()
        except RuntimeError as e:
            # same rule as simkit: a dev checkout with no Vulkan, or the elevated CI process (checked again below it)
            if "no GPU device" in str(e) and (not getattr(sys, "frozen", False) or ELEVATED in str(e)):
                return {"skipped": str(e)}
            raise

    def components():
        """The manifest loads, the installer shipped every bundled component, and installed ones load."""
        from ..components import load, status

        m = load()
        out = {c.id: vars(status(c)) for c in m.for_platform()}
        report["hidden_components"] = [c.id for c in m.components if c.hidden]  # paused: never offered
        if getattr(sys, "frozen", False):
            missing = [c.id for c in m.for_platform() if c.bundle and out[c.id]["where"] != "bundled"]
            if missing:
                raise RuntimeError(f"the installer should have shipped {missing}")
        if out.get("zozo", {}).get("installed"):
            out["zozo"]["loads"] = zozo_loads()
        if out.get("steam-audio", {}).get("installed"):
            out["steam-audio"]["env"] = os.environ.get("ORRUNFX_STEAMAUDIO_HOME")
        return out

    check("components", components)
    check("warp", warp)
    check("native_core", native_core)
    check("voice_fx", voice_fx)
    check("simulate", simulate)
    check("simulate_gpu", simulate_gpu)
    check("character", character)
    check("simkit", simkit)
    check("render", render)
    check("window", window)
    check("self_contained", self_contained)  # last: after every other check has loaded what it needs
    report["ok"] = ok
    Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if ok else 1


def log_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(Path.home(), ".local", "state")
    return Path(base) / "orrun-fx"


def ensure_streams() -> None:
    """A windowed .exe starts with no stdout or stderr (they are None), and Warp, Newton and Python's
    own warnings write to them. Send both to a log file the user can find and attach to a bug report."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        d = log_dir()
        d.mkdir(parents=True, exist_ok=True)
        stream = open(d / "orrunfx.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    except OSError:
        stream = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream


def preload_native_libraries() -> None:
    """Load USD's native libraries on the main thread before the sim worker starts.

    Otherwise the worker can import pxr (loading the first scene) while the main thread sets up OpenGL:
    PyOpenGL looks GL functions up with dlsym while holding the GIL, USD's library constructors need the GIL
    while dlopen holds the loader lock, and the app hangs with a black window (about 3 starts in 10 in the
    December 2026 judge run)."""
    try:
        from pxr import Gf, Sdf, Tf, Usd, UsdGeom  # noqa: F401
    except ImportError:  # USD is optional for some installs; nothing to race with then
        pass


def install_kernels() -> None:
    """Put the installer's precompiled solver kernels where Warp looks, before any kernel loads (core/gpu_kernels).
    Every process that simulates calls it: the copy happens once, and each process picks CUBIN or PTX for itself."""
    from ..core import gpu_kernels

    if gpu_kernels.shipped_dir() is None:  # a source checkout: Warp compiles and caches as it always did
        return
    try:
        rep = gpu_kernels.install()
    except Exception as e:  # noqa: BLE001 - a broken kernel folder only costs a compile later
        print(f"gpu kernels: not installed ({e})", file=sys.stderr)
        return
    if rep.get("copied") or rep.get("skipped"):
        print(f"gpu kernels: {rep}", file=sys.stderr)


def offer_first_run(window) -> None:
    """Open the setup window once, on the first start with a required component missing."""
    from ..components import missing_required
    from ..components.store import read_settings, write_settings

    try:
        if read_settings().get("first_run_offered") or not missing_required():
            return
        write_settings({"first_run_offered": True})
    except Exception:  # noqa: BLE001 - never block start-up on this
        return
    window.show_components(first_run=True)


def install_components(which: str, report_path: str | None) -> int:
    """Download components with no window; the report says what happened to each."""
    from ..components import load
    from ..components.store import install_many

    m = load()
    if which == "all":
        comps = m.for_platform()
    elif which == "required":
        comps = [c for c in m.for_platform() if c.required]
    else:
        comps = [m.get(i.strip()) for i in which.split(",") if i.strip()]
    events: list[dict] = []
    last = [0.0]

    def note(e) -> None:
        # the report is rewritten as things happen, so a run that hangs still shows how far it got
        if e.state == "downloading":
            if time.monotonic() - last[0] < 5:
                return
            last[0] = time.monotonic()
        events.append(e.as_dict())
        if report_path:
            Path(report_path).write_text(json.dumps({"ok": None, "events": events}, indent=2), encoding="utf-8")

    res = install_many(comps, note)
    report = {"ok": not any(res.values()), "results": res, "events": events}
    text = json.dumps(report, indent=2)
    if report_path:
        Path(report_path).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0 if report["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    ensure_streams()
    raw = sys.argv[1:] if argv is None else argv
    if raw[:1] == ["--simworker"]:  # the installed app bakes sims in a copy of itself (Engine.bake)
        from ..components import activate
        from ..core import simworker

        activate()
        install_kernels()
        return simworker.run(raw[1:])
    if raw[:1] == ["--livesim"]:  # ... and plays them in one too, so a solver crash never closes the app
        from ..components import activate
        from ..core import livesim

        activate()
        install_kernels()
        return livesim.serve()
    if raw[:1] == ["--ntcbake"]:  # ... and Rendered's background neural texture bakes (vk/ntc_bake.py)
        from ..components import activate
        from .vk import ntc_bake

        activate()
        return ntc_bake.main(raw[1:])
    if raw[:1] == ["--render"]:  # ... and Render Image / Animation's final renders (app/final_render.py)
        from ..components import activate
        from . import final_render

        activate()
        return final_render.render_main(raw[1:])
    if raw[:1] == ["--story"]:  # ... and the Story window's films (app/story_panel.py)
        from ..components import activate
        from ..interchange import cli

        activate()
        install_kernels()
        return cli.main(["story", *raw[1:]])
    if raw[:1] == ["--filmpreview"]:  # ... and Rendered's film preview (orrunrender film_preview.py)
        from ..components import activate
        from .vk import rendered

        activate()
        return rendered.film_worker_main()
    if raw[:1] == ["--warmrender"]:  # ... and compiles Rendered's GPU programs ahead of the window (vk/rendered.py)
        from ..components import activate
        from .vk import rendered

        activate()
        return rendered.warm_main(raw[1:])
    if raw[:1] == ["--liveflesh"]:  # ... and the Pose tool's live flesh, so it never waits on the window
        from ..components import activate
        from ..core import liveflesh

        activate()
        install_kernels()
        return liveflesh.serve()
    if raw[:1] == ["--voicefx"]:  # ... and voice FX away from Warp: pedalboard/Praat are GPL-only (docs/LICENSING.md)
        from ..audio.voice import fxworker

        return fxworker.main(raw[1:])
    args = parse(argv)
    if args.version:
        print(f"orrun-fx {__version__}")
        return 0
    prefs = load_prefs()
    from ..components import activate

    activate()  # point the solvers at installed and bundled components (ZOZO, Steam Audio...)
    install_kernels()  # the installer's precompiled solver kernels, before any solver builds
    if args.zozo_check:
        return zozo_check(args.zozo_check)
    if args.install_components:
        return install_components(args.install_components, args.report)
    if args.self_test:
        return self_test(args.self_test)

    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("orrun-fx")
    if not compiled_core_works():
        return 1
    preload_native_libraries()
    if args.components:
        from ..components.store import write_settings

        write_settings({"first_run_offered": True})
        if not args.then_start:
            from .components_dialog import ComponentsDialog

            ComponentsDialog(first_run=True).exec()
            return 0
    from PySide6.QtCore import QSettings

    # layouts, shading, recent scenes and the start screen choice are kept between sessions

    qs = QSettings("orrun-fx", "orrun-fx")
    if not prefs.path.exists():
        prefs.import_qsettings(qs)  # shading, Solid options and the start screen choice from before Preferences
    w = MainWindow(settings=qs, prefs=prefs)  # Stage: the only layout
    w.ask_to_save = True
    from . import errors
    from .prefs_apply import folder

    errors.install(w, folder(prefs, "paths.logs"))  # every uncaught error: a toast with Details, and the rotating log
    from . import stall_log

    w._stall_log = stall_log.install(w, folder(prefs, "paths.logs"))  # a stuck window writes its stacks (stall.log)
    w.start_autosave()  # a crash-recovery copy of the scene, rewritten after every change (Preferences > Save & Load)
    will_start = not args.scene and not args.components and bool(prefs.get("interface.start_screen"))
    if args.scene:
        w.open_path(args.scene)
    elif not will_start:  # the start screen picks the scene; loading a sample behind it only flashes it later
        w.load_preset("fluid_tank_gate", spacing=0.05)
    if not args.no_agents:
        try:
            w.start_agent_link()  # Claude or Hermes, through orrunfx-mcp, now edit what the artist sees
        except OSError as e:  # no local socket: the app still works, agents get a headless scene
            print(f"agent link not started: {e}", file=sys.stderr)
    if args.shading:
        apply_shading(w, args.shading)
    w.show()
    from PySide6.QtCore import QTimer

    if prefs.get("save.recover_prompt"):  # Preferences > Save & Load > Offer Recovery After a Crash
        # after a crash: offer the autosave back, once the window is up
        QTimer.singleShot(400, w, lambda: w.recovery_at_start(bool(args.scene)))
    start = None
    if not args.scene and not args.components:
        start = w.maybe_show_start_screen()
    if args.components:
        w.show_components(first_run=True)  # from the installer: downloads run while the app is open
    elif start is None:
        offer_first_run(w)  # with the start screen up, its "This PC" card offers setup instead of a second window
    return app.exec()


def compiled_core_works() -> bool:
    """Whether the compiled core loads. Nothing runs without it, so the person is told at the start and the app closes."""
    from ..core import native

    try:
        native.core("transform_points")
        native.core("FIELD_PROGRAM")  # an older core lacks it, and could not read today's fields
        return True
    except native.NativeCoreMissing as e:
        from PySide6.QtWidgets import QMessageBox

        print(e, file=sys.stderr)
        QMessageBox.critical(None, "A part of the app is missing",
                             f"The app can't start: its compiled core is missing or too old. Installing the app again puts it back.\n\n{e}")
        return False


def load_prefs():
    """The user's preferences (app/prefs.py), with what must be set before Qt and numpy start applied."""
    from .prefs import Preferences, default_path
    from .prefs_apply import before_app

    prefs = Preferences(default_path())
    report = prefs.load()
    for why in report.skipped:
        print(f"preferences: {why}", file=sys.stderr)
    before_app(prefs)
    return prefs


def apply_shading(w, spec: str) -> None:
    """--shading: "solid", "lit", "debug", or "matcap[:Name]" = Solid, that matcap (Clay), cavity and outline."""
    from . import matcap as MC

    mode, _, name = spec.partition(":")
    if mode == "matcap":
        name = name or MC.DEFAULT
        if name not in MC.MATCAPS:
            raise SystemExit(f"--shading: unknown matcap {name!r}; choose from {', '.join(MC.NAMES)}")
        w.set_solid(light="matcap", matcap=name, cavity=True, outline=True)
    elif mode in ("solid", "lit", "debug"):
        w.set_shading(mode)
    else:
        raise SystemExit(f"--shading: {spec!r} is not solid, lit, debug or matcap[:NAME]")


if __name__ == "__main__":
    sys.exit(main())
