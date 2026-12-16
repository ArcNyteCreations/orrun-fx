# SPDX-License-Identifier: GPL-3.0-or-later
"""Precompiled GPU kernels for the solvers, so an artist's first simulation does not compile for minutes.

Warp compiles each module of kernels on first use (NVRTC) and keeps the result in its kernel cache, keyed by
a hash of the module's source, options and Warp version (never a file path). The installer now carries that
cache already filled for the GPUs most artists have:

* ``record(out)`` (CI) wraps Warp's module loading: every module the test run loads is also compiled ahead of
  time, with no GPU needed, as CUBIN for ``ARCHS`` and PTX for ``PTX_ARCH``, into ``out`` in Warp's own cache
  layout. A module's hash depends on what it holds when it loads (a generic kernel's overloads, the
  repeatable-mode option), so recording what real runs load catches the forms the app will ask for, which a
  list of source files would not. The nightly run records the solver tests (sim-kernels.yml).
* ``install()`` (app start) copies what this PC's GPUs can use into Warp's cache and asks Warp for CUBIN when
  every GPU's arch was shipped; other GPUs get the PTX (the driver turns it into machine code once). A module
  the folder lacks, or whose source changed, compiles as before.

``python -m orrunfx.core.gpu_kernels merge|ship|info`` joins per-worker recordings, packs a folder for the
installer and describes a folder. ``ship`` gives every module a short folder name (``m0``, ``m1``...) and drops
the module name from its file names (manifest key ``short``): Warp's module names can run past 150 characters
(a kernel defined in a function carries ``<locals>``), and under the app's install folder they overflow
Windows' 260-character path limit, which aborts the installer build. ``install()`` restores the real names.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
from collections.abc import Iterable
from pathlib import Path

# CUBIN for the consumer GPUs artists use (RTX 30 = 86, RTX 40 = 89, RTX 50 = 120); every other NVIDIA GPU
# from sm_75 on loads the PTX
ARCHS = (86, 89, 120)
PTX_ARCH = 75
MANIFEST = "manifest.json"
ENV_DIR = "ORRUNFX_KERNELS"  # a shipped kernel folder to use (else the frozen app's _internal/kernels)

_recording: dict | None = None
_lock = threading.Lock()


# ---------------------------------------------------------------------------------------------- recording
def record(out: str | os.PathLike, archs: Iterable[int] = ARCHS, ptx_arch: int | None = PTX_ARCH) -> None:
    """From now on, every Warp module this process loads is also compiled ahead of time into ``out``."""
    global _recording
    import warp as wp
    from warp._src.context import Module

    if _recording is not None:
        return
    wp.init()
    root = Path(out).resolve() / wp.config.version
    root.mkdir(parents=True, exist_ok=True)
    _recording = {"root": root, "archs": tuple(archs), "ptx_arch": ptx_arch, "seen": set(), "failed": {},
                  "seconds": 0.0}
    original = Module.load

    def load(self, device, *args, **kwargs):
        try:
            _aot(self)
        except Exception as e:  # noqa: BLE001 - recording never changes what the run does
            _recording["failed"][self.name] = f"{type(e).__name__}: {e}"[:300]
        return original(self, device, *args, **kwargs)

    Module.load = load
    _recording["original"] = original
    import atexit

    atexit.register(_write_manifest)


def stop() -> dict | None:
    """Stop recording, write the manifest and return it (tests; a recording run just exits)."""
    global _recording
    rec = _recording
    if rec is None:
        return None
    from warp._src.context import Module

    Module.load = rec["original"]
    _write_manifest()
    _recording = None
    return read_manifest(rec["root"].parent)


def _aot(module) -> None:
    import warp as wp

    rec = _recording
    if rec is None:  # stop() ran while a module was loading
        return
    ident = module.get_module_identifier()
    with _lock:
        if ident in rec["seen"]:
            return
        rec["seen"].add(ident)
    d = rec["root"] / ident
    t = time.perf_counter()
    if rec["archs"]:
        wp.compile_aot_module(module, arch=list(rec["archs"]), module_dir=d, use_ptx=False)
    if rec["ptx_arch"]:
        wp.compile_aot_module(module, arch=[rec["ptx_arch"]], module_dir=d, use_ptx=True)
    for f in d.iterdir():  # only what a GPU loads
        if f.is_file() and f.suffix not in (".meta", ".cubin", ".ptx"):
            f.unlink()
    rec["seconds"] += time.perf_counter() - t


def _write_manifest() -> None:
    import warp as wp

    rec = _recording
    if rec is None:
        return
    mods = sorted(p.name for p in rec["root"].iterdir() if p.is_dir() and any(p.glob("*.meta")))
    man = {"warp": wp.config.version, "archs": list(rec["archs"]), "ptx_arch": rec["ptx_arch"], "modules": mods,
           "failed": rec["failed"], "seconds": round(rec["seconds"], 1)}
    (rec["root"].parent / MANIFEST).write_text(json.dumps(man, indent=1), encoding="utf-8")


def merge(parts: Iterable[str | os.PathLike], out: str | os.PathLike) -> dict:
    """Join recordings (one per test worker or CI job) into one folder."""
    out = Path(out)
    man: dict = {"warp": None, "archs": [], "ptx_arch": None, "modules": [], "failed": {}, "seconds": 0.0}
    for part in parts:
        pm = read_manifest(Path(part))
        if pm is None:
            continue
        if man["warp"] not in (None, pm["warp"]):
            raise ValueError(f"{part}: recorded with Warp {pm['warp']}, others with {man['warp']}")
        man["warp"] = pm["warp"]
        man["archs"] = sorted(set(man["archs"]) | set(pm["archs"]))
        man["ptx_arch"] = man["ptx_arch"] or pm.get("ptx_arch")
        man["failed"].update(pm.get("failed", {}))
        man["seconds"] = round(man["seconds"] + pm.get("seconds", 0.0), 1)
        for d in (Path(part) / pm["warp"]).iterdir():
            if d.is_dir() and any(d.glob("*.meta")):
                (out / pm["warp"] / d.name).mkdir(parents=True, exist_ok=True)
                for f in d.iterdir():
                    shutil.copyfile(f, out / pm["warp"] / d.name / f.name)
    if man["warp"] is None:
        raise FileNotFoundError("no recording found")
    man["modules"] = sorted(p.name for p in (out / man["warp"]).iterdir() if p.is_dir())
    out.mkdir(parents=True, exist_ok=True)
    (out / MANIFEST).write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man


def ship(src: str | os.PathLike, out: str | os.PathLike) -> dict:
    """Copy a recorded folder for the installer with short names: module folder ``m<i>``, files without the
    module name (``<name>.sm89.cubin`` -> ``sm89.cubin``). The manifest's ``short`` maps them back."""
    src, out = Path(src), Path(out)
    man = read_manifest(src)
    if man is None:
        raise FileNotFoundError(f"{src}: no {MANIFEST}")
    short: dict[str, str] = {}
    for i, name in enumerate(m for m in man["modules"] if (src / man["warp"] / m).is_dir()):
        key = f"m{i}"
        short[key] = name
        (out / man["warp"] / key).mkdir(parents=True, exist_ok=True)
        for f in (src / man["warp"] / name).iterdir():
            rest = f.name[len(name) + 1:] if f.name.startswith(name + ".") else f.name
            shutil.copyfile(f, out / man["warp"] / key / rest)
    man = {**man, "short": short}
    (out / MANIFEST).write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man


# ---------------------------------------------------------------------------------------------- installing
def shipped_dir() -> Path | None:
    """The folder of precompiled kernels this install carries, if any."""
    env = os.environ.get(ENV_DIR)
    if env:
        p = Path(env)
    elif getattr(sys, "frozen", False):
        p = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "kernels"
    else:
        return None
    return p if (p / MANIFEST).is_file() else None


def read_manifest(folder: Path) -> dict | None:
    try:
        return json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _cuda_archs() -> list[int]:
    import warp as wp

    return [d.arch for d in wp.get_cuda_devices()] if wp.is_cuda_available() else []


def install(folder: str | os.PathLike | None = None) -> dict:
    """Copy the shipped kernels this PC's GPUs can use into Warp's cache and pick CUBIN or PTX. Safe to call
    again: files already there are left alone. Returns what it did (the app logs it)."""
    src = Path(folder) if folder else shipped_dir()
    report: dict = {"shipped": str(src) if src else None, "copied": 0, "output": None}
    if src is None:
        return report
    man = read_manifest(src)
    import warp as wp

    wp.init()
    if not man or man.get("warp") != wp.config.version:
        report["skipped"] = f"built for Warp {man and man.get('warp')}, running {wp.config.version}"
        return report
    archs = _cuda_archs()
    if not archs:
        report["skipped"] = "no CUDA GPU"
        return report
    want = {f".sm{a}.cubin" for a in archs if a in man["archs"]}
    if man.get("ptx_arch"):
        want.add(f".sm{man['ptx_arch']}.ptx")
    cache = wp.config.kernel_cache_dir  # set by wp.init() above
    if not cache:
        report["skipped"] = "Warp has no kernel cache folder"
        return report
    dst = Path(cache)
    short = man.get("short")  # shipped by ship(): short folder and file names, real ones restored here
    for key, name in (short.items() if short else ((m, m) for m in man["modules"])):
        sd, dd = src / man["warp"] / key, dst / name
        if not sd.is_dir():
            continue
        for f in sd.iterdir():
            real = f"{name}.{f.name}" if short else f.name
            if not (real.endswith(".meta") or any(real.endswith(w) for w in want)):
                continue
            t = dd / real
            if t.exists() and t.stat().st_size == f.stat().st_size:
                continue
            dd.mkdir(parents=True, exist_ok=True)
            tmp = t.with_name(t.name + ".part")
            shutil.copyfile(f, tmp)
            os.replace(tmp, t)  # Warp never sees half a file
            report["copied"] += 1
    if all(a in man["archs"] for a in archs):
        wp.config.cuda_output = "cubin"  # exact machine code for every GPU here: no driver JIT at all
    report["output"] = wp.config.cuda_output or "auto"
    return report


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m orrunfx.core.gpu_kernels", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge", help="join recordings into one folder")
    m.add_argument("--out", required=True)
    m.add_argument("parts", nargs="+")
    s = sub.add_parser("ship", help="copy a folder for the installer with short path names")
    s.add_argument("src")
    s.add_argument("out")
    i = sub.add_parser("info", help="describe a kernel folder")
    i.add_argument("folder")
    a = ap.parse_args(argv)
    if a.cmd == "merge":
        man = merge(a.parts, a.out)
    elif a.cmd == "ship":
        man = ship(a.src, a.out)
    else:
        man = read_manifest(Path(a.folder))
        if man is None:
            print("no manifest")
            return 1
    print(f"{len(man['modules'])} modules, CUBIN {man['archs']}, PTX sm_{man['ptx_arch']}, Warp {man['warp']}, "
          f"{len(man.get('failed', {}))} failed, {man.get('seconds', 0)} s compiling")
    for name, why in sorted(man.get("failed", {}).items()):
        print(f"  failed {name}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
