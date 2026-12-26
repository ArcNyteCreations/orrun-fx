# SPDX-License-Identifier: GPL-3.0-or-later
"""The voice FX process: runs a voice effects chain (fx.py) away from Warp.

pedalboard (Spotify, with JUCE) and Praat are licensed GPL-3 only. Warp's native library links NVIDIA parts
under NVIDIA's own licence, which Orrastra's GPL exception covers for our code but cannot cover for theirs. So
the two never load in the same process (docs/LICENSING.md): a process that has Warp or Newton loaded calls
``run_isolated``, which starts this module (``orrunfx.exe --voicefx DIR`` in the installed app,
``python -m orrunfx.audio.voice.fxworker DIR`` from source), hands it the take and the chain through files in
DIR, and reads the result back. This process refuses to import Warp or Newton.
"""

from __future__ import annotations

import importlib.abc
import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

from .fx import NO_GPL_NEIGHBOURS, FxError

# errors that keep their type on the way back, so command guards turn them into readable command errors
_KINDS = {"FxError": FxError, "ValueError": ValueError, "KeyError": KeyError, "TypeError": TypeError,
          "FileNotFoundError": FileNotFoundError, "PermissionError": PermissionError, "OSError": OSError}
ENGINE_ORDER = ("world", "praat", "cepstral")
_ENGINE_MODULE = {"world": "pyworld", "praat": "parselmouth"}

TIMEOUT_S = 900  # a long take through the heaviest chain is well under a minute; a hung process is killed


class _Refuse(importlib.abc.MetaPathFinder):
    """Makes ``import warp`` / ``import newton`` fail in this process, so nothing slips in by a side import."""

    def find_spec(self, name, path=None, target=None):  # noqa: ARG002 - the finder protocol
        if name.split(".", 1)[0] in NO_GPL_NEIGHBOURS:
            raise ImportError(f"{name} is not allowed in the voice FX process (docs/LICENSING.md)")
        return None


def _env() -> dict:
    """The worker imports this same orrunfx, even from a source checkout."""
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def command(folder: Path) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--voicefx", str(folder)]
    return [sys.executable, "-m", "orrunfx.audio.voice.fxworker", str(folder)]


def run_isolated(x: np.ndarray, sr: int, chain: dict, engine: str) -> np.ndarray:
    """``fx.apply_here`` in the voice FX process. Settings errors come back as ``FxError``."""
    with tempfile.TemporaryDirectory(prefix="orrunfx-voicefx-") as tmp:
        folder = Path(tmp)
        np.save(folder / "in.npy", np.asarray(x))
        try:
            job = json.dumps({"sr": int(sr), "chain": chain, "engine": engine}, default=_plain)
        except (TypeError, ValueError) as e:
            raise FxError(f"chain settings cannot be passed to the voice FX process: {e}") from None
        (folder / "job.json").write_text(job, encoding="utf-8")
        try:
            p = subprocess.run(command(folder), env=_env(), capture_output=True, text=True, timeout=TIMEOUT_S,
                               stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"the voice FX process took over {TIMEOUT_S} s and was stopped") from None
        err = folder / "error.json"
        if err.exists():
            e = json.loads(err.read_text(encoding="utf-8"))
            kind = _KINDS.get(e["kind"])
            if kind is not None:
                raise kind(e["message"])
            raise RuntimeError(f"voice FX process: {e['message']}\n{e.get('trace', '')}")
        out = folder / "out.npy"
        if p.returncode != 0 or not out.exists():
            raise RuntimeError(f"the voice FX process failed (exit {p.returncode}): {p.stderr[-2000:]}")
        return np.load(out)


def _plain(v):
    """Chain values JSON cannot carry as they are: paths, numpy numbers and arrays."""
    if isinstance(v, os.PathLike):
        return os.fspath(v)
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(f"{type(v).__name__} {v!r} is not a chain value")


def usable_engine(asked: str) -> str:
    """The asked engine, or the next one down when its module is installed but will not import (a broken DLL,
    a wheel built for another numpy): the parent only looked the module up, it did not import it."""
    for name in ENGINE_ORDER[ENGINE_ORDER.index(asked):]:
        mod = _ENGINE_MODULE.get(name)
        if mod is None:
            return name
        try:
            __import__(mod)
            return name
        except ImportError:
            continue
    return "cepstral"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m orrunfx.audio.voice.fxworker FOLDER", file=sys.stderr)
        return 2
    folder = Path(args[0])
    sys.meta_path.insert(0, _Refuse())
    from . import fx

    try:
        if fx.shares_process_with_warp():
            raise RuntimeError("Warp is already loaded in the voice FX process")
        job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
        if job["engine"] not in ENGINE_ORDER:
            raise FxError(f"unknown voice engine {job['engine']!r}")
        engine = usable_engine(job["engine"])
        fx.engine = lambda: engine  # ty: ignore[invalid-assignment]  # the caller's choice (tests pick one; the app passes what it found)
        y = fx.apply_here(np.load(folder / "in.npy"), job["sr"], fx.load_chain(job["chain"]))
        np.save(folder / "out.npy", y)
        return 0
    except Exception as e:  # noqa: BLE001 - every failure goes back to the caller, with its kind
        (folder / "error.json").write_text(json.dumps({"kind": type(e).__name__, "message": str(e),
                                                       "trace": traceback.format_exc()}), encoding="utf-8")
        return 1


if __name__ == "__main__":
    sys.exit(main())
