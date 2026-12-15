"""Voice FX runs away from Warp: pedalboard and Praat (GPL-only) never share a process with Warp's NVIDIA
parts (docs/LICENSING.md). fx.apply hands the chain to the voice FX process when Warp or Newton is loaded."""

import importlib.util
import subprocess
import sys

import numpy as np
import pytest

from orrunfx.audio.voice import fx, fxworker
from orrunfx.audio.voice.fx import FxError

from .conftest import SR, vowel

ROOT = __import__("pathlib").Path(__file__).resolve().parents[3]


def _pretend_warp(monkeypatch):
    """Pretend Warp is loaded here, so fx.apply goes to the voice FX process."""
    monkeypatch.setitem(sys.modules, "warp", sys.modules.get("warp") or type(sys)("warp"))


@pytest.fixture
def warp_loaded(monkeypatch):
    _pretend_warp(monkeypatch)


def _here(x, chain, monkeypatch):
    """The chain in this process (only allowed while Warp is not loaded here)."""
    if "warp" in sys.modules or "newton" in sys.modules:
        pytest.skip("Warp is loaded in this test process, so the chain cannot run here to compare")
    return fx.apply_here(x, SR, fx.load_chain(chain))


def test_same_take_as_in_this_process(monkeypatch):
    x = vowel(0.4)
    here = _here(x, "large_creature", monkeypatch)
    _pretend_warp(monkeypatch)
    away = fx.apply(x, SR, "large_creature")
    assert away.shape == here.shape == (1, len(x)) and away.dtype == np.float32
    np.testing.assert_allclose(away, here, atol=1e-5)


def test_the_callers_engine_choice_reaches_the_process(monkeypatch):
    x = vowel(0.4)
    monkeypatch.setattr(fx, "engine", lambda: "cepstral")
    here = _here(x, {"pitch_semitones": -5}, monkeypatch)  # same engine, patched here too
    _pretend_warp(monkeypatch)
    away = fx.apply(x, SR, {"pitch_semitones": -5})
    np.testing.assert_allclose(away, here, atol=1e-5)


def test_settings_errors_come_back_as_fx_errors(warp_loaded):
    with pytest.raises(FxError, match="unknown pedalboard plugin"):
        fx.apply(vowel(0.1), SR, {"pedalboard": [{"type": "Nope"}]})
    with pytest.raises(FxError, match="unknown chain settings"):
        fx.apply(vowel(0.1), SR, {"pitch": 3})  # refused here, before any process starts


def test_gpl_parts_refuse_to_load_beside_warp(warp_loaded):
    for call in (lambda: fx._board([]), lambda: fx._praat(vowel(0.1), SR, 2, 1, 0, 0),
                 lambda: fx._cepstral(vowel(0.1), SR, 2, 1, 0, 0)):
        with pytest.raises(RuntimeError, match="must not load in a process with Warp"):
            call()


def test_the_voice_fx_process_refuses_warp():
    finder = fxworker._Refuse()
    for name in ("warp", "warp.sim", "newton", "newton.solvers"):
        with pytest.raises(ImportError, match="not allowed in the voice FX process"):
            finder.find_spec(name)
    assert finder.find_spec("numpy") is None


@pytest.mark.skipif(importlib.util.find_spec("warp") is None, reason="needs warp-lang")
def test_a_real_warp_process_never_loads_pedalboard_or_praat():
    code = (
        "import sys, numpy as np, warp\n"
        "from orrunfx.audio.voice import fx\n"
        "y = fx.apply(np.sin(np.arange(12000) / 24000 * 880).astype(np.float32), 24000, 'growl')\n"
        "assert np.isfinite(y).all() and y.shape == (1, 12000)\n"
        "print([m for m in ('pedalboard', 'parselmouth') if m in sys.modules])\n"
    )
    out = subprocess.run([sys.executable, "-c", code], env=fxworker._env(), capture_output=True, text=True,
                         timeout=300, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "[]"


def test_other_errors_keep_their_type(warp_loaded, tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a wav at all")
    with pytest.raises((ValueError, OSError)):  # what reading it raises here, not a RuntimeError
        fx.apply(vowel(0.1), SR, {"body": {"ir": str(bad)}})


def test_paths_and_numpy_numbers_can_be_sent(warp_loaded, tmp_path):
    y = fx.apply(vowel(0.2), SR, {"gain_db": np.float32(-6.0), "body": {"modes": np.array([[400.0, 0.2, 1.0]]),
                                                                         "mix": np.float64(0.2)}})
    assert y.shape == (1, len(vowel(0.2))) and np.isfinite(y).all()
    with pytest.raises(FxError, match="cannot be passed"):
        fx.apply(vowel(0.1), SR, {"gain_db": object()})


def test_a_broken_engine_falls_back_to_the_next(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyworld", None)  # installed-but-broken looks like this to an import
    assert fxworker.usable_engine("world") in ("praat", "cepstral")
    monkeypatch.setitem(sys.modules, "parselmouth", None)
    assert fxworker.usable_engine("world") == "cepstral" and fxworker.usable_engine("cepstral") == "cepstral"
