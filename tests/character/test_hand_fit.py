# SPDX-License-Identifier: GPL-3.0-or-later
"""Data-fitted characters, D0: the fit harness, the constant catalogue, fitted files and the CPU gates."""

import dataclasses
import json
import time

import numpy as np
import pytest

from orrunfx.character.fit import Param, fit
from orrunfx.character.fit import catalogue as cat
from orrunfx.character.fit import fitted, gates
from orrunfx.character.fit.optimize import cmaes
from orrunfx.character.fit.sources import SOURCES, USES

pytest.importorskip("splatchar")


def test_least_squares_recovers_a_known_spectrum_model():
    x = np.linspace(400, 700, 61)
    truth = {"a": 0.03, "k": 0.004}

    def model(v):
        return np.exp(-v["k"] * (x - 400)) + v["a"]

    r = fit([Param("a", 0.5, 1e-3, 1.0, log=True), Param("k", 0.01, 1e-4, 0.1, log=True)],
            residuals=lambda v: model(v) - model(truth))
    assert r["a"] == pytest.approx(truth["a"], rel=1e-5)
    assert r["k"] == pytest.approx(truth["k"], rel=1e-5)
    assert r.method == "lsq" and r.loss < 1e-12 and not r.at_bounds


def test_a_fit_that_wants_past_a_bound_says_so():
    r = fit([Param("a", 0.5, 0.0, 1.0)], residuals=lambda v: np.array([v["a"] - 2.0]))
    assert r["a"] == pytest.approx(1.0, abs=1e-6) and r.at_bounds == ["a"]


def test_cmaes_minimises_a_noisy_rosenbrock_and_repeats():
    rng = np.random.default_rng(1)

    def loss(v):
        a, b = v["a"], v["b"]
        return (1 - a) ** 2 + 100 * (b - a * a) ** 2 + 1e-4 * rng.standard_normal()

    ps = [Param("a", -1.0, -2.0, 2.0), Param("b", 2.0, -1.0, 3.0)]
    r = fit(ps, loss=loss, method="cmaes", max_evals=3000)
    assert r["a"] == pytest.approx(1.0, abs=0.05) and r["b"] == pytest.approx(1.0, abs=0.1)
    f = lambda u: float(np.sum((u - 0.3) ** 2))  # noqa: E731
    assert np.array_equal(cmaes(f, np.full(3, 0.9), seed=4)[0], cmaes(f, np.full(3, 0.9), seed=4)[0])


def test_params_refuse_bad_bounds():
    with pytest.raises(ValueError, match="lower bound"):
        Param("x", 0.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="positive lower bound"):
        Param("x", 0.5, 0.0, 1.0, log=True)
    with pytest.raises(ValueError, match="outside"):
        Param("x", 3.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="unique"):
        fit([Param("x", 0.5, 0, 1), Param("x", 0.5, 0, 1)], residuals=lambda v: np.zeros(1))


def test_sources_have_licences_and_uses():
    for s in SOURCES.values():
        assert s.use in USES and s.licence and s.title, s.key


def test_every_look_constant_is_on_the_board():
    r = gates.catalogue()
    assert r.passed, "\n".join(r.problems)
    assert r.numbers["constants"] >= 70 and r.numbers["unfitted"] == 0


def test_an_uncatalogued_constant_fails_the_board(monkeypatch):
    from orrunfx.character import stores

    monkeypatch.setattr(stores, "NAIL_GLOSS", 0.3, raising=False)
    r = gates.catalogue()
    assert not r.passed and any("NAIL_GLOSS" in p for p in r.problems)


def test_fitted_files_match_the_code(tmp_path):
    r = gates.fitted_files()
    assert r.passed, "\n".join(r.problems)
    f = fitted.load_all()[0]
    wrong = dataclasses.replace(f, values={k: v * 1.1 for k, v in f.values.items()})
    assert any("in the code but the fit found" in p for p in fitted.check([wrong]))
    unknown = dataclasses.replace(f, sources=["nowhere"])
    assert any("unknown source" in p for p in fitted.check([unknown]))
    with pytest.raises(ValueError, match="unknown sources"):
        unknown.save(tmp_path)


def test_nist_skin_gate():
    from orrunfx_testing import assert_fast

    t = time.perf_counter()
    r = gates.nist_skin()
    assert_fast(time.perf_counter() - t, 60.0, "the NIST gate")  # plan A2: all CPU gates within 15 min
    assert r.passed, r.summary
    assert r.numbers["people"] == 100


def test_board_prints_and_writes_json(tmp_path, capsys, monkeypatch):
    from orrunfx.character.fit.__main__ import main

    monkeypatch.setitem(gates.GATES, "nist_skin", lambda: gates.GateResult("nist_skin", True, "stub"))  # own test
    assert main(["--constants", "--json", str(tmp_path / "board.json")]) == 0
    out = capsys.readouterr().out
    assert "[PASS] catalogue" in out and "REGION_LOOK[blood.hand]" in out and "inline" in out
    board = json.loads((tmp_path / "board.json").read_text())
    assert {g["name"] for g in board["gates"]} == set(gates.GATES)
    assert len(board["constants"]) == len(cat.catalogue()) and board["gaps"]


def test_nist_skin_gate_catches_a_wrong_skin_constant(monkeypatch):
    from orrunfx.character import skin_optics as so

    monkeypatch.setattr(so, "EPIDERMIS_MUSP", 5000.0)  # the published low end, 50 /cm, instead of the fitted 110
    so._absorbers.cache_clear()
    try:
        assert not gates.nist_skin().passed
    finally:
        monkeypatch.undo()
        so._absorbers.cache_clear()
