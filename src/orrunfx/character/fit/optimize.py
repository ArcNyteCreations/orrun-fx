# SPDX-License-Identifier: GPL-3.0-or-later
"""Fit bounded parameters to a measurement: least squares for smooth residuals, CMA-ES for noisy ones.

A fit is ``Param``s (bounds, optional log scale) plus a residual function of their values. The optimizer works
in a unit box (log-scaled where asked), so parameters of very different size fit together.

* ``method="lsq"``: ``scipy.optimize.least_squares`` (trust-region reflective, bounded). For residuals that are
  smooth in the parameters: spectra, distances, statistics of a deterministic model.
* ``method="cmaes"``: a small bounded CMA-ES (Hansen 2016, "The CMA Evolution Strategy: A Tutorial"), written
  here from the tutorial's equations. For noisy losses such as statistics of a seeded render or of Monte Carlo,
  and for up to ~30 parameters. Fixed seed: the same call gives the same answer.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Param:
    name: str
    start: float
    lo: float
    hi: float
    log: bool = False  # fit log(value): for values spanning decades (absorber amounts, scales)

    def __post_init__(self):
        if not self.lo < self.hi:
            raise ValueError(f"{self.name}: lower bound {self.lo} is not below the upper bound {self.hi}")
        if self.log and self.lo <= 0:
            raise ValueError(f"{self.name}: a log parameter needs a positive lower bound, not {self.lo}")
        if not self.lo <= self.start <= self.hi:
            raise ValueError(f"{self.name}: start {self.start} is outside [{self.lo}, {self.hi}]")

    def to_unit(self, v):
        if self.log:
            return (np.log(v) - np.log(self.lo)) / (np.log(self.hi) - np.log(self.lo))
        return (v - self.lo) / (self.hi - self.lo)

    def from_unit(self, u):
        u = np.clip(u, 0.0, 1.0)
        if self.log:
            return float(np.exp(np.log(self.lo) + u * (np.log(self.hi) - np.log(self.lo))))
        return float(self.lo + u * (self.hi - self.lo))


@dataclass
class FitResult:
    values: dict[str, float]
    loss: float  # 0.5 * sum of squared residuals (lsq) or the loss function's value (cmaes)
    evaluations: int
    method: str
    at_bounds: list[str] = field(default_factory=list)  # parameters that ended on a bound: the data wants more

    def __getitem__(self, name: str) -> float:
        return self.values[name]


def _at_bounds(params: Sequence[Param], u: np.ndarray, tol: float = 1e-3) -> list[str]:
    return [p.name for p, x in zip(params, u, strict=True) if x <= tol or x >= 1 - tol]


def fit(params: Sequence[Param], residuals: Callable[[dict[str, float]], np.ndarray] | None = None,
        loss: Callable[[dict[str, float]], float] | None = None, method: str = "lsq", *, max_evals: int = 2000,
        seed: int = 0, sigma: float = 0.25) -> FitResult:
    """Fit ``params``. ``lsq`` needs ``residuals(values) -> array``; ``cmaes`` takes ``loss(values) -> float`` (or
    uses half the residuals' sum of squares). ``values`` is a dict name -> value."""
    params = list(params)
    if len({p.name for p in params}) != len(params):
        raise ValueError("parameter names must be unique")
    names = [p.name for p in params]

    def values(u):
        return {p.name: p.from_unit(x) for p, x in zip(params, u, strict=True)}

    u0 = np.array([p.to_unit(p.start) for p in params], np.float64)
    if method == "lsq":
        if residuals is None:
            raise ValueError("method 'lsq' needs residuals")
        from scipy.optimize import least_squares

        calls = [0]

        def fun(u):
            calls[0] += 1
            return np.asarray(residuals(values(u)), np.float64).ravel()

        r = least_squares(fun, np.clip(u0, 1e-9, 1 - 1e-9), bounds=(0.0, 1.0), max_nfev=max_evals, x_scale=1.0)
        return FitResult(values(r.x), float(r.cost), calls[0], method, _at_bounds(params, r.x))
    if method == "cmaes":
        if loss is None:
            if residuals is None:
                raise ValueError("method 'cmaes' needs loss or residuals")

            def loss(v):  # noqa: E306 - the default loss from residuals
                return 0.5 * float(np.sum(np.square(residuals(v))))
        u, f, n = cmaes(lambda u: loss(values(u)), u0, sigma=sigma, max_evals=max_evals, seed=seed)
        return FitResult(values(u), f, n, method, _at_bounds(params, u))
    raise ValueError(f"unknown method {method!r}; use 'lsq' or 'cmaes' ({', '.join(names)})")


def cmaes(f: Callable[[np.ndarray], float], x0: np.ndarray, sigma: float = 0.25, max_evals: int = 2000,
          seed: int = 0, tol: float = 1e-10) -> tuple[np.ndarray, float, int]:
    """Minimise ``f`` over the unit box from ``x0``. Samples outside the box are evaluated at their clipped point
    plus a quadratic penalty on the distance (Hansen's boundary handling, simplified), so the search never leaves
    the box for long. Returns (best x, best f, evaluations)."""
    rng = np.random.default_rng(seed)
    n = len(x0)
    lam = 4 + int(3 * np.log(n))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1.0 / np.sum(w**2)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chin = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))
    m = np.clip(np.asarray(x0, np.float64), 0, 1)
    pc, ps = np.zeros(n), np.zeros(n)
    B, D, C = np.eye(n), np.ones(n), np.eye(n)
    best_x, best_f, evals, gen = m.copy(), float(f(m)), 1, 0
    while evals + lam <= max_evals:
        z = rng.standard_normal((lam, n))
        y = z * D @ B.T
        x = m + sigma * y
        xc = np.clip(x, 0, 1)
        fx = np.array([f(xi) for xi in xc]) + 1e3 * np.sum((x - xc) ** 2, 1)
        evals += lam
        order = np.argsort(fx)
        if fx[order[0]] < best_f:
            best_f, best_x = float(fx[order[0]]), xc[order[0]].copy()
        yw = w @ y[order[:mu]]
        m = m + sigma * yw
        cinv_half = B @ np.diag(1 / D) @ B.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * cinv_half @ yw
        gen += 1
        hs = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * gen)) < (1.4 + 2 / (n + 1)) * chin
        pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * mueff) * yw
        ymu = y[order[:mu]]
        C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hs) * cc * (2 - cc) * C)
             + cmu * (ymu.T * w) @ ymu)
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chin - 1))
        C = np.triu(C) + np.triu(C, 1).T
        D2, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(D2, 1e-20))
        if sigma * D.max() < tol or np.ptp(fx) < tol * max(1.0, abs(best_f)):
            break
    return best_x, best_f, evals
