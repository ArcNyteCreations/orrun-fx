# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU gates of the data-fitted plan: each checks a fit against its data and returns a number with its limit.

They run in CI with the character tests (``tests/character/test_fit.py``) and print on the gate board
(``python -m orrunfx.character.fit``). Gates that need a GPU render run elsewhere and are only listed
(``EXTERNAL``).
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass, field
from importlib import resources
from io import BytesIO

import numpy as np

from . import catalogue as cat
from . import fitted
from .optimize import Param, fit
from .sources import SOURCES


@dataclass
class GateResult:
    name: str
    passed: bool
    summary: str
    numbers: dict[str, float] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


# Gates that need a GPU render: run by their own jobs, listed on the board.
EXTERNAL = (
    ("fr7_grown_finger", "posed grown finger vs the Commons photos (look_gate statistics)",
     "orrunrender.bench.fr7_grown on the GPU runner (slang-render workflow)"),
    ("skin_gate", "renderer skin walk vs the display model (C1 dE)", "orrunrender.bench.skin_gate on the GPU runner"),
)

# NIST gate limits: per-person fits with the shipped constants (2026-12-18: mean 0.75, p90 1.47, max 4.7 on the
# darkest forearms, rms 0.0078), with margin. Sensitivity: EPIDERMIS_MUSP 50 /cm (published low end) gives mean
# 2.1 and fails; DERMIS_SCATTER is only weakly held (1.6 fails on p90, 0.9 scores 0.68: a refit lead for D1).
NIST_MEAN_DE = 1.0
NIST_P90_DE = 1.6
NIST_MEAN_RMS = 0.01
SURFACE_REFLECTION = 0.035  # the NIST port sees the skin's specular reflection too (skin_optics docstring)


def nist_spectra() -> tuple[np.ndarray, np.ndarray]:
    """(wavelengths nm (k,), reflectance (100, k)) of the NIST forearms, 400-700 nm every 5 nm."""
    raw = resources.files("orrunfx.character").joinpath("data/nist_skin_forearm.npz").read_bytes()
    with np.load(BytesIO(raw)) as d:
        return d["nm"].astype(np.float64), d["reflectance_u16"].astype(np.float64) / 65535.0


def nist_skin(people: int | None = None) -> GateResult:
    """Fit each NIST forearm's melanin, eumelanin and blood with the shipped skin model (scatter and epidermis held
    at their defaults, as in the fit that set ``EPIDERMIS_MUSP`` and ``DERMIS_SCATTER``, so a wrong constant shows
    here); CIEDE2000 of the fitted colour against the measured one, and the spectral rms."""
    from splatchar.family import skin_optics as so

    nm, refl = nist_spectra()
    wl = so.wavelengths()

    def lab(r):  # Lab of a 400-700 nm spectrum (k,), the same way for model and measurement
        return so.xyz_to_lab(so.xyz(np.interp(wl, nm, r)[None]))[0]

    des, rms, bounds = [], [], {}
    for target in refl[: people or len(refl)]:
        params = [Param("melanin", 0.05, 0.005, 0.5, log=True), Param("eumelanin", 0.6, 0.0, 1.0),
                  Param("blood", 0.02, 0.0005, 0.1, log=True)]

        def model(v):
            s = so.Skin(melanin=v["melanin"], eumelanin=v["eumelanin"], blood=v["blood"])  # scatter 1: the constant
            return np.interp(nm, wl, so.reflectance(s)[0] + SURFACE_REFLECTION)

        r = fit(params, residuals=lambda v, t=target: model(v) - t, max_evals=200)
        got = model(r.values)
        des.append(float(so.delta_e(lab(got), lab(target))))
        rms.append(float(np.sqrt(np.mean((got - target) ** 2))))
        for b in r.at_bounds:
            bounds[b] = bounds.get(b, 0) + 1
    des, rms = np.array(des), np.array(rms)
    nums = {"mean_de": float(des.mean()), "p90_de": float(np.percentile(des, 90)), "max_de": float(des.max()),
            "mean_rms": float(rms.mean()), "people": float(len(des))}
    ok = nums["mean_de"] <= NIST_MEAN_DE and nums["p90_de"] <= NIST_P90_DE and nums["mean_rms"] <= NIST_MEAN_RMS
    at = ", ".join(f"{k} {v}" for k, v in sorted(bounds.items()))
    return GateResult("nist_skin", ok, f"dE mean {nums['mean_de']:.2f} (<= {NIST_MEAN_DE}), p90 {nums['p90_de']:.2f} "
                      f"(<= {NIST_P90_DE}), max {nums['max_de']:.2f}; rms {nums['mean_rms']:.4f}"
                      + (f"; at bounds: {at}" if at else ""), nums)


def _module_constants(mod) -> set[str]:
    out = set()
    for k, v in vars(mod).items():
        if not k.isupper() or k.startswith("_") or callable(v) or isinstance(v, type):
            continue
        if isinstance(v, (int, float, tuple, dict, list)) and not isinstance(v, bool):
            out.add(k)
    return out


def catalogue() -> GateResult:
    """Every look constant of ``catalogue.MODULES`` is catalogued, resolves, names a known source and status;
    ``skin_maps.generate``'s region layer holds no inline numbers."""
    rows = cat.catalogue()
    problems = []
    named = {(c.module, c.name) for c in rows}
    for m in cat.MODULES:
        mod = importlib.import_module(m)
        for k in sorted(_module_constants(mod) - cat.NOT_LOOK):
            if (m, k) not in named:
                problems.append(f"{m}:{k} is not on the board (catalogue it, or add it to NOT_LOOK if not a look)")
    seen = set()
    for c in rows:
        if c.where in seen:
            problems.append(f"{c.where} is catalogued twice")
        seen.add(c.where)
        if c.status not in cat.STATUSES:
            problems.append(f"{c.where}: unknown status {c.status!r}")
        if c.source not in SOURCES:
            problems.append(f"{c.where}: unknown source {c.source!r}")
        if c.status == "judged" and c.source != "judges" and not c.note:
            problems.append(f"{c.where}: judged from {c.source} needs a note saying how")
        try:
            c.value()
        except (ImportError, AttributeError, KeyError) as e:
            problems.append(f"{c.where}: does not resolve ({e!r})")
    import inspect

    from orrunfx.character import skin_maps

    src = inspect.getsource(skin_maps.generate)
    layer2 = src[src.index("# -- layer 2"): src.index("# surface optics")]
    for hit in re.findall(r"lerp\([^,]+,\s*-?\d[\d.e-]*", layer2):
        problems.append(f"skin_maps.generate layer 2 has an inline value: {hit}... (put it in REGION_LOOK)")
    counts = {s: sum(c.status == s for c in rows) for s in cat.STATUSES}
    return GateResult("catalogue", not problems, f"{len(rows)} constants: " + ", ".join(
        f"{v} {k}" for k, v in counts.items()) + f"; {len(cat.GAPS)} inline gaps listed", {
        "constants": float(len(rows)), **{k: float(v) for k, v in counts.items()}}, problems)


def fitted_files() -> GateResult:
    files = fitted.load_all()
    problems = fitted.check(files)
    fitted_rows = {c.where for c in cat.catalogue() if c.status == "fitted"}
    for f in files:
        problems += [f"{f.name}: {w} is fitted but not catalogued as fitted" for w in f.values if w not in fitted_rows]
    return GateResult("fitted_files", not problems, f"{len(files)} fitted files, "
                      f"{sum(len(f.values) for f in files)} values match the code" if not problems else
                      f"{len(problems)} problems", {"files": float(len(files))}, problems)


GATES = {"catalogue": catalogue, "fitted_files": fitted_files, "nist_skin": nist_skin}


def run_all() -> list[GateResult]:
    return [g() for g in GATES.values()]
