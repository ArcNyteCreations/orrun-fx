# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU gates of the data-fitted plan: each checks a fit against its data and returns a number with its limit.

They run in CI with the character tests (``tests/character/test_hand_fit.py``) and print on the gate board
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


# Gates run by other jobs (a GPU render, or the renderer's CPU tests: orrunfx may not import orrunrender), listed.
EXTERNAL = (
    ("fr7_grown_finger", "posed grown finger vs the Commons photos (look_gate statistics)",
     "orrunrender.bench.fr7_grown on the GPU runner (slang-render workflow)"),
    ("skin_gate", "renderer skin walk vs the display model (C1 dE)", "orrunrender.bench.skin_gate on the GPU runner"),
    ("relief_photos", "relief recipe on a CPU patch vs the Commons photos' crop envelopes (D1; CPU, downloads them; target |z| 1.5, held at the D1 floor)",
     "experimental/orrun-render/tests/test_relief_fit.py in renderer-tests (runs when recipe_maps.py changes)"),
)

# NIST gate limits: per-person fits with the shipped constants (2026-12-18, DERMIS_SCATTER 0.9: mean 0.68, p90 1.20,
# max 4.4 on the darkest forearms, rms 0.0076), with margin. Sensitivity: EPIDERMIS_MUSP 50 /cm (published low end)
# gives mean 2.1 and fails; DERMIS_SCATTER's optimum is broad (0.8-1.0 within 0.01 of the mean; 1.21 gave 0.75 /
# p90 1.47, 1.6 fails on p90).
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
    from orrunfx.character import skin_optics as so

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

    src = inspect.getsource(skin_maps.values_at)  # generate's layers, without the character
    layer2 = src[src.index("# -- layer 2"): src.index("# surface optics")]
    for hit in re.findall(r"lerp\([^,]+,\s*-?\d[\d.e-]*", layer2):
        problems.append(f"skin_maps.generate layer 2 has an inline value: {hit}... (put it in REGION_LOOK)")
    so = src[src.index("# surface optics"): src.index("base = np.stack")]
    from orrunfx.character import recipe_maps

    sections = [("skin_maps.generate surface optics", so)] + [
        (f"recipe_maps.{f.__name__}", inspect.getsource(f)) for f in (recipe_maps.ridge_depth, recipe_maps.pore_values,
                                                                      recipe_maps.relief_values, recipe_maps.anisotropy)]
    for where, text in sections:
        for hit in re.findall(r"(?<![\w.\[\"])\d*\.\d+\s*\*|\*\s*\d*\.\d+(?![\w\]])", text):
            problems.append(f"{where} has an inline value: {hit.strip()} (name it in the module's *_LOOK)")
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


# D1 hand colour limits: the shipped region values against each Xiao group's back-of-hand minus forearm difference,
# and the same fit with each group left out predicting it (2026-12-18: max CIEDE2000 1.04, max |z| 0.7); the palm
# against JSCC table III (fitted, 3 values for 2 multipliers) and table II (11 people, another instrument
# correction: v* differs from table III by 2.1, z 2.4 on its own small SD).
HAND_DE00 = 1.5
HAND_Z = 1.0
PALM_FIT_Z = 0.5
PALM_CHECK_Z = 2.5


def hand_colour() -> GateResult:
    """The hand's region colour multipliers (``REGION_LOOK``) against published site colorimetry through the skin
    model (``fit.colour``): back of hand (Xiao et al. 2017, 4 groups, leave one out) and palm (JSCC 1981)."""
    from orrunfx.character.skin_maps import REGION_LOOK, SUN

    from . import colour as C

    look = dict(REGION_LOOK)
    problems = []
    fore = {g: C.forearm_skin(d["inner_arm"], surface=C.SURFACE_REFLECTION) for g, d in C.XIAO_2017.items()}
    from orrunfx.character.skin_optics import delta_e as de00

    shipped_de, shipped_z = [], []
    for g, d in C.XIAO_2017.items():
        f = fore[g]
        p = (C.skin_lab(C.back_of_hand(f, look, SUN)[None], C.SURFACE_REFLECTION)[0]
             - C.skin_lab(f[None], C.SURFACE_REFLECTION)[0])
        w = np.asarray(d["back_of_hand"]) - np.asarray(d["inner_arm"])
        arm = np.asarray(d["inner_arm"])
        shipped_de.append(float(de00(arm + p, arm + w)))
        shipped_z.append(float(np.abs((p - w) / np.asarray(d["sd_hand"])).max()))
    loo = C.fit_back_of_hand(look).held_out
    loo_de = max(v["delta_e00"] for v in loo.values())
    loo_z = max(max(abs(z) for z in v["z"]) for v in loo.values())
    if max(shipped_de) > HAND_DE00 or max(shipped_z) > HAND_Z:
        problems.append(f"back of hand: shipped values miss Xiao (dE00 {max(shipped_de):.2f}, |z| {max(shipped_z):.2f})")
    if loo_de > HAND_DE00 or loo_z > HAND_Z:
        problems.append(f"back of hand: leave-one-group-out dE00 {loo_de:.2f}, |z| {loo_z:.2f}")
    palm = {}
    for k in C.JSCC_1981:
        d = C.JSCC_1981[k]
        from orrunfx.character.skin_optics import Skin

        f = Skin().as_array()
        p = C.luv(C.skin_lab(C.palm(f, look, SUN)[None])[0]) - C.luv(C.skin_lab(f[None])[0])
        palm[k] = float(np.abs((p - (np.asarray(d["palm"]) - np.asarray(d["inner_arm"]))) / np.asarray(d["sd_palm"])).max())
    if palm["table3"] > PALM_FIT_Z:
        problems.append(f"palm: JSCC table III |z| {palm['table3']:.2f} > {PALM_FIT_Z}")
    if palm["table2"] > PALM_CHECK_Z:
        problems.append(f"palm: JSCC table II |z| {palm['table2']:.2f} > {PALM_CHECK_Z}")
    nums = {"hand_de00_max": max(shipped_de), "hand_z_max": max(shipped_z), "hand_loo_de00_max": loo_de,
            "hand_loo_z_max": loo_z, "palm_table3_z": palm["table3"], "palm_table2_z": palm["table2"]}
    return GateResult("hand_colour", not problems,
                      f"back of hand dE00 max {max(shipped_de):.2f}, held-out {loo_de:.2f} (<= {HAND_DE00}); "
                      f"palm |z| {palm['table3']:.2f} fit, {palm['table2']:.2f} table II (<= {PALM_CHECK_Z})",
                      nums, problems)


# D1 nail limits on the grown founder hand (2026-12-18 after the fit: width |z| <= 1.63 (pinky: the finger is
# thick for its nail, a D2 shape fault), length (fold to fingertip) <= 0.96, W/L 0.86-0.98; transverse radius is
# the finger's shape: thumb and pinky are outside 1 SD of both Jung and Murdan, a D2 item).
NAIL_Z = 2.0
NAIL_WL = (0.8, 1.05)
NAIL_RADIUS_Z = 2.0


def nail_size(src=None, sex: float | None = None, hand_length_mm: float | None = None) -> GateResult:
    """The nail plates of the grown founder hand against Jung et al. 2015 (width, length, W/L) and the transverse
    radius against Jung and Murdan (the better of the two), sizes scaled by hand length."""
    from . import nails as N

    if src is None:
        try:
            src, sex, hand_length_mm = grown_founder()
        except ImportError as e:  # warp or splatchar missing: the grown hand can't be built here
            return GateResult("nail_size", True, f"skipped ({e})", {})
    assert sex is not None and hand_length_mm is not None  # set together with src by grown_founder
    c = N.check(src, sex, hand_length_mm)
    problems = []
    wz = max(abs(z) for z in c["width"]["z"])
    lz = max(abs(z) for z in c["length"]["z"])
    rz = max(min(abs(a), abs(b)) for a, b in zip(c["radius"]["z"], c["murdan_radius_z"], strict=True))
    if wz > NAIL_Z or lz > NAIL_Z:
        problems.append(f"nail width |z| {wz:.2f} or length |z| {lz:.2f} > {NAIL_Z}: {c}")
    if not all(NAIL_WL[0] <= x <= NAIL_WL[1] for x in c["w_over_l"]):
        problems.append(f"nail W/L {c['w_over_l']} outside {NAIL_WL}")
    if rz > NAIL_RADIUS_Z:
        problems.append(f"nail transverse radius |z| {rz:.2f} > {NAIL_RADIUS_Z}: {c['radius']}")
    return GateResult("nail_size", not problems, f"width |z| max {wz:.2f}, length {lz:.2f} (<= {NAIL_Z}); W/L "
                      f"{min(c['w_over_l']):.2f}-{max(c['w_over_l']):.2f}; radius |z| max {rz:.2f} (<= {NAIL_RADIUS_Z})",
                      {"width_z": wz, "length_z": lz, "radius_z": rz}, problems)


_GROWN = {}


def grown_founder():
    """(grown skin source, sex, hand length mm) of the founder's grown left hand (built once, ~12 s on a CPU)."""
    if not _GROWN:
        from orrunfx.character import grown_bench as B
        from orrunfx.character import grown_hand as G

        m = B.founder()
        model = G.grow_member_hand(m)
        _GROWN["v"] = (G.grown_source(m, model), G.member_params(m).sex, G.measure(model)["hand_length"] * 1e3)
    return _GROWN["v"]


GATES = {"catalogue": catalogue, "fitted_files": fitted_files, "nist_skin": nist_skin, "hand_colour": hand_colour,
         "nail_size": nail_size}


def run_all() -> list[GateResult]:
    return [g() for g in GATES.values()]
