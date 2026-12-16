# SPDX-License-Identifier: GPL-3.0-or-later
"""MPM Lite materials: presets for sand, snow, mud and jelly, and the 16-float record the GPU reads
(``simkit/shaders/mpm.slang``, ``MAT``).

Every number an artist sets is a physical one (pascals, degrees, pascal-seconds), so a preset can be checked
against the lab: the sand's friction angle against its angle of repose and column collapse runout, the mud's
yield stress against a slump test (tests/mpm). A body's own values override its preset where they are not 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

KINDS = {"jelly": 0, "snow": 1, "sand": 2, "mud": 3}
MAT = 16


@dataclass(frozen=True)
class Material:
    kind: str
    density: float  # kg/m^3, bulk (sand with its air)
    stiffness: float  # Young's modulus [Pa]
    poisson: float
    friction_angle: float = 0.0  # sand: internal friction [degrees]
    compression: float = 0.0  # snow: critical compression (theta_c) before it packs
    stretch: float = 0.0  # snow: critical stretch (theta_s) before it breaks
    hardening: float = 0.0  # snow: how much stiffer packed snow gets (xi)
    max_hardening: float = 1.0  # snow: most its stiffness may grow (x)
    min_hardening: float = 1.0  # snow: least (broken snow, x)
    yield_stress: float = 0.0  # mud: shear yield stress [Pa] (a rheometer's Bingham tau_y)
    viscosity: float = 0.0  # mud: consistency past yield [Pa s^n]
    flow_index: float = 1.0  # mud: n (1 Bingham, < 1 shear thinning)
    bulk: float = 0.0  # mud: bulk modulus [Pa]
    colour: tuple = (0.8, 0.8, 0.8)  # viewport colour (linear RGB)
    # look (docs/MPM.md "Look"): a second colour the surface mottles towards and grains vary to, Lit roughness,
    # render grains per particle (0: a smooth surface only)
    colour2: tuple = (0.7, 0.7, 0.7)
    roughness: float = 0.5
    grains: int = 0


PRESETS: dict[str, Material] = {
    # dry sand: Klar et al. 2016's stiffness, a 32 degree friction angle (dry quartz sand, 30-35); dry quartz sand's
    # albedo is about 0.3-0.45 (pale golden quartz, owner 2026-12-16: the first browns read too brown), with darker
    # mineral grains; matte; drawn as grains
    "sand": Material("sand", 1600.0, 3.5e5, 0.3, friction_angle=32.0, colour=(0.78, 0.67, 0.49),
                     colour2=(0.58, 0.48, 0.34), roughness=0.95, grains=16),
    # wet packing snow: Stomakhin et al. 2013's reference values
    "snow": Material("snow", 400.0, 1.4e5, 0.2, compression=2.5e-2, stretch=7.5e-3, hardening=10.0,
                     max_hardening=20.0, min_hardening=0.1, colour=(0.90, 0.92, 0.95), colour2=(0.78, 0.83, 0.92),
                     roughness=0.6),
    # mud: Bingham, 1 kPa yield (thick mud: it stands in heaps about tau_y / (rho g) = 6 cm deep and slumps
    # rather than spreading into a film), 50 Pa s past yield, bulk stiff enough to keep volume in 1%; wet: dark
    # and glossy
    "mud": Material("mud", 1700.0, 1.2e5, 0.3, yield_stress=1000.0, viscosity=50.0, flow_index=1.0, bulk=2.0e5,
                    colour=(0.13, 0.085, 0.05), colour2=(0.07, 0.045, 0.03), roughness=0.22),
    "jelly": Material("jelly", 1000.0, 5.0e4, 0.3, colour=(0.85, 0.30, 0.35), colour2=(0.75, 0.22, 0.28),
                      roughness=0.15),
}

OVERRIDES = ("density", "stiffness", "poisson", "friction_angle", "yield_stress", "viscosity", "flow_index",
             "hardening")


def resolve(kind: str, **over) -> Material:
    """The preset with every override that is not 0 (``flow_index`` and the rest are physical, so 0 = preset)."""
    if kind not in PRESETS:
        raise ValueError(f"unknown MPM material {kind!r} (one of {', '.join(PRESETS)})")
    base = PRESETS[kind]
    vals = {k: float(v) for k, v in over.items() if k in OVERRIDES and v}
    from dataclasses import replace

    return replace(base, **vals)


def lame(m: Material) -> tuple[float, float]:
    E, nu = m.stiffness, m.poisson
    return E / (2.0 * (1.0 + nu)), E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))


def wave_speed(m: Material, hardening: float = 1.0) -> float:
    """Fastest elastic wave [m/s] (the explicit step's limit): P-wave, or the mud's bulk + shear one."""
    mu, lam = lame(m)
    if m.kind == "mud":
        return math.sqrt((m.bulk + 4.0 / 3.0 * mu) / m.density)
    return math.sqrt(hardening * (lam + 2.0 * mu) / m.density)


def record(m: Material, particle_volume: float) -> np.ndarray:
    """The GPU's 16 floats: kind, mu, lambda, particle mass, particle volume, -, -, -, then per kind 8..12."""
    mu, lam = lame(m)
    r = np.zeros(MAT, np.float32)
    r[0], r[1], r[2] = KINDS[m.kind], mu, lam
    r[3], r[4] = m.density * particle_volume, particle_volume
    if m.kind == "snow":
        r[8], r[9], r[10], r[11], r[12] = m.compression, m.stretch, m.hardening, m.max_hardening, m.min_hardening
    elif m.kind == "sand":
        s = math.sin(math.radians(m.friction_angle))
        r[8] = math.sqrt(2.0 / 3.0) * 2.0 * s / (3.0 - s)  # Drucker-Prager cone matched to Mohr-Coulomb (Klar 2016)
    elif m.kind == "mud":
        r[8], r[9], r[10], r[11] = m.bulk, m.yield_stress, m.viscosity, m.flow_index
    return r


def plastic_start(m: Material) -> tuple[float, float]:
    """A particle's plastic state at rest: snow J_p = 1, sand's volume correction 0."""
    return (1.0, 0.0) if m.kind == "snow" else (0.0, 0.0)
