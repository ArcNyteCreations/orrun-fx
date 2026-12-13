"""Write src/orrunrender/data/hair_energy.npz: 1 / albedo of a rough GGX dielectric interface for the hair BSDF.

The Huang hair model divides each rough interface event by the interface's single-scattering albedo, so
energy GGX loses to multiple microfacet bounces comes back (Cycles reads its ggx_glass_E tables for this).
Index 1 is sqrt(roughness) in [0, 1], index 2 the cosine of incidence in [0, 1]; [0] enters the fibre
(eta = HAIR_IOR), [1] leaves it (eta = 1 / HAIR_IOR). Run: python scripts/hair_energy_table.py
"""

from __future__ import annotations

import numpy as np

from orrunrender.hair import DATA, E_RES, HAIR_IOR, glass_albedo


def main() -> None:
    mu = np.linspace(0.0, 1.0, E_RES)
    out = np.zeros((2, E_RES, E_RES))
    for k, eta in enumerate((HAIR_IOR, 1.0 / HAIR_IOR)):
        for i, sr in enumerate(np.linspace(0.0, 1.0, E_RES)):
            out[k, i] = glass_albedo(eta, sr * sr, mu, n=1 << 16, seed=1000 * k + i)
    inv = 1.0 / np.maximum(out, 1.0e-3)
    np.savez_compressed(DATA / "hair_energy.npz", inv_albedo=inv.astype(np.float32), albedo=out.astype(np.float32),
                        eta=np.float32(HAIR_IOR))
    print("albedo range", out.min(), out.max())


if __name__ == "__main__":
    main()
