"""OpenPBR lobes on the GPU (principled.slang): thin film against an exact Airy reference in numpy (complex
amplitudes, coherent sum), per wavelength (spectral kernel) and integrated with the CIE observer (RGB kernel,
Belcour and Barla's approximation). Energy of the new lobes is in test_furnace.py."""

from __future__ import annotations

import numpy as np
import pytest

spy = pytest.importorskip("slangpy")

from orrunrender import spectral as SP  # noqa: E402
from orrunrender.bench import scenes as S  # noqa: E402
from orrunrender.slang.renderer import SlangRenderer  # noqa: E402

# XYZ (equal-energy white) -> linear Rec.709, the matrix principled.slang uses (tf_xyz_to_rgb)
XYZ_E_TO_RGB = np.array([[3.1466575, -1.6664636, -0.4801939], [-0.9955216, 1.9557568, 0.0397649],
                         [0.0635948, -0.2145632, 1.1509684]])


def _fresnel_amp(n1, n2, ci):
    """Complex amplitude reflection (s, p) and the refracted cosine, from medium n1 into n2."""
    st2 = (n1 / n2) ** 2 * (1 - ci**2)
    ct = np.sqrt(1 - st2 + 0j)
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    rp = (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    return rs, rp, ct


def airy_exact(ci, lam_nm, d_um, n2, n3):
    """Reflectance of a film (n2, thickness d) in air over a dielectric n3, unpolarised, exact (coherent)."""
    r12s, r12p, ct = _fresnel_amp(1.0, n2, ci)
    r23s, r23p, _ = _fresnel_amp(n2, n3, ct)
    beta = 2 * np.pi * n2 * d_um * 1e3 * ct / lam_nm
    e = np.exp(2j * beta)
    rs = (r12s + r23s * e) / (1 + r12s * r23s * e)
    rp = (r12p + r23p * e) / (1 + r12p * r23p * e)
    return 0.5 * (abs(rs) ** 2 + abs(rp) ** 2)


def _run(qa, qlam, qf0):
    n = len(qa)
    with SlangRenderer(S.furnace("field", 0.8, 8, 8), "vulkan") as r:
        dev = r.dev
        k = dev.create_compute_kernel(r.load_program("principled_check.slang", ["tf_check"]))

        def buf(a):
            return dev.create_buffer(usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
                                     data=np.ascontiguousarray(a, np.float32).reshape(-1).view(np.uint8))

        out = buf(np.zeros((n, 4)))
        k.dispatch([n, 1, 1], vars={"R": r.res, "q_a": buf(qa), "q_lam": buf(qlam), "q_f0": buf(qf0), "q_out": out,
                                    "q_n": n})
        return out.to_numpy().view(np.float32).reshape(n, 4)


def test_thin_film():
    rng = np.random.default_rng(3)
    cases = [(c, d, n2, n3) for c in (1.0, 0.8, 0.5, 0.25) for d in (0.1, 0.3, 0.6) for (n2, n3) in
             ((1.33, 1.0001), (1.4, 1.5), (2.0, 1.5), (1.3, 1.8))]
    m = len(cases)
    lam = rng.uniform(380.0, 780.0, (m, 4))
    qa = np.array([[c, d, n2, n3] for c, d, n2, n3 in cases], np.float32)
    # spectral kernel: exact Airy per wavelength (series to 24 orders)
    got = _run(qa, lam, np.zeros((m, 4)))
    want = np.array([[airy_exact(c, lam[i, j], d, n2, n3) for j in range(4)] for i, (c, d, n2, n3) in enumerate(cases)])
    np.testing.assert_allclose(got, want, atol=1e-4)
    # RGB kernel: Belcour's approximation against the exact spectrum seen by the CIE observer (equal-energy white)
    got = _run(qa, np.full((m, 4), -1.0), np.zeros((m, 4)))[:, :3]
    wl, cmf, _d65 = SP.tables()
    xyz_w = cmf.sum(0)
    want = []
    for c, d, n2, n3 in cases:
        spec = airy_exact(c, wl, d, n2, n3)
        xyz = (spec[:, None] * cmf).sum(0) / xyz_w
        want.append(np.clip(XYZ_E_TO_RGB @ xyz, 0, 1))
    err = np.abs(got - np.array(want))
    print("belcour vs observer: mean %.4f max %.4f" % (err.mean(), err.max()))
    assert err.mean() < 0.005 and err.max() < 0.03, (err.mean(), err.max())


def test_dispersive_glass_keeps_energy_in_spectral_film():
    """A glass ball with strong dispersion (Abbe 10) under a white sky, hero-wavelength spectral film: the paths that
    keep only their hero wavelength after a dispersive refraction (x4) still give back the sky."""
    from orrunrender import metrics as M
    from orrunrender.principled import Principled
    from orrunrender.slang import FilmRenderer

    s = S.furnace("glass", 1.0, 24, 24)
    s.materials[-1].bsdf = Principled(transmission_weight=1.0, roughness=0.2, dispersion_scale=1.0, dispersion_abbe=10.0)
    img = FilmRenderer(s, "vulkan", spectral=True).render(256, seed=1)
    assert M.furnace_error(img, 1.0) < 0.02
