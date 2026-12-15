"""Hair: the Huang 2022 hair BSDF (energy, sampling against evaluation), the white furnace, pigment, the hair
tool's curves, and agreement with Cycles' Principled Hair (Huang model). Strand geometry: test_strands.py."""

import math
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from orrunrender import Renderer
from orrunrender import hair as H
from orrunrender.bench import scenes as S
from orrunrender.scene import Camera, Scene
from orrunrender.strands import read_hair_usda

FIXTURE = Path(__file__).parent / "data" / "hair_small.usda"


def test_energy_table_matches_fresh_monte_carlo():
    tab = H.energy_table()
    for k, eta in ((0, H.HAIR_IOR), (1, 1.0 / H.HAIR_IOR)):
        for i, j in ((8, 16), (16, 8), (24, 28)):
            sr, mu = i / (H.E_RES - 1), j / (H.E_RES - 1)
            fresh = H.glass_albedo(eta, sr * sr, np.array([mu]), n=1 << 14, seed=99)[0]
            assert 1.0 / tab[k, i, j] == pytest.approx(fresh, rel=0.01)


@wp.kernel
def _albedo(theta: float, h: float, cov: float, rough: float, tilt: float, sig: wp.vec4, n_eval: int,
            tab: wp.array(dtype=float, ndim=3), out_s: wp.array(dtype=wp.vec4), out_e: wp.array(dtype=wp.vec4)):
    """Per thread: one sample weight (lobe picked by energy) and an eval integral over the sphere."""
    i = wp.tid()
    rng = wp.rand_init(1234, i)
    t = wp.vec3(1.0, 0.0, 0.0)
    wi = wp.vec3(wp.sin(theta), 0.0, wp.cos(theta))
    hh = h
    if hh < -1.0:
        hh = wp.randf(rng) * 2.0 - 1.0
    x = wp.normalize(wp.cross(t, wi))
    zc = wp.normalize(wp.cross(x, t))
    f = H.hair_frame(t, -hh * x + wp.sqrt(1.0 - hh * hh) * zc, wi, cov, sig, rough, tilt)
    s = H.hair_sample(f, wp.vec4(wp.randf(rng), wp.randf(rng), wp.randf(rng), wp.randf(rng)), tab, wp.randi(rng))
    if s.ok == 1:
        out_s[i] = s.w
    acc = wp.vec4(0.0)
    for k in range(n_eval):
        z = 1.0 - 2.0 * wp.randf(rng)
        r = wp.sqrt(wp.max(0.0, 1.0 - z * z))
        ph = 2.0 * 3.14159265 * wp.randf(rng)
        acc += H.hair_eval(f, wp.vec3(r * wp.cos(ph), r * wp.sin(ph), z), tab, wp.randi(rng)) * (4.0 * 3.14159265)
    out_e[i] = acc / float(n_eval)


def albedo(device, theta_deg, h=-2.0, cov=1e9, rough=0.3, sig=0.0, n=1 << 15, n_eval=4):
    tab = wp.array(H.energy_table(), dtype=float, device=device)
    os_ = wp.zeros(n, dtype=wp.vec4, device=device)
    oe = wp.zeros(n, dtype=wp.vec4, device=device)
    wp.launch(_albedo, dim=n, inputs=[math.radians(theta_deg), h, cov, rough, 2.0, wp.vec4(sig), n_eval, tab,
                                      os_, oe], device=device)
    return float(os_.numpy()[:, 0].mean()), float(oe.numpy()[:, 0].mean())


@pytest.mark.parametrize("rough", [0.15, 0.3, 0.6])
@pytest.mark.parametrize("theta", [0, 45, 70])
def test_white_hair_keeps_all_its_energy(device, rough, theta):
    """A white fibre (no absorption) scatters exactly what hits it: sample weights average to 1. Cycles'
    version gains up to 7% at grazing angles and high roughness (wrong-side microfacet samples)."""
    s, _ = albedo(device, theta, rough=rough, n=1 << 16, n_eval=0)
    assert s == pytest.approx(1.0, abs=0.006)


@pytest.mark.parametrize("theta,h,cov,sig", [(0, -2.0, 1e9, 0.0), (60, -2.0, 1e9, 0.0), (30, 0.4, 0.01, 0.0),
                                             (30, -2.0, 1e9, 0.6), (30, 0.8, 0.01, 2.0)])
def test_sampling_agrees_with_evaluation(device, theta, h, cov, sig):
    """Light sampling (eval) and BSDF sampling must see the same BSDF, or MIS blends two different images.
    Cycles' TRRT+ eval disagrees with its own sampler by up to 4x for white hair; ours agree within 3%."""
    s, e = albedo(device, theta, h=h, cov=cov, sig=sig, n=1 << 14, n_eval=8)
    assert e == pytest.approx(s, rel=0.03)


def test_white_furnace_full_renderer(device):
    """24 crossing white fibres in a white sky: every pixel must come out exactly white (gate 0.5%)."""
    from orrunrender.bench.run import furnace_case

    row = furnace_case("hair", 1.0, 32, 512, device)
    assert row["error"] < 0.005, row


def _fibre(melanin, redness, rough=0.3, n=6):
    xs = np.linspace(-1.5, 1.5, n + 1)
    strand = np.column_stack([xs, np.zeros(n + 1), np.ones(n + 1)])
    g = S.strand_curves([strand], 0.25, melanin, redness, rough)
    s = Scene(camera=Camera(position=(0, -3, 1), target=(0, 0, 1), fov_deg=30, width=24, height=24),
              environment=(1, 1, 1), max_bounces=8)
    s.add_material()
    s.add_strands(g)
    return s


def test_pigment_darkens_and_reddens(device):
    band = lambda img: img[10:14, 4:20].reshape(-1, 3).mean(0)  # noqa: E731
    light = band(Renderer(_fibre(0.1, 0.0), device=device).render(256))
    dark = band(Renderer(_fibre(0.8, 0.0), device=device).render(256))
    red = band(Renderer(_fibre(0.5, 1.0), device=device).render(256))
    brown = band(Renderer(_fibre(0.5, 0.0), device=device).render(256))
    assert dark.mean() < 0.6 * light.mean()
    assert red[0] / red[2] > 1.2 * brown[0] / brown[2]


def test_spectral_hair_matches_rgb(device):
    """The spectral renderer's power-law melanin spectra land near Cycles' RGB coefficients."""
    s = _fibre(0.4, 0.3)
    rgb = Renderer(s, device=device).render(512)[10:14, 4:20].reshape(-1, 3).mean(0)
    spec = Renderer(s, device=device, spectral=True).render(512)[10:14, 4:20].reshape(-1, 3).mean(0)
    assert np.all(np.isfinite(spec))
    assert np.allclose(spec, rgb, rtol=0.1), (spec, rgb)


def test_groom_fixture_renders(device):
    """The hair tool's own USD export (60 curly Catmull-Rom hairs, two pigments) renders as strands."""
    st = read_hair_usda(FIXTURE)
    lo, hi = st.bounds()
    c = 0.5 * (lo + hi)
    span = float((hi - lo).max())
    s = Scene(camera=Camera(position=tuple(c + [0, -2.5 * span, 0.3 * span]), target=tuple(c), fov_deg=40,
                            width=32, height=32), environment=(1, 1, 1), max_bounces=6)
    s.add_material()
    s.add_strands(st)
    r = Renderer(s, device=device)
    assert r.n_hair == r.strands.n > len(st)
    img = r.render(32)
    assert np.all(np.isfinite(img)) and img.min() < 0.9  # something is in front of the white sky


@pytest.mark.cycles
def test_groom_agrees_with_cycles(device):
    """Our hair against Cycles' Principled Hair (Huang) on the same curves. Small and noisy on the CPU, so
    the bar is brightness and colour; the GPU bench measures FLIP on the 20k groom. Ours is a little darker
    where Cycles' sampler gains energy (see test_white_hair_keeps_all_its_energy)."""
    pytest.importorskip("bpy")
    from orrunrender.bench import cycles

    scene = S.groom(width=32, height=32, strands=1500)
    ours = Renderer(scene, device=device).render(512, chunk=128)
    ref = cycles.render(scene, spp=512, device="CPU").image
    assert abs(ours.mean() / ref.mean() - 1) < 0.04
    assert np.allclose(ours.reshape(-1, 3).mean(0) / ref.reshape(-1, 3).mean(0), 1.0, atol=0.05)
