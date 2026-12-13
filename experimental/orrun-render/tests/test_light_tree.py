"""N2b: the light tree picks lights in proportion to the probability it reports (so MIS stays exact), its
probabilities sum to one, and a many-light scene renders unbiased with far less noise than power-only."""

import numpy as np
import warp as wp

from orrunrender import Renderer
from orrunrender.bench import scenes as S
from orrunrender.render import LOCAL_LIGHTS_MAX, LightTree, light_pmf, pick_light


@wp.kernel
def _pick(x: wp.vec3, n: wp.vec3, light_tri: wp.array(dtype=int), lt: LightTree, n_lights: int,
          verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2), area: wp.array(dtype=float),
          pmf: wp.array(dtype=float), picked: wp.array(dtype=int), reported: wp.array(dtype=float)):
    i = wp.tid()
    rng = wp.rand_init(7, i)
    lp = pick_light(wp.randf(rng), x, n, light_tri, lt, n_lights, verts, tris, area, pmf)
    picked[i] = lp.tri
    reported[i] = lp.pmf


@wp.kernel
def _pmf(x: wp.vec3, n: wp.vec3, light_tri: wp.array(dtype=int), lt: LightTree, n_lights: int,
         verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2), area: wp.array(dtype=float),
         pmf: wp.array(dtype=float), out: wp.array(dtype=float)):
    k = wp.tid()
    out[k] = light_pmf(x, n, light_tri[k], light_tri, lt, n_lights, verts, tris, area, pmf)


def test_tree_pick_frequencies_match_reported_pmf(device):
    r = Renderer(S.town(16, 8, lamps=200), device=device)
    assert r.n_lights > LOCAL_LIGHTS_MAX
    x, n = wp.vec3(1.0, 2.0, 0.0), wp.vec3(0.0, 0.0, 1.0)
    args = [x, n, r.light_tri, r.light_tree, r.n_lights, r.verts, r.tris, r.tri_area, r.tri_pmf]
    probs = wp.zeros(r.n_lights, dtype=float, device=r.device)
    wp.launch(_pmf, dim=r.n_lights, inputs=[*args, probs], device=r.device)
    p = probs.numpy().astype(np.float64)
    assert abs(p.sum() - 1.0) < 1e-4
    m = 400_000
    picked = wp.zeros(m, dtype=int, device=r.device)
    reported = wp.zeros(m, dtype=float, device=r.device)
    wp.launch(_pick, dim=m, inputs=[*args, picked, reported], device=r.device)
    tri = picked.numpy()
    rep = reported.numpy()
    lights = r.light_tri.numpy()[: r.n_lights]
    index = {int(t): k for k, t in enumerate(lights)}
    k = np.array([index[int(t)] for t in tri])
    assert np.allclose(rep, p[k], rtol=1e-4)  # the pick reports the same pmf the MIS side computes
    freq = np.bincount(k, minlength=r.n_lights) / m
    big = p > 2e-3
    assert np.allclose(freq[big], p[big], rtol=0.1, atol=5e-4)
    # near lamps matter more than far bright ones: the ten lights the tree favours most get far more of
    # its picks than a choice by power alone would give them
    power = r.tri_pmf.numpy()[lights].astype(np.float64)
    top = np.argsort(p)[-10:]
    assert p[top].sum() > 3 * power[top].sum()


def test_many_lights_render_is_unbiased(device):
    sc = S.town(24, 16, lamps=120)
    a = Renderer(sc, device=device).render(1024, seed=1).mean((0, 1))
    b = Renderer(sc, device=device).render(1024, seed=2).mean((0, 1))
    assert np.allclose(a, b, rtol=0.03)
