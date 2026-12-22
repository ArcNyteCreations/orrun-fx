# SPDX-License-Identifier: GPL-3.0-or-later
"""Appearance helpers kept after the splat-era film renderer (appearance/film.py) was removed: skin colour
cleanup, image metrics and the Cycles reference export (film_v2_gate and the bench still use cycles_ref)."""

import numpy as np

from splatchar.appearance import image_metrics as IM
from splatchar.appearance import lighting as LT
from splatchar.appearance.camera import look_at


def test_skin_cleanup_removes_colour_noise_keeps_brightness_detail():
    from splatchar.appearance.skin import clean_skin_albedo

    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 0.1, (6000, 3))
    base = np.array([0.5, 0.33, 0.25])
    freckle = (np.sin(pts[:, 0] * 300) > 0.9)[:, None] * 0.6 + (1 - (np.sin(pts[:, 0] * 300) > 0.9)[:, None])
    truth = base * freckle
    noisy = np.clip(truth * np.exp(rng.normal(0, 0.25, (len(pts), 3))), 0, 1)
    noisy[:300] = [0.2, 0.3, 0.6]  # blue blotches (a view's background) are not skin
    clean, rep = clean_skin_albedo(noisy, pts)
    od = lambda a: -np.log(np.clip(a, 1e-3, 1))  # noqa: E731
    chroma = lambda a: od(a) - od(a).mean(1, keepdims=True)  # noqa: E731
    err_before = np.abs(chroma(noisy) - chroma(truth)).mean()
    err_after = np.abs(chroma(clean) - chroma(truth)).mean()
    assert err_after < 0.4 * err_before
    assert (clean[:300, 2] < clean[:300, 0]).mean() > 0.95  # blue blotches pulled back to skin (red > blue)
    # freckles (brightness) survive: darker where the pattern is
    f = freckle[:, 0] < 1
    assert clean[f].mean() < 0.85 * clean[~f].mean()
    assert rep["chroma_outliers"] > 0


def test_image_metrics():
    rng = np.random.default_rng(1)
    smooth = np.full((80, 80, 3), 0.5)
    noisy = np.clip(smooth + rng.normal(0, 0.05, smooth.shape), 0, 1)
    m = np.ones((80, 80), bool)
    assert IM.speckle(noisy, m) > 5 * IM.speckle(smooth, m)
    assert IM.ssim(smooth, smooth, m) > 0.999 and IM.ssim(noisy, smooth, m) < 0.9
    assert IM.clipped(np.ones((4, 4, 3)), np.ones((4, 4), bool)) == 1.0
    out = IM.compare(noisy, m, smooth)
    assert {"speckle", "chroma_noise", "clipped", "psnr_db", "ssim"} <= set(out)


def test_cycles_export_layout(tmp_path):
    from splatchar.appearance import cycles_ref as CR

    lt = LT.sunset()
    env = CR.env_blender(lt, 32, 64)
    # rows start at the bottom: the top row is sky (blue-ish), the bottom row dark ground
    assert env[-1].mean() > env[0].mean()
    cam = look_at([0, -1, 0], [0, 0, 0], 32, 24)
    V = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0, 0.1]])
    CR.export_shot(tmp_path / "s.npz", V, np.array([[0, 1, 2]]), np.full((3, 3), 0.5), cam, lt, samples=4)
    d = np.load(tmp_path / "s.npz")
    assert d["sun_dirs"].shape == (1, 3) and tuple(d["size"]) == (32, 24)
    assert "error" in CR.render(tmp_path / "s.npz", tmp_path / "o", python="")
