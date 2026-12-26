# SPDX-License-Identifier: GPL-3.0-or-later
"""Cleaning up keys, the numbers (docs/plans/motion-cleanup.md A3, A5, A6)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from orrunfx.anim import clean as CL
from orrunfx.anim import curve as C

T = np.arange(121.0)


def walkish(n=6, seed=3):
    r = np.random.default_rng(seed)
    return np.stack([sum(r.uniform(2, 20) * np.sin(2 * np.pi * T / p + r.uniform(0, 6)) for p in (30.0, 61.0, 15.0)) for _ in range(n)], 1)


def reader(Y):
    return lambda t: np.stack([np.interp(np.ravel(t), T, c) for c in Y.T], 1)


def test_whole_turns_come_off():
    y = np.array([10.0, 170.0, -175.0, -160.0, 170.0, 530.0])
    assert CL.unwrap(y).tolist() == [10.0, 170.0, 185.0, 200.0, 170.0, 170.0]


def test_every_flip_is_found_and_every_turn_stays():
    r = np.random.default_rng(1)
    E = walkish(3) * [1.5, 1.0, 2.0]
    bad = E.copy()
    for i in r.choice(np.arange(1, 121), 40, replace=False):
        bad[i] = bad[i] + 360.0 * r.integers(-1, 2, 3) if r.random() < 0.5 else [bad[i, 0] + 180, 180 - bad[i, 1], bad[i, 2] - 180]
    got = CL.unflip(bad)
    assert np.allclose(got, E, atol=1e-9)
    turn = lambda e: Rotation.from_euler("xyz", e, degrees=True).as_matrix()  # noqa: E731
    assert np.abs(turn(got) - turn(bad)).max() < 1e-9


def test_gaussian_is_scipys():
    Y = walkish()
    want = gaussian_filter1d(Y, 2.0, axis=0, truncate=3.0, mode="nearest")
    assert np.allclose(CL.gaussian(reader(Y), T, (0, 120), 2.0, 6), want, atol=1e-10)
    assert np.allclose(CL.gaussian(reader(Y), T, (0, 120), 2.0, 6, factor=0.5), 0.5 * (want + Y), atol=1e-10)


def test_butterworth_is_scipys():
    Y = walkish()
    want = sosfiltfilt(butter(4, 3.0, fs=24.0, output="sos"), Y, axis=0)
    assert np.allclose(CL.butterworth(reader(Y), T, (0, 120), 24.0, 3.0, 4), want, atol=1e-10)
    part = CL.butterworth(reader(Y), T, (0, 120), 24.0, 3.0, 4, ends=10)
    assert np.allclose(part[[0, -1]], Y[[0, -1]]) and np.allclose(part[20:100], want[20:100])
    with pytest.raises(CL.CleanError, match="below 12"):
        CL.butterworth(reader(Y), T, (0, 120), 24.0, 13.0)


@pytest.mark.parametrize("allowed", [0.05, 0.5, 3.0])
def test_fewer_keys_never_stray_further_than_allowed(allowed):
    Y = walkish()
    fit = CL.fewer(T, Y, allowed)
    keys = [CL.keys_of(T, fit, c) for c in range(Y.shape[1])]
    played = np.array([[C.value_at(k, float(f)) for k in keys] for f in T])
    assert np.abs(played - Y).max() <= allowed + 1e-5
    assert np.abs(played - CL.curve_of(T, fit)).max() < 1e-5  # the keys play the fit
    assert np.allclose(played[[0, -1]], Y[[0, -1]], atol=1e-5)
    if allowed >= 0.5:
        assert len(fit.at) <= 40


def test_a_curve_drawn_with_few_keys_is_found_again():
    keys = [[0, 0.0, "smooth"], [30, 40.0, "smooth"], [50, -10.0, "smooth"], [120, 5.0, "smooth"]]
    Y = np.array([[C.value_at(keys, float(f))] for f in T])
    fit = CL.fewer(T, Y, 0.01)
    assert len(fit.at) <= 6


def test_jumps_and_noise_still_end():
    r = np.random.default_rng(0)
    for Y in (np.where(T[:, None] < 50, 0.0, 100.0), r.normal(size=(121, 3)) * 50.0, np.zeros((121, 2))):
        fit = CL.fewer(T, Y, 0.1)
        assert np.abs(CL.curve_of(T, fit) - Y).max() <= 0.1 + 1e-6
    assert len(fit.at) == 2


def test_the_judge_is_heard():
    Y = walkish(2)
    at_40 = lambda now, rows: np.abs(now[:, 0] - Y[rows, 0]) / np.where(np.arange(121)[rows] == 40, 0.001, 1e9)  # noqa: E731
    fit = CL.fewer(T, Y, 5.0, at_40)
    assert abs(CL.curve_of(T, fit)[40, 0] - Y[40, 0]) <= 0.001


def test_a_number_of_keys():
    Y = walkish()
    a, b = CL.fewer_by_count(T, Y, 20), CL.fewer_by_count(T, Y, 40)
    assert len(a.at) <= 20 and 30 < len(b.at) <= 40
    off = lambda f: np.abs(CL.curve_of(T, f) - Y).max()  # noqa: E731
    assert off(b) < off(a)


def test_keys_that_say_nothing_go():
    y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0004, 2.0])[:, None]
    assert CL.needless(np.arange(7), y, 0.001).tolist() == [True, False, True, True, False, True, True]
