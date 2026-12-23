// SPDX-License-Identifier: GPL-3.0-or-later
//! Phasor noise for terrain ravines (orrunfx/terrain/phasor.py `_sums`): the same IEEE operations in the same order as
//! the numpy twin, so the result is bit for bit the same.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::guard;

const TAU: f64 = std::f64::consts::TAU;
const PI: f64 = std::f64::consts::PI;
const HALF_PI: f64 = std::f64::consts::FRAC_PI_2;
const TAU_LO: f64 = 2.4492935982947064e-16;
const KERNELS: u32 = 2; // KERNELS_PER_CELL

/// `fmath.fsin`
fn fsin(x: f64) -> f64 {
    let k = (x * (1.0 / TAU) + 0.5).floor();
    let mut r = (x - k * TAU) - k * TAU_LO;
    if r > HALF_PI {
        r = PI - r;
    }
    if r < -HALF_PI {
        r = -PI - r;
    }
    let r2 = r * r;
    let mut p = -7.647163731819816e-13;
    p = p * r2 + 1.6059043836821613e-10;
    p = p * r2 - 2.505210838544172e-08;
    p = p * r2 + 2.7557319223985893e-06;
    p = p * r2 - 0.0001984126984126984;
    p = p * r2 + 0.008333333333333333;
    p = p * r2 - 0.16666666666666666;
    r + r * r2 * p
}

/// `fmath.hash2`; `add` holds the seed and salt
fn hash2(x: i64, y: i64, add: u32) -> u32 {
    let mut h = (x as u32)
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add((y as u32).wrapping_mul(0x85EB_CA77))
        .wrapping_add(add);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^ (h >> 15)
}

/// `fmath.rehash`
fn rehash(h: u32, salt: u32) -> u32 {
    let mut h = h ^ salt.wrapping_mul(0x9E37_79B1);
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^ (h >> 16)
}

fn unit(h: u32) -> f64 {
    h as f64 * (1.0 / 4294967296.0)
}

fn sums(x: f64, y: f64, wx: f64, wy: f64, f: f64, radius: f64, add: u32) -> (f64, f64) {
    let (cx, cy) = ((x / radius).floor(), (y / radius).floor());
    let (ix, iy) = (cx as i64, cy as i64);
    let (mut re, mut im) = (0.0, 0.0);
    for dy in -1i64..=1 {
        for dx in -1i64..=1 {
            let h = hash2(ix.wrapping_add(dx), iy.wrapping_add(dy), add);
            for k in 0..KERNELS {
                let h1 = rehash(h, 3 * k + 1);
                let h2 = rehash(h1, 3 * k + 2);
                let ox = x - (cx + dx as f64 + unit(h1)) * radius;
                let oy = y - (cy + dy as f64 + unit(h2)) * radius;
                let d2 = (ox * ox + oy * oy) / (radius * radius);
                let w = (1.0 - d2).clamp(0.0, 1.0);
                if w == 0.0 {
                    continue; // adds nothing
                }
                let w = w * w;
                let ph = f * (wx * ox + wy * oy) + TAU * unit(rehash(h2, 3 * k + 3));
                re += w * fsin(ph + HALF_PI);
                im += w * fsin(ph);
            }
        }
    }
    (re, im)
}

/// The phasor field's real and imaginary parts at each point; kernels lie on cells of `radius` metres.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn phasor_sums<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    wx: PyReadonlyArray1<'_, f64>,
    wy: PyReadonlyArray1<'_, f64>,
    f: f64,
    radius: f64,
    add: u32,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    guard("phasor_sums", || {
        let (x, y, wx, wy) = (x.as_array(), y.as_array(), wx.as_array(), wy.as_array());
        let n = x.len();
        if y.len() != n || wx.len() != n || wy.len() != n {
            return Err(PyValueError::new_err(
                "phasor_sums: x, y, wx and wy must be as long",
            ));
        }
        if radius.is_nan() || radius <= 0.0 {
            return Err(PyValueError::new_err("phasor_sums: radius must be over 0"));
        }
        let (re, im): (Vec<f64>, Vec<f64>) = py.detach(|| {
            (0..n)
                .into_par_iter()
                .with_min_len(1024)
                .map(|i| sums(x[i], y[i], wx[i], wy[i], f, radius, add))
                .unzip()
        });
        Ok((re.into_pyarray(py), im.into_pyarray(py)))
    })
}
