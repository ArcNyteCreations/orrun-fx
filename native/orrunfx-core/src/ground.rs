// SPDX-License-Identifier: GPL-3.0-or-later
//! A ground texture's height, laid without a repeat (orrunfx/look/ground.py `_laid`): three hashed copies a point,
//! blended by its place in a triangle lattice, each read between two mip levels.

use numpy::ndarray::ArrayView2;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::guard;

const HEX: f64 = 2.0; // HEX
const SHARP: i32 = 7; // SHARP

/// `ground.hash2`
fn hash2(i: i64, j: i64, k: u32) -> (f64, f64) {
    let mut h = (i as u32).wrapping_mul(0x8DA6_B343)
        ^ (j as u32).wrapping_mul(0xD816_3841)
        ^ k.wrapping_mul(0xCB1A_B31F);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    ((h & 0xFFFF) as f64 / 65536.0, (h >> 16) as f64 / 65536.0)
}

/// `ground._bilinear`: the image repeats
fn bilinear(img: &ArrayView2<'_, f32>, u: f64, v: f64) -> f64 {
    let n = img.nrows();
    let (x, y) = (u * n as f64 - 0.5, v * n as f64 - 0.5);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let at = |c: f64| (c as i64).rem_euclid(n as i64) as usize;
    let (i0, j0) = (at(x0), at(y0));
    let (i1, j1) = ((i0 + 1) % n, (j0 + 1) % n);
    let top = img[(j0, i0)] as f64 * (1.0 - fx) + img[(j0, i1)] as f64 * fx;
    let low = img[(j1, i0)] as f64 * (1.0 - fx) + img[(j1, i1)] as f64 * fx;
    top * (1.0 - fy) + low * fy
}

fn laid(
    a: &ArrayView2<'_, f32>,
    b: &ArrayView2<'_, f32>,
    t: f64,
    u: f64,
    v: f64,
    salt: u32,
) -> f64 {
    let (hu, hv) = (u * HEX, v * HEX);
    let (x, y) = (hu - hv / 3f64.sqrt(), 2.0 * hv / 3f64.sqrt());
    let (i, j) = (x.floor(), y.floor());
    let (fx, fy) = (x - i, y - j);
    let s = if fx + fy > 1.0 { 1.0 } else { 0.0 };
    let z = 1.0 - fx - fy;
    let s2 = 2.0 * s - 1.0;
    let w = [-z * s2, s - fy * s2, s - fx * s2].map(|q| q.powi(SHARP));
    let total = w[0] + w[1] + w[2];
    let (i, j, s) = (i as i64, j as i64, s as i64);
    let corners = [(i + s, j + s), (i + s, j + 1 - s), (i + 1 - s, j + s)];
    let mut out = 0.0;
    for (&(ci, cj), w) in corners.iter().zip(w) {
        let (ox, oy) = hash2(ci, cj, salt);
        let mut h = bilinear(a, u + ox, v + oy);
        if t > 0.0 {
            h = h * (1.0 - t) + bilinear(b, u + ox, v + oy) * t;
        }
        out += w / total * h;
    }
    out
}

/// Heights at (u, v), in tiles: `a` and `b` are two square mip levels, read `t` of the way from one to the other.
#[pyfunction]
pub fn ground_heights<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'_, f32>,
    b: PyReadonlyArray2<'_, f32>,
    t: f64,
    u: PyReadonlyArray1<'_, f64>,
    v: PyReadonlyArray1<'_, f64>,
    salt: u32,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    guard("ground_heights", || {
        let (a, b, u, v) = (a.as_array(), b.as_array(), u.as_array(), v.as_array());
        if u.len() != v.len() {
            return Err(PyValueError::new_err(
                "ground_heights: u and v must be as long",
            ));
        }
        for m in [&a, &b] {
            if m.nrows() == 0 || m.nrows() != m.ncols() {
                return Err(PyValueError::new_err(
                    "ground_heights: the levels must be square",
                ));
            }
        }
        let out: Vec<f64> = py.detach(|| {
            (0..u.len())
                .into_par_iter()
                .with_min_len(1024)
                .map(|i| laid(&a, &b, t, u[i], v[i], salt))
                .collect()
        });
        Ok(out.into_pyarray(py))
    })
}
