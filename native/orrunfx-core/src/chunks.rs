// SPDX-License-Identifier: GPL-3.0-or-later
//! Chunk kernels for the scale core (docs/NATIVE_CORE.md "Chunks"): per-chunk bounds of a point array and
//! a Morton (Z-order) sort that makes fixed-size index chunks spatially compact.
//!
//! Twins in `orrunfx.core.native` give the same bits: bounds use numpy's `minimum`/`maximum` rule (a NaN
//! wins) folded left to right; Morton codes quantise in f64 exactly as the twin does, and ties keep index order.

use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

/// numpy's minimum: `(isnan(a) || a <= b) ? a : b`
#[inline]
fn np_min(a: f32, b: f32) -> f32 {
    if a.is_nan() || a <= b {
        a
    } else {
        b
    }
}

/// numpy's maximum: `(isnan(a) || a >= b) ? a : b`
#[inline]
fn np_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || a >= b {
        a
    } else {
        b
    }
}

fn points3<'a>(points: &'a PyReadonlyArray2<'_, f32>) -> PyResult<&'a [f32]> {
    if points.shape()[1] != 3 {
        return Err(PyValueError::new_err("points must be (n, 3)"));
    }
    points
        .as_slice()
        .map_err(|_| PyValueError::new_err("points must be C-contiguous"))
}

type Bounds<'py> = (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>);

/// (lo, hi): the bounds of each run of `chunk` points, shape (ceil(n / chunk), 3) each.
#[pyfunction]
pub fn chunk_bounds<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f32>,
    chunk: usize,
) -> PyResult<Bounds<'py>> {
    if chunk == 0 {
        return Err(PyValueError::new_err("chunk must be at least 1"));
    }
    let p = points3(&points)?;
    let n = p.len() / 3;
    let k = n.div_ceil(chunk);
    let (lo, hi): (Vec<[f32; 3]>, Vec<[f32; 3]>) = py.detach(|| {
        (0..k)
            .into_par_iter()
            .map(|c| {
                let rows = &p[c * chunk * 3..(((c + 1) * chunk).min(n)) * 3];
                let mut lo = [rows[0], rows[1], rows[2]];
                let mut hi = lo;
                for r in rows.chunks_exact(3).skip(1) {
                    for d in 0..3 {
                        lo[d] = np_min(lo[d], r[d]);
                        hi[d] = np_max(hi[d], r[d]);
                    }
                }
                (lo, hi)
            })
            .unzip()
    });
    let flat = |v: Vec<[f32; 3]>| Array2::from_shape_vec((k, 3), v.concat()).expect("k x 3");
    Ok((flat(lo).into_pyarray(py), flat(hi).into_pyarray(py)))
}

/// Spread the low 21 bits of x so there are two zero bits between each.
#[inline]
fn spread(x: u64) -> u64 {
    let mut x = x & 0x1f_ffff;
    x = (x | x << 32) & 0x1f00000000ffff;
    x = (x | x << 16) & 0x1f0000ff0000ff;
    x = (x | x << 8) & 0x100f00f00f00f00f;
    x = (x | x << 4) & 0x10c30c30c30c30c3;
    x = (x | x << 2) & 0x1249249249249249;
    x
}

const LEVELS: f64 = 2_097_152.0; // 2^21 cells per axis

/// Z-order of the points inside the box lo..hi: a permutation (int64) that sorts them by Morton code, ties
/// in index order. Points outside the box clamp to its faces; NaN counts as the low face.
#[pyfunction]
pub fn morton_order<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f32>,
    lo: [f64; 3],
    hi: [f64; 3],
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let p = points3(&points)?;
    let scale: Vec<f64> = (0..3)
        .map(|d| {
            let w = hi[d] - lo[d];
            if w > 0.0 {
                LEVELS / w
            } else {
                0.0
            }
        })
        .collect();
    let order = py.detach(|| {
        let mut keyed: Vec<(u64, i64)> = p
            .par_chunks_exact(3)
            .enumerate()
            .map(|(i, r)| {
                let mut code = 0u64;
                for d in 0..3 {
                    let q = ((r[d] as f64 - lo[d]) * scale[d]).floor();
                    let q = if q.is_nan() || q < 0.0 {
                        0.0
                    } else {
                        q.min(LEVELS - 1.0)
                    };
                    code |= spread(q as u64) << d;
                }
                (code, i as i64)
            })
            .collect();
        keyed.par_sort_unstable();
        keyed.into_iter().map(|(_, i)| i).collect::<Vec<i64>>()
    });
    Ok(Array1::from_vec(order).into_pyarray(py))
}
