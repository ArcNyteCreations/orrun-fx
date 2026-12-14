// SPDX-License-Identifier: GPL-3.0-or-later
//! Chunk kernels for the scale core (docs/NATIVE_CORE.md "Chunks"): per-chunk bounds of a point array and
//! a Morton (Z-order) sort that makes fixed-size index chunks spatially compact.
//!
//! Twins in `orrunfx.core.native` give the same bits: bounds use numpy's `minimum`/`maximum` rule (a NaN
//! wins) folded left to right; Morton codes quantise in f64 exactly as the twin does, and ties keep index order.

use crate::guard;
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
    guard("chunk_bounds", || {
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
                    for r in rows.as_chunks::<3>().0.iter().skip(1) {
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
    })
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

fn scales(lo: &[f64; 3], hi: &[f64; 3]) -> [f64; 3] {
    let mut s = [0.0; 3];
    for d in 0..3 {
        let w = hi[d] - lo[d];
        s[d] = if w > 0.0 { LEVELS / w } else { 0.0 };
    }
    s
}

#[inline]
fn code_of(r: &[f32], lo: &[f64; 3], scale: &[f64; 3]) -> u64 {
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
    code
}

/// Z-order of the points inside the box lo..hi: a permutation (int64) that sorts them by Morton code, ties
/// in index order. Points outside the box clamp to its faces; NaN counts as the low face.
#[pyfunction]
pub fn morton_order<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f32>,
    lo: [f64; 3],
    hi: [f64; 3],
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    guard("morton_order", || {
        let p = points3(&points)?;
        let scale = scales(&lo, &hi);
        let order = py.detach(|| {
            let mut keyed: Vec<(u64, i64)> = p
                .par_chunks_exact(3)
                .enumerate()
                .map(|(i, r)| (code_of(r, &lo, &scale), i as i64))
                .collect();
            keyed.par_sort_unstable();
            keyed.into_iter().map(|(_, i)| i).collect::<Vec<i64>>()
        });
        Ok(Array1::from_vec(order).into_pyarray(py))
    })
}

/// 63-bit Z-order codes of the points inside lo..hi (21 bits per axis, x lowest), as morton_order uses them.
#[pyfunction]
pub fn morton_codes<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f32>,
    lo: [f64; 3],
    hi: [f64; 3],
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    guard("morton_codes", || {
        let p = points3(&points)?;
        let scale = scales(&lo, &hi);
        let codes: Vec<u64> = py.detach(|| {
            p.par_chunks_exact(3)
                .map(|r| code_of(r, &lo, &scale))
                .collect()
        });
        Ok(Array1::from_vec(codes).into_pyarray(py))
    })
}

type Clusters<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i64>>,
);

/// LOD nodes from runs of leaves: run i is leaves first[i]..first[i + 1] (the last runs to the end). Returns
/// (centre: the leaves' mean, summed in f64 in order; radius: max over leaves of |leaf - centre| + leaf radius,
/// in f64, rounded to f32 then one step up; count).
#[pyfunction]
pub fn lod_cluster<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f32>,
    radius: numpy::PyReadonlyArray1<'py, f32>,
    first: numpy::PyReadonlyArray1<'py, i64>,
) -> PyResult<Clusters<'py>> {
    guard("lod_cluster", || {
        let p = points3(&points)?;
        let n = p.len() / 3;
        let r = radius
            .as_slice()
            .map_err(|_| PyValueError::new_err("radius must be contiguous"))?;
        let f = first
            .as_slice()
            .map_err(|_| PyValueError::new_err("first must be contiguous"))?;
        if r.len() != n {
            return Err(PyValueError::new_err("one radius per point"));
        }
        for (i, &a) in f.iter().enumerate() {
            let b = f.get(i + 1).copied().unwrap_or(n as i64);
            if a < 0 || a >= b || b > n as i64 || (i == 0 && a != 0) {
                return Err(PyValueError::new_err(
                    "first must start at 0 and rise, inside the points",
                ));
            }
        }
        let out: Vec<([f32; 3], f32, i64)> = py.detach(|| {
            f.par_iter()
                .enumerate()
                .map(|(i, &a)| {
                    let a = a as usize;
                    let b = f.get(i + 1).map(|&x| x as usize).unwrap_or(n);
                    let mut s = [0f64; 3];
                    for row in p[a * 3..b * 3].as_chunks::<3>().0 {
                        for d in 0..3 {
                            s[d] += row[d] as f64;
                        }
                    }
                    let cnt = (b - a) as f64;
                    let c = [
                        (s[0] / cnt) as f32,
                        (s[1] / cnt) as f32,
                        (s[2] / cnt) as f32,
                    ];
                    let mut far = f64::NEG_INFINITY;
                    for (j, row) in p[a * 3..b * 3].as_chunks::<3>().0.iter().enumerate() {
                        let dx = row[0] as f64 - c[0] as f64;
                        let dy = row[1] as f64 - c[1] as f64;
                        let dz = row[2] as f64 - c[2] as f64;
                        let reach = (dx * dx + dy * dy + dz * dz).sqrt() + r[a + j] as f64;
                        if reach > far || reach.is_nan() {
                            far = reach;
                        }
                    }
                    let rf = far as f32;
                    (c, next_up(rf), (b - a) as i64)
                })
                .collect()
        });
        let m = out.len();
        let mut cs = Vec::with_capacity(m * 3);
        let mut rs = Vec::with_capacity(m);
        let mut ns = Vec::with_capacity(m);
        for (c, rr, k) in out {
            cs.extend_from_slice(&c);
            rs.push(rr);
            ns.push(k);
        }
        Ok((
            Array2::from_shape_vec((m, 3), cs)
                .expect("m x 3")
                .into_pyarray(py),
            Array1::from_vec(rs).into_pyarray(py),
            Array1::from_vec(ns).into_pyarray(py),
        ))
    })
}

/// numpy's nextafter(x, +inf) for f32.
fn next_up(x: f32) -> f32 {
    if x.is_nan() || x == f32::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f32::from_bits(1);
    }
    let b = x.to_bits();
    f32::from_bits(if x > 0.0 { b + 1 } else { b - 1 })
}
