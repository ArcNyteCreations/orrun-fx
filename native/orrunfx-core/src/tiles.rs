// SPDX-License-Identifier: GPL-3.0-or-later
//! The tile bake's least-squares solve (orrunfx/unified/colour_quality.py `_lsq`), natively.
//!
//! Texel values x minimising |A x - c|^2 + lam |x - x0|^2, A the bilinear read (4 weights a sample, all 4 in
//! the sample's own tile), by Jacobi-preconditioned conjugate gradients on the three channels at once: the
//! same iteration as the numpy twin. Every sample touches one tile only, so A^T A is applied tile by tile in
//! parallel (samples grouped by tile once), and the CG dot products are summed per tile in float64, in tile
//! order: the same result on any number of threads. The twin's scipy sums run in another order, so the two
//! agree to float32 rounding (CLOSE tier), not bit for bit. The GIL is released.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{count, guard};

struct Sys<'a> {
    idx: &'a [i32],
    w: &'a [f32],
    order: Vec<u32>,
    start: Vec<usize>,
    r2: usize,
    lam: f32,
}

impl Sys<'_> {
    /// out = A^T (A p) + lam p, tile by tile.
    fn apply(&self, p: &[f32], out: &mut [f32]) {
        let r2 = self.r2;
        out.par_chunks_mut(r2 * 3).enumerate().for_each(|(t, o)| {
            let base = t * r2;
            for (j, v) in o.iter_mut().enumerate() {
                *v = self.lam * p[base * 3 + j];
            }
            for &s in &self.order[self.start[t]..self.start[t + 1]] {
                let s = s as usize;
                let mut a = [0f32; 3];
                for k in 0..4 {
                    let i = self.idx[s * 4 + k] as usize;
                    let wk = self.w[s * 4 + k];
                    for ch in 0..3 {
                        a[ch] += wk * p[i * 3 + ch];
                    }
                }
                for k in 0..4 {
                    let i = self.idx[s * 4 + k] as usize - base;
                    let wk = self.w[s * 4 + k];
                    for ch in 0..3 {
                        o[i * 3 + ch] += wk * a[ch];
                    }
                }
            }
        });
    }
}

/// Per-channel sum of a[i] * b[i], per tile in float64, then over tiles in order.
fn dot(a: &[f32], b: &[f32], r2: usize) -> [f64; 3] {
    let parts: Vec<[f64; 3]> = a
        .par_chunks(r2 * 3)
        .zip(b.par_chunks(r2 * 3))
        .map(|(x, y)| {
            let mut s = [0f64; 3];
            for (j, (u, v)) in x.iter().zip(y).enumerate() {
                s[j % 3] += *u as f64 * *v as f64;
            }
            s
        })
        .collect();
    let mut s = [0f64; 3];
    for p in parts {
        for ch in 0..3 {
            s[ch] += p[ch];
        }
    }
    s
}

/// The median of the texels' own weights, those without a sample left out (0 when none has one).
fn median_of_used(diag: &[f64]) -> f32 {
    let mut used: Vec<f32> = diag
        .iter()
        .map(|&d| d as f32)
        .filter(|&d| d > 0.0)
        .collect();
    if used.is_empty() {
        return 0.0;
    }
    let (half, odd) = (used.len() / 2, used.len() % 2 == 1);
    let (below, &mut mid, _) = used.select_nth_unstable_by(half, f32::total_cmp);
    if odd {
        return mid;
    }
    (below.iter().copied().fold(f32::MIN, f32::max) + mid) / 2.0
}

fn solve(sys: &mut Sys<'_>, lam_rel: f64, c: &[f32], x: &mut [f32], iters: usize) {
    let m3 = x.len();
    let r2 = sys.r2;
    let n = c.len() / 3;
    // diag of A^T A and the Jacobi preconditioner
    let mut diag = vec![0f64; m3 / 3];
    for s in 0..n {
        for k in 0..4 {
            let wk = sys.w[s * 4 + k];
            diag[sys.idx[s * 4 + k] as usize] += (wk * wk) as f64;
        }
    }
    sys.lam = (lam_rel * median_of_used(&diag) as f64) as f32;
    let sys = &*sys;
    let pre: Vec<f32> = diag
        .iter()
        .map(|&d| 1.0f32 / (d as f32 + sys.lam))
        .collect();
    drop(diag);
    // r = (A^T c + lam x0) - (A^T A x + lam x) = A^T (c - A x0) at the start (x = x0)
    let mut r = vec![0f32; m3];
    r.par_chunks_mut(r2 * 3).enumerate().for_each(|(t, o)| {
        let base = t * r2;
        for &s in &sys.order[sys.start[t]..sys.start[t + 1]] {
            let s = s as usize;
            let mut a = [0f32; 3];
            for k in 0..4 {
                let i = sys.idx[s * 4 + k] as usize;
                for ch in 0..3 {
                    a[ch] += sys.w[s * 4 + k] * x[i * 3 + ch];
                }
            }
            for k in 0..4 {
                let i = sys.idx[s * 4 + k] as usize - base;
                for ch in 0..3 {
                    o[i * 3 + ch] += sys.w[s * 4 + k] * (c[s * 3 + ch] - a[ch]);
                }
            }
        }
    });
    let mut z: Vec<f32> = r.iter().enumerate().map(|(j, &v)| v * pre[j / 3]).collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z, r2);
    let mut ap = vec![0f32; m3];
    for _ in 0..iters {
        sys.apply(&p, &mut ap);
        let pap = dot(&p, &ap, r2);
        let alpha: [f32; 3] = std::array::from_fn(|ch| (rz[ch] / pap[ch].max(1e-30)) as f32);
        x.par_iter_mut()
            .zip(r.par_iter_mut())
            .zip(p.par_iter().zip(ap.par_iter()))
            .enumerate()
            .for_each(|(j, ((xv, rv), (pv, av)))| {
                *xv += alpha[j % 3] * pv;
                *rv -= alpha[j % 3] * av;
            });
        z.par_iter_mut()
            .zip(r.par_iter())
            .enumerate()
            .for_each(|(j, (zv, rv))| *zv = rv * pre[j / 3]);
        let rz_new = dot(&r, &z, r2);
        let beta: [f32; 3] = std::array::from_fn(|ch| (rz_new[ch] / rz[ch].max(1e-30)) as f32);
        p.par_iter_mut()
            .zip(z.par_iter())
            .enumerate()
            .for_each(|(j, (pv, zv))| *pv = *pv * beta[j % 3] + zv);
        rz = rz_new;
    }
}

/// The tile bake's least squares (colour_quality._lsq): samples' 4 texel indices (n, 4) int32 and bilinear
/// weights (n, 4) float32, their values (n, 3) float32, start texels x0 (m, 3) float32 (m a multiple of
/// r*r, every sample's 4 texels in one r*r tile), `iters` CG steps, damping `lam_rel` times the median of A^T A's diagonal. Returns x (m, 3) float32.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn tile_lsq<'py>(
    py: Python<'py>,
    idx: PyReadonlyArray2<'py, i32>,
    w: PyReadonlyArray2<'py, f32>,
    c: PyReadonlyArray2<'py, f32>,
    x0: PyReadonlyArray2<'py, f32>,
    r2: usize,
    iters: usize,
    lam_rel: f64,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    guard("tile_lsq", || {
        let (ia, wa, ca, xa) = (idx.as_array(), w.as_array(), c.as_array(), x0.as_array());
        let n = ia.nrows();
        let m = xa.nrows();
        if ia.ncols() != 4
            || wa.ncols() != 4
            || wa.nrows() != n
            || ca.ncols() != 3
            || ca.nrows() != n
            || xa.ncols() != 3
        {
            return Err(PyValueError::new_err(
                "tile_lsq: idx and w (n, 4), c (n, 3), x0 (m, 3)",
            ));
        }
        if n >= u32::MAX as usize {
            return Err(PyValueError::new_err("tile_lsq: too many samples"));
        }
        if r2 == 0 || m % r2 != 0 {
            return Err(PyValueError::new_err(
                "tile_lsq: m must be a multiple of r*r",
            ));
        }
        if !(lam_rel.is_finite() && lam_rel >= 0.0) {
            return Err(PyValueError::new_err(
                "tile_lsq: lam_rel must be finite and >= 0",
            ));
        }
        let slice = |e| PyValueError::new_err(format!("tile_lsq: {e} must be contiguous"));
        let (iv, wv, cv) = (
            idx.as_slice().map_err(|_| slice("idx"))?,
            w.as_slice().map_err(|_| slice("w"))?,
            c.as_slice().map_err(|_| slice("c"))?,
        );
        let tiles = m / r2;
        let mut x: Vec<f32> = Vec::new();
        x.try_reserve_exact(count(&[m, 3], "tile_lsq")?)
            .map_err(|_| PyValueError::new_err("tile_lsq: out of memory"))?;
        let res = py.detach(|| -> Result<(), String> {
            x.extend(xa.iter().copied());
            // group samples by tile (counting sort), checking every texel lies in the sample's tile
            let mut cnt = vec![0usize; tiles + 1];
            let mut tile = Vec::new();
            tile.try_reserve_exact(n)
                .map_err(|_| "tile_lsq: out of memory".to_string())?;
            for s in 0..n {
                let i0 = iv[s * 4];
                if i0 < 0 || i0 as usize >= m {
                    return Err("tile_lsq: texel index out of range".into());
                }
                let t = i0 as usize / r2;
                for k in 1..4 {
                    let i = iv[s * 4 + k];
                    if i < 0 || i as usize >= m || i as usize / r2 != t {
                        return Err("tile_lsq: a sample's texels must lie in one tile".into());
                    }
                }
                tile.push(t as u32);
                cnt[t + 1] += 1;
            }
            for t in 0..tiles {
                cnt[t + 1] += cnt[t];
            }
            let start = cnt.clone();
            let mut fill = cnt;
            let mut order = vec![0u32; n];
            for (s, &t) in tile.iter().enumerate() {
                order[fill[t as usize]] = s as u32;
                fill[t as usize] += 1;
            }
            drop(tile);
            let mut sys = Sys {
                idx: iv,
                w: wv,
                order,
                start,
                r2,
                lam: 0.0,
            };
            solve(&mut sys, lam_rel, cv, &mut x, iters);
            Ok(())
        });
        res.map_err(PyValueError::new_err)?;
        Ok(Array2::from_shape_vec((m, 3), x)
            .expect("shape")
            .into_pyarray(py))
    })
}
