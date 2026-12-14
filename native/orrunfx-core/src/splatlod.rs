// SPDX-License-Identifier: GPL-3.0-or-later
//! `splat_levels`: what each coarse LOD node of a splat set draws as (`lod.splat_levels`, SplatLOD's rules):
//! the opacity x area weighted centre and albedo, the moment-matched covariance (scale + rotation), coverage
//! opacity 1 - prod(1 - a_i A_i / A_node) and the weighted majority material and shell.
//!
//! Built for buckets of millions of splats (core/stream.py runs one per worker) and so for 10B-splat scenes:
//!
//! - The splats are read once, through the LOD's order, for the finest coarse level. Coarser levels are
//!   unions of finer nodes (Morton prefixes), so their weight, centre, albedo and covariance come from their
//!   children's (parallel-axis rule: C = sum W_c (C_c + d_c d_c^T) / W, d_c = mu_c - mu), not from the
//!   leaves again. A level that is not such a union falls back to the leaves.
//! - Coverage and majority depend on the node's own area, so they read three slim per-leaf arrays (a x area,
//!   material, shell: 24 bytes a splat) once per level.
//! - The first entry returned is the leaves themselves in LOD order (level 0).
//! - Nodes run in parallel (rayon), with the GIL released. No (n, 3, 3) temporaries: memory is ~24 bytes a
//!   splat plus the output.
//!
//! The numpy twin sums in another order and uses LAPACK's eigh, so the results agree within rounding, not bit
//! for bit (docs/NATIVE_CORE.md "Splat levels"): centre, albedo, opacity and covariance to ~1e-12 relative
//! before the float32 store, axes up to sign (same Gaussian), material/shell exactly unless two values tie.

use crate::guard;
use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use rayon::prelude::*;
use std::f64::consts::PI;

/// Per node: weight, weighted centre, albedo and covariance (upper triangle xx xy xz yy yz zz).
#[derive(Clone, Copy, Default)]
struct Mom {
    w: f64,
    mu: [f64; 3],
    col: [f64; 3],
    c: [f64; 6],
}

fn f32_slice<'a>(a: &'a PyReadonlyArray2<'_, f32>, cols: usize, what: &str) -> PyResult<&'a [f32]> {
    if a.shape()[1] != cols {
        return Err(PyValueError::new_err(format!("{what} must be (n, {cols})")));
    }
    a.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{what} must be C-contiguous")))
}

fn slice1<'a, T: numpy::Element>(a: &'a PyReadonlyArray1<'_, T>, what: &str) -> PyResult<&'a [T]> {
    a.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{what} must be contiguous")))
}

/// The twin's `_matrix_from_quat` (q normalised in float64), then R diag(s^2) R^T.
#[inline]
fn leaf_cov(s: &[f32], q: &[f32]) -> [f64; 6] {
    let (w, x, y, z) = (q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64);
    let nrm = (w * w + x * x + y * y + z * z).sqrt();
    let (w, x, y, z) = (w / nrm, x / nrm, y / nrm, z / nrm);
    let r = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    let s2 = [
        (s[0] as f64) * (s[0] as f64),
        (s[1] as f64) * (s[1] as f64),
        (s[2] as f64) * (s[2] as f64),
    ];
    let e = |i: usize, k: usize| {
        r[i][0] * s2[0] * r[k][0] + r[i][1] * s2[1] * r[k][1] + r[i][2] * s2[2] * r[k][2]
    };
    [e(0, 0), e(0, 1), e(0, 2), e(1, 1), e(1, 2), e(2, 2)]
}

/// The twin's `_area`: pi x the two largest of three axes.
#[inline]
fn area(s: [f64; 3]) -> f64 {
    let (mut a, mut b, mut c) = (s[0], s[1], s[2]);
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return f64::NAN; // np.sort puts NaN last, so the twin's area is NaN too
    }
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    if b > c {
        std::mem::swap(&mut b, &mut c);
    }
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    let _ = a;
    PI * c * b
}

/// Eigen-decomposition of a symmetric 3x3 (cyclic Jacobi, float64): eigenvalues ascending, eigenvectors as
/// columns of `v` (v[row][col]).
fn eigh3(c: [f64; 6]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut a = [[c[0], c[1], c[2]], [c[1], c[3], c[4]], [c[2], c[4], c[5]]];
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _sweep in 0..64 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        let diag = a[0][0].abs() + a[1][1].abs() + a[2][2].abs();
        if off == 0.0 || off <= diag * 1e-18 || !off.is_finite() {
            break;
        }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let t = if theta.is_infinite() {
                0.0
            } else if theta == 0.0 {
                1.0
            } else {
                t
            };
            let cs = 1.0 / (t * t + 1.0).sqrt();
            let sn = t * cs;
            for row in a.iter_mut() {
                let (akp, akq) = (row[p], row[q]);
                row[p] = cs * akp - sn * akq;
                row[q] = sn * akp + cs * akq;
            }
            let (rp, rq) = (a[p], a[q]);
            for k in 0..3 {
                a[p][k] = cs * rp[k] - sn * rq[k];
                a[q][k] = sn * rp[k] + cs * rq[k];
            }
            for row in v.iter_mut() {
                let (vkp, vkq) = (row[p], row[q]);
                row[p] = cs * vkp - sn * vkq;
                row[q] = sn * vkp + cs * vkq;
            }
        }
    }
    let mut idx = [0usize, 1, 2];
    let ev = [a[0][0], a[1][1], a[2][2]];
    idx.sort_by(|&i, &j| {
        ev[i]
            .partial_cmp(&ev[j])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut vs = [[0.0; 3]; 3];
    for (col, &i) in idx.iter().enumerate() {
        for r in 0..3 {
            vs[r][col] = v[r][i];
        }
    }
    ([ev[idx[0]], ev[idx[1]], ev[idx[2]]], vs)
}

/// The twin's `_quat_from_matrix` (columns = axes) for one matrix.
fn quat(m: &[[f64; 3]; 3]) -> [f64; 4] {
    let t = m[0][0] + m[1][1] + m[2][2];
    let w = (1.0 + t).max(0.0).sqrt() / 2.0;
    let x = (1.0 + m[0][0] - m[1][1] - m[2][2]).max(0.0).sqrt() / 2.0;
    let y = (1.0 - m[0][0] + m[1][1] - m[2][2]).max(0.0).sqrt() / 2.0;
    let z = (1.0 - m[0][0] - m[1][1] + m[2][2]).max(0.0).sqrt() / 2.0;
    let q = [
        w,
        x.copysign(m[2][1] - m[1][2]),
        y.copysign(m[0][2] - m[2][0]),
        z.copysign(m[1][0] - m[0][1]),
    ];
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
}

#[inline]
fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// A splat's weight from a x area: a fully transparent one still gets a tiny share (the twin's 1e-30).
#[inline]
fn weight(aa: f64) -> f64 {
    if aa > 0.0 {
        aa
    } else {
        1e-30
    }
}

/// NaN stays NaN (np.maximum), unlike f64::max.
#[inline]
fn nan_max(x: f64, lo: f64) -> f64 {
    if x.is_nan() {
        x
    } else {
        x.max(lo)
    }
}

/// Weighted majority of `vals` over one node (ties: the smallest value). `dense` (values - lo, range < len)
/// is a scratch table, left zeroed; `touched` its used slots.
fn majority(
    vals: &[i64],
    aa: &[f64],
    lo: i64,
    dense: &mut [f64],
    touched: &mut Vec<usize>,
    pairs: &mut Vec<(i64, f64)>,
) -> i64 {
    if !dense.is_empty() {
        touched.clear();
        for (&v, &x) in vals.iter().zip(aa) {
            let w = weight(x);
            let k = (v - lo) as usize;
            if dense[k] == 0.0 {
                touched.push(k);
            }
            dense[k] += w;
        }
        let (mut best, mut bw) = (usize::MAX, f64::NEG_INFINITY);
        for &k in touched.iter() {
            let w = dense[k];
            if w > bw || (w == bw && k < best) {
                best = k;
                bw = w;
            }
            dense[k] = 0.0;
        }
        return best as i64 + lo;
    }
    pairs.clear();
    pairs.extend(vals.iter().copied().zip(aa.iter().map(|&x| weight(x))));
    pairs.sort_by_key(|p| p.0); // stable: the weights of one value add in leaf order
    let (mut best, mut bw) = (0i64, f64::NEG_INFINITY);
    let mut i = 0;
    while i < pairs.len() {
        let v = pairs[i].0;
        let mut s = 0.0;
        while i < pairs.len() && pairs[i].0 == v {
            s += pairs[i].1;
            i += 1;
        }
        if s > bw {
            best = v;
            bw = s;
        }
    }
    best
}

/// Dense majority tables (material, shell; kept zeroed), touched slots, sorted pairs.
type Scratch = (Vec<f64>, Vec<f64>, Vec<usize>, Vec<(i64, f64)>);

thread_local! {
    /// Per worker thread: dense majority tables (material, shell; kept zeroed), touched slots, sorted pairs.
    static SCRATCH: std::cell::RefCell<Scratch> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
}

struct Out {
    center: Vec<f32>,
    color: Vec<f32>,
    scale: Vec<f32>,
    rot: Vec<f32>,
    opacity: Vec<f32>,
    material: Vec<i32>,
    shell: Vec<i32>,
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub fn splat_levels<'py>(
    py: Python<'py>,
    p: PyReadonlyArray2<'py, f32>,
    scale: PyReadonlyArray2<'py, f32>,
    rot: PyReadonlyArray2<'py, f32>,
    color: PyReadonlyArray2<'py, f32>,
    opacity: PyReadonlyArray1<'py, f32>,
    material: PyReadonlyArray1<'py, i64>,
    shell: PyReadonlyArray1<'py, i64>,
    order: PyReadonlyArray1<'py, i64>,
    firsts: Vec<PyReadonlyArray1<'py, i64>>,
) -> PyResult<Bound<'py, PyList>> {
    guard("splat_levels", || {
        let n = p.shape()[0];
        let (ps, ss, qs, cs) = (
            f32_slice(&p, 3, "p")?,
            f32_slice(&scale, 3, "scale")?,
            f32_slice(&rot, 4, "rot")?,
            f32_slice(&color, 3, "color")?,
        );
        let (os, ms, shs, ord) = (
            slice1(&opacity, "opacity")?,
            slice1(&material, "material")?,
            slice1(&shell, "shell")?,
            slice1(&order, "order")?,
        );
        if ss.len() != 3 * n
            || qs.len() != 4 * n
            || cs.len() != 3 * n
            || os.len() != n
            || ms.len() != n
            || shs.len() != n
            || ord.len() != n
        {
            return Err(PyValueError::new_err("one row per splat in every array"));
        }
        if ord.iter().any(|&o| o < 0 || o as usize >= n) {
            return Err(PyValueError::new_err("order out of range"));
        }
        let fs: Vec<&[i64]> = firsts
            .iter()
            .map(|f| slice1(f, "first"))
            .collect::<PyResult<_>>()?;
        for f in &fs {
            if !f.is_empty()
                && (f[0] != 0 || f.windows(2).any(|w| w[1] <= w[0]) || f[f.len() - 1] as usize >= n)
            {
                return Err(PyValueError::new_err(
                    "first must start at 0 and rise, inside the splats",
                ));
            }
            if f.is_empty() && n > 0 {
                return Err(PyValueError::new_err("an empty level over splats"));
            }
        }

        let outs: Vec<Out> = py.detach(|| {
            // slim per-leaf arrays in LOD order: a x area (coverage), its weight, material, shell
            let aa: Vec<f64> = ord
                .par_iter()
                .map(|&o| {
                    let o = o as usize;
                    let x = os[o] as f64;
                    let a = if x.is_nan() { x } else { x.clamp(0.0, 1.0) };
                    let s = &ss[3 * o..3 * o + 3];
                    a * area([s[0] as f64, s[1] as f64, s[2] as f64])
                })
                .collect();
            let mat: Vec<i64> = ord.par_iter().map(|&o| ms[o as usize]).collect();
            let shl: Vec<i64> = ord.par_iter().map(|&o| shs[o as usize]).collect();
            let range = |v: &[i64]| -> (i64, Option<usize>) {
                let (lo, hi) = v
                    .par_iter()
                    .fold(|| (i64::MAX, i64::MIN), |(a, b), &x| (a.min(x), b.max(x)))
                    .reduce(
                        || (i64::MAX, i64::MIN),
                        |(a, b), (c, d)| (a.min(c), b.max(d)),
                    );
                if v.is_empty() {
                    return (0, None);
                }
                let k = (hi as i128 - lo as i128 + 1) as u128;
                (lo, if k <= 1 << 16 { Some(k as usize) } else { None })
            };
            let (mlo, mk) = range(&mat);
            let (slo, sk) = range(&shl);

            // the leaves themselves, in LOD order (the twin's level 0)
            let gather = |src: &[f32], w: usize| -> Vec<f32> {
                let mut v = vec![0.0f32; w * n];
                v.par_chunks_mut(w).zip(ord.par_iter()).for_each(|(d, &o)| {
                    d.copy_from_slice(&src[w * o as usize..w * o as usize + w]);
                });
                v
            };
            let mut outs = Vec::with_capacity(fs.len() + 1);
            outs.push(Out {
                center: gather(ps, 3),
                color: gather(cs, 3),
                scale: gather(ss, 3),
                rot: gather(qs, 4),
                opacity: ord
                    .par_iter()
                    .map(|&o| os[o as usize].clamp(0.0, 1.0))
                    .collect(),
                material: mat.par_iter().map(|&x| x as i32).collect(),
                shell: shl.par_iter().map(|&x| x as i32).collect(),
            });
            let mut prev: Option<(&[i64], Vec<Mom>)> = None;
            for f in &fs {
                let m = f.len();
                let end = |i: usize| if i + 1 < m { f[i + 1] as usize } else { n };
                // children of each node in the previous (finer) level, when this level is a union of its nodes
                let kids: Option<Vec<usize>> = prev.as_ref().and_then(|(pf, _)| {
                    let ks: Vec<usize> = f
                        .par_iter()
                        .map(|&x| pf.partition_point(|&y| y < x))
                        .collect();
                    let nested = ks
                        .par_iter()
                        .zip(f.par_iter())
                        .all(|(&k, &x)| k < pf.len() && pf[k] == x);
                    nested.then_some(ks)
                });
                let moms: Vec<Mom> = match (&kids, &prev) {
                    (Some(ks), Some((pf, pm))) => (0..m)
                        .into_par_iter()
                        .map(|i| {
                            let (a, b) = (ks[i], if i + 1 < m { ks[i + 1] } else { pf.len() });
                            let ch = &pm[a..b];
                            let w: f64 = ch.iter().map(|c| c.w).sum();
                            let mut mu = [0.0; 3];
                            let mut col = [0.0; 3];
                            for c in ch {
                                for j in 0..3 {
                                    mu[j] += c.mu[j] * c.w;
                                    col[j] += c.col[j] * c.w;
                                }
                            }
                            for j in 0..3 {
                                mu[j] /= w;
                                col[j] /= w;
                            }
                            let mut cc = [0.0; 6];
                            for c in ch {
                                let d = [c.mu[0] - mu[0], c.mu[1] - mu[1], c.mu[2] - mu[2]];
                                let dd = [
                                    d[0] * d[0],
                                    d[0] * d[1],
                                    d[0] * d[2],
                                    d[1] * d[1],
                                    d[1] * d[2],
                                    d[2] * d[2],
                                ];
                                for j in 0..6 {
                                    cc[j] += (c.c[j] + dd[j]) * c.w;
                                }
                            }
                            for x in cc.iter_mut() {
                                *x /= w;
                            }
                            Mom { w, mu, col, c: cc }
                        })
                        .collect(),
                    _ => (0..m)
                        .into_par_iter()
                        .map(|i| {
                            let (a, b) = (f[i] as usize, end(i));
                            let mut w = 0.0;
                            let mut mu = [0.0; 3];
                            let mut col = [0.0; 3];
                            for k in a..b {
                                let o = ord[k] as usize;
                                let wk = weight(aa[k]);
                                w += wk;
                                for j in 0..3 {
                                    mu[j] += ps[3 * o + j] as f64 * wk;
                                    col[j] += cs[3 * o + j] as f64 * wk;
                                }
                            }
                            for j in 0..3 {
                                mu[j] /= w;
                                col[j] /= w;
                            }
                            let mut cc = [0.0; 6];
                            for k in a..b {
                                let o = ord[k] as usize;
                                let wk = weight(aa[k]);
                                let cv = leaf_cov(&ss[3 * o..3 * o + 3], &qs[4 * o..4 * o + 4]);
                                let d = [
                                    ps[3 * o] as f64 - mu[0],
                                    ps[3 * o + 1] as f64 - mu[1],
                                    ps[3 * o + 2] as f64 - mu[2],
                                ];
                                let dd = [
                                    d[0] * d[0],
                                    d[0] * d[1],
                                    d[0] * d[2],
                                    d[1] * d[1],
                                    d[1] * d[2],
                                    d[2] * d[2],
                                ];
                                for j in 0..6 {
                                    cc[j] += (cv[j] + dd[j]) * wk;
                                }
                            }
                            for x in cc.iter_mut() {
                                *x /= w;
                            }
                            Mom { w, mu, col, c: cc }
                        })
                        .collect(),
                };
                // per node: shape, then coverage and majority from the leaves
                #[allow(clippy::type_complexity)]
                let rows: Vec<(
                    [f32; 3],
                    [f32; 3],
                    [f32; 3],
                    [f32; 4],
                    f32,
                    i32,
                    i32,
                )> = (0..m)
                    .into_par_iter()
                    .map(|i| {
                        let mo = &moms[i];
                        let (ev, mut vec) = eigh3(mo.c);
                        if det3(&vec) < 0.0 {
                            for r in vec.iter_mut() {
                                r[0] = -r[0];
                            }
                        }
                        let sn = [
                            nan_max(ev[0], 0.0).sqrt(),
                            nan_max(ev[1], 0.0).sqrt(),
                            nan_max(ev[2], 0.0).sqrt(),
                        ];
                        let an = nan_max(area(sn), 1e-30);
                        let (a, b) = (f[i] as usize, end(i));
                        let mut lk = 0.0;
                        for &x in &aa[a..b] {
                            let cover = (x / an).clamp(0.0, 1.0);
                            let cover = if cover.is_nan() || x.is_nan() {
                                f64::NAN
                            } else {
                                cover.min(1.0 - 1e-12)
                            };
                            lk += (-cover).ln_1p();
                        }
                        let q = quat(&vec);
                        let (mmaj, smaj) = SCRATCH.with(|sc| {
                            let sc = &mut *sc.borrow_mut();
                            // the tables stay zeroed between uses, so growing keeps them right
                            for (t, k) in [(&mut sc.0, mk), (&mut sc.1, sk)] {
                                let k = k.unwrap_or(0);
                                if t.len() < k {
                                    t.resize(k, 0.0);
                                }
                            }
                            let (dm, ds, touched, pairs) =
                                (&mut sc.0, &mut sc.1, &mut sc.2, &mut sc.3);
                            (
                                majority(
                                    &mat[a..b],
                                    &aa[a..b],
                                    mlo,
                                    &mut dm[..mk.unwrap_or(0)],
                                    touched,
                                    pairs,
                                ),
                                majority(
                                    &shl[a..b],
                                    &aa[a..b],
                                    slo,
                                    &mut ds[..sk.unwrap_or(0)],
                                    touched,
                                    pairs,
                                ),
                            )
                        });
                        (
                            [mo.mu[0] as f32, mo.mu[1] as f32, mo.mu[2] as f32],
                            [mo.col[0] as f32, mo.col[1] as f32, mo.col[2] as f32],
                            [sn[0] as f32, sn[1] as f32, sn[2] as f32],
                            [q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32],
                            (1.0 - lk.exp()).clamp(0.0, 1.0) as f32,
                            mmaj as i32,
                            smaj as i32,
                        )
                    })
                    .collect();
                let mut o = Out {
                    center: Vec::with_capacity(3 * m),
                    color: Vec::with_capacity(3 * m),
                    scale: Vec::with_capacity(3 * m),
                    rot: Vec::with_capacity(4 * m),
                    opacity: Vec::with_capacity(m),
                    material: Vec::with_capacity(m),
                    shell: Vec::with_capacity(m),
                };
                for r in rows {
                    o.center.extend_from_slice(&r.0);
                    o.color.extend_from_slice(&r.1);
                    o.scale.extend_from_slice(&r.2);
                    o.rot.extend_from_slice(&r.3);
                    o.opacity.push(r.4);
                    o.material.push(r.5);
                    o.shell.push(r.6);
                }
                outs.push(o);
                prev = Some((f, moms));
            }
            outs
        });

        let list = PyList::empty(py);
        for o in outs {
            let m = o.opacity.len();
            let arr2 = |v: Vec<f32>, w: usize| -> Bound<'py, PyArray2<f32>> {
                Array2::from_shape_vec((m, w), v)
                    .expect("shape")
                    .into_pyarray(py)
            };
            let t = (
                arr2(o.center, 3),
                arr2(o.color, 3),
                arr2(o.scale, 3),
                arr2(o.rot, 4),
                PyArray1::from_vec(py, o.opacity),
                PyArray1::from_vec(py, o.material),
                PyArray1::from_vec(py, o.shell),
            );
            list.append(t)?;
        }
        Ok(list)
    })
}
