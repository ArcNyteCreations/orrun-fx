// SPDX-License-Identifier: GPL-3.0-or-later
//! Sharp-edge cells of a brick store (orrunfx/unified/bricks.py `find_edges` and `edge_distance`), natively.
//!
//! The same method, order and bits as the numpy twin when it samples the same field program (through
//! `sdf_eval`, in the same batches): pass 1 finds the surface cells whose crossing normals spread past the
//! angle, pass 2 takes every surface cell next to one and fits 2 or 3 planes to its Hermite samples (12 edge
//! crossings and a 3^3 grid projected onto the surface). Every sum has numpy's fixed order (`_dot3`,
//! `_seq_sum`), max/min/argmax/argmin/median follow numpy's NaN and tie rules, and the 3x3 corner solve is
//! Cramer's rule (`_solve3`). The GIL is released.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::bricks::{eval_batched, index, morton, quantise, take_meshes, MeshArgs, Shape, BRICK};
use crate::guard;
use crate::sdf::Program;

pub const PLANES: usize = 3;
pub const BYTES: usize = 1 + 3 * PLANES;
const RANGE: f64 = 2.0;
const NS: usize = 39; // 12 edge crossings + 27 inner samples

const E12: [(usize, usize); 12] = [
    (0, 1),
    (0, 2),
    (0, 4),
    (1, 3),
    (1, 5),
    (2, 3),
    (2, 6),
    (3, 7),
    (4, 5),
    (4, 6),
    (5, 7),
    (6, 7),
];

#[inline]
fn c8(i: usize) -> [i64; 3] {
    [(i & 1) as i64, ((i >> 1) & 1) as i64, ((i >> 2) & 1) as i64]
}

type V3 = [f64; 3];
type F3 = [f32; 3];

#[inline]
fn dot3(a: V3, b: V3) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline]
fn dot3f(a: F3, b: F3) -> f32 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline]
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

// numpy's maximum / minimum: NaN wins, ties give the second operand
macro_rules! np_minmax {
    ($max:ident, $min:ident, $t:ty) => {
        #[inline]
        fn $max(a: $t, b: $t) -> $t {
            if a.is_nan() || b.is_nan() {
                <$t>::NAN
            } else if a > b {
                a
            } else {
                b
            }
        }
        #[inline]
        #[allow(dead_code)]
        fn $min(a: $t, b: $t) -> $t {
            if a.is_nan() || b.is_nan() {
                <$t>::NAN
            } else if a < b {
                a
            } else {
                b
            }
        }
    };
}
np_minmax!(maxd, mind, f64);
np_minmax!(maxf, minf, f32);

/// np.argmin: the first NaN, else the first smallest.
fn argmin(v: &[f64]) -> usize {
    let mut k = 0;
    for (i, &x) in v.iter().enumerate() {
        if x.is_nan() {
            return i;
        }
        if x < v[k] {
            k = i;
        }
    }
    k
}

/// np.argmax: the first NaN, else the first largest.
fn argmax(v: &[f64]) -> usize {
    let mut k = 0;
    for (i, &x) in v.iter().enumerate() {
        if x.is_nan() {
            return i;
        }
        if x > v[k] {
            k = i;
        }
    }
    k
}

/// np.median (NaN if any is NaN; the mean of the two middle values for an even count).
fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    if v.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_unstable_by(|a, b| a.partial_cmp(b).expect("no NaN"));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// bricks.oct_encode for one normal.
fn oct_encode(n: V3) -> [u8; 2] {
    let s = maxd((n[0].abs() + n[1].abs()) + n[2].abs(), 1e-30);
    let (x, y, z) = (n[0] / s, n[1] / s, n[2] / s);
    let sx = if x >= 0.0 { 1.0 } else { -1.0 };
    let sy = if y >= 0.0 { 1.0 } else { -1.0 };
    let u = if z < 0.0 { (1.0 - y.abs()) * sx } else { x };
    let v = if z < 0.0 { (1.0 - x.abs()) * sy } else { y };
    let q = |t: f64| ((t * 127.0).round_ties_even() + 128.0).clamp(1.0, 255.0) as u8;
    [q(u), q(v)]
}

/// bricks.oct_decode for one normal (float32).
fn oct_decode(q: [u8; 2]) -> F3 {
    let u = (q[0] as f32 - 128.0) / 127.0f32;
    let v = (q[1] as f32 - 128.0) / 127.0f32;
    let z = 1.0 - u.abs() - v.abs();
    let t = maxf(-z, 0.0);
    let n = [
        u - if u >= 0.0 { t } else { -t },
        v - if v >= 0.0 { t } else { -t },
        z,
    ];
    let l = dot3f(n, n).sqrt();
    [n[0] / l, n[1] / l, n[2] / l]
}

/// bricks._solve3 for one system: Cramer's rule in a fixed order, and the determinant.
fn solve3(a: [V3; 3], b: V3) -> (V3, f64) {
    let cross = |u: V3, v: V3| -> V3 {
        [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
    };
    let (c12, c20, c01) = (cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1]));
    let det = dot3(a[0], c12);
    let safe = if det == 0.0 { 1.0 } else { det };
    let mut x = [0.0; 3];
    for k in 0..3 {
        x[k] = ((c12[k] * b[0] + c20[k] * b[1]) + c01[k] * b[2]) / safe;
    }
    (x, det)
}

/// bricks.edge_distance for one cell's planes and one point relative to the cell centre (float32).
pub fn edge_distance(pl: &[u8], rel: F3, cell: f64) -> f32 {
    let cnt = (pl[0] & 3) as usize;
    let use_min = (pl[0] >> 2) & 1 == 1;
    let scale = (RANGE * cell) as f32;
    let mut ns = [[0f32; 3]; PLANES];
    let mut ds = [0f32; PLANES];
    let mut d = 0f32;
    for k in 0..PLANES {
        let n = oct_decode([pl[1 + 3 * k], pl[2 + 3 * k]]);
        let o = (pl[3 + 3 * k] as f32 - 128.0) / 127.0f32 * scale;
        let dk = dot3f(n, rel) - o;
        ns[k] = n;
        ds[k] = dk;
        if k == 0 {
            d = dk;
        } else if k < cnt {
            d = if use_min { minf(d, dk) } else { maxf(d, dk) };
        }
    }
    let sgn: f32 = if use_min { -1.0 } else { 1.0 };
    let used = |k: usize| k < cnt;
    let mut e = [0f32; PLANES];
    let mut e0 = [0f32; PLANES];
    for k in 0..PLANES {
        e[k] = if used(k) {
            ds[k] * sgn
        } else {
            f32::NEG_INFINITY
        };
        e0[k] = if used(k) { e[k] } else { 0.0 };
    }
    let mut g = [[0f32; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            g[i][k] = dot3f(ns[i], ns[k]);
        }
    }
    // e.max(1): NaN propagates
    let mut emax = e[0];
    for &x in &e[1..] {
        emax = if emax.is_nan() || x.is_nan() {
            f32::NAN
        } else if x > emax {
            x
        } else {
            emax
        };
    }
    let out = emax > 0.0;
    let mut best = f32::INFINITY;
    let tol = (1e-5 * cell) as f32;
    for i in 0..PLANES {
        let mut ok = used(i) && e[i] > 0.0;
        for j in 0..PLANES {
            if j != i {
                ok &= !used(j) || (e0[j] - e0[i] * g[i][j] <= tol);
            }
        }
        if ok {
            best = minf(best, e[i]);
        }
    }
    for (i, j) in [(0usize, 1usize), (0, 2), (1, 2)] {
        let c = g[i][j];
        let s2 = 1.0 - c * c;
        let good = used(i) && used(j) && s2 > 1e-4f32;
        let s2 = maxf(s2, 1e-4f32);
        let (ei, ej) = if good { (e0[i], e0[j]) } else { (0.0, 0.0) };
        let a = (ei - c * ej) / s2;
        let b = (ej - c * ei) / s2;
        let mut ok = good && a > 0.0 && b > 0.0;
        let k = 3 - i - j;
        ok &= !used(k) || (e0[k] - a * g[i][k] - b * g[j][k] <= tol);
        let line = maxf(a * ei + b * ej, 0.0).sqrt();
        if ok {
            best = minf(best, line);
        }
    }
    if cnt == 3 {
        let nn = [
            [ns[0][0] as f64, ns[0][1] as f64, ns[0][2] as f64],
            [ns[1][0] as f64, ns[1][1] as f64, ns[1][2] as f64],
            [ns[2][0] as f64, ns[2][1] as f64, ns[2][2] as f64],
        ];
        let (v, det) = solve3(nn, [e0[0] as f64, e0[1] as f64, e0[2] as f64]);
        let vd = if det.abs() > 1e-6 {
            dot3(v, v).sqrt()
        } else {
            f64::INFINITY
        } as f32;
        best = minf(best, vd);
    }
    if out && best.is_finite() {
        sgn * best
    } else {
        d
    }
}

struct Ctx<'a> {
    prog: &'a Program,
    origin: V3,
    cell: f64,
    h: f64,
    batch: usize,
}

impl Ctx<'_> {
    fn dist(&self, p: &[V3]) -> Vec<f64> {
        eval_batched(self.prog, p, self.batch)
    }

    /// find_edges.grad: unit normals and |grad| by central differences, the 6 offset sets in one call.
    fn grad(&self, p: &[V3]) -> (Vec<V3>, Vec<f64>) {
        let m = p.len();
        let h = self.h;
        let mut q = Vec::with_capacity(6 * m);
        for s in [h, -h] {
            q.extend(p.iter().map(|a| {
                if s > 0.0 {
                    [a[0] + h, a[1] + 0.0, a[2] + 0.0]
                } else {
                    [a[0] - h, a[1] - 0.0, a[2] - 0.0]
                }
            }));
        }
        for s in [h, -h] {
            q.extend(p.iter().map(|a| {
                if s > 0.0 {
                    [a[0] + 0.0, a[1] + h, a[2] + 0.0]
                } else {
                    [a[0] - 0.0, a[1] - h, a[2] - 0.0]
                }
            }));
        }
        for s in [h, -h] {
            q.extend(p.iter().map(|a| {
                if s > 0.0 {
                    [a[0] + 0.0, a[1] + 0.0, a[2] + h]
                } else {
                    [a[0] - 0.0, a[1] - 0.0, a[2] - h]
                }
            }));
        }
        let d = self.dist(&q);
        let mut n = Vec::with_capacity(m);
        let mut mag = Vec::with_capacity(m);
        for i in 0..m {
            let g = [
                d[i] - d[m + i],
                d[2 * m + i] - d[3 * m + i],
                d[4 * m + i] - d[5 * m + i],
            ];
            let l = dot3(g, g).sqrt();
            let s = maxd(l, 1e-30);
            n.push([g[0] / s, g[1] / s, g[2] / s]);
            mag.push(l / (2.0 * h));
        }
        (n, mag)
    }

    fn clean(mag: &[f64]) -> Vec<bool> {
        let t = 0.97 * if mag.is_empty() { 1.0 } else { median(mag) };
        mag.iter().map(|&x| x >= t).collect()
    }

    /// find_edges.crossings: per cell 12 samples (points, normals, mask, clean); points only when `points`.
    #[allow(clippy::type_complexity)]
    fn crossings(
        &self,
        base: &[[i64; 3]],
        vals: &[[f64; 8]],
        points: bool,
    ) -> (Vec<V3>, Vec<V3>, Vec<bool>, Vec<bool>) {
        let m = base.len();
        let mut mask = vec![false; m * 12];
        let mut q = Vec::new();
        for i in 0..m {
            for (e, &(a, b)) in E12.iter().enumerate() {
                let (va, vb) = (vals[i][a], vals[i][b]);
                if (va < 0.0) != (vb < 0.0) {
                    mask[i * 12 + e] = true;
                    let t = va / (va - vb);
                    let (e0, e1) = (c8(a), c8(b));
                    let mut p = [0.0; 3];
                    for k in 0..3 {
                        let loc = e0[k] as f64 + t * ((e1[k] - e0[k]) as f64);
                        p[k] = self.origin[k] + (base[i][k] as f64 + loc) * self.cell;
                    }
                    q.push(p);
                }
            }
        }
        let (n, mag) = self.grad(&q);
        let mut pp = vec![[0.0; 3]; m * 12];
        let mut nn = vec![[0.0; 3]; m * 12];
        let mut kk = vec![false; m * 12];
        let d = if points { self.dist(&q) } else { Vec::new() };
        let cl = if points {
            Self::clean(&mag)
        } else {
            Vec::new()
        };
        let mut r = 0;
        for (j, &on) in mask.iter().enumerate() {
            if on {
                nn[j] = n[r];
                if points {
                    pp[j] = [
                        q[r][0] - d[r] * n[r][0],
                        q[r][1] - d[r] * n[r][1],
                        q[r][2] - d[r] * n[r][2],
                    ];
                    kk[j] = cl[r];
                }
                r += 1;
            }
        }
        (pp, nn, mask, kk)
    }
}

/// find_edges.spread over one cell's samples: the first masked normal and each sample's cosine to it (2 where
/// masked out).
fn spread(n: &[V3], m: &[bool], d0: &mut [f64]) -> V3 {
    let first = m.iter().position(|&x| x).unwrap_or(0);
    let n0 = n[first];
    for (i, o) in d0.iter_mut().enumerate() {
        *o = if m[i] { dot3(n[i], n0) } else { 2.0 };
    }
    n0
}

/// A surface cell: its level-0 brick row, base cell and 8 corner values.
type Surf = (usize, [i64; 3], [f64; 8]);

pub struct EdgeArgs {
    pub cos_t: f64,
    pub cos10: f64,
    pub per: usize,
    pub far: f32,
}

/// find_edges after the reset: sorted cell ids and their planes.
pub fn find(
    prog: &Program,
    st: &Shape<'_>,
    l0: &[[i64; 3]],
    a: &EdgeArgs,
    batch: usize,
) -> (Vec<u32>, Vec<u8>) {
    let cell = st.cell;
    let cx = Ctx {
        prog,
        origin: st.origin,
        cell,
        h: 0.01 * cell,
        batch,
    };
    let n0 = l0.len();
    let scale = st.band * st.cell_at(0);
    let per = a.per.max(1);

    // pass 1: surface cells and whether their crossing normals spread past the angle
    let mut bi_all: Vec<usize> = Vec::new();
    let mut base_all: Vec<[i64; 3]> = Vec::new();
    let mut val_all: Vec<[f64; 8]> = Vec::new();
    let mut feat: Vec<bool> = Vec::new();
    let mut s = 0;
    while s < n0 {
        let e = (s + per).min(n0);
        // the apron of these bricks, dequantised (float32), then each surface cell's 8 corners
        let cells: Vec<Vec<Surf>> = (s..e)
            .into_par_iter()
            .map(|b| {
                let src = &st.sdf[0][b * 512..b * 512 + 512];
                let mut v = [0f32; 729];
                for z in 0..9usize {
                    for y in 0..9usize {
                        for x in 0..9usize {
                            let q = if x < 8 && y < 8 && z < 8 {
                                src[z * 64 + y * 8 + x]
                            } else {
                                let c = [
                                    l0[b][0] * BRICK + x as i64,
                                    l0[b][1] * BRICK + y as i64,
                                    l0[b][2] * BRICK + z as i64,
                                ];
                                quantise(st.corner(c, 0, a.far) as f64, scale)
                            };
                            v[(z * 9 + y) * 9 + x] = st.dequantise(q, 0);
                        }
                    }
                }
                let mut out = Vec::new();
                for z in 0..8usize {
                    for y in 0..8usize {
                        for x in 0..8usize {
                            let mut cv = [0f64; 8];
                            let (mut neg, mut all) = (false, true);
                            for (i, o) in cv.iter_mut().enumerate() {
                                let c = c8(i);
                                let w = v[((z + c[2] as usize) * 9 + y + c[1] as usize) * 9
                                    + x
                                    + c[0] as usize];
                                neg |= w < 0.0;
                                all &= w < 0.0;
                                *o = w as f64;
                            }
                            if neg && !all {
                                let base = [
                                    l0[b][0] * BRICK + x as i64,
                                    l0[b][1] * BRICK + y as i64,
                                    l0[b][2] * BRICK + z as i64,
                                ];
                                out.push((b, base, cv));
                            }
                        }
                    }
                }
                out
            })
            .collect();
        let start = base_all.len();
        for c in cells.into_iter().flatten() {
            bi_all.push(c.0);
            base_all.push(c.1);
            val_all.push(c.2);
        }
        if base_all.len() > start {
            let (_, nn, mm, _) = cx.crossings(&base_all[start..], &val_all[start..], false);
            let mut d0 = [0f64; 12];
            for i in 0..base_all.len() - start {
                spread(&nn[i * 12..i * 12 + 12], &mm[i * 12..i * 12 + 12], &mut d0);
                let mn = d0.iter().copied().fold(f64::INFINITY, |acc, x| {
                    if acc.is_nan() || x.is_nan() {
                        f64::NAN
                    } else if x < acc {
                        x
                    } else {
                        acc
                    }
                });
                feat.push(mn < a.cos_t);
            }
        }
        s = e;
    }
    if base_all.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut fkey: Vec<u64> = base_all
        .iter()
        .zip(&feat)
        .filter(|(_, &f)| f)
        .map(|(b, _)| morton(*b))
        .collect();
    if fkey.is_empty() {
        return (Vec::new(), Vec::new());
    }
    fkey.sort_unstable();
    let cand: Vec<usize> = base_all
        .par_iter()
        .enumerate()
        .filter(|(_, b)| {
            for oz in -1..=1i64 {
                for oy in -1..=1i64 {
                    for ox in -1..=1i64 {
                        let k =
                            morton([(b[0] + ox).max(0), (b[1] + oy).max(0), (b[2] + oz).max(0)]);
                        if fkey.binary_search(&k).is_ok() {
                            return true;
                        }
                    }
                }
            }
            false
        })
        .map(|(i, _)| i)
        .collect();

    // pass 2: the candidates, with surface points inside the cell too
    let g3: Vec<V3> = {
        let t = [0.25, 0.5, 0.75];
        let mut v = Vec::with_capacity(27);
        for c in t {
            for b in t {
                for a in t {
                    v.push([a - 0.5, b - 0.5, c - 0.5]);
                }
            }
        }
        v
    };
    let mut found: Vec<(u32, [u8; BYTES])> = Vec::new();
    for sel in cand.chunks(per * 8) {
        let m = sel.len();
        let base: Vec<[i64; 3]> = sel.iter().map(|&i| base_all[i]).collect();
        let vals: Vec<[f64; 8]> = sel.iter().map(|&i| val_all[i]).collect();
        let ctr: Vec<V3> = base
            .iter()
            .map(|b| {
                let mut c = [0.0; 3];
                for k in 0..3 {
                    c[k] = st.origin[k] + (b[k] as f64 + 0.5) * cell;
                }
                c
            })
            .collect();
        let (p1, n1, m1, k1) = cx.crossings(&base, &vals, true);
        let mut tp: Vec<V3> = Vec::with_capacity(m * 27);
        for c in &ctr {
            for g in &g3 {
                tp.push([c[0] + g[0] * cell, c[1] + g[1] * cell, c[2] + g[2] * cell]);
            }
        }
        let (tn, _) = cx.grad(&tp);
        let d = cx.dist(&tp);
        for i in 0..tp.len() {
            tp[i] = [
                tp[i][0] - d[i] * tn[i][0],
                tp[i][1] - d[i] * tn[i][1],
                tp[i][2] - d[i] * tn[i][2],
            ];
        }
        let d2 = cx.dist(&tp);
        let good: Vec<bool> = (0..tp.len())
            .map(|i| {
                let c = ctr[i / 27];
                (0..3).all(|k| ((tp[i][k] - c[k]) / cell).abs() <= 0.5) && d2[i].abs() < 0.02 * cell
            })
            .collect();
        let (tn, mag) = cx.grad(&tp);
        let tclean = Ctx::clean(&mag);
        let mut nn = vec![[0.0; 3]; m * NS];
        let mut pp = vec![[0.0; 3]; m * NS];
        let mut aa = vec![false; m * NS];
        let mut mm = vec![false; m * NS];
        for i in 0..m {
            for e in 0..12 {
                let (r, j) = (i * NS + e, i * 12 + e);
                nn[r] = n1[j];
                pp[r] = p1[j];
                aa[r] = m1[j];
                mm[r] = m1[j] && k1[j];
            }
            for e in 0..27 {
                let (r, j) = (i * NS + 12 + e, i * 27 + e);
                nn[r] = tn[j];
                pp[r] = tp[j];
                aa[r] = good[j];
                mm[r] = good[j] && tclean[j];
            }
        }
        // clean only where the normal just inside and just outside the surface agree
        let q: Vec<usize> = (0..m * NS).filter(|&r| mm[r]).collect();
        if !q.is_empty() {
            let off = 0.05 * cell;
            let pa: Vec<V3> = q
                .iter()
                .map(|&r| {
                    let (p, n) = (pp[r], nn[r]);
                    [p[0] + off * n[0], p[1] + off * n[1], p[2] + off * n[2]]
                })
                .collect();
            let pb: Vec<V3> = q
                .iter()
                .map(|&r| {
                    let (p, n) = (pp[r], nn[r]);
                    [p[0] - off * n[0], p[1] - off * n[1], p[2] - off * n[2]]
                })
                .collect();
            let (na, _) = cx.grad(&pa);
            let (nb, _) = cx.grad(&pb);
            for (t, &r) in q.iter().enumerate() {
                mm[r] = dot3(na[t], nb[t]) > a.cos10;
            }
        }
        let res: Vec<Option<(u32, [u8; BYTES])>> = (0..m)
            .into_par_iter()
            .map(|i| {
                fit(
                    st,
                    &cx,
                    a,
                    &nn[i * NS..i * NS + NS],
                    &pp[i * NS..i * NS + NS],
                    &aa[i * NS..i * NS + NS],
                    &mm[i * NS..i * NS + NS],
                    ctr[i],
                    base[i],
                    &vals[i],
                    l0[bi_all[sel[i]]],
                    bi_all[sel[i]],
                )
            })
            .collect();
        found.extend(res.into_iter().flatten());
    }
    found.sort_unstable_by_key(|x| x.0);
    let cid = found.iter().map(|x| x.0).collect();
    let mut planes = Vec::with_capacity(found.len() * BYTES);
    for (_, p) in &found {
        planes.extend_from_slice(p);
    }
    (cid, planes)
}

/// Seq sum (numpy _seq_sum over one row).
fn seq_sum(v: impl Iterator<Item = f64>) -> f64 {
    let mut it = v;
    let mut acc = it.next().unwrap_or(0.0);
    for x in it {
        acc += x;
    }
    acc
}

/// One candidate cell's planes (find_edges pass 2 after the samples), or None.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn fit(
    st: &Shape<'_>,
    cx: &Ctx<'_>,
    a: &EdgeArgs,
    n: &[V3],
    p: &[V3],
    aa: &[bool],
    mm: &[bool],
    ctr: V3,
    base: [i64; 3],
    vals: &[f64; 8],
    brick: [i64; 3],
    bi: usize,
) -> Option<(u32, [u8; BYTES])> {
    let cell = cx.cell;
    let mut d0 = [0f64; NS];
    let n0 = spread(n, aa, &mut d0);
    let i1 = argmin(&d0);
    if d0[i1].is_nan() || d0[i1] >= a.cos_t {
        return None;
    }
    let gw: Vec<f64> = aa.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect();
    let n1 = n[i1];
    let far2: Vec<f64> = (0..NS)
        .map(|e| {
            if mm[e] {
                maxd(d0[e], dot3(n[e], n1))
            } else {
                2.0
            }
        })
        .collect();
    let i2 = argmin(&far2);
    let third = far2[i2] < a.cos_t;
    let mut c = [n0, n1, n[i2]];
    let mut lab = [0usize; NS];
    for _ in 0..2 {
        for e in 0..NS {
            let mut sims = [dot3(n[e], c[0]), dot3(n[e], c[1]), dot3(n[e], c[2])];
            if !third {
                sims[2] = -9.0;
            }
            lab[e] = argmax(&sims);
        }
        for k in 0..PLANES {
            let mut sn = [0.0; 3];
            for j in 0..3 {
                sn[j] = seq_sum((0..NS).map(|e| if mm[e] && lab[e] == k { n[e][j] } else { 0.0 }));
            }
            let ln = dot3(sn, sn).sqrt();
            if ln > 1e-12 {
                let s = maxd(ln, 1e-30);
                c[k] = [sn[0] / s, sn[1] / s, sn[2] / s];
            }
        }
    }
    let cnt = if third { 3usize } else { 2 };
    let mut ok = true;
    let mut enc = [0u8; BYTES];
    enc[0] = cnt as u8;
    for k in 0..PLANES {
        let mut w: Vec<f64> = (0..NS)
            .map(|e| if mm[e] && lab[e] == k { 1.0 } else { 0.0 })
            .collect();
        let s0 = seq_sum(w.iter().copied());
        if s0.is_nan() || s0 <= 0.0 {
            w = (0..NS)
                .map(|e| if aa[e] && lab[e] == k { 1.0 } else { 0.0 })
                .collect();
        }
        let ws = seq_sum(w.iter().copied());
        ok &= ws > 0.0 || k >= cnt;
        let o = seq_sum((0..NS).map(|e| dot3(sub(p[e], ctr), c[k]) * w[e])) / maxd(ws, 1.0);
        let oe = oct_encode(if cnt > k { c[k] } else { [1.0, 0.0, 0.0] });
        enc[1 + 3 * k] = oe[0];
        enc[2 + 3 * k] = oe[1];
        let ov = if k < cnt { o } else { 0.0 };
        enc[3 + 3 * k] =
            ((ov / (RANGE * cell) * 127.0).round_ties_even() + 128.0).clamp(1.0, 255.0) as u8;
    }
    let rel: Vec<F3> = p
        .iter()
        .map(|q| {
            let r = sub(*q, ctr);
            [r[0] as f32, r[1] as f32, r[2] as f32]
        })
        .collect();
    let ng = maxd(seq_sum(gw.iter().copied()), 1.0);
    let crel: Vec<F3> = (0..8)
        .map(|i| {
            let o = c8(i);
            let mut r = [0f32; 3];
            for k in 0..3 {
                r[k] = (st.origin[k] + ((base[k] + o[k]) as f64) * cell - ctr[k]) as f32;
            }
            r
        })
        .collect();
    let mut errs = [0.0; 2];
    let mut worst = [0.0; 2];
    let mut cds = [[0f32; 8]; 2];
    let mut score = [0.0; 2];
    for op in 0..2usize {
        let mut e = enc;
        e[0] |= (op as u8) << 2;
        let aw: Vec<f64> = (0..NS)
            .map(|j| (edge_distance(&e, rel[j], cell).abs() as f64) * gw[j])
            .collect();
        errs[op] = seq_sum(aw.iter().copied()) / ng;
        let mut wm = aw[0];
        for &x in &aw[1..] {
            wm = if wm.is_nan() || x.is_nan() {
                f64::NAN
            } else if x > wm {
                x
            } else {
                wm
            };
        }
        worst[op] = wm;
        let mut wrong = 0i64;
        for i in 0..8 {
            cds[op][i] = edge_distance(&e, crel[i], cell);
            if ((cds[op][i] < 0.0) != (vals[i] < 0.0)) && vals[i].abs() >= 0.1 * cell {
                wrong += 1;
            }
        }
        score[op] = errs[op] + wrong as f64 * cell;
    }
    let use_min = score[1] < score[0];
    enc[0] |= (use_min as u8) << 2;
    let u = use_min as usize;
    let (err, wst) = (errs[u], worst[u]);
    let etri = seq_sum((0..NS).map(|j| (st.level(p[j], 0, a.far).abs() as f64) * gw[j])) / ng;
    let cd = cds[u];
    let mut agree = true;
    for i in 0..8 {
        let v = vals[i];
        agree &= v.abs() < 0.1 * cell || ((cd[i] < 0.0) == (v < 0.0));
        let (ac, av) = (cd[i].abs() as f64, v.abs());
        agree &= ac > av - 0.2 * cell && ac < 3f64.sqrt() * av + 0.2 * cell;
    }
    let keep =
        ok && agree && seq_sum(gw.iter().copied()) >= 3.0 && err < 0.5 * etri && wst < 0.15 * cell;
    if !keep {
        return None;
    }
    let lc = [
        base[0] - brick[0] * BRICK,
        base[1] - brick[1] * BRICK,
        base[2] - brick[2] * BRICK,
    ];
    let id = bi as u64 * 512 + (lc[2] * 64 + lc[1] * 8 + lc[0]) as u64;
    Some((id as u32, enc))
}

type EdgesOut<'py> = (
    Bound<'py, numpy::PyArray1<u32>>,
    Bound<'py, numpy::PyArray2<u8>>,
);

/// The sharp-edge cells of a built store (bricks.find_edges with a field program): sorted level-0 cell ids
/// (brick row * 512 + z*64 + y*8 + x) and their planes (k, 10). numpy twin: find_edges sampling the program
/// through sdf_eval (same bits).
#[pyfunction]
#[pyo3(signature = (program, coords, sdf, origin, cell, band, dense_top, top0, dims, far, cos_t, cos10, batch, per, meshes=None))]
#[allow(clippy::too_many_arguments)]
pub fn brick_edges<'py>(
    py: Python<'py>,
    program: &str,
    coords: Vec<PyReadonlyArray2<'py, i32>>,
    sdf: Vec<PyReadonlyArray2<'py, u8>>,
    origin: [f64; 3],
    cell: f64,
    band: f64,
    dense_top: bool,
    top0: [i64; 3],
    dims: [i64; 3],
    far: f64,
    cos_t: f64,
    cos10: f64,
    batch: usize,
    per: usize,
    meshes: MeshArgs<'py>,
) -> PyResult<EdgesOut<'py>> {
    guard("brick_edges", || {
        let ms = take_meshes(py, meshes)?;
        let prog = Program::parse(program, &ms).map_err(PyValueError::new_err)?;
        if !(cell > 0.0 && cell.is_finite() && band > 0.0) {
            return Err(PyValueError::new_err(
                "brick_edges: cell and band must be positive",
            ));
        }
        if coords.is_empty() || coords.len() != sdf.len() {
            return Err(PyValueError::new_err(
                "brick_edges: one sdf array per level",
            ));
        }
        let mut cs = Vec::with_capacity(coords.len());
        for c in &coords {
            let a = c.as_array();
            if a.ncols() != 3 {
                return Err(PyValueError::new_err("brick_edges: coords need 3 columns"));
            }
            cs.push(
                a.rows()
                    .into_iter()
                    .map(|r| [r[0] as i64, r[1] as i64, r[2] as i64])
                    .collect::<Vec<_>>(),
            );
        }
        let mut sl = Vec::with_capacity(sdf.len());
        for (s, c) in sdf.iter().zip(&cs) {
            let sv = s
                .as_slice()
                .map_err(|_| PyValueError::new_err("brick_edges: sdf must be contiguous"))?;
            if s.as_array().ncols() != 512 || s.as_array().nrows() != c.len() {
                return Err(PyValueError::new_err(
                    "brick_edges: sdf must be (n, 512) per level",
                ));
            }
            sl.push(sv);
        }
        if cs[0].len() >= 1 << 23 {
            return Err(PyValueError::new_err(
                "brick_edges: edge cells need fewer than 2**23 level-0 bricks",
            ));
        }
        let args = EdgeArgs {
            cos_t,
            cos10,
            per,
            far: far as f32,
        };
        let (cid, planes) = py
            .detach(|| -> Result<(Vec<u32>, Vec<u8>), String> {
                let ix = index(&cs, top0, dims, &[])?;
                let st = Shape {
                    origin,
                    cell,
                    band,
                    dense_top,
                    top0,
                    dims,
                    sdf: sl,
                    ix,
                };
                Ok(find(&prog, &st, &cs[0], &args, batch.max(1)))
            })
            .map_err(PyValueError::new_err)?;
        let k = cid.len();
        Ok((
            numpy::ndarray::Array1::from(cid).into_pyarray(py),
            Array2::from_shape_vec((k, BYTES), planes)
                .expect("shape")
                .into_pyarray(py),
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oct_round_trips_axes() {
        for n in [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]] {
            let d = oct_decode(oct_encode(n));
            assert!((d[0] as f64 - n[0]).abs() < 1e-6 && (d[2] as f64 - n[2]).abs() < 1e-6);
        }
    }

    #[test]
    fn median_and_ties_follow_numpy() {
        assert_eq!(median(&[4.0, 1.0, 5.0, 2.0]), 3.0);
        assert!(median(&[1.0, f64::NAN]).is_nan());
        assert_eq!(argmin(&[2.0, 1.0, 1.0]), 1);
        assert_eq!(argmax(&[1.0, f64::NAN, 3.0]), 1);
    }

    #[test]
    fn solve3_inverts() {
        let (x, det) = solve3(
            [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 4.0]],
            [1.0, 1.0, 1.0],
        );
        assert_eq!(det, 8.0);
        assert_eq!(x, [1.0, 0.5, 0.25]);
    }
}
