// SPDX-License-Identifier: GPL-3.0-or-later
//! Sharp-edge cells of a brick store (orrunfx/unified/bricks.py `find_edges` and `edge_distance`), natively.
//!
//! The same method, order and bits as the numpy twin when it samples the same field program (through
//! `sdf_eval`, in the same batches): pass 1 finds the surface cells whose crossing normals spread past the
//! angle, pass 2 takes every surface cell next to one and fits 2 or 3 planes to its Hermite samples (12 edge
//! crossings and a 3^3 grid projected onto the surface), pass 3 gives the cells next to an edge cell that the
//! fit missed a neighbour's planes where its crease runs through them or they read better than trilinear
//! (`_borrow_planes`). Every sum has numpy's fixed order (`_dot3`,
//! `_seq_sum`), max/min/argmax/argmin/median follow numpy's NaN and tie rules, and the 3x3 corner solve is
//! Cramer's rule (`_solve3`). The GIL is released.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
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
/// Cells: a crease on a cell face runs through the cells on both sides (numpy `_THROUGH`).
const THROUGH: f64 = 0.03;
/// Header bit of a saddle corner (3 planes): plane 0 combined by the record's max or min with the other two, which
/// combine the other way. A pocket's top corner is `max(d0, min(d1, d2))`, a boss's foot `min(d0, max(d1, d2))`.
const SADDLE: u8 = 8;
/// The faces at a corner lie at least 20 degrees apart: closer planes are one curved face (a chamfer round a bend),
/// fitted by two of its tangent planes, and there is no corner there
const FACE_COS: f32 = 0.94;
/// Two neighbours' copies of one plane agree within this many offset steps (0.016 cell each), moving included.
const SAME_STEPS: i32 = 5;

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
    if pl[0] & SADDLE != 0 {
        return sgn * saddle_distance(ns, ds.map(|x| sgn * x));
    }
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

/// Outside the wedge where both plane values are negative (`c` the normals' cosine): the distance to it.
#[inline]
fn wedge(ei: f32, ej: f32, c: f32) -> f32 {
    let s2 = 1.0 - c * c;
    let (a, b) = (ei - c * ej, ej - c * ei);
    if s2 > 1e-4 && a > 0.0 && b > 0.0 {
        maxf((a * ei + b * ej) / s2, 0.0).sqrt()
    } else {
        maxf(ei, ej)
    }
}

/// The distance to the solid `max(e0, min(e1, e2)) <= 0`, exact on both sides: it is the union of the wedges (0, 1)
/// and (0, 2), and its outside is the half space over plane 0 joined with the wedge over planes 1 and 2.
fn saddle_distance(n: [F3; PLANES], e: F3) -> f32 {
    if maxf(e[0], minf(e[1], e[2])) > 0.0 {
        minf(
            wedge(e[0], e[1], dot3f(n[0], n[1])),
            wedge(e[0], e[2], dot3f(n[0], n[2])),
        )
    } else {
        maxf(e[0], -wedge(-e[1], -e[2], dot3f(n[1], n[2])))
    }
}

/// Where distances come from: a compiled program, or the field's own Python function (a sculpted layer, a scan) in
/// the same batches. The first Python error is kept and raised at the end; until then the distances read far.
pub enum Source {
    Program(Program),
    Call(Py<PyAny>, std::sync::Mutex<Option<PyErr>>),
}

impl Source {
    fn dist(&self, p: &[V3], batch: usize) -> Vec<f64> {
        let (call, failed) = match self {
            Source::Program(prog) => return eval_batched(prog, p, batch),
            Source::Call(call, failed) => (call, failed),
        };
        let mut out = Vec::with_capacity(p.len());
        for s in p.chunks(batch.max(1)) {
            if failed.lock().is_ok_and(|e| e.is_some()) {
                break;
            }
            let got = Python::attach(|py| -> PyResult<Vec<f64>> {
                let q = Array2::from_shape_fn((s.len(), 3), |(i, k)| s[i][k]).into_pyarray(py);
                let d = call.call1(py, (q,))?;
                let d = d.extract::<PyReadonlyArray1<'_, f64>>(py)?;
                if d.len() != s.len() {
                    return Err(PyValueError::new_err(
                        "brick_edges: distance gave another number of values than points",
                    ));
                }
                Ok(d.as_array().to_vec())
            });
            match got {
                Ok(d) => out.extend(d),
                Err(e) => {
                    if let Ok(mut f) = failed.lock() {
                        *f = Some(e);
                    }
                }
            }
        }
        out.resize(p.len(), 1e30);
        out
    }
}

struct Ctx<'a> {
    source: &'a Source,
    origin: V3,
    cell: f64,
    h: f64,
    batch: usize,
}

impl Ctx<'_> {
    fn dist(&self, p: &[V3]) -> Vec<f64> {
        self.source.dist(p, self.batch)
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
    source: &Source,
    st: &Shape<'_>,
    l0: &[[i64; 3]],
    a: &EdgeArgs,
    batch: usize,
) -> (Vec<u32>, Vec<u8>) {
    let cell = st.cell;
    let cx = Ctx {
        source,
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
    let mut found: Vec<(u32, [u8; BYTES], [i64; 3])> = Vec::new();
    for sel in cand.chunks(per * 8) {
        let m = sel.len();
        let base: Vec<[i64; 3]> = sel.iter().map(|&i| base_all[i]).collect();
        let vals: Vec<[f64; 8]> = sel.iter().map(|&i| val_all[i]).collect();
        let sm = samples(&cx, a, &g3, &base, &vals);
        let res: Vec<Option<(u32, [u8; BYTES])>> = (0..m)
            .into_par_iter()
            .map(|i| {
                fit(
                    st,
                    &cx,
                    a,
                    &sm.n[i * NS..i * NS + NS],
                    &sm.p[i * NS..i * NS + NS],
                    &sm.a[i * NS..i * NS + NS],
                    &sm.m[i * NS..i * NS + NS],
                    sm.ctr[i],
                    &sm.q[i * 27..i * 27 + 27],
                    &sm.dq[i * 27..i * 27 + 27],
                    base[i],
                    &vals[i],
                    l0[bi_all[sel[i]]],
                    bi_all[sel[i]],
                )
            })
            .collect();
        for (i, r) in res.into_iter().enumerate() {
            if let Some((id, enc)) = r {
                found.push((id, enc, base[i]));
            }
        }
    }
    found.sort_unstable_by_key(|x| x.0);
    let more = if found.is_empty() {
        Vec::new()
    } else {
        borrow_planes(st, &cx, a, l0, &g3, &found, scale)
    };
    let mut all: Vec<(u32, [u8; BYTES])> = found.iter().map(|x| (x.0, x.1)).collect();
    all.extend(more);
    all.sort_unstable_by_key(|x| x.0);
    settle_corners(st, &cx, a, l0, &g3, &mut all);
    let cid = all.iter().map(|x| x.0).collect();
    let mut planes = Vec::with_capacity(all.len() * BYTES);
    for (_, p) in &all {
        planes.extend_from_slice(p);
    }
    (cid, planes)
}

/// find_edges.samples: Hermite samples of cells (12 edge crossings and the 3^3 grid projected onto the
/// surface): centres, normals, points, every surface sample (`a`) and the clean ones (`m`), NS per cell.
struct Samples {
    ctr: Vec<V3>,
    n: Vec<V3>,
    p: Vec<V3>,
    a: Vec<bool>,
    m: Vec<bool>,
    /// the 3^3 grid inside each cell and the source's distance there (27 per cell)
    q: Vec<V3>,
    dq: Vec<f64>,
}

fn samples(cx: &Ctx<'_>, a: &EdgeArgs, g3: &[V3], base: &[[i64; 3]], vals: &[[f64; 8]]) -> Samples {
    let cell = cx.cell;
    let m = base.len();
    let ctr: Vec<V3> = base
        .iter()
        .map(|b| {
            let mut c = [0.0; 3];
            for k in 0..3 {
                c[k] = cx.origin[k] + (b[k] as f64 + 0.5) * cell;
            }
            c
        })
        .collect();
    let (p1, n1, m1, k1) = cx.crossings(base, vals, true);
    let mut tp: Vec<V3> = Vec::with_capacity(m * 27);
    for c in &ctr {
        for g in g3 {
            tp.push([c[0] + g[0] * cell, c[1] + g[1] * cell, c[2] + g[2] * cell]);
        }
    }
    let (tn, _) = cx.grad(&tp);
    let d = cx.dist(&tp);
    let q_raw = tp.clone();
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
    Samples {
        ctr,
        n: nn,
        p: pp,
        a: aa,
        m: mm,
        q: q_raw,
        dq: d,
    }
}

/// find_edges.crease_through for one record: whether its crease (2 planes: their line; 3: the three rays from
/// the corner) passes through its own cell, the cube +-0.5 cell widened by `THROUGH`. Cell units.
pub fn crease_through(pl: &[u8]) -> bool {
    crease_rays(pl).iter().any(|&x| x)
}

/// find_edges._crease_rays: whether each plane pair's crease passes through the record's cell; entry k is the
/// pair without plane k (2-plane records: entry 2 only).
fn crease_rays(pl: &[u8]) -> [bool; 3] {
    let cnt = pl[0] & 3;
    let sg = if (pl[0] >> 2) & 1 == 1 { -1.0 } else { 1.0 };
    let mut n = [[0f64; 3]; PLANES];
    let mut o = [0f64; PLANES];
    for k in 0..PLANES {
        let d = oct_decode([pl[1 + 3 * k], pl[2 + 3 * k]]);
        n[k] = [d[0] as f64, d[1] as f64, d[2] as f64];
        o[k] = (pl[3 + 3 * k] as f64 - 128.0) / 127.0 * RANGE;
    }
    let lim = 0.5 + THROUGH;
    let three = cnt == 3;
    let mut out = [false; 3];
    for (i, j, k) in [(0usize, 1usize, 2usize), (0, 2, 1), (1, 2, 0)] {
        let c = dot3(n[i], n[j]);
        let den0 = 1.0 - c * c;
        let line = den0 > 1e-6;
        let den = if line { den0 } else { 1.0 };
        let (a, b) = ((o[i] - c * o[j]) / den, (o[j] - c * o[i]) / den);
        let p0 = [
            a * n[i][0] + b * n[j][0],
            a * n[i][1] + b * n[j][1],
            a * n[i][2] + b * n[j][2],
        ];
        let u = cross(n[i], n[j]);
        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
        for ax in 0..3 {
            let (ua, pa) = (u[ax], p0[ax]);
            if ua.abs() < 1e-12 {
                if pa.abs() > lim {
                    lo = f64::INFINITY;
                }
            } else {
                let (t1, t2) = ((-lim - pa) / ua, (lim - pa) / ua);
                lo = npmax(lo, npmin(t1, t2));
                hi = npmin(hi, npmax(t1, t2));
            }
        }
        // a saddle's creases with plane 0 lie where the third plane is above zero, not below
        let sk = if pl[0] & SADDLE != 0 && k != 0 {
            -sg
        } else {
            sg
        };
        let g0 = sk * (dot3(n[k], p0) - o[k]);
        let g1 = sk * dot3(n[k], u);
        let par = g1.abs() < 1e-12;
        let tb = -g0 / if par { 1.0 } else { g1 };
        if three && par && g0 > THROUGH {
            lo = f64::INFINITY;
        } else if three && !par && g1 < 0.0 {
            lo = npmax(lo, tb);
        }
        if three && !par && g1 > 0.0 {
            hi = npmin(hi, tb);
        }
        out[k] = line && (k == 2 || three) && lo <= hi;
    }
    out
}

#[inline]
fn cross(u: V3, v: V3) -> V3 {
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

/// numpy's maximum/minimum (NaN wins).
#[inline]
fn npmax(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if b > a {
        b
    } else {
        a
    }
}

#[inline]
fn npmin(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if b < a {
        b
    } else {
        a
    }
}

/// The 26 neighbour offsets in numpy's `_NEIGH26` order (z, then y, then x).
fn neigh26() -> Vec<[i64; 3]> {
    let mut v = Vec::with_capacity(26);
    for z in 0..3i64 {
        for y in 0..3i64 {
            for x in 0..3i64 {
                if (x, y, z) != (1, 1, 1) {
                    v.push([x - 1, y - 1, z - 1]);
                }
            }
        }
    }
    v
}

/// One level-0 corner of brick row `b` (local corner `c`, 0..=8 per axis) as the apron has it, dequantised.
fn apron_value(
    st: &Shape<'_>,
    l0: &[[i64; 3]],
    b: usize,
    c: [usize; 3],
    far: f32,
    scale: f64,
) -> f32 {
    let q = if c[0] < 8 && c[1] < 8 && c[2] < 8 {
        st.sdf[0][b * 512 + c[2] * 64 + c[1] * 8 + c[0]]
    } else {
        let g = [
            l0[b][0] * BRICK + c[0] as i64,
            l0[b][1] * BRICK + c[1] as i64,
            l0[b][2] * BRICK + c[2] as i64,
        ];
        quantise(st.corner(g, 0, far) as f64, scale)
    };
    st.dequantise(q, 0)
}

/// find_edges pass 3 (`_borrow_planes`): every level-0 cell next to an edge cell (`found`: sorted ids, planes,
/// base cells) that has none borrows a neighbour's planes, moved to its own centre, where the crease passes
/// through it, the planes agree with its corners and fit its own surface samples within 0.15 cell: the closest
/// fit of all its neighbours (ties: the lowest neighbour id, then neighbour order).
#[allow(clippy::needless_range_loop)]
fn borrow_planes(
    st: &Shape<'_>,
    cx: &Ctx<'_>,
    a: &EdgeArgs,
    l0: &[[i64; 3]],
    g3: &[V3],
    found: &[(u32, [u8; BYTES], [i64; 3])],
    scale: f64,
) -> Vec<(u32, [u8; BYTES])> {
    let cell = cx.cell;
    let nbr = neigh26();
    let mut ekey: Vec<u64> = found.iter().map(|f| morton(f.2)).collect();
    ekey.sort_unstable();
    // (target id, source, neighbour, target base, target brick row)
    let mut pairs: Vec<(u64, usize, usize, [i64; 3], usize)> = Vec::new();
    for (si, f) in found.iter().enumerate() {
        for (ni, o) in nbr.iter().enumerate() {
            let t = [f.2[0] + o[0], f.2[1] + o[1], f.2[2] + o[2]];
            let (row, _) = st
                .ix
                .find(st.top0, st.dims, 0, [t[0] >> 3, t[1] >> 3, t[2] >> 3]);
            if row == crate::bricks::NONE {
                continue;
            }
            if t.iter().all(|&x| x >= 0) && ekey.binary_search(&morton(t)).is_ok() {
                continue;
            }
            let b = row as usize;
            let lc = [
                t[0] - l0[b][0] * BRICK,
                t[1] - l0[b][1] * BRICK,
                t[2] - l0[b][2] * BRICK,
            ];
            let tid = b as u64 * 512 + (lc[2] * 64 + lc[1] * 8 + lc[0]) as u64;
            pairs.push((tid, si, ni, t, b));
        }
    }
    pairs.sort_unstable_by_key(|p| (p.0, p.1, p.2));
    // groups: one per target cell
    let mut first: Vec<usize> = Vec::new();
    for (i, p) in pairs.iter().enumerate() {
        if i == 0 || p.0 != pairs[i - 1].0 {
            first.push(i);
        }
    }
    let per = a.per.max(1);
    let mut out = Vec::new();
    for (ci, grp) in first.chunks(per * 8).enumerate() {
        let g0 = ci * per * 8;
        let base: Vec<[i64; 3]> = grp.iter().map(|&i| pairs[i].3).collect();
        let vals: Vec<[f64; 8]> = grp
            .iter()
            .map(|&i| {
                let (t, b) = (pairs[i].3, pairs[i].4);
                let lc = [
                    (t[0] - l0[b][0] * BRICK) as usize,
                    (t[1] - l0[b][1] * BRICK) as usize,
                    (t[2] - l0[b][2] * BRICK) as usize,
                ];
                let mut v = [0f64; 8];
                for (k, o) in v.iter_mut().enumerate() {
                    let c = c8(k);
                    *o = apron_value(
                        st,
                        l0,
                        b,
                        [
                            lc[0] + c[0] as usize,
                            lc[1] + c[1] as usize,
                            lc[2] + c[2] as usize,
                        ],
                        a.far,
                        scale,
                    ) as f64;
                }
                v
            })
            .collect();
        let sm = samples(cx, a, g3, &base, &vals);
        let hi = if g0 + grp.len() < first.len() {
            first[g0 + grp.len()]
        } else {
            pairs.len()
        };
        let res: Vec<Option<(u32, [u8; BYTES])>> = (0..grp.len())
            .into_par_iter()
            .map(|r| {
                let i0 = grp[r];
                let i1 = if r + 1 < grp.len() { grp[r + 1] } else { hi };
                let mut best: Option<Judged> = None;
                let ng = seq_sum((0..NS).map(|j| if sm.a[r * NS + j] { 1.0 } else { 0.0 }));
                let etri = seq_sum((0..NS).map(|j| {
                    let w = if sm.a[r * NS + j] { 1.0 } else { 0.0 };
                    (st.level(sm.p[r * NS + j], 0, a.far).abs() as f64) * w
                })) / maxd(ng, 1.0);
                let tgt = Target {
                    r,
                    base: base[r],
                    vals: &vals[r],
                    ng,
                    etri,
                    far: a.far,
                };
                for pi in i0..i1 {
                    let (_, si, ni, _, _) = pairs[pi];
                    if let Some(got) = borrow_one(st, cell, &sm, &tgt, &found[si].1, nbr[ni]) {
                        if best.is_none_or(|b| got.err < b.err) {
                            best = Some(got);
                        }
                    }
                }
                // no neighbour's planes fit well: a corner whose own cells show only a sliver of one of its faces.
                // Its three planes are in the neighbours, two here and two there
                if best.is_none_or(|b| b.worst > 0.05 * cell) {
                    let near: Vec<_> = pairs[i0..i1]
                        .iter()
                        .map(|p| (&found[p.1].1, nbr[p.2]))
                        .collect();
                    if let Some(pl) = three_planes(&near).filter(three_faces) {
                        for enc in three_ways(&pl) {
                            if let Some(got) = judge(st, cell, &sm, &tgt, &enc) {
                                if best.is_none_or(|b| got.err < b.err) {
                                    best = Some(got);
                                }
                            }
                        }
                    }
                }
                best.map(|b| (pairs[i0].0 as u32, b.enc))
            })
            .collect();
        out.extend(res.into_iter().flatten());
    }
    out
}

/// A record that fits a pass-3 target cell, with its mean and worst error on the cell's surface samples.
#[derive(Clone, Copy)]
struct Judged {
    err: f64,
    worst: f64,
    enc: [u8; BYTES],
}

/// Pass 4: each corner a record holds goes to the cell it lies in. That cell's own samples can miss a sliver of the
/// third face, so its fit settled for two planes or none. The corner's record, moved there, replaces that where it
/// reads the surface points round the corner better by half. `all` is (cell id, record), sorted by id.
fn settle_corners(
    st: &Shape<'_>,
    cx: &Ctx<'_>,
    a: &EdgeArgs,
    l0: &[[i64; 3]],
    g3: &[V3],
    all: &mut Vec<(u32, [u8; BYTES])>,
) {
    let cell = cx.cell;
    let nbr = neigh26();
    // (target id, its centre, the moved record, the corner)
    let mut todo: Vec<(u32, V3, [u8; BYTES], V3)> = Vec::new();
    for (id, rec) in all.iter() {
        if rec[0] & 3 != 3 || !three_faces(rec) {
            continue;
        }
        let (b, lc) = ((id / 512) as usize, (id % 512) as i64);
        let at = [
            l0[b][0] * BRICK + (lc & 7),
            l0[b][1] * BRICK + (lc >> 3 & 7),
            l0[b][2] * BRICK + (lc >> 6),
        ];
        let mut n = [[0.0; 3]; 3];
        let mut o = [0.0; 3];
        for c in 0..PLANES {
            let d = oct_decode([rec[1 + 3 * c], rec[2 + 3 * c]]);
            n[c] = [d[0] as f64, d[1] as f64, d[2] as f64];
            o[c] = (rec[3 + 3 * c] as f64 - 128.0) / 127.0 * RANGE;
        }
        let (x, det) = solve3(n, o);
        if det.abs() < 1e-3 {
            continue;
        }
        for off in &nbr {
            // the corner lies in the cell `off` away (or on its face: both sides hold it)
            if !(0..3).all(|k| (x[k] - off[k] as f64).abs() <= 0.52) {
                continue;
            }
            let t = [at[0] + off[0], at[1] + off[1], at[2] + off[2]];
            let (row, _) = st
                .ix
                .find(st.top0, st.dims, 0, [t[0] >> 3, t[1] >> 3, t[2] >> 3]);
            if row == crate::bricks::NONE {
                continue;
            }
            let tid = row * 512 + (((t[2] & 7) * 64 + (t[1] & 7) * 8 + (t[0] & 7)) as u32);
            if let Ok(i) = all.binary_search_by_key(&tid, |r| r.0) {
                if all[i].1[0] & 3 == 3 {
                    continue;
                }
            }
            let mut enc = *rec;
            if !(0..PLANES).all(|c| match moved_plane(rec, c, *off) {
                Some(p) => {
                    enc[1 + 3 * c..4 + 3 * c].copy_from_slice(&p);
                    true
                }
                None => false,
            }) {
                continue;
            }
            let mut ctr = [0.0; 3];
            let mut corner = [0.0; 3];
            for k in 0..3 {
                ctr[k] = cx.origin[k] + (t[k] as f64 + 0.5) * cell;
                corner[k] = cx.origin[k] + (at[k] as f64 + 0.5 + x[k]) * cell;
            }
            todo.push((tid, ctr, enc, corner));
        }
    }
    if todo.is_empty() {
        return;
    }
    // the surface round each corner: a grid 0.4 cell wide, projected
    let mut p: Vec<V3> = Vec::with_capacity(todo.len() * g3.len());
    for (_, _, _, c) in &todo {
        p.extend(g3.iter().map(|g| {
            let w = 0.8 * cell;
            [c[0] + g[0] * w, c[1] + g[1] * w, c[2] + g[2] * w]
        }));
    }
    for _ in 0..2 {
        let (n, _) = cx.grad(&p);
        let d = cx.dist(&p);
        for (q, (n, d)) in p.iter_mut().zip(n.iter().zip(&d)) {
            *q = [q[0] - d * n[0], q[1] - d * n[1], q[2] - d * n[2]];
        }
    }
    let on = cx.dist(&p);
    // and the target cell's own corners: a second edge near by must not be read by this corner's planes
    let half = |ctr: &V3, i: usize| -> V3 {
        let o = c8(i);
        std::array::from_fn(|k| ctr[k] + (o[k] as f64 - 0.5) * cell)
    };
    let ends: Vec<V3> = todo
        .iter()
        .flat_map(|(_, ctr, _, _)| (0..8).map(move |i| half(ctr, i)))
        .collect();
    let ends_d = cx.dist(&ends);
    let mut best: Vec<(u32, f64, [u8; BYTES])> = Vec::new();
    for (i, (tid, ctr, enc, _)) in todo.iter().enumerate() {
        if !(0..8).all(|k| {
            let r = sub(ends[8 * i + k], *ctr);
            let r = [r[0] as f32, r[1] as f32, r[2] as f32];
            corner_agrees(edge_distance(enc, r, cell), ends_d[8 * i + k], cell)
        }) {
            continue;
        }
        let own = all
            .binary_search_by_key(tid, |r| r.0)
            .ok()
            .map(|j| all[j].1);
        let (mut was, mut now, mut worst, mut m) = (0.0, 0.0, 0.0f64, 0);
        for j in i * g3.len()..(i + 1) * g3.len() {
            let r = sub(p[j], *ctr);
            if on[j].abs() > 0.02 * cell || r.iter().any(|x| x.abs() > 0.5 * cell) {
                continue;
            }
            let r = [r[0] as f32, r[1] as f32, r[2] as f32];
            let e = edge_distance(enc, r, cell).abs() as f64;
            was += match &own {
                Some(o) => edge_distance(o, r, cell).abs() as f64,
                None => st.level(p[j], 0, a.far).abs() as f64,
            };
            now += e;
            worst = maxd(worst, e);
            m += 1;
        }
        if m > 0 && worst < 0.1 * cell && now < 0.5 * was {
            best.push((*tid, now / m as f64, *enc));
        }
    }
    best.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.total_cmp(&y.1)));
    best.dedup_by_key(|x| x.0);
    for (tid, _, enc) in best {
        match all.binary_search_by_key(&tid, |r| r.0) {
            Ok(i) => all[i].1 = enc,
            Err(i) => all.insert(i, (tid, enc)),
        }
    }
}

/// Plane `c` of a record moved by `off` cells: its normal and offset (cells), None past the offset's range.
fn moved_plane(rec: &[u8; BYTES], c: usize, off: [i64; 3]) -> Option<[u8; 3]> {
    let d = oct_decode([rec[1 + 3 * c], rec[2 + 3 * c]]);
    let n = [d[0] as f64, d[1] as f64, d[2] as f64];
    let o = (rec[3 + 3 * c] as f64 - 128.0) / 127.0 * RANGE
        - dot3(n, [off[0] as f64, off[1] as f64, off[2] as f64]);
    let q = (o / RANGE * 127.0).round_ties_even() + 128.0;
    (1.0..=255.0)
        .contains(&q)
        .then_some([rec[1 + 3 * c], rec[2 + 3 * c], q as u8])
}

/// The planes neighbours' records hold, moved to the target cell, where they are exactly three different ones (as a
/// record's plane bytes with an empty header).
fn three_planes(near: &[(&[u8; BYTES], [i64; 3])]) -> Option<[u8; BYTES]> {
    let mut got: Vec<[u8; 3]> = Vec::new();
    for (rec, off) in near {
        for c in 0..(rec[0] & 3) as usize {
            let Some(p) = moved_plane(rec, c, *off) else {
                continue;
            };
            let n = oct_decode([p[0], p[1]]);
            let same = |q: &[u8; 3]| {
                dot3f(oct_decode([q[0], q[1]]), n) > 0.999
                    && (q[2] as i32 - p[2] as i32).abs() <= SAME_STEPS
            };
            if !got.iter().any(same) {
                if got.len() == PLANES {
                    return None;
                }
                got.push(p);
            }
        }
    }
    if got.len() < PLANES {
        return None;
    }
    let mut enc = [0u8; BYTES];
    for (c, p) in got.iter().enumerate() {
        enc[1 + 3 * c..4 + 3 * c].copy_from_slice(p);
    }
    Some(enc)
}

/// Whether a record's three planes are three faces, not two tangent planes of one curved face.
fn three_faces(planes: &[u8; BYTES]) -> bool {
    let n = |c: usize| oct_decode([planes[1 + 3 * c], planes[2 + 3 * c]]);
    [(0, 1), (0, 2), (1, 2)]
        .iter()
        .all(|&(i, j)| dot3f(n(i), n(j)) < FACE_COS)
}

/// Every way three planes meet: their max or min, and the saddles (each plane in turn against the other two).
fn three_ways(planes: &[u8; BYTES]) -> Vec<[u8; BYTES]> {
    let mut out = Vec::with_capacity(8);
    for op in [0u8, 4] {
        let mut e = *planes;
        e[0] = 3 | op;
        out.push(e);
    }
    if !three_faces(planes) {
        return out;
    }
    for k in 0..PLANES {
        for op in [0u8, 4] {
            let mut e = *planes;
            e[0] = 3 | op | SADDLE;
            for c in 0..3 {
                e.swap(1 + c, 1 + 3 * k + c);
            }
            out.push(e);
        }
    }
    out
}

/// A pass-3 target cell: its row in the samples, base cell, corners, surface sample count and trilinear error.
struct Target<'a> {
    r: usize,
    base: [i64; 3],
    vals: &'a [f64; 8],
    ng: f64,
    etri: f64,
    far: f32,
}

/// One borrowed record for target row `r` of `sm`: the source planes moved by `off` cells, or None where they
/// don't fit; with the mean distance error over the target's surface samples.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn borrow_one(
    st: &Shape<'_>,
    cell: f64,
    sm: &Samples,
    t: &Target<'_>,
    src: &[u8; BYTES],
    off: [i64; 3],
) -> Option<Judged> {
    let mut enc = *src;
    let cnt = (enc[0] & 3) as usize;
    for c in 0..cnt {
        enc[3 + 3 * c] = moved_plane(src, c, off)?[2];
    }
    let full = judge(st, cell, sm, t, &enc);
    // a corner's record where only one of its creases runs through the cell becomes that crease's two planes
    let rays = crease_rays(&enc);
    if cnt == 3 && rays.iter().filter(|&&x| x).count() == 1 {
        let k = rays.iter().position(|&x| x).unwrap_or(0);
        let keep = [if k == 0 { 1 } else { 0 }, if k == 2 { 1 } else { 2 }];
        let mut red = [0u8; BYTES];
        red[0] = 2 | (enc[0] & 4);
        if enc[0] & SADDLE != 0 && k == 0 {
            red[0] ^= 4; // a saddle's planes 1 and 2 meet the other way round
        }
        for (c, &kp) in keep.iter().enumerate() {
            red[1 + 3 * c..4 + 3 * c].copy_from_slice(&enc[1 + 3 * kp..4 + 3 * kp]);
        }
        let un = oct_encode([1.0, 0.0, 0.0]);
        red[7] = un[0];
        red[8] = un[1];
        red[9] = 128;
        if let Some(x) = judge(st, cell, sm, t, &red) {
            return Some(x);
        }
    }
    full
}

/// Whether a record's distance `cd` at a cell corner fits the shape's own `v` there: the same side, about as far.
fn corner_agrees(cd: f32, v: f64, cell: f64) -> bool {
    let (ac, av) = (cd.abs() as f64, v.abs());
    (av < 0.1 * cell || ((cd < 0.0) == (v < 0.0)))
        && ac > av - 0.2 * cell
        && ac < 3f64.sqrt() * av + 0.2 * cell
}

/// A moved record judged in the target cell: its mean error on the target's surface samples where it fits.
#[allow(clippy::needless_range_loop)]
fn judge(
    st: &Shape<'_>,
    cell: f64,
    sm: &Samples,
    t: &Target<'_>,
    enc: &[u8; BYTES],
) -> Option<Judged> {
    let enc = *enc;
    let (r, base, vals) = (t.r, t.base, t.vals);
    let ctr = sm.ctr[r];
    let mut aw = [0f64; NS];
    for j in 0..NS {
        let rel = sub(sm.p[r * NS + j], ctr);
        let e =
            edge_distance(&enc, [rel[0] as f32, rel[1] as f32, rel[2] as f32], cell).abs() as f64;
        aw[j] = e * if sm.a[r * NS + j] { 1.0 } else { 0.0 };
    }
    let ng = seq_sum((0..NS).map(|j| if sm.a[r * NS + j] { 1.0 } else { 0.0 }));
    let err = seq_sum(aw.iter().copied()) / maxd(ng, 1.0);
    let mut wst = aw[0];
    for &x in &aw[1..] {
        wst = npmax(wst, x);
    }
    let fits = wst < 0.15 * cell;
    if !fits {
        return None;
    }
    for i in 0..8 {
        let o = c8(i);
        let mut rel = [0f32; 3];
        for k in 0..3 {
            rel[k] = (st.origin[k] + ((base[k] + o[k]) as f64) * cell - ctr[k]) as f32;
        }
        if !corner_agrees(edge_distance(&enc, rel, cell), vals[i], cell) {
            return None;
        }
    }
    // the crease runs through the cell, or (a face cell next to it) the planes read it better than trilinear by
    // half, on its surface samples or just off the surface
    if !crease_through(&enc)
        && !(t.ng >= 3.0 && err < 0.5 * t.etri)
        && !better_off_surface(
            st,
            t.far,
            cell,
            &enc,
            &sm.q[r * 27..r * 27 + 27],
            &sm.dq[r * 27..r * 27 + 27],
            sm.ctr[r],
        )
    {
        return None;
    }
    Some(Judged {
        err,
        worst: wst,
        enc,
    })
}

/// find_edges._better_off_surface for one record: whether it reads the source better than trilinear by half on
/// its cell's 3^3 grid `q` (source distances `dq`), counting the points within half a cell of the surface (3+).
fn better_off_surface(
    st: &Shape<'_>,
    far: f32,
    cell: f64,
    enc: &[u8; BYTES],
    q: &[V3],
    dq: &[f64],
    ctr: V3,
) -> bool {
    let near: Vec<f64> = dq
        .iter()
        .map(|d| if d.abs() < 0.5 * cell { 1.0 } else { 0.0 })
        .collect();
    let tri = seq_sum((0..27).map(|j| (st.level(q[j], 0, far) as f64 - dq[j]).abs() * near[j]));
    let pl = seq_sum((0..27).map(|j| {
        let r = sub(q[j], ctr);
        (edge_distance(enc, [r[0] as f32, r[1] as f32, r[2] as f32], cell) as f64 - dq[j]).abs()
            * near[j]
    }));
    seq_sum(near.iter().copied()) >= 3.0 && pl < 0.5 * tri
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
    q: &[V3],
    dq: &[f64],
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
        ok &= s0 > 0.0 || k >= cnt; // a clean sample for each plane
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
    let tries = if third {
        three_ways(&enc)
    } else {
        let mut min = enc;
        min[0] |= 4;
        vec![enc, min]
    };
    let mut best: Option<(f64, f64, f64, [f32; 8])> = None;
    for e in tries {
        let aw: Vec<f64> = (0..NS)
            .map(|j| (edge_distance(&e, rel[j], cell).abs() as f64) * gw[j])
            .collect();
        let err = seq_sum(aw.iter().copied()) / ng;
        let wst = aw[1..].iter().fold(aw[0], |m, &x| npmax(m, x));
        let mut cd = [0f32; 8];
        let mut wrong = 0i64;
        for i in 0..8 {
            cd[i] = edge_distance(&e, crel[i], cell);
            if ((cd[i] < 0.0) != (vals[i] < 0.0)) && vals[i].abs() >= 0.1 * cell {
                wrong += 1;
            }
        }
        let score = err + wrong as f64 * cell;
        if best.is_none_or(|b| score < b.0) {
            best = Some((score, err, wst, cd));
            enc = e;
        }
    }
    let (_, err, wst, cd) = best?;
    let etri = seq_sum((0..NS).map(|j| (st.level(p[j], 0, a.far).abs() as f64) * gw[j])) / ng;
    let mut agree = true;
    for i in 0..8 {
        let v = vals[i];
        agree &= v.abs() < 0.1 * cell || ((cd[i] < 0.0) == (v < 0.0));
        let (ac, av) = (cd[i].abs() as f64, v.abs());
        agree &= ac > av - 0.2 * cell && ac < 3f64.sqrt() * av + 0.2 * cell;
    }
    // better than trilinear on the surface samples, or just off the surface (an edge on a grid line)
    let better = err < 0.5 * etri || better_off_surface(st, a.far, cell, &enc, q, dq, ctr);
    let keep = ok && agree && seq_sum(gw.iter().copied()) >= 3.0 && better && wst < 0.15 * cell;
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
/// through sdf_eval (same bits). With ``distance`` (points (n, 3) -> (n,) float64) that is asked instead of a program.
#[pyfunction]
#[pyo3(signature = (program, coords, sdf, origin, cell, band, dense_top, top0, dims, far, cos_t, cos10, batch, per, meshes=None, distance=None))]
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
    distance: Option<Py<PyAny>>,
) -> PyResult<EdgesOut<'py>> {
    guard("brick_edges", || {
        let source = match distance {
            Some(call) => Source::Call(call, std::sync::Mutex::new(None)),
            None => {
                let ms = take_meshes(py, meshes)?;
                Source::Program(Program::parse(program, &ms).map_err(PyValueError::new_err)?)
            }
        };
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
                Ok(find(&source, &st, &cs[0], &args, batch.max(1)))
            })
            .map_err(PyValueError::new_err)?;
        if let Source::Call(_, failed) = source {
            if let Some(e) = failed.into_inner().ok().flatten() {
                return Err(e);
            }
        }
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

    /// A right-angled pocket corner: on the axes' far side of each piece the distance is the known one.
    #[test]
    fn saddle_corner_distance_is_exact() {
        let mut pl = [0u8; BYTES];
        // max(z, min(x, y)): a block under z = 0 without the quarter x > 0, y > 0
        for (k, n) in [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            .iter()
            .enumerate()
        {
            let q = oct_encode(*n);
            pl[1 + 3 * k..4 + 3 * k].copy_from_slice(&[q[0], q[1], 128]);
        }
        let r2 = 2f32.sqrt();
        for (p, d) in [
            ([-0.3, -0.3, 0.2], 0.2),
            ([-0.3, -0.3, -0.2], -0.2),
            ([-0.1, -0.1, -0.4], -0.1 * r2), // inside, nearest the concave edge of the pocket
            ([0.1, 0.3, -0.4], 0.1),         // in the pocket, nearest a wall
            ([0.3, 0.3, 0.3], 0.3 * r2),     // over the pocket, nearest a rim
            ([0.2, -0.3, 0.1], 0.1),
        ] {
            pl[0] = 3 | SADDLE;
            assert!((edge_distance(&pl, p, 1.0) - d).abs() < 1e-5, "{p:?}");
            let mut inv = pl; // the complement: every normal turned, min for max
            inv[0] |= 4;
            for k in 0..3 {
                let n = oct_decode([pl[1 + 3 * k], pl[2 + 3 * k]]);
                let q = oct_encode([-n[0] as f64, -n[1] as f64, -n[2] as f64]);
                inv[1 + 3 * k..3 + 3 * k].copy_from_slice(&q);
            }
            assert!((edge_distance(&inv, p, 1.0) + d).abs() < 1e-5, "{p:?}");
        }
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
