// SPDX-License-Identifier: GPL-3.0-or-later
//! Retopology's position field (orrunfx/unified/quadmesh.py, `_pos_sweep`): Gauss-Seidel sweeps that line up each
//! vertex's quad lattice with its neighbours'. A colour's vertices share no edge, so they update in parallel. Same
//! operations in the same order as the numpy twin, so the same bits (einsum adds a 3-vector's products as
//! (0 + 2) + 1, hence `dot`).

use numpy::ndarray::ArrayView2;
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::guard;

type P3 = [f64; 3];

#[inline]
fn dot(a: P3, b: P3) -> f64 {
    (a[0] * b[0] + a[2] * b[2]) + a[1] * b[1]
}
#[inline]
fn cross(a: P3, b: P3) -> P3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn zip(a: P3, b: P3, f: impl Fn(f64, f64) -> f64) -> P3 {
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2])]
}
#[inline]
fn sub(a: P3, b: P3) -> P3 {
    zip(a, b, |x, y| x - y)
}
/// a + d * s
#[inline]
fn along(a: P3, d: P3, s: f64) -> P3 {
    zip(a, d, |x, y| x + y * s)
}

/// The point of the lattice (origin o, axes q and t, spacing s) nearest p.
#[inline]
fn round4(o: P3, q: P3, t: P3, p: P3, s: f64) -> P3 {
    let d = sub(p, o);
    let a = (dot(q, d) / s).round_ties_even() * s;
    let b = (dot(t, d) / s).round_ties_even() * s;
    along(along(o, q, a), t, b)
}

/// q1 turned by the quarter turn (and sign) that best matches q0.
#[inline]
fn orient(q0: P3, q1: P3, n1: P3) -> P3 {
    let t1 = cross(n1, q1);
    let (d0, d1) = (dot(q0, q1), dot(q0, t1));
    let (b, d) = if d1.abs() > d0.abs() {
        (t1, d1)
    } else {
        (q1, d0)
    };
    let s = if d < 0.0 { -1.0 } else { 1.0 };
    [b[0] * s, b[1] * s, b[2] * s]
}

/// A point between p0 and p1 near both tangent planes.
#[inline]
fn middle(p0: P3, n0: P3, p1: P3, n1: P3) -> P3 {
    let (n0p0, n0p1) = (dot(n0, p0), dot(n0, p1));
    let (n1p1, n1p0) = (dot(n1, p1), dot(n1, p0));
    let n0n1 = dot(n0, n1);
    let den = 1.0 / (1.0 - n0n1 * n0n1 + 1e-4);
    let l0 = 2.0 * (n0p1 - n0p0 - n0n1 * (n1p0 - n1p1)) * den;
    let l1 = 2.0 * (n1p0 - n1p1 - n0n1 * (n0p1 - n0p0)) * den;
    let mut m = [0.0; 3];
    for k in 0..3 {
        m[k] = 0.5 * (p0[k] + p1[k]) - 0.25 * (n0[k] * l0 + n1[k] * l1);
    }
    m
}

struct Field<'a> {
    v: &'a [P3],
    n: &'a [P3],
    q: &'a [P3],
    s: &'a [f64],
    kind: &'a [u8],
    start: &'a [i64],
    dst: &'a [i64],
    w: &'a [f64],
}

impl Field<'_> {
    /// Vertex i's new lattice point from its neighbours' `o`.
    fn update(&self, i: usize, o: &[P3]) -> P3 {
        let (v, n, q, s, own) = (self.v[i], self.n[i], self.q[i], self.s[i], o[i]);
        let t = cross(n, q);
        let (mut sum, mut tot) = ([0.0f64; 3], 0.0f64);
        for e in self.start[i] as usize..self.start[i + 1] as usize {
            let (j, w) = (self.dst[e] as usize, self.w[e]);
            let q1 = orient(q, self.q[j], self.n[j]);
            let mid = middle(v, n, self.v[j], self.n[j]);
            let b1 = round4(o[j], q1, cross(self.n[j], q1), mid, self.s[j]);
            let b0 = round4(own, q, t, b1, s);
            for k in 0..3 {
                sum[k] += (b1[k] - (b0[k] - own[k])) * w;
            }
            tot += w;
        }
        let d = tot.max(1e-30);
        let mut p = [sum[0] / d, sum[1] / d, sum[2] / d];
        let off = dot(n, sub(p, v));
        p = if tot > 0.0 {
            zip(p, n, |x, y| x - y * off)
        } else {
            own
        };
        p = round4(p, q, t, v, s);
        match self.kind[i] {
            2 => v, // a corner
            1 => {
                // the lattice line through the crease, phase kept
                let l = along(v, q, dot(q, sub(p, v)));
                along(l, q, (dot(q, sub(v, l)) / s).round_ties_even() * s)
            }
            _ => p,
        }
    }
}

fn rows(a: ArrayView2<'_, f64>, n: usize, what: &str) -> PyResult<Vec<P3>> {
    if a.dim() != (n, 3) {
        return Err(PyValueError::new_err(format!("{what} must be ({n}, 3)")));
    }
    Ok(a.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect())
}

/// `iters` sweeps over the position field `o` (n, 3), in place. `kind` per vertex: 0 free, 1 on a crease, 2 a
/// corner. Neighbours of vertex i are dst[start[i]..start[i + 1]] with weights w. `order` lists the vertices
/// colour by colour, colour c being order[colour[c]..colour[c + 1]].
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn quad_positions(
    py: Python<'_>,
    v: PyReadonlyArray2<'_, f64>,
    n: PyReadonlyArray2<'_, f64>,
    q: PyReadonlyArray2<'_, f64>,
    mut o: PyReadwriteArray2<'_, f64>,
    s: PyReadonlyArray1<'_, f64>,
    kind: PyReadonlyArray1<'_, u8>,
    start: PyReadonlyArray1<'_, i64>,
    dst: PyReadonlyArray1<'_, i64>,
    w: PyReadonlyArray1<'_, f64>,
    order: PyReadonlyArray1<'_, i64>,
    colour: PyReadonlyArray1<'_, i64>,
    iters: usize,
) -> PyResult<()> {
    guard("quad_positions", || {
        let bad = |m: &str| PyValueError::new_err(format!("quad_positions: {m}"));
        let m = v.as_array().nrows();
        let (vv, nn, qq) = (
            rows(v.as_array(), m, "vertices")?,
            rows(n.as_array(), m, "normals")?,
            rows(q.as_array(), m, "directions")?,
        );
        let mut oo = rows(o.as_array(), m, "positions")?;
        let (s, kind, w) = (s.as_slice()?, kind.as_slice()?, w.as_slice()?);
        let (start, dst) = (start.as_slice()?, dst.as_slice()?);
        let (order, colour) = (order.as_slice()?, colour.as_slice()?);
        if s.len() != m || kind.len() != m || start.len() != m + 1 || w.len() != dst.len() {
            return Err(bad("array lengths differ"));
        }
        let runs = |a: &[i64], end: usize| {
            a.first() == Some(&0)
                && a.last() == Some(&(end as i64))
                && a.windows(2).all(|p| p[0] <= p[1])
        };
        if !runs(start, dst.len()) || !runs(colour, order.len()) {
            return Err(bad("offsets must rise from 0 to the end"));
        }
        if dst.iter().chain(order).any(|&i| i < 0 || i as usize >= m) {
            return Err(bad("a vertex is out of range"));
        }
        let f = Field {
            v: &vv,
            n: &nn,
            q: &qq,
            s,
            kind,
            start,
            dst,
            w,
        };
        py.detach(|| {
            let mut fresh: Vec<P3> = Vec::new();
            for _ in 0..iters {
                for c in colour.windows(2) {
                    let ids = &order[c[0] as usize..c[1] as usize];
                    ids.par_iter()
                        .with_min_len(256)
                        .map(|&i| f.update(i as usize, &oo))
                        .collect_into_vec(&mut fresh);
                    for (&i, p) in ids.iter().zip(&fresh) {
                        oo[i as usize] = *p;
                    }
                }
            }
        });
        for (mut r, p) in o.as_array_mut().rows_mut().into_iter().zip(&oo) {
            for k in 0..3 {
                r[k] = p[k];
            }
        }
        Ok(())
    })
}
