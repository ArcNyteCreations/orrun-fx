// SPDX-License-Identifier: GPL-3.0-or-later
//! Lighter versions of a hard surface that keep its shape (orrunfx/core/copies_view.py): edges are joined to one
//! point, the least harm first, where the harm is how far the point lies from the planes of all the faces it stands
//! for (Garland and Heckbert, SIGGRAPH 97). Open edges and the lines between two colours hold their place.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{filled, guard};

type V3 = [f64; 3];
/// A quadric: a symmetric 3x3 (xx, xy, xz, yy, yz, zz), a vector, a number, and the area it was summed over.
type Q = [f64; 11];

const HOLD: f64 = 4.0; // how much more an open edge or a colour line weighs than a face of its size
const CREASE: f64 = 0.766; // cos 40 degrees: faces that meet more sharply keep normals of their own

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn unit(a: V3) -> (V3, f64) {
    let l = dot(a, a).sqrt();
    if l > 0.0 {
        ([a[0] / l, a[1] / l, a[2] / l], l)
    } else {
        ([0.0; 3], 0.0)
    }
}

fn plane(n: V3, p: V3, w: f64, area: f64) -> Q {
    let d = -dot(n, p);
    [
        w * n[0] * n[0],
        w * n[0] * n[1],
        w * n[0] * n[2],
        w * n[1] * n[1],
        w * n[1] * n[2],
        w * n[2] * n[2],
        w * n[0] * d,
        w * n[1] * d,
        w * n[2] * d,
        w * d * d,
        area,
    ]
}
fn add(a: &mut Q, b: &Q) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}
fn harm(q: &Q, p: V3) -> f64 {
    let v = p[0] * p[0] * q[0]
        + p[1] * p[1] * q[3]
        + p[2] * p[2] * q[5]
        + 2.0 * (p[0] * p[1] * q[1] + p[0] * p[2] * q[2] + p[1] * p[2] * q[4])
        + 2.0 * (p[0] * q[6] + p[1] * q[7] + p[2] * q[8])
        + q[9];
    v.max(0.0)
}
/// The point of least harm, when the planes meet well enough to say.
fn best(q: &Q) -> Option<V3> {
    let (a, b, c, d, e, f) = (q[0], q[1], q[2], q[3], q[4], q[5]);
    let det = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d);
    let size = (a + d + f) / 3.0;
    if size <= 0.0 || det.abs() < 1e-4 * size * size * size {
        return None;
    }
    let r = [-q[6], -q[7], -q[8]];
    Some([
        (r[0] * (d * f - e * e) - b * (r[1] * f - e * r[2]) + c * (r[1] * e - d * r[2])) / det,
        (a * (r[1] * f - e * r[2]) - r[0] * (b * f - c * e) + c * (b * r[2] - r[1] * c)) / det,
        (a * (d * r[2] - r[1] * e) - b * (b * r[2] - r[1] * c) + r[0] * (b * e - c * d)) / det,
    ])
}

struct Join {
    cost: f64,
    a: u32,
    b: u32,
    turn: u32, // the sum of both ends' turns when this was reckoned: an older one is stale
    at: V3,
}
impl PartialEq for Join {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Join {}
impl PartialOrd for Join {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Join {
    fn cmp(&self, o: &Self) -> Ordering {
        // the heap gives its largest first: the least harm; ties by the points, so that every run is the same
        o.cost
            .total_cmp(&self.cost)
            .then(o.a.cmp(&self.a))
            .then(o.b.cmp(&self.b))
            .then(o.turn.cmp(&self.turn))
    }
}

pub(crate) struct Level {
    pub points: Vec<V3>,
    pub tris: Vec<[i64; 3]>,
    pub own: Vec<i64>,
    pub off: f64, // about how far its surface strays from the first one's, m
}

struct Work {
    p: Vec<V3>,
    q: Vec<Q>,
    turn: Vec<u32>,
    t: Vec<[u32; 3]>,
    live: Vec<bool>,
    of: Vec<Vec<u32>>, // the faces at each point
    left: usize,
    heap: BinaryHeap<Join>,
}

impl Work {
    fn face(&self, t: [u32; 3]) -> V3 {
        let (a, b, c) = (
            self.p[t[0] as usize],
            self.p[t[1] as usize],
            self.p[t[2] as usize],
        );
        cross(sub(b, a), sub(c, a))
    }

    fn offer(&mut self, a: u32, b: u32) {
        let (a, b) = (a.min(b), a.max(b));
        let (i, j) = (a as usize, b as usize);
        let mut q = self.q[i];
        add(&mut q, &self.q[j]);
        let (pa, pb) = (self.p[i], self.p[j]);
        let mid = [0, 1, 2].map(|k| 0.5 * (pa[k] + pb[k]));
        let long = dot(sub(pa, pb), sub(pa, pb));
        let mut at = pa;
        let mut cost = f64::INFINITY;
        // (a point far from the edge is the planes' nearly parallel answer, not a corner)
        let free = best(&q).filter(|x| dot(sub(*x, mid), sub(*x, mid)) <= 4.0 * long);
        for x in [Some(pa), Some(pb), Some(mid), free].into_iter().flatten() {
            let h = harm(&q, x);
            if h < cost {
                (cost, at) = (h, x);
            }
        }
        cost += 1e-9 * q[10] * long; // flat parts: short edges first
        let turn = self.turn[i].wrapping_add(self.turn[j]);
        self.heap.push(Join {
            cost,
            a,
            b,
            turn,
            at,
        });
    }

    /// Whether a face would turn over, or turn into a sliver, if `v` moved to `to`; faces with `other` go away.
    fn folds(&self, v: u32, other: u32, to: V3) -> bool {
        for &f in &self.of[v as usize] {
            let t = self.t[f as usize];
            if !self.live[f as usize] || t.contains(&other) {
                continue;
            }
            let k = if t[0] == v {
                0
            } else if t[1] == v {
                1
            } else {
                2
            };
            let (x, y) = (
                self.p[t[(k + 1) % 3] as usize],
                self.p[t[(k + 2) % 3] as usize],
            );
            let was = cross(sub(x, self.p[v as usize]), sub(y, self.p[v as usize]));
            let now = cross(sub(x, to), sub(y, to));
            let (was, a0) = unit(was);
            let (n, a1) = unit(now);
            if a0 > 0.0 && dot(was, n) < 0.2 {
                return true;
            }
            let long = dot(sub(x, y), sub(x, y))
                .max(dot(sub(x, to), sub(x, to)))
                .max(dot(sub(y, to), sub(y, to)));
            if a1 < 0.01 * long && a1 < 0.5 * a0 {
                return true;
            }
        }
        false
    }

    fn join(&mut self, j: &Join) {
        let (a, b) = (j.a as usize, j.b as usize);
        self.p[a] = j.at;
        let qb = self.q[b];
        add(&mut self.q[a], &qb);
        self.turn[a] = self.turn[a].wrapping_add(1);
        self.turn[b] = self.turn[b].wrapping_add(1);
        let moved = std::mem::take(&mut self.of[b]);
        let mut at = std::mem::take(&mut self.of[a]);
        for f in moved {
            if !self.live[f as usize] {
                continue;
            }
            let t = &mut self.t[f as usize];
            if t.contains(&j.a) {
                self.live[f as usize] = false;
                self.left -= 1;
                continue;
            }
            for v in t.iter_mut() {
                if *v == j.b {
                    *v = j.a;
                }
            }
            at.push(f);
        }
        at.retain(|&f| self.live[f as usize]);
        // two faces on the same three points: one is enough, also for the two sides of a plate gone flat
        let mut seen: Vec<([u32; 3], u32)> = at
            .iter()
            .map(|&f| {
                let mut s = self.t[f as usize];
                s.sort_unstable();
                (s, f)
            })
            .collect();
        seen.sort_unstable();
        for w in 0..seen.len().saturating_sub(1) {
            let (x, y) = (seen[w], seen[w + 1]);
            if x.0 == y.0 && self.live[x.1 as usize] && self.live[y.1 as usize] {
                self.live[y.1 as usize] = false;
                self.left -= 1;
            }
        }
        at.retain(|&f| self.live[f as usize]);
        let mut near: Vec<u32> = at
            .iter()
            .flat_map(|&f| self.t[f as usize])
            .filter(|&v| v != j.a)
            .collect();
        near.sort_unstable();
        near.dedup();
        self.of[a] = at;
        for v in near {
            self.offer(j.a, v);
        }
    }

    /// The surface as it is now, its points parted where faces meet sharply.
    fn level(&self, off: f64) -> Level {
        let n = self.t.len();
        let faces: Vec<usize> = (0..n).filter(|&f| self.live[f]).collect();
        let unit_n: Vec<V3> = (0..n)
            .map(|f| {
                if self.live[f] {
                    unit(self.face(self.t[f])).0
                } else {
                    [0.0; 3]
                }
            })
            .collect();
        let mut out = Level {
            points: Vec::new(),
            tris: vec![[0; 3]; faces.len()],
            own: faces.iter().map(|&f| f as i64).collect(),
            off,
        };
        let mut place = vec![0u32; n];
        for (i, &f) in faces.iter().enumerate() {
            place[f] = i as u32;
        }
        for v in 0..self.p.len() {
            let mut todo: Vec<u32> = self.of[v]
                .iter()
                .copied()
                .filter(|&f| self.live[f as usize])
                .collect();
            while let Some(first) = todo.pop() {
                let mut group = vec![first];
                let mut k = 0;
                while k < group.len() {
                    let f = group[k];
                    let t = self.t[f as usize];
                    let mut i = 0;
                    while i < todo.len() {
                        let u = self.t[todo[i] as usize];
                        let share = t.iter().any(|x| *x as usize != v && u.contains(x));
                        if share && dot(unit_n[f as usize], unit_n[todo[i] as usize]) > CREASE {
                            group.push(todo.swap_remove(i));
                        } else {
                            i += 1;
                        }
                    }
                    k += 1;
                }
                let at = out.points.len() as i64;
                out.points.push(self.p[v]);
                for f in group {
                    let t = self.t[f as usize];
                    for c in 0..3 {
                        if t[c] as usize == v {
                            out.tris[place[f as usize] as usize][c] = at;
                        }
                    }
                }
            }
        }
        out
    }
}

pub(crate) fn levels(
    p: Vec<V3>,
    t: Vec<[u32; 3]>,
    label: &[i64],
    counts: &[usize],
) -> PyResult<Vec<Level>> {
    let (np, nt) = (p.len(), t.len());
    let mut w = Work {
        q: filled(np, [0.0; 11], "simplify")?,
        turn: filled(np, 0u32, "simplify")?,
        live: filled(nt, true, "simplify")?,
        of: filled(np, Vec::new(), "simplify")?,
        left: nt,
        heap: BinaryHeap::new(),
        p,
        t,
    };
    let mut edges: Vec<(u32, u32, u32)> = Vec::new();
    edges
        .try_reserve_exact(3 * nt)
        .map_err(|_| PyValueError::new_err("simplify: out of memory"))?;
    for f in 0..nt {
        let t = w.t[f];
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            w.live[f] = false;
            w.left -= 1;
            continue;
        }
        let (n, twice) = unit(w.face(t));
        let q = plane(n, w.p[t[0] as usize], 0.5 * twice, 0.5 * twice);
        for k in 0..3 {
            add(&mut w.q[t[k] as usize], &q);
            w.of[t[k] as usize].push(f as u32);
            let (a, b) = (t[k], t[(k + 1) % 3]);
            edges.push((a.min(b), a.max(b), f as u32));
        }
    }
    edges.sort_unstable();
    let mut i = 0;
    while i < edges.len() {
        let mut j = i + 1;
        while j < edges.len() && edges[j].0 == edges[i].0 && edges[j].1 == edges[i].1 {
            j += 1;
        }
        let (a, b, f) = edges[i];
        if j - i == 1
            || edges[i + 1..j]
                .iter()
                .any(|e| label[e.2 as usize] != label[f as usize])
        {
            // a wall along the edge, square to its face
            let (pa, pb) = (w.p[a as usize], w.p[b as usize]);
            let (along, long) = unit(sub(pb, pa));
            for e in &edges[i..j] {
                let (n, _) = unit(w.face(w.t[e.2 as usize]));
                let (side, _) = unit(cross(along, n));
                let q = plane(side, pa, HOLD * long * long, 0.0);
                add(&mut w.q[a as usize], &q);
                add(&mut w.q[b as usize], &q);
            }
        }
        i = j;
    }
    edges.dedup_by_key(|e| (e.0, e.1));
    for (a, b, _) in edges {
        w.offer(a, b);
    }
    let mut out = Vec::new();
    let mut off: f64 = 0.0;
    for &most in counts {
        while w.left > most {
            let Some(j) = w.heap.pop() else { break };
            let (a, b) = (j.a as usize, j.b as usize);
            if w.of[a].is_empty()
                || w.of[b].is_empty()
                || j.turn != w.turn[a].wrapping_add(w.turn[b])
            {
                continue;
            }
            if w.folds(j.a, j.b, j.at) || w.folds(j.b, j.a, j.at) {
                continue;
            }
            let mut q = w.q[a];
            add(&mut q, &w.q[b]);
            if q[10] > 0.0 {
                off = off.max((harm(&q, j.at) / q[10]).sqrt());
            }
            w.join(&j);
        }
        out.push(w.level(off));
    }
    Ok(out)
}

type LevelOut<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray1<i64>>,
    f64,
);

/// Versions of a surface with at most `counts` triangles each (finest first): (points, triangles, the triangle each
/// was, about how far it strays from the first). Points must be welded; `label`: a number a triangle, whose borders stay.
#[pyfunction]
pub fn simplify<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'_, f64>,
    tris: PyReadonlyArray2<'_, i64>,
    label: PyReadonlyArray1<'_, i64>,
    counts: Vec<usize>,
) -> PyResult<Vec<LevelOut<'py>>> {
    guard("simplify", || {
        let (p, t) = (points.as_array(), tris.as_array());
        if p.ncols() != 3 || t.ncols() != 3 || label.len()? != t.nrows() {
            return Err(PyValueError::new_err(
                "simplify: points (n, 3), triangles (m, 3) and m labels",
            ));
        }
        if p.nrows() >= u32::MAX as usize || t.nrows() >= (u32::MAX / 3) as usize {
            return Err(PyValueError::new_err(
                "simplify: too many points or triangles",
            ));
        }
        if p.iter().any(|x| !x.is_finite()) || t.iter().any(|&i| i < 0 || i as usize >= p.nrows()) {
            return Err(PyValueError::new_err(
                "simplify: a point is not finite or a triangle names no point",
            ));
        }
        let p: Vec<V3> = p.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
        let t: Vec<[u32; 3]> = t
            .rows()
            .into_iter()
            .map(|r| [r[0] as u32, r[1] as u32, r[2] as u32])
            .collect();
        let label: Vec<i64> = label.as_array().iter().copied().collect();
        let made = py.detach(|| levels(p, t, &label, &counts))?;
        Ok(made
            .into_iter()
            .map(|l| {
                let p = Array2::from_shape_fn((l.points.len(), 3), |(i, k)| l.points[i][k]);
                let t = Array2::from_shape_fn((l.tris.len(), 3), |(i, k)| l.tris[i][k]);
                (
                    p.into_pyarray(py),
                    t.into_pyarray(py),
                    l.own.into_pyarray(py),
                    l.off,
                )
            })
            .collect())
    })
}
