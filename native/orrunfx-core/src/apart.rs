// SPDX-License-Identifier: GPL-3.0-or-later
//! Holding touching skin apart (orrunfx/character/skin_apart.py): which samples of a surface face each other close by, and
//! the normal equations of the moves that part them. Every query and every vertex is worked out alone and in a fixed
//! order, so the answers are the same on any number of threads. The GIL is released.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{count, guard};

type Found<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>);
type Blocks<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// Points sorted into cubes half as wide as the search reaches: a cube's points are `at[start[c]..start[c + 1]]`, by number.
struct Grid {
    keys: Vec<u64>,
    start: Vec<usize>,
    at: Vec<u32>,
    lo: [f64; 3],
    side: f64,
}

const SIDE: i64 = 1 << 21;
const REACH: i64 = 2; // cubes, to each side

impl Grid {
    fn cell(&self, x: &[f64]) -> [i64; 3] {
        std::array::from_fn(|k| ((x[k] - self.lo[k]) / self.side).floor() as i64)
    }

    fn key(c: [i64; 3]) -> u64 {
        ((c[0] as u64) << 42) | ((c[1] as u64) << 21) | c[2] as u64
    }

    fn new(x: &[f64], side: f64) -> Option<Grid> {
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in x.as_chunks::<3>().0 {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        if (0..3).any(|k| (hi[k] - lo[k]) / side >= (SIDE - 1 - REACH) as f64) {
            return None;
        }
        let mut g = Grid {
            keys: Vec::new(),
            start: Vec::new(),
            at: Vec::new(),
            lo,
            side,
        };
        let mut all: Vec<(u64, u32)> = x
            .par_chunks_exact(3)
            .enumerate()
            .map(|(i, p)| (Self::key(g.cell(p)), i as u32))
            .collect();
        all.par_sort_unstable();
        for (n, (k, _)) in all.iter().enumerate() {
            if g.keys.last() != Some(k) {
                g.keys.push(*k);
                g.start.push(n);
            }
        }
        g.start.push(all.len());
        g.at = all.into_iter().map(|(_, i)| i).collect();
        Some(g)
    }

    /// The points of the cubes round `c`, a run of `z` neighbours at a time (their keys are next to each other).
    fn around(&self, c: [i64; 3], mut each: impl FnMut(std::ops::Range<usize>)) {
        for dx in -REACH..=REACH {
            for dy in -REACH..=REACH {
                let (a, b) = (c[0] + dx, c[1] + dy);
                if a < 0 || b < 0 {
                    continue;
                }
                let first = Self::key([a, b, (c[2] - REACH).max(0)]);
                let last = Self::key([a, b, c[2] + REACH]);
                let i = self.keys.partition_point(|k| *k < first);
                let mut j = i;
                while j < self.keys.len() && self.keys[j] <= last {
                    j += 1;
                }
                if j > i {
                    each(self.start[i]..self.start[j]);
                }
            }
        }
    }
}

/// For each point i, up to `k` points j nearest to it among those closer than `far`, where a pair's distance is that of
/// (x_i, -turn_i) from (x_j, turn_j) in six dimensions: near in place and turned the other way. Returns (i, j), by i and
/// then from the nearest (the lower number first where two are as near).
#[pyfunction]
pub fn facing_near<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    turn: PyReadonlyArray2<'py, f64>,
    k: usize,
    far: f64,
) -> PyResult<Found<'py>> {
    guard("facing_near", || {
        let bad = |s: &str| PyValueError::new_err(format!("facing_near: {s}"));
        let n = x.as_array().nrows();
        if x.as_array().ncols() != 3 || turn.as_array().dim() != (n, 3) || n >= u32::MAX as usize {
            return Err(bad("x (n, 3) and turn (n, 3)"));
        }
        if !(far.is_finite() && far > 0.0) || !(1..=64).contains(&k) {
            return Err(bad("far must be above 0, k 1 to 64"));
        }
        let xv = x.as_slice().map_err(|_| bad("x must be contiguous"))?;
        let tv = turn
            .as_slice()
            .map_err(|_| bad("turn must be contiguous"))?;
        if xv.iter().chain(tv).any(|v| !v.is_finite()) {
            return Err(bad("points must be finite"));
        }
        let found = py.detach(|| -> Option<(Vec<i64>, Vec<i64>)> {
            let g = Grid::new(xv, far / REACH as f64)?;
            // in the cubes' order: what is near in space is near in memory
            let near: Vec<[f64; 6]> =
                g.at.par_iter()
                    .map(|&j| {
                        let q = j as usize * 3;
                        [xv[q], xv[q + 1], xv[q + 2], tv[q], tv[q + 1], tv[q + 2]]
                    })
                    .collect();
            let far2 = far * far;
            let mut got: Vec<(u32, u32, u32)> = (0..n)
                .into_par_iter()
                .chunks(4096)
                .flat_map_iter(|some| {
                    let mut out = Vec::new();
                    let mut best: Vec<(f64, u32)> = Vec::with_capacity(k + 1);
                    for i in some {
                        let p = near[i];
                        best.clear();
                        g.around(g.cell(&p[..3]), |js| {
                            for (q, &j) in near[js.clone()].iter().zip(&g.at[js]) {
                                let lim = if best.len() < k { far2 } else { best[k - 1].0 };
                                let (d0, d1, d2) = (p[0] - q[0], p[1] - q[1], p[2] - q[2]);
                                let (e0, e1, e2) = (p[3] + q[3], p[4] + q[4], p[5] + q[5]);
                                let d = d0 * d0 + d1 * d1 + d2 * d2 + (e0 * e0 + e1 * e1 + e2 * e2);
                                if d > lim
                                    || d >= far2
                                    || (best.len() == k && (d, j) >= best[k - 1])
                                {
                                    continue;
                                }
                                let at = best.partition_point(|y| *y < (d, j));
                                best.insert(at, (d, j));
                                best.truncate(k);
                            }
                        });
                        let me = g.at[i];
                        out.extend(
                            best.iter()
                                .enumerate()
                                .map(|(o, &(_, j))| (me, o as u32, j)),
                        );
                    }
                    out
                })
                .collect();
            got.par_sort_unstable();
            Some(
                got.into_iter()
                    .map(|(i, _, j)| (i as i64, j as i64))
                    .unzip(),
            )
        });
        let (a, b) = found.ok_or_else(|| bad("the points are too far apart for that distance"))?;
        Ok((a.into_pyarray(py), b.into_pyarray(py)))
    })
}

/// A^T A and A^T b of wishes on `m` vertices' moves. Wish r says: the sum over its corners c of `w[r, c]` times the move of
/// vertex `at[r, c]` (-1: one that stands still), measured along `way[r]`, should be `want[r]`; it counts `each[r]` times.
/// Returns block rows of 3 x 3 blocks (indptr (m + 1,), vertex of each block, blocks (n, 9)) and the right side (3 m,).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn wish_equations<'py>(
    py: Python<'py>,
    at: PyReadonlyArray2<'py, i64>,
    w: PyReadonlyArray2<'py, f64>,
    way: PyReadonlyArray2<'py, f64>,
    want: PyReadonlyArray1<'py, f64>,
    each: PyReadonlyArray1<'py, f64>,
    m: usize,
) -> PyResult<Blocks<'py>> {
    guard("wish_equations", || {
        let bad = |s: &str| PyValueError::new_err(format!("wish_equations: {s}"));
        let (n, c) = at.as_array().dim();
        if w.as_array().dim() != (n, c)
            || way.as_array().dim() != (n, 3)
            || want.as_array().len() != n
            || each.as_array().len() != n
            || n >= u32::MAX as usize
        {
            return Err(bad("at and w (n, c), way (n, 3), want and each (n,)"));
        }
        let slice = |_| bad("arrays must be contiguous");
        let (iv, wv) = (at.as_slice().map_err(slice)?, w.as_slice().map_err(slice)?);
        let (dv, bv) = (
            way.as_slice().map_err(slice)?,
            want.as_slice().map_err(slice)?,
        );
        let ev = each.as_slice().map_err(slice)?;
        if iv.iter().any(|&i| i < -1 || i >= m as i64) {
            return Err(bad("a vertex is out of range"));
        }
        let rows = count(&[m, 3], "wish_equations")?;
        // the (wish, corner)s of each vertex, in order
        let mut start = vec![0usize; m + 1];
        for &i in iv.iter().filter(|i| **i >= 0) {
            start[i as usize + 1] += 1;
        }
        for i in 0..m {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut mine = vec![0usize; start[m]];
        for (k, &i) in iv.iter().enumerate().filter(|(_, i)| **i >= 0) {
            mine[fill[i as usize]] = k;
            fill[i as usize] += 1;
        }
        type Row = (Vec<i64>, Vec<[f64; 9]>, [f64; 3]);
        let got: Vec<Row> = py.detach(|| {
            (0..m)
                .into_par_iter()
                .map_init(
                    || vec![u32::MAX; m],
                    |slot, i| {
                        let (mut js, mut blocks) = (Vec::<i64>::new(), Vec::<[f64; 9]>::new());
                        let mut b = [0f64; 3];
                        for &k in &mine[start[i]..start[i + 1]] {
                            let r = k / c;
                            let d = &dv[r * 3..r * 3 + 3];
                            let g = ev[r] * wv[k];
                            for x in 0..3 {
                                b[x] += g * d[x] * bv[r];
                            }
                            for o in r * c..(r + 1) * c {
                                if iv[o] < 0 {
                                    continue;
                                }
                                let s = &mut slot[iv[o] as usize];
                                if *s == u32::MAX {
                                    *s = js.len() as u32;
                                    js.push(iv[o]);
                                    blocks.push([0.0; 9]);
                                }
                                let q = &mut blocks[*s as usize];
                                let h = g * wv[o];
                                for x in 0..3 {
                                    for y in 0..3 {
                                        q[x * 3 + y] += h * d[x] * d[y];
                                    }
                                }
                            }
                        }
                        for &j in &js {
                            slot[j as usize] = u32::MAX;
                        }
                        (js, blocks, b)
                    },
                )
                .collect()
        });
        let mut ptr = Vec::with_capacity(m + 1);
        ptr.push(0i64);
        let (mut js, mut blocks, mut b) = (Vec::new(), Vec::new(), Vec::with_capacity(rows));
        for (j, q, x) in got {
            js.extend(j);
            blocks.extend(q.into_iter().flatten());
            b.extend(x);
            ptr.push(js.len() as i64);
        }
        let blocks = Array2::from_shape_vec((js.len(), 9), blocks).expect("shape");
        Ok((
            ptr.into_pyarray(py),
            js.into_pyarray(py),
            blocks.into_pyarray(py),
            b.into_pyarray(py),
        ))
    })
}
