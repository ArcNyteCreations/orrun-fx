// SPDX-License-Identifier: GPL-3.0-or-later
//! LOD kernels for huge streamed results (docs/NATIVE_CORE.md "Streamed results"):
//!
//! - `lod_select`: the level per chunk for one camera, with the budget's binary search (`PointLOD.select`).
//!   Far chunks are judged in blocks: a tree over chunk ranges keeps the largest "top level error in pixels"
//!   under it, so every block whose worst chunk already takes its coarsest level is counted in one step.
//!   That is exact (a chunk takes its top level exactly when that error is under the bound), so the result
//!   is the numpy twin's, bit for bit, at a cost that grows with what is near the camera, not with the scene.
//! - `mesh_levels`: the vertex clustering loop of `meshstream.bucket_levels` (cluster ids per octree depth,
//!   drop collapsed triangles, one copy per chunk, mean corners, the error per chunk).
//! - `unique_pairs`: each (a, b) pair once as (min, max), sorted (the viewport's edge list).
//!
//! Every float is summed and compared in the twin's order, so both give the same bits (tests/core/test_native_lod.py).

use crate::guard;
use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

#[inline]
fn np_max64(a: f64, b: f64) -> f64 {
    if a.is_nan() || a >= b {
        a
    } else {
        b
    }
}

fn slice1<'a, T: numpy::Element>(a: &'a PyReadonlyArray1<'_, T>, what: &str) -> PyResult<&'a [T]> {
    a.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{what} must be contiguous")))
}

fn slice2<'a, T: numpy::Element>(a: &'a PyReadonlyArray2<'_, T>, what: &str) -> PyResult<&'a [T]> {
    a.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{what} must be C-contiguous")))
}

// -- select ----------------------------------------------------------------------------------------------
const BLOCK: usize = 32; // chunks per tree leaf

struct Sel<'a> {
    err: &'a [f64], // (levels, k) max error per level and chunk
    nodes: &'a [i64],
    levels: usize,
    k: usize,
    ppu: f64,
    dist: Vec<f64>,
    vis: Vec<bool>,
    // tree over blocks of chunks: per tree node, the largest top-level pixel error (NaN wins) and the node
    // count of its visible chunks at their top level; leaves are blocks (heap layout, size 2 * leaves)
    tmax: Vec<f64>,
    tcount: Vec<i64>,
    leaves: usize,
}

impl Sel<'_> {
    #[inline]
    fn px(&self, l: usize, c: usize) -> f64 {
        self.err[l * self.k + c] * self.ppu / self.dist[c]
    }

    /// numpy twin's pick for one chunk: the coarsest level whose error is under tau, else 0; -1 when hidden
    #[inline]
    fn level(&self, c: usize, tau: f64) -> i64 {
        if !self.vis[c] {
            return -1;
        }
        for l in (0..self.levels).rev() {
            if self.px(l, c) <= tau {
                return l as i64;
            }
        }
        0
    }

    fn block_total(&self, b: usize, tau: f64) -> i64 {
        let (a, e) = (b * BLOCK, ((b + 1) * BLOCK).min(self.k));
        let mut s = 0i64;
        for c in a..e {
            let l = self.level(c, tau);
            if l >= 0 {
                s += self.nodes[l as usize * self.k + c];
            }
        }
        s
    }

    fn total_at(&self, i: usize, tau: f64) -> i64 {
        if self.tmax[i] <= tau {
            return self.tcount[i]; // every chunk below takes its top level
        }
        if i >= self.leaves {
            let b = i - self.leaves;
            return if b * BLOCK < self.k {
                self.block_total(b, tau)
            } else {
                0
            };
        }
        if i < self.leaves >> 4 {
            // a big subtree: both halves on the pool
            let (a, b) = rayon::join(
                || self.total_at(2 * i, tau),
                || self.total_at(2 * i + 1, tau),
            );
            return a + b;
        }
        self.total_at(2 * i, tau) + self.total_at(2 * i + 1, tau)
    }

    fn total(&self, tau: f64) -> i64 {
        if self.k == 0 {
            return 0;
        }
        self.total_at(1, tau)
    }

    fn pick(&self, tau: f64) -> Vec<i64> {
        (0..self.k)
            .into_par_iter()
            .map(|c| self.level(c, tau))
            .collect()
    }
}

/// (level per chunk, tau): `PointLOD.select` for one view. `max_error`, `nodes`: (levels, k); `lo`, `hi`:
/// (k, 3) chunk boxes; `ppu` = pixels per unit at distance 1; `budget` < 0 means none; `visible` (k,) bool.
#[pyfunction]
#[pyo3(signature = (max_error, nodes, lo, hi, eye, ppu, max_error_px, budget, visible=None))]
#[allow(clippy::too_many_arguments)]
pub fn lod_select<'py>(
    py: Python<'py>,
    max_error: PyReadonlyArray2<'py, f64>,
    nodes: PyReadonlyArray2<'py, i64>,
    lo: PyReadonlyArray2<'py, f64>,
    hi: PyReadonlyArray2<'py, f64>,
    eye: [f64; 3],
    ppu: f64,
    max_error_px: f64,
    budget: i64,
    visible: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, f64)> {
    guard("lod_select", || {
        let levels = max_error.shape()[0];
        let k = max_error.shape()[1];
        if nodes.shape() != [levels, k]
            || lo.shape() != [k, 3]
            || hi.shape() != [k, 3]
            || levels == 0
        {
            return Err(PyValueError::new_err(
                "max_error and nodes must be (levels, k), lo and hi (k, 3)",
            ));
        }
        let err = slice2(&max_error, "max_error")?;
        let nd = slice2(&nodes, "nodes")?;
        let lo = slice2(&lo, "lo")?;
        let hi = slice2(&hi, "hi")?;
        let vis: Vec<bool> = match &visible {
            Some(v) => {
                let s = slice1(v, "visible")?;
                if s.len() != k {
                    return Err(PyValueError::new_err("visible needs one flag per chunk"));
                }
                s.to_vec()
            }
            None => vec![true; k],
        };
        let (lvl, tau) = py.detach(|| {
            let dist: Vec<f64> = (0..k)
                .into_par_iter()
                .map(|c| {
                    let mut s = 0.0f64;
                    for d in 0..3 {
                        let a = lo[c * 3 + d] - eye[d];
                        let b = eye[d] - hi[c * 3 + d];
                        let x = np_max64(np_max64(a, b), 0.0);
                        s = if d == 0 { x * x } else { s + x * x };
                    }
                    np_max64(s.sqrt(), 1e-6)
                })
                .collect();
            let nblocks = k.div_ceil(BLOCK).max(1);
            let leaves = nblocks.next_power_of_two();
            let mut sel = Sel {
                err,
                nodes: nd,
                levels,
                k,
                ppu,
                dist,
                vis,
                tmax: vec![f64::NEG_INFINITY; 2 * leaves],
                tcount: vec![0; 2 * leaves],
                leaves,
            };
            let top = levels - 1;
            let per_block: Vec<(f64, i64)> = (0..nblocks)
                .into_par_iter()
                .map(|b| {
                    let (mut m, mut s) = (f64::NEG_INFINITY, 0i64);
                    for c in b * BLOCK..((b + 1) * BLOCK).min(k) {
                        if !sel.vis[c] {
                            continue; // hidden: level -1 whatever tau is, no nodes
                        }
                        m = np_max64(sel.px(top, c), m);
                        s += sel.nodes[top * k + c];
                    }
                    (m, s)
                })
                .collect();
            for (b, (m, s)) in per_block.into_iter().enumerate() {
                sel.tmax[leaves + b] = m;
                sel.tcount[leaves + b] = s;
            }
            for i in (1..leaves).rev() {
                sel.tmax[i] = np_max64(sel.tmax[2 * i], sel.tmax[2 * i + 1]);
                sel.tcount[i] = sel.tcount[2 * i] + sel.tcount[2 * i + 1];
            }
            let mut tau = max_error_px;
            if budget >= 0 && sel.total(tau) > budget {
                let (mut lo_t, mut hi_t) = (tau, tau);
                while sel.total(hi_t) > budget && hi_t < 1e12 {
                    hi_t *= 4.0;
                }
                for _ in 0..40 {
                    let mid = (lo_t * hi_t).sqrt();
                    if sel.total(mid) > budget {
                        lo_t = mid;
                    } else {
                        hi_t = mid;
                    }
                    if hi_t / lo_t < 1.01 {
                        break;
                    }
                }
                tau = hi_t;
            }
            (sel.pick(tau), tau)
        });
        Ok((Array1::from_vec(lvl).into_pyarray(py), tau))
    })
}

// -- mesh clustering -------------------------------------------------------------------------------------
type MeshLevels<'py> = (
    Vec<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray1<i64>>)>,
    Bound<'py, PyArray2<f64>>,
);

/// The coarse levels of one mesh bucket (`meshstream.bucket_levels` after the corner points are sorted):
/// `sc` the corner points' Morton codes sorted, `so` their sort order, `inv` (m, 3) each triangle's corner
/// points (rows of `pu`), `pu` (nu, 3) f64 positions, triangles in chunks of `chunk`. Returns the levels
/// after level 0 as (corners (t, 3, 3) f32, chunk of each) and the errors (levels, k) from level 0 on.
#[pyfunction]
pub fn mesh_levels<'py>(
    py: Python<'py>,
    sc: PyReadonlyArray1<'py, u64>,
    so: PyReadonlyArray1<'py, i64>,
    inv: PyReadonlyArray2<'py, i64>,
    pu: PyReadonlyArray2<'py, f64>,
    chunk: usize,
    depth: u32,
) -> PyResult<MeshLevels<'py>> {
    guard("mesh_levels", || {
        let sc = slice1(&sc, "sc")?;
        let so = slice1(&so, "so")?;
        let inv = slice2(&inv, "inv")?;
        let pu = slice2(&pu, "pu")?;
        let nu = sc.len();
        let m = inv.len() / 3;
        if so.len() != nu
            || pu.len() != nu * 3
            || chunk == 0
            || m == 0
            || depth == 0
            || 3 * depth > 63
        {
            return Err(PyValueError::new_err(
                "mesh_levels: sc, so and pu need one row per corner point",
            ));
        }
        if so.iter().any(|&i| i < 0 || i as usize >= nu)
            || inv.iter().any(|&i| i < 0 || i as usize >= nu)
        {
            return Err(PyValueError::new_err(
                "mesh_levels: an index is outside the corner points",
            ));
        }
        let k = m.div_ceil(chunk);
        let (levels, errors) = py.detach(|| {
            let mut out: Vec<(Vec<f32>, Vec<i64>)> = Vec::new();
            let mut errors: Vec<Vec<f64>> = vec![vec![0.0; k]];
            let mut last = m;
            let mut last_clusters = nu;
            let mut cid = vec![0i64; nu];
            for d in (0..depth).rev() {
                let shift = 3 * (depth - d);
                let mut ncl = 0usize;
                let mut run = -1i64;
                for i in 0..nu {
                    if i == 0 || (sc[i] >> shift) != (sc[i - 1] >> shift) {
                        ncl += 1;
                        run += 1;
                    }
                    cid[so[i] as usize] = run;
                }
                if ncl == last_clusters && d != 0 {
                    continue;
                }
                last_clusters = ncl;
                let cid_ref = &cid;
                // per chunk: the triangles that keep three clusters, smallest id first (winding kept), sorted
                // and once each: the twin's np.unique over (chunk, ids)
                let per_chunk: Vec<Vec<[i64; 3]>> = (0..k)
                    .into_par_iter()
                    .map(|c| {
                        let mut v: Vec<[i64; 3]> = Vec::new();
                        for t in c * chunk..((c + 1) * chunk).min(m) {
                            let a = cid_ref[inv[t * 3] as usize];
                            let b = cid_ref[inv[t * 3 + 1] as usize];
                            let e = cid_ref[inv[t * 3 + 2] as usize];
                            if a == b || b == e || a == e {
                                continue;
                            }
                            let r = if a <= b && a <= e {
                                0
                            } else if b <= e {
                                1
                            } else {
                                2
                            };
                            let x = [a, b, e];
                            v.push([x[r], x[(r + 1) % 3], x[(r + 2) % 3]]);
                        }
                        v.sort_unstable();
                        v.dedup();
                        v
                    })
                    .collect();
                let count: usize = per_chunk.iter().map(|v| v.len()).sum();
                if count * 2 > last && count > 0 {
                    continue;
                }
                // cluster means: sums in point order (np.bincount), then / count
                let mut sum = vec![0.0f64; ncl * 3];
                let mut cnt = vec![0.0f64; ncl];
                for &c in cid.iter() {
                    cnt[c as usize] += 1.0;
                }
                for a in 0..3 {
                    for i in 0..nu {
                        sum[cid[i] as usize * 3 + a] += pu[i * 3 + a];
                    }
                }
                let mean: Vec<f64> = (0..ncl * 3).map(|j| sum[j] / cnt[j / 3]).collect();
                let moved: Vec<f64> = (0..nu)
                    .into_par_iter()
                    .map(|i| {
                        let c = cid[i] as usize;
                        let mut s = 0.0f64;
                        for a in 0..3 {
                            let x = pu[i * 3 + a] - mean[c * 3 + a];
                            s = if a == 0 { x * x } else { s + x * x };
                        }
                        s.sqrt()
                    })
                    .collect();
                let prev = errors.last().unwrap();
                let err: Vec<f64> = (0..k)
                    .into_par_iter()
                    .map(|c| {
                        let mut e = f64::NEG_INFINITY;
                        for t in c * chunk..((c + 1) * chunk).min(m) {
                            let mut r = moved[inv[t * 3] as usize];
                            r = np_max64(r, moved[inv[t * 3 + 1] as usize]);
                            r = np_max64(r, moved[inv[t * 3 + 2] as usize]);
                            e = if t == c * chunk { r } else { np_max64(e, r) };
                        }
                        np_max64(e, prev[c])
                    })
                    .collect();
                errors.push(err);
                let mut corners = Vec::with_capacity(count * 9);
                let mut ck = Vec::with_capacity(count);
                for (c, v) in per_chunk.iter().enumerate() {
                    for tri in v {
                        for &p in tri {
                            for a in 0..3 {
                                corners.push(mean[p as usize * 3 + a] as f32);
                            }
                        }
                        ck.push(c as i64);
                    }
                }
                out.push((corners, ck));
                last = count;
                if count == 0 {
                    break;
                }
            }
            (out, errors)
        });
        let mut lv = Vec::with_capacity(levels.len());
        for (corners, ck) in levels {
            let t = ck.len();
            let a = Array3::from_shape_vec((t, 3, 3), corners).expect("shape");
            lv.push((a.into_pyarray(py), Array1::from_vec(ck).into_pyarray(py)));
        }
        let nl = errors.len();
        let flat: Vec<f64> = errors.into_iter().flatten().collect();
        let e = Array2::from_shape_vec((nl, k), flat).expect("shape");
        Ok((lv, e.into_pyarray(py)))
    })
}

// -- edges -----------------------------------------------------------------------------------------------
/// Each pair (a[i], b[i]) once as (min, max), sorted by the first then the second: np.unique(np.sort(pairs,
/// axis=1), axis=0).
#[pyfunction]
pub fn unique_pairs<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<'py, i64>,
    b: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    guard("unique_pairs", || {
        let a = slice1(&a, "a")?;
        let b = slice1(&b, "b")?;
        if a.len() != b.len() {
            return Err(PyValueError::new_err("a and b need the same length"));
        }
        let v = py.detach(|| {
            let mut v: Vec<(i64, i64)> = a
                .par_iter()
                .zip(b.par_iter())
                .map(|(&x, &y)| if x <= y { (x, y) } else { (y, x) })
                .collect();
            v.par_sort_unstable();
            v.dedup();
            v
        });
        let n = v.len();
        let flat: Vec<i64> = v.into_iter().flat_map(|(x, y)| [x, y]).collect();
        Ok(Array2::from_shape_vec((n, 2), flat)
            .expect("shape")
            .into_pyarray(py))
    })
}
