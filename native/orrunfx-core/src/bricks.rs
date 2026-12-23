// SPDX-License-Identifier: GPL-3.0-or-later
//! The unified field's brick build (orrunfx/unified/bricks.py `BrickStore.from_distance`), natively.
//!
//! Same algorithm, same order, same bits as the numpy twin when both sample the same distance: a dense grid
//! of top-level bricks, then per level (top down) a cheap cull on brick centres, the 8^3 corners of every
//! candidate quantised to the u8 band, the bricks with a corner within `keep` cells kept, sorted by Morton key,
//! and their 8 children the next level's candidates (sorted x, y, z, as np.unique sorts them). The distance
//! is a field program (sdf.rs) evaluated in the twin's batches, because the recipe's culling depends on the
//! batch it is handed. No (n, 512, 3) temporaries live longer than one batch, and the GIL is released.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use rayon::prelude::*;

use std::sync::Arc;

use numpy::PyReadonlyArray2;

use crate::mesh::Mesh;
use crate::sdf::Program;
use crate::{count, guard};

pub const BRICK: i64 = 8;
pub const MAX_COORD: i64 = 1 << 21;

/// numpy `_spread`: the 21 low bits of v, two zero bits between each.
#[inline]
pub fn spread(v: u64) -> u64 {
    let mut v = v & 0x1F_FFFF;
    v = (v | (v << 32)) & 0x1F_0000_0000_FFFF;
    v = (v | (v << 16)) & 0x1F_0000_FF00_00FF;
    v = (v | (v << 8)) & 0x100F_00F0_0F00_F00F;
    v = (v | (v << 4)) & 0x10C3_0C30_C30C_30C3;
    (v | (v << 2)) & 0x1249_2492_4924_9249
}

/// 63-bit Morton key of a brick coord (bricks.morton).
#[inline]
pub fn morton(c: [i64; 3]) -> u64 {
    spread(c[0] as u64) | (spread(c[1] as u64) << 1) | (spread(c[2] as u64) << 2)
}

/// The u8 band value of a distance (BrickStore.quantise): round half to even, like np.round.
#[inline]
pub fn quantise(d: f64, scale: f64) -> u8 {
    let t = (d / scale).clamp(-1.0, 1.0);
    ((t + 1.0) * 127.5).round_ties_even() as u8
}

pub struct Built {
    pub coord: Vec<[i64; 3]>,
    pub sdf: Vec<u8>,
}

pub struct Params {
    pub origin: [f64; 3],
    pub cell: f64,
    pub levels: usize,
    pub band: f64,
    pub lipschitz: f64,
    pub keep: f64,
    pub cull: bool,
    pub dense_top: bool,
    pub b0: [i64; 3],
    pub b1: [i64; 3],
    pub batch: usize,
}

pub(crate) fn eval_batched(prog: &Program, p: &[[f64; 3]], batch: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(p.len());
    for s in p.chunks(batch.max(1)) {
        out.extend(prog.eval(s));
    }
    out
}

pub(crate) type MeshArgs<'py> =
    Option<Vec<(PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, i64>)>>;

/// Welded meshes (points (n, 3) float64, triangles (m, 3) int64) as distance fields, BVHs built without the GIL.
pub(crate) fn take_meshes(py: Python<'_>, meshes: MeshArgs<'_>) -> PyResult<Vec<Arc<Mesh>>> {
    let mut out = Vec::new();
    for (v, t) in meshes.unwrap_or_default() {
        let (v, t) = (v.as_array(), t.as_array());
        if v.ncols() != 3 || t.ncols() != 3 {
            return Err(PyValueError::new_err(
                "mesh: points and triangles need 3 columns",
            ));
        }
        let vv: Vec<[f64; 3]> = v.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
        let mut tt = Vec::with_capacity(t.nrows());
        for r in t.rows() {
            let mut x = [0u32; 3];
            for k in 0..3 {
                x[k] = u32::try_from(r[k])
                    .map_err(|_| PyValueError::new_err("mesh: bad triangle index"))?;
            }
            tt.push(x);
        }
        let m = py
            .detach(|| Mesh::new(vv, tt))
            .map_err(PyValueError::new_err)?;
        out.push(Arc::new(m));
    }
    Ok(out)
}

/// Every level, finest first (index 0), each sorted by Morton key.
pub fn build(prog: &Program, a: &Params) -> Result<Vec<Built>, String> {
    if a.levels == 0 || a.levels > 21 {
        return Err("brick_build: levels must be 1..21".into());
    }
    for k in 0..3 {
        if a.b0[k] < 0 || a.b1[k] < a.b0[k] || a.b1[k] >= MAX_COORD >> (a.levels - 1) {
            return Err("brick_build: the top grid is out of range".into());
        }
    }
    let top = a.levels - 1;
    // the dense top grid, x slowest (np.meshgrid(..., indexing="ij").reshape(-1, 3))
    let mut cand: Vec<[i64; 3]> = Vec::new();
    let n_top = (0..3)
        .map(|k| (a.b1[k] - a.b0[k] + 1) as u128)
        .product::<u128>();
    if n_top > 1 << 26 {
        return Err("brick_build: the top grid is too large".into());
    }
    for x in a.b0[0]..=a.b1[0] {
        for y in a.b0[1]..=a.b1[1] {
            for z in a.b0[2]..=a.b1[2] {
                cand.push([x, y, z]);
            }
        }
    }
    let mut built: Vec<Option<Built>> = (0..a.levels).map(|_| None).collect();
    for lv in (0..=top).rev() {
        let cl = a.cell * (1u64 << lv) as f64;
        let sparse = lv < top || !a.dense_top;
        if a.cull && sparse && !cand.is_empty() {
            let side = 8.0 * cl;
            let ctr: Vec<[f64; 3]> = cand
                .iter()
                .map(|c| {
                    [
                        a.origin[0] + (c[0] as f64 + 0.5) * side,
                        a.origin[1] + (c[1] as f64 + 0.5) * side,
                        a.origin[2] + (c[2] as f64 + 0.5) * side,
                    ]
                })
                .collect();
            let dc = eval_batched(prog, &ctr, a.batch);
            let reach = a.lipschitz * (3f64.sqrt() * 0.5 * 8.0 * cl + a.keep * cl);
            cand = cand
                .into_iter()
                .zip(dc)
                .filter(|(_, d)| d.abs() <= reach)
                .map(|(c, _)| c)
                .collect();
        }
        let per = (a.batch / 512).max(1);
        let scale = a.band * cl;
        let keep_d = a.keep * cl;
        let mut sdf: Vec<u8> = Vec::new();
        let n_sdf = cand
            .len()
            .checked_mul(512)
            .ok_or("brick_build: too many bricks")?;
        sdf.try_reserve_exact(n_sdf)
            .map_err(|_| format!("brick_build: can't allocate {n_sdf} bytes"))?;
        sdf.resize(n_sdf, 0);
        let mut kept = vec![true; cand.len()];
        let mut pts: Vec<[f64; 3]> = Vec::with_capacity(per.min(cand.len()) * 512);
        for (bi, chunk) in cand.chunks(per).enumerate() {
            pts.clear();
            for c in chunk {
                for z in 0..8i64 {
                    for y in 0..8i64 {
                        for x in 0..8i64 {
                            pts.push([
                                a.origin[0] + ((c[0] * BRICK + x) as f64) * cl,
                                a.origin[1] + ((c[1] * BRICK + y) as f64) * cl,
                                a.origin[2] + ((c[2] * BRICK + z) as f64) * cl,
                            ]);
                        }
                    }
                }
            }
            let d = prog.eval(&pts);
            let s0 = bi * per;
            for (j, row) in d.chunks(512).enumerate() {
                let out = &mut sdf[(s0 + j) * 512..(s0 + j + 1) * 512];
                let mut mn = f64::INFINITY;
                for (o, &v) in out.iter_mut().zip(row) {
                    *o = quantise(v, scale);
                    // np.abs(d).min(1): a NaN wins the min
                    let av = v.abs();
                    mn = if mn.is_nan() || av.is_nan() {
                        f64::NAN
                    } else {
                        mn.min(av)
                    };
                }
                if sparse {
                    kept[s0 + j] = mn <= keep_d;
                }
            }
        }
        let mut rows: Vec<(u64, [i64; 3], usize)> = cand
            .iter()
            .enumerate()
            .filter(|(i, _)| kept[*i])
            .map(|(i, c)| (morton(*c), *c, i))
            .collect();
        rows.sort_by_key(|r| r.0);
        let mut lsdf = Vec::with_capacity(rows.len() * 512);
        for r in &rows {
            lsdf.extend_from_slice(&sdf[r.2 * 512..r.2 * 512 + 512]);
        }
        let kept_c: Vec<[i64; 3]> = rows.iter().map(|r| r.1).collect();
        if lv > 0 {
            let mut kids: Vec<[i64; 3]> = Vec::with_capacity(kept_c.len() * 8);
            for c in &kept_c {
                for (dx, dy, dz) in [
                    (0, 0, 0),
                    (1, 0, 0),
                    (0, 1, 0),
                    (1, 1, 0),
                    (0, 0, 1),
                    (1, 0, 1),
                    (0, 1, 1),
                    (1, 1, 1),
                ] {
                    kids.push([c[0] * 2 + dx, c[1] * 2 + dy, c[2] * 2 + dz]);
                }
            }
            kids.sort_unstable();
            kids.dedup();
            cand = kids;
        }
        built[lv] = Some(Built {
            coord: kept_c,
            sdf: lsdf,
        });
    }
    Ok(built
        .into_iter()
        .map(|b| b.expect("every level built"))
        .collect())
}

/// `BrickStore.from_distance` for a field program: a list of (coord int32 (n, 3), sdf uint8 (n, 512)), finest
/// level first. numpy twin: the same method sampling the program through `sdf_eval` (same bits).
#[pyfunction]
#[pyo3(signature = (program, origin, cell, levels, band, lipschitz, keep, cull, dense_top, b0, b1, batch, meshes=None))]
#[allow(clippy::too_many_arguments)]
pub fn brick_build<'py>(
    py: Python<'py>,
    program: &str,
    origin: [f64; 3],
    cell: f64,
    levels: usize,
    band: f64,
    lipschitz: f64,
    keep: f64,
    cull: bool,
    dense_top: bool,
    b0: [i64; 3],
    b1: [i64; 3],
    batch: usize,
    meshes: Option<Vec<(PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, i64>)>>,
) -> PyResult<Bound<'py, PyList>> {
    guard("brick_build", || {
        let ms = take_meshes(py, meshes)?;
        let prog = Program::parse(program, &ms).map_err(PyValueError::new_err)?;
        if !(cell > 0.0 && cell.is_finite() && band > 0.0) {
            return Err(PyValueError::new_err(
                "brick_build: cell and band must be positive",
            ));
        }
        let a = Params {
            origin,
            cell,
            levels,
            band,
            lipschitz,
            keep,
            cull,
            dense_top,
            b0,
            b1,
            batch,
        };
        let out = py
            .detach(|| build(&prog, &a))
            .map_err(PyValueError::new_err)?;
        let list = PyList::empty(py);
        for b in out {
            let n = b.coord.len();
            let mut c = Vec::with_capacity(count(&[n, 3], "brick_build")?);
            for r in &b.coord {
                c.extend(r.iter().map(|&v| v as i32));
            }
            let coord = Array2::from_shape_vec((n, 3), c).expect("shape");
            let sdf = Array2::from_shape_vec((n, 512), b.sdf).expect("shape");
            let coord: Bound<'py, PyArray2<i32>> = coord.into_pyarray(py);
            let sdf: Bound<'py, PyArray2<u8>> = sdf.into_pyarray(py);
            list.append((coord, sdf))?;
        }
        Ok(list)
    })
}

/// Distances of a field program at points (m, 3) float64, as one recipe call with this batch gives them.
#[pyfunction]
#[pyo3(signature = (program, p, meshes=None))]
pub fn sdf_eval<'py>(
    py: Python<'py>,
    program: &str,
    p: PyReadonlyArray2<'py, f64>,
    meshes: Option<Vec<(PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, i64>)>>,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    guard("sdf_eval", || {
        let ms = take_meshes(py, meshes)?;
        let prog = Program::parse(program, &ms).map_err(PyValueError::new_err)?;
        let a = p.as_array();
        if a.ncols() != 3 {
            return Err(PyValueError::new_err(
                "sdf_eval: points must have 3 columns",
            ));
        }
        let pts: Vec<[f64; 3]> = a.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
        let d = py.detach(|| prog.eval(&pts));
        Ok(numpy::ndarray::Array1::from(d).into_pyarray(py))
    })
}

/// A field program kept parsed, for a field that is asked again and again (picking, sculpting on it): `sdf_eval`
/// parses its program every call.
#[pyclass(frozen, module = "orrunfx_core")]
pub struct SdfProgram {
    prog: Program,
}

#[pymethods]
impl SdfProgram {
    #[new]
    #[pyo3(signature = (program, meshes=None))]
    fn new<'py>(
        py: Python<'py>,
        program: &str,
        meshes: Option<Vec<(PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, i64>)>>,
    ) -> PyResult<Self> {
        guard("SdfProgram", || {
            let ms = take_meshes(py, meshes)?;
            Ok(SdfProgram {
                prog: Program::parse(program, &ms).map_err(PyValueError::new_err)?,
            })
        })
    }

    /// Distances at points (n, 3).
    fn eval<'py>(
        &self,
        py: Python<'py>,
        p: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        guard("SdfProgram.eval", || {
            let a = p.as_array();
            if a.ncols() != 3 {
                return Err(PyValueError::new_err("points must have 3 columns"));
            }
            let pts: Vec<[f64; 3]> = a.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
            let d = py.detach(|| self.prog.eval(&pts));
            Ok(numpy::ndarray::Array1::from(d).into_pyarray(py))
        })
    }
}

pub const NONE: u32 = u32::MAX;

pub struct Index {
    pub top: Vec<u32>,
    pub child: Vec<Vec<[u32; 8]>>,
    pub slot: Vec<u32>,
    pub bits: Vec<[u32; 16]>,
    pub first: Vec<u32>,
}

/// The runtime brick index (docs/BRICK_LAYOUT.md, orrunfx/unified/layout.py `build_np`): the top grid's rows,
/// each brick's 8 child rows, and the level-0 sharp-edge masks.
pub fn index(
    coords: &[Vec<[i64; 3]>],
    top0: [i64; 3],
    dims: [i64; 3],
    edge_cell: &[u32],
) -> Result<Index, String> {
    let nl = coords.len();
    if nl == 0 {
        return Err("brick_index: no levels".into());
    }
    if dims.iter().any(|&d| d <= 0) {
        return Err("brick_index: empty top grid".into());
    }
    let n_top = dims
        .iter()
        .try_fold(1i64, |a, &d| a.checked_mul(d))
        .ok_or("brick_index: top grid too large")?;
    if n_top > 1 << 30 {
        return Err("brick_index: top grid too large".into());
    }
    let mut top: Vec<u32> = Vec::new();
    top.try_reserve_exact(n_top as usize)
        .map_err(|_| "brick_index: can't allocate the top grid")?;
    top.resize(n_top as usize, NONE);
    for (i, c) in coords[nl - 1].iter().enumerate() {
        let r = [c[0] - top0[0], c[1] - top0[1], c[2] - top0[2]];
        if (0..3).any(|k| r[k] < 0 || r[k] >= dims[k]) {
            return Err("brick_index: a top-level brick lies outside the top grid".into());
        }
        top[((r[2] * dims[1] + r[1]) * dims[0] + r[0]) as usize] = i as u32;
    }
    let mut child = vec![Vec::new()];
    for lv in 1..nl {
        let keys: Vec<u64> = coords[lv].iter().map(|c| morton(*c)).collect();
        let mut ch = vec![[NONE; 8]; coords[lv].len()];
        for (i, c) in coords[lv - 1].iter().enumerate() {
            let pk = morton([c[0] >> 1, c[1] >> 1, c[2] >> 1]);
            let p = keys.binary_search(&pk).map_err(|_| {
                format!(
                    "brick_index: a level-{} brick has no parent at level {lv}",
                    lv - 1
                )
            })?;
            let k = ((c[0] & 1) | ((c[1] & 1) << 1) | ((c[2] & 1) << 2)) as usize;
            ch[p][k] = i as u32;
        }
        child.push(ch);
    }
    let n0 = coords[0].len();
    let mut slot = vec![NONE; n0];
    let mut bits: Vec<[u32; 16]> = Vec::new();
    let mut first: Vec<u32> = Vec::new();
    let mut prev: Option<u32> = None;
    for (r, &cid) in edge_cell.iter().enumerate() {
        if prev.is_some_and(|p| cid <= p) {
            return Err("brick_index: edge cells must be sorted and unique".into());
        }
        prev = Some(cid);
        let b = (cid >> 9) as usize;
        if b >= n0 {
            return Err("brick_index: an edge cell lies past level 0".into());
        }
        if slot[b] == NONE {
            slot[b] = bits.len() as u32;
            bits.push([0; 16]);
            first.push(r as u32);
        }
        let j = cid & 511;
        bits[slot[b] as usize][(j >> 5) as usize] |= 1 << (j & 31);
    }
    Ok(Index {
        top,
        child,
        slot,
        bits,
        first,
    })
}

impl Index {
    /// Row of brick `c` at `level` (NONE if absent) and the level the walk ended at (`levels` past the top grid).
    pub fn find(&self, top0: [i64; 3], dims: [i64; 3], level: usize, c: [i64; 3]) -> (u32, usize) {
        let nl = self.child.len();
        let t = nl - 1;
        let sh = (t - level) as u32;
        let r = [
            (c[0] >> sh) - top0[0],
            (c[1] >> sh) - top0[1],
            (c[2] >> sh) - top0[2],
        ];
        if (0..3).any(|k| r[k] < 0 || r[k] >= dims[k]) {
            return (NONE, nl);
        }
        let mut row = self.top[((r[2] * dims[1] + r[1]) * dims[0] + r[0]) as usize];
        if row == NONE {
            return (NONE, nl);
        }
        let mut at = t;
        for m in (level + 1..=t).rev() {
            let s = (m - 1 - level) as u32;
            let k =
                (((c[0] >> s) & 1) | (((c[1] >> s) & 1) << 1) | (((c[2] >> s) & 1) << 2)) as usize;
            let nxt = self.child[m][row as usize][k];
            if nxt == NONE {
                return (NONE, at);
            }
            row = nxt;
            at = m - 1;
        }
        (row, at)
    }

    /// Record row of local cell `j` (0..511) of level-0 brick `b`, or NONE.
    pub fn edge_record(&self, b: usize, j: u32) -> u32 {
        let Some(&s) = self.slot.get(b) else {
            return NONE;
        };
        if s == NONE {
            return NONE;
        }
        let w = &self.bits[s as usize];
        let (q, bit) = ((j >> 5) as usize, j & 31);
        if (w[q] >> bit) & 1 == 0 {
            return NONE;
        }
        let below: u32 = w[..q].iter().map(|x| x.count_ones()).sum::<u32>()
            + (w[q] & ((1u32 << bit) - 1)).count_ones();
        self.first[s as usize] + below
    }
}

type IndexOut<'py> = (
    Bound<'py, numpy::PyArray1<u32>>,
    Vec<Bound<'py, PyArray2<u32>>>,
    Bound<'py, numpy::PyArray1<u32>>,
    Bound<'py, PyArray2<u32>>,
    Bound<'py, numpy::PyArray1<u32>>,
);

/// The runtime brick index of a store: (top, child per level >= 1, edge_slot, edge_bits, edge_first).
/// numpy twin: orrunfx.unified.layout.build_np (same values).
#[pyfunction]
pub fn brick_index<'py>(
    py: Python<'py>,
    coords: Vec<PyReadonlyArray2<'py, i32>>,
    top0: [i64; 3],
    dims: [i64; 3],
    edge_cell: numpy::PyReadonlyArray1<'py, u32>,
) -> PyResult<IndexOut<'py>> {
    guard("brick_index", || {
        let mut cs = Vec::with_capacity(coords.len());
        for c in &coords {
            let a = c.as_array();
            if a.ncols() != 3 {
                return Err(PyValueError::new_err("brick_index: coords need 3 columns"));
            }
            cs.push(
                a.rows()
                    .into_iter()
                    .map(|r| [r[0] as i64, r[1] as i64, r[2] as i64])
                    .collect::<Vec<_>>(),
            );
        }
        let e = edge_cell.as_array().to_vec();
        let ix = py
            .detach(|| index(&cs, top0, dims, &e))
            .map_err(PyValueError::new_err)?;
        let to2 = |v: Vec<[u32; 8]>| {
            let n = v.len();
            Array2::from_shape_vec((n, 8), v.into_iter().flatten().collect())
                .expect("shape")
                .into_pyarray(py)
        };
        let child = ix.child.into_iter().skip(1).map(to2).collect();
        let ns = ix.bits.len();
        let bits = Array2::from_shape_vec((ns, 16), ix.bits.into_iter().flatten().collect())
            .expect("shape");
        Ok((
            numpy::ndarray::Array1::from(ix.top).into_pyarray(py),
            child,
            numpy::ndarray::Array1::from(ix.slot).into_pyarray(py),
            bits.into_pyarray(py),
            numpy::ndarray::Array1::from(ix.first).into_pyarray(py),
        ))
    })
}

/// The shape of a brick store, for reads: its levels' coords (Morton order) and u8 distances.
pub struct Shape<'a> {
    pub origin: [f64; 3],
    pub cell: f64,
    pub band: f64,
    pub dense_top: bool,
    pub top0: [i64; 3],
    pub dims: [i64; 3],
    pub sdf: Vec<&'a [u8]>,
    pub ix: Index,
}

impl Shape<'_> {
    pub(crate) fn cell_at(&self, lv: usize) -> f64 {
        self.cell * (1u64 << lv) as f64
    }

    fn top(&self) -> usize {
        self.sdf.len() - 1
    }

    pub(crate) fn dequantise(&self, q: u8, lv: usize) -> f32 {
        (q as f32 / 127.5f32 - 1.0) * (self.band * self.cell_at(lv)) as f32
    }

    /// BrickStore._corner_values for one integer corner.
    pub fn corner(&self, mut c: [i64; 3], lv: usize, absent: f32) -> f32 {
        let top = self.top();
        if lv == top && self.dense_top {
            for k in 0..3 {
                let t0 = self.top0[k] * BRICK;
                c[k] = c[k].clamp(t0, t0 + self.dims[k] * BRICK - 1);
            }
        }
        let (row, _) = self
            .ix
            .find(self.top0, self.dims, lv, [c[0] >> 3, c[1] >> 3, c[2] >> 3]);
        if row != NONE {
            let j = ((c[2] & 7) * 64 + (c[1] & 7) * 8 + (c[0] & 7)) as usize;
            return self.dequantise(self.sdf[lv][row as usize * 512 + j], lv);
        }
        if lv < top {
            let cl = self.cell_at(lv);
            let p = [
                self.origin[0] + c[0] as f64 * cl,
                self.origin[1] + c[1] as f64 * cl,
                self.origin[2] + c[2] as f64 * cl,
            ];
            return self.level(p, lv + 1, absent);
        }
        absent
    }

    /// BrickStore._sdf_level for one point, without sharp-edge cells (coarse levels have none).
    pub fn level(&self, p: [f64; 3], lv: usize, absent: f32) -> f32 {
        let top = self.top();
        let cl = self.cell_at(lv);
        let g = [
            (p[0] - self.origin[0]) / cl,
            (p[1] - self.origin[1]) / cl,
            (p[2] - self.origin[2]) / cl,
        ];
        let i0 = [
            g[0].floor() as i64,
            g[1].floor() as i64,
            g[2].floor() as i64,
        ];
        if lv < top || !self.dense_top {
            let (row, _) = self.ix.find(
                self.top0,
                self.dims,
                lv,
                [i0[0] >> 3, i0[1] >> 3, i0[2] >> 3],
            );
            if row == NONE {
                return if lv < top {
                    self.level(p, lv + 1, absent)
                } else {
                    absent
                };
            }
        }
        let f = [
            (g[0] - i0[0] as f64) as f32,
            (g[1] - i0[1] as f64) as f32,
            (g[2] - i0[2] as f64) as f32,
        ];
        let mut acc = 0.0f32;
        for dx in 0..2i64 {
            let wx = if dx == 1 { f[0] } else { 1.0 - f[0] };
            for dy in 0..2i64 {
                let wy = if dy == 1 { f[1] } else { 1.0 - f[1] };
                for dz in 0..2i64 {
                    let wz = if dz == 1 { f[2] } else { 1.0 - f[2] };
                    let v = self.corner([i0[0] + dx, i0[1] + dy, i0[2] + dz], lv, absent);
                    acc += ((wx * wy) * wz) * v;
                }
            }
        }
        acc
    }
}

/// BrickStore.apron: (n, 9, 9, 9) u8 [z, y, x] of level `level`'s bricks with the +1 corners filled in from the
/// neighbour brick or the coarser level. numpy twin: the same method (same bits).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn brick_apron<'py>(
    py: Python<'py>,
    coords: Vec<PyReadonlyArray2<'py, i32>>,
    sdf: Vec<PyReadonlyArray2<'py, u8>>,
    origin: [f64; 3],
    cell: f64,
    band: f64,
    dense_top: bool,
    top0: [i64; 3],
    dims: [i64; 3],
    level: usize,
    absent: f64,
) -> PyResult<Bound<'py, numpy::PyArray4<u8>>> {
    guard("brick_apron", || {
        if coords.len() != sdf.len() || level >= coords.len() {
            return Err(PyValueError::new_err(
                "brick_apron: one sdf array per level, and the level must exist",
            ));
        }
        let mut cs = Vec::with_capacity(coords.len());
        for c in &coords {
            let a = c.as_array();
            if a.ncols() != 3 {
                return Err(PyValueError::new_err("brick_apron: coords need 3 columns"));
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
                .map_err(|_| PyValueError::new_err("brick_apron: sdf must be contiguous"))?;
            if s.as_array().ncols() != 512 || s.as_array().nrows() != c.len() {
                return Err(PyValueError::new_err(
                    "brick_apron: sdf must be (n, 512) per level",
                ));
            }
            sl.push(sv);
        }
        let n = cs[level].len();
        let mut out: Vec<u8> = Vec::new();
        let total = count(&[n, 729], "brick_apron")?;
        out.try_reserve_exact(total)
            .map_err(|_| PyValueError::new_err("brick_apron: out of memory"))?;
        out.resize(total, 0);
        let lc = &cs[level];
        let res = py.detach(|| -> Result<(), String> {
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
            let scale = band * st.cell_at(level);
            let absent = absent as f32;
            out.par_chunks_mut(729).enumerate().for_each(|(i, o)| {
                let b = lc[i];
                let src = &st.sdf[level][i * 512..i * 512 + 512];
                for z in 0..9usize {
                    for y in 0..9usize {
                        for x in 0..9usize {
                            o[(z * 9 + y) * 9 + x] = if x < 8 && y < 8 && z < 8 {
                                src[z * 64 + y * 8 + x]
                            } else {
                                let c = [
                                    b[0] * BRICK + x as i64,
                                    b[1] * BRICK + y as i64,
                                    b[2] * BRICK + z as i64,
                                ];
                                quantise(st.corner(c, level, absent) as f64, scale)
                            };
                        }
                    }
                }
            });
            Ok(())
        });
        res.map_err(PyValueError::new_err)?;
        Ok(numpy::ndarray::Array4::from_shape_vec((n, 9, 9, 9), out)
            .expect("shape")
            .into_pyarray(py))
    })
}

type FindOut<'py> = (
    Bound<'py, numpy::PyArray1<u32>>,
    Bound<'py, numpy::PyArray1<i64>>,
    Bound<'py, numpy::PyArray1<u32>>,
);

/// Walk the runtime index (layout.BrickIndex.find and edge_record): rows and stop levels of bricks `query` at
/// `level`, and the sharp-edge record of each (level-0 brick, local cell) in `cells`. numpy twin:
/// orrunfx.unified.layout.lookup (same values).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn brick_find<'py>(
    py: Python<'py>,
    coords: Vec<PyReadonlyArray2<'py, i32>>,
    top0: [i64; 3],
    dims: [i64; 3],
    edge_cell: numpy::PyReadonlyArray1<'py, u32>,
    level: usize,
    query: PyReadonlyArray2<'py, i64>,
    cells: PyReadonlyArray2<'py, i64>,
) -> PyResult<FindOut<'py>> {
    guard("brick_find", || {
        if level >= coords.len() {
            return Err(PyValueError::new_err("brick_find: no such level"));
        }
        let mut cs = Vec::with_capacity(coords.len());
        for c in &coords {
            let a = c.as_array();
            if a.ncols() != 3 {
                return Err(PyValueError::new_err("brick_find: coords need 3 columns"));
            }
            cs.push(
                a.rows()
                    .into_iter()
                    .map(|r| [r[0] as i64, r[1] as i64, r[2] as i64])
                    .collect::<Vec<_>>(),
            );
        }
        let (q, ce) = (query.as_array(), cells.as_array());
        if q.ncols() != 3 || ce.ncols() != 2 {
            return Err(PyValueError::new_err(
                "brick_find: query (m, 3) and cells (k, 2)",
            ));
        }
        let qv: Vec<[i64; 3]> = q.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
        let cv: Vec<(i64, i64)> = ce.rows().into_iter().map(|r| (r[0], r[1])).collect();
        let e = edge_cell.as_array().to_vec();
        let (rows, at, rec) = py
            .detach(|| -> Result<_, String> {
                let ix = index(&cs, top0, dims, &e)?;
                let mut rows = Vec::with_capacity(qv.len());
                let mut at = Vec::with_capacity(qv.len());
                for c in &qv {
                    let (r, a) = ix.find(top0, dims, level, *c);
                    rows.push(r);
                    at.push(a as i64);
                }
                let rec = cv
                    .iter()
                    .map(|&(b, j)| {
                        if b < 0 || !(0..512).contains(&j) {
                            NONE
                        } else {
                            ix.edge_record(b as usize, j as u32)
                        }
                    })
                    .collect::<Vec<u32>>();
                Ok((rows, at, rec))
            })
            .map_err(PyValueError::new_err)?;
        Ok((
            numpy::ndarray::Array1::from(rows).into_pyarray(py),
            numpy::ndarray::Array1::from(at).into_pyarray(py),
            numpy::ndarray::Array1::from(rec).into_pyarray(py),
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morton_matches_known_keys() {
        assert_eq!(morton([1, 0, 0]), 1);
        assert_eq!(morton([0, 1, 0]), 2);
        assert_eq!(morton([0, 0, 1]), 4);
        assert_eq!(morton([3, 3, 3]), 63);
        assert_eq!(spread(0x1F_FFFF), 0x1249_2492_4924_9249);
    }

    #[test]
    fn quantise_rounds_half_to_even() {
        assert_eq!(quantise(0.0, 1.0), 128); // 127.5 -> 128 (even)
        assert_eq!(quantise(-1.0, 1.0), 0);
        assert_eq!(quantise(5.0, 1.0), 255);
    }

    #[test]
    fn the_index_finds_every_brick_and_its_ancestors() {
        let prog = Program::parse(
            r#"{"root": 0, "nodes": [{"kind": "sphere", "radius": 0.3}]}"#,
            &[],
        )
        .unwrap();
        let a = Params {
            origin: [-1.0, -1.0, -1.0],
            cell: 0.02,
            levels: 3,
            band: 4.0,
            lipschitz: 1.0,
            keep: 1.8,
            cull: true,
            dense_top: true,
            b0: [0, 0, 0],
            b1: [2, 2, 2],
            batch: 100_000,
        };
        let lv = build(&prog, &a).unwrap();
        let coords: Vec<Vec<[i64; 3]>> = lv.iter().map(|b| b.coord.clone()).collect();
        let ix = index(&coords, [0, 0, 0], [3, 3, 3], &[5, 7, 600]).unwrap();
        for (l, cs) in coords.iter().enumerate() {
            for (i, c) in cs.iter().enumerate() {
                assert_eq!(ix.find([0, 0, 0], [3, 3, 3], l, *c), (i as u32, l));
            }
        }
        // a level-0 brick far from the surface: absent, the walk ends at a stored ancestor
        let (r, at) = ix.find([0, 0, 0], [3, 3, 3], 0, [0, 0, 0]);
        assert_eq!(r, NONE);
        assert!(at >= 1);
        assert_eq!(ix.find([0, 0, 0], [3, 3, 3], 0, [99, 0, 0]).1, 3);
        assert_eq!(ix.edge_record(0, 5), 0);
        assert_eq!(ix.edge_record(0, 7), 1);
        assert_eq!(ix.edge_record(0, 6), NONE);
        assert_eq!(ix.edge_record(1, 600 - 512), 2);
    }

    #[test]
    fn a_sphere_builds_a_pyramid() {
        let prog = Program::parse(
            r#"{"root": 0, "nodes": [{"kind": "sphere", "radius": 0.3}]}"#,
            &[],
        )
        .unwrap();
        let a = Params {
            origin: [-1.0, -1.0, -1.0],
            cell: 0.02,
            levels: 3,
            band: 4.0,
            lipschitz: 1.0,
            keep: 1.8,
            cull: true,
            dense_top: true,
            b0: [0, 0, 0],
            b1: [2, 2, 2],
            batch: 100_000,
        };
        let lv = build(&prog, &a).unwrap();
        assert_eq!(lv.len(), 3);
        assert_eq!(lv[2].coord.len(), 27);
        assert!(!lv[0].coord.is_empty());
        for w in lv[0].coord.windows(2) {
            assert!(morton(w[0]) < morton(w[1]));
        }
    }
}
