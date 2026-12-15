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

fn eval_batched(prog: &Program, p: &[[f64; 3]], batch: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(p.len());
    for s in p.chunks(batch.max(1)) {
        out.extend(prog.eval(s));
    }
    out
}

type MeshArgs<'py> = Option<Vec<(PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, i64>)>>;

/// Welded meshes (points (n, 3) float64, triangles (m, 3) int64) as distance fields, BVHs built without the GIL.
fn take_meshes(py: Python<'_>, meshes: MeshArgs<'_>) -> PyResult<Vec<Arc<Mesh>>> {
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
        let n_sdf = cand.len().checked_mul(512).ok_or("brick_build: too many bricks")?;
        sdf.try_reserve_exact(n_sdf).map_err(|_| format!("brick_build: can't allocate {n_sdf} bytes"))?;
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
