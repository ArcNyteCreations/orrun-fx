// SPDX-License-Identifier: GPL-3.0-or-later
//! Orrastra compiled core: CPU geometry kernels for the node graph (docs/NATIVE_CORE.md).
//!
//! Rules every kernel keeps:
//! - It has a numpy twin in `orrunfx.core.native` that gives the SAME bits: same operations in the same
//!   order, no fused multiply-add. tests/core/test_native.py compares the two.
//! - Long loops run with the GIL released (`py.detach`), so the UI keeps drawing while geometry cooks.
//! - Inputs are checked here and bad input raises ValueError; nothing panics across the boundary.

use numpy::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

mod apart;
mod bake;
mod bc;
mod bricks;
mod cache;
mod chunks;
mod cliffs;
mod concat;
mod edges;
mod erode;
mod fbx;
mod feathers;
mod gen;
mod ground;
mod images;
mod land;
mod lodsel;
mod mesh;
mod meshq;
mod noise;
mod normals;
mod phasor;
mod quadfield;
mod rig;
mod sculpt;
mod sdf;
mod simplify;
mod skin;
mod solidmesh;
mod sound;
mod splat;
mod tiles;
mod warp;

/// Below this many points a parallel loop costs more than it saves.
const PAR_MIN: usize = 16_384;

/// Run a kernel's body so that a panic (an overflow, a slice out of range, a bug) comes back to Python as
/// `ValueError` instead of pyo3's `PanicException`, which is a BaseException and slips past the app's
/// `except Exception` handlers on cook and stream threads. Every `#[pyfunction]` body goes through this
/// (tests/core/test_native_boundary.py checks it).
pub(crate) fn guard<T>(what: &str, body: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        Ok(r) => r,
        Err(e) => {
            let msg = e
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| e.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "panic".to_string());
            Err(PyValueError::new_err(format!("{what}: refused ({msg})")))
        }
    }
}

/// The product of `dims` as an element count, or ValueError when it overflows.
pub(crate) fn count(dims: &[usize], what: &str) -> PyResult<usize> {
    dims.iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| PyValueError::new_err(format!("{what}: size {dims:?} is too large")))
}

/// `vec![v; n]` that returns ValueError instead of aborting the process when the memory can't be had.
/// Use it for every size a caller or a file gives (an allocation failure in Rust is an abort, not an error).
pub(crate) fn filled<T: Clone>(n: usize, v: T, what: &str) -> PyResult<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|_| {
        PyValueError::new_err(format!(
            "{what}: can't allocate {n} elements of {} bytes",
            std::mem::size_of::<T>()
        ))
    })?;
    out.resize(n, v);
    Ok(out)
}

fn rows3(a: &ArrayView2<f64>, what: &str) -> PyResult<usize> {
    if a.ncols() != 3 {
        return Err(PyValueError::new_err(format!(
            "{what} must have 3 columns, not {}",
            a.ncols()
        )));
    }
    Ok(a.nrows())
}

/// out = (p - pivot) @ m.T + offset for every row (or only rows where mask is true; others are copied).
/// numpy twin: native._transform_np. `offset` is pivot + translate, added once, as the twin does.
#[pyfunction]
#[pyo3(signature = (p, m, pivot, offset, mask=None))]
fn transform_points<'py>(
    py: Python<'py>,
    p: PyReadonlyArray2<'py, f64>,
    m: [[f64; 3]; 3],
    pivot: [f64; 3],
    offset: [f64; 3],
    mask: Option<PyReadonlyArray1<'py, bool>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    guard("transform_points", || {
        let a = p.as_array();
        let n = rows3(&a, "points")?;
        if let Some(k) = &mask {
            if k.len() != n {
                return Err(PyValueError::new_err(format!(
                    "mask has {} entries for {n} points",
                    k.len()
                )));
            }
        }
        let owned;
        let src: &[f64] = match a.as_slice() {
            Some(s) => s,
            None => {
                owned = a.as_standard_layout().into_owned();
                owned.as_slice().expect("standard layout")
            }
        };
        let msk: Option<&[bool]> = match &mask {
            Some(k) => Some(
                k.as_slice()
                    .map_err(|_| PyValueError::new_err("mask must be contiguous"))?,
            ),
            None => None,
        };
        let mut out = vec![0.0f64; count(&[n, 3], "transform_points")?];
        py.detach(|| {
            let f = |(i, (q, s)): (usize, (&mut [f64], &[f64]))| {
                if let Some(k) = msk {
                    if !k[i] {
                        q.copy_from_slice(s);
                        return;
                    }
                }
                let x = s[0] - pivot[0];
                let y = s[1] - pivot[1];
                let z = s[2] - pivot[2];
                for r in 0..3 {
                    // the twin's order: ((x*m0 + y*m1) + z*m2) + offset
                    q[r] = ((x * m[r][0] + y * m[r][1]) + z * m[r][2]) + offset[r];
                }
            };
            if n >= PAR_MIN {
                out.par_chunks_mut(3)
                    .zip(src.par_chunks(3))
                    .with_min_len(PAR_MIN / 4)
                    .enumerate()
                    .for_each(f);
            } else {
                out.chunks_mut(3).zip(src.chunks(3)).enumerate().for_each(f);
            }
        });
        Ok(Array2::from_shape_vec((n, 3), out)
            .expect("n x 3")
            .into_pyarray(py))
    })
}

/// Divide each row (or each row where mask is true) by its length, in place; zero rows stay zero.
/// numpy twin: native._unit_rows_np (np.linalg.norm sums ((x*x + y*y) + z*z), then np.divide).
#[pyfunction]
#[pyo3(signature = (a, mask=None))]
fn unit_rows(
    py: Python<'_>,
    mut a: PyReadwriteArray2<'_, f64>,
    mask: Option<PyReadonlyArray1<'_, bool>>,
) -> PyResult<()> {
    guard("unit_rows", || {
        let n = rows3(&a.as_array(), "rows")?;
        let msk: Option<&[bool]> = match &mask {
            Some(k) => {
                if k.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "mask has {} entries for {n} rows",
                        k.len()
                    )));
                }
                Some(
                    k.as_slice()
                        .map_err(|_| PyValueError::new_err("mask must be contiguous"))?,
                )
            }
            None => None,
        };
        let s = a
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("rows must be contiguous"))?;
        py.detach(|| {
            let f = |(i, q): (usize, &mut [f64])| {
                if let Some(k) = msk {
                    if !k[i] {
                        return;
                    }
                }
                let l = ((q[0] * q[0] + q[1] * q[1]) + q[2] * q[2]).sqrt();
                if l > 0.0 {
                    q[0] /= l;
                    q[1] /= l;
                    q[2] /= l;
                }
            };
            if n >= PAR_MIN {
                s.par_chunks_mut(3)
                    .with_min_len(PAR_MIN / 4)
                    .enumerate()
                    .for_each(f);
            } else {
                s.chunks_mut(3).enumerate().for_each(f);
            }
        });
        Ok(())
    })
}

/// True when any vertex refers to a point outside 0..n_points.
#[pyfunction]
fn any_out_of_range(
    py: Python<'_>,
    verts: PyReadonlyArray1<'_, i64>,
    n_points: i64,
) -> PyResult<bool> {
    guard("any_out_of_range", || {
        let v: ArrayView1<i64> = verts.as_array();
        Ok(match v.as_slice() {
            // branch-free min/max per block (the compiler vectorises it), blocks in parallel
            Some(s) => py.detach(|| {
                let bad = |b: &[i64]| {
                    let (lo, hi) = b
                        .iter()
                        .fold((i64::MAX, i64::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
                    lo < 0 || hi >= n_points
                };
                if s.len() < PAR_MIN {
                    bad(s)
                } else {
                    s.par_chunks(PAR_MIN * 4).any(bad)
                }
            }),
            None => v.iter().any(|&x| x < 0 || x >= n_points),
        })
    })
}

fn owner_slice<'a>(owner: &'a PyReadonlyArray1<'_, i64>) -> PyResult<&'a [i64]> {
    owner
        .as_slice()
        .map_err(|_| PyValueError::new_err("owner must be contiguous"))
}

fn bad_owner(w: i64, n_out: usize) -> PyErr {
    PyValueError::new_err(format!("owner {w} is outside 0..{n_out}"))
}

/// Index of the first element of each owner, or -1 where an owner has none.
#[pyfunction]
fn segment_first<'py>(
    py: Python<'py>,
    owner: PyReadonlyArray1<'py, i64>,
    n_out: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    guard("segment_first", || {
        let o = owner_slice(&owner)?;
        let mut first = filled(n_out, -1i64, "segment_first")?;
        let first = py
            .detach(|| {
                for (i, &w) in o.iter().enumerate() {
                    if w < 0 || w as usize >= n_out {
                        return Err(w);
                    }
                    let f = &mut first[w as usize];
                    if *f < 0 {
                        *f = i as i64;
                    }
                }
                Ok(first)
            })
            .map_err(|w| bad_owner(w, n_out))?;
        Ok(Array1::from_vec(first).into_pyarray(py))
    })
}

fn reduce_kind(op: &str) -> PyResult<(f64, u8)> {
    match op {
        "sum" => Ok((0.0, 0u8)),
        "min" => Ok((f64::INFINITY, 1u8)),
        "max" => Ok((f64::NEG_INFINITY, 2u8)),
        _ => Err(PyValueError::new_err(format!(
            "op must be sum, min or max, not {op:?}"
        ))),
    }
}

/// Fold rows of `vals` (m x k) into `out` (n_out x k) by owner, in element order. Err(owner) on a bad owner.
fn reduce_rows(
    out: &mut [f64],
    vals: &[f64],
    o: &[i64],
    k: usize,
    n_out: usize,
    kind: u8,
) -> Result<(), i64> {
    for (i, &w) in o.iter().enumerate() {
        if w < 0 || w as usize >= n_out {
            return Err(w);
        }
        let dst = &mut out[w as usize * k..w as usize * k + k];
        let src = &vals[i * k..i * k + k];
        for c in 0..k {
            dst[c] = match kind {
                0 => dst[c] + src[c],
                // np.minimum / np.maximum: a NaN wins
                1 => {
                    if src[c].is_nan() || src[c] < dst[c] {
                        src[c]
                    } else {
                        dst[c]
                    }
                }
                _ => {
                    if src[c].is_nan() || src[c] > dst[c] {
                        src[c]
                    } else {
                        dst[c]
                    }
                }
            };
        }
    }
    Ok(())
}

/// Reduce rows of `values` (m, k) into n_out rows by owner: "sum", "min" or "max", in element order
/// (the same order np.add.at / np.minimum.at use, so sums give the same bits).
/// Rows no element reaches stay 0 for sum and +inf / -inf for min / max, as the numpy twin leaves them.
#[pyfunction]
fn segment_reduce<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    owner: PyReadonlyArray1<'py, i64>,
    n_out: usize,
    op: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    guard("segment_reduce", || {
        let v = values.as_array();
        let o = owner_slice(&owner)?;
        if v.nrows() != o.len() {
            return Err(PyValueError::new_err(format!(
                "{} values for {} owners",
                v.nrows(),
                o.len()
            )));
        }
        let k = v.ncols();
        let (init, kind) = reduce_kind(op)?;
        let vals = v
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("values must be C-contiguous"))?;
        let mut out = filled(
            count(&[n_out, k], "segment_reduce")?,
            init,
            "segment_reduce",
        )?;
        let out = py
            .detach(|| reduce_rows(&mut out, vals, o, k, n_out, kind).map(|_| out))
            .map_err(|w| bad_owner(w, n_out))?;
        Ok(Array2::from_shape_vec((n_out, k), out)
            .expect("n x k")
            .into_pyarray(py))
    })
}

/// `segment_reduce` that folds into an existing `out` (n_out, k) instead of a fresh one, so a long input
/// can be reduced span after span with the same bits as one call (the order of every owner's elements is
/// kept). `out` must start at 0 (sum) or +inf / -inf (min / max) for the first span.
#[pyfunction]
fn segment_reduce_into(
    py: Python<'_>,
    mut out: PyReadwriteArray2<'_, f64>,
    values: PyReadonlyArray2<'_, f64>,
    owner: PyReadonlyArray1<'_, i64>,
    op: &str,
) -> PyResult<()> {
    guard("segment_reduce_into", || {
        let v = values.as_array();
        let o = owner_slice(&owner)?;
        if v.nrows() != o.len() {
            return Err(PyValueError::new_err(format!(
                "{} values for {} owners",
                v.nrows(),
                o.len()
            )));
        }
        let k = v.ncols();
        let (_, kind) = reduce_kind(op)?;
        let n_out = out.as_array().nrows();
        if out.as_array().ncols() != k {
            return Err(PyValueError::new_err("out and values differ in columns"));
        }
        let vals = v
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("values must be C-contiguous"))?;
        let dst = out
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("out must be C-contiguous"))?;
        py.detach(|| reduce_rows(dst, vals, o, k, n_out, kind))
            .map_err(|w| bad_owner(w, n_out))
    })
}

#[pymodule]
fn orrunfx_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(transform_points, m)?)?;
    m.add_function(wrap_pyfunction!(any_out_of_range, m)?)?;
    m.add_function(wrap_pyfunction!(unit_rows, m)?)?;
    m.add_function(wrap_pyfunction!(normals::vertex_normals, m)?)?;
    m.add_function(wrap_pyfunction!(segment_first, m)?)?;
    m.add_function(wrap_pyfunction!(segment_reduce, m)?)?;
    m.add_function(wrap_pyfunction!(segment_reduce_into, m)?)?;
    m.add_function(wrap_pyfunction!(chunks::chunk_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(chunks::morton_order, m)?)?;
    m.add_function(wrap_pyfunction!(chunks::morton_codes, m)?)?;
    m.add_function(wrap_pyfunction!(chunks::lod_cluster, m)?)?;
    m.add_function(wrap_pyfunction!(lodsel::lod_select, m)?)?;
    m.add_function(wrap_pyfunction!(lodsel::mesh_levels, m)?)?;
    m.add_function(wrap_pyfunction!(lodsel::unique_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(concat::concat_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(bricks::brick_build, m)?)?;
    m.add_function(wrap_pyfunction!(bricks::sdf_eval, m)?)?;
    m.add_class::<erode::Erosion>()?;
    m.add_class::<bricks::SdfProgram>()?;
    m.add_function(wrap_pyfunction!(bricks::brick_index, m)?)?;
    m.add_function(wrap_pyfunction!(bricks::brick_apron, m)?)?;
    m.add_function(wrap_pyfunction!(bricks::brick_find, m)?)?;
    m.add_function(wrap_pyfunction!(edges::brick_edges, m)?)?;
    // what `SdfProgram` and `brick_edges` read, for a newer app on an older wheel: 2 = flat bevels on boxes and
    // cylinders, bands that join by min or max with ends, edge cells from a `distance` callback
    m.add("FIELD_PROGRAM", 2)?;
    m.add_function(wrap_pyfunction!(apart::facing_near, m)?)?;
    m.add_function(wrap_pyfunction!(apart::wish_equations, m)?)?;
    m.add_function(wrap_pyfunction!(skin::skin_follow, m)?)?;
    m.add_function(wrap_pyfunction!(skin::facing_normals, m)?)?;
    m.add_function(wrap_pyfunction!(tiles::tile_lsq, m)?)?;
    m.add_function(wrap_pyfunction!(bake::tile_raster, m)?)?;
    m.add_function(wrap_pyfunction!(bake::tile_fit_prep, m)?)?;
    m.add_function(wrap_pyfunction!(bake::tile_dilate, m)?)?;
    m.add_function(wrap_pyfunction!(bake::brick_rows, m)?)?;
    m.add_function(wrap_pyfunction!(images::triplanar_read, m)?)?;
    m.add_function(wrap_pyfunction!(bc::bc7_encode, m)?)?;
    m.add_function(wrap_pyfunction!(bc::bc7_decode, m)?)?;
    m.add_function(wrap_pyfunction!(bc::bc4_encode, m)?)?;
    m.add_function(wrap_pyfunction!(bc::bc4_decode, m)?)?;
    m.add_function(wrap_pyfunction!(concat::concat_offset_i64, m)?)?;
    m.add_class::<gen::BrickGen>()?;
    m.add_class::<meshq::MeshBvh>()?;
    m.add_function(wrap_pyfunction!(simplify::simplify, m)?)?;
    m.add_class::<sculpt::SculptStroke>()?;
    m.add_function(wrap_pyfunction!(sculpt::sculpt_correction, m)?)?;
    m.add_function(wrap_pyfunction!(sculpt::sculpt_correction_stats, m)?)?;
    m.add_function(wrap_pyfunction!(sculpt::sculpt_layer_distance, m)?)?;
    m.add_function(wrap_pyfunction!(sculpt::sculpt_changed, m)?)?;
    m.add_function(wrap_pyfunction!(solidmesh::winding_inside, m)?)?;
    m.add_function(wrap_pyfunction!(solidmesh::voxel_fill, m)?)?;
    m.add_function(wrap_pyfunction!(quadfield::quad_positions, m)?)?;
    m.add_function(wrap_pyfunction!(noise::rock_waves, m)?)?;
    m.add_function(wrap_pyfunction!(ground::ground_heights, m)?)?;
    m.add_function(wrap_pyfunction!(land::land_noise, m)?)?;
    m.add_function(wrap_pyfunction!(land::land_layers, m)?)?;
    m.add_function(wrap_pyfunction!(land::tiff_lzw, m)?)?;
    m.add_function(wrap_pyfunction!(phasor::phasor_sums, m)?)?;
    m.add_function(wrap_pyfunction!(feathers::feather_beside, m)?)?;
    m.add_function(wrap_pyfunction!(cliffs::cliff_cut, m)?)?;
    m.add_function(wrap_pyfunction!(fbx::fbx_scene, m)?)?;
    m.add_function(wrap_pyfunction!(rig::cone_fold, m)?)?;
    m.add_function(wrap_pyfunction!(sound::ring_modes, m)?)?;
    m.add_function(wrap_pyfunction!(sound::ring_bubbles, m)?)?;
    m.add_function(wrap_pyfunction!(sound::water_folding, m)?)?;
    m.add_function(wrap_pyfunction!(splat::splat_cells, m)?)?;
    m.add_class::<rig::PoseLimits>()?;
    m.add_class::<cache::CacheWriter>()?;
    m.add_class::<cache::CacheReader>()?;
    Ok(())
}

/// Pure-Rust entry points for the libFuzzer targets in `fuzz/` (backlog B39). Not part of the Python API.
#[doc(hidden)]
pub mod fuzzing {
    /// Scan a frame cache held in memory, as `CacheReader` scans a file: damaged or hostile bytes must end
    /// the scan cleanly, never panic or allocate more than the bytes can back.
    pub fn cache_scan(bytes: &[u8]) -> usize {
        match crate::cache::scan(&mut std::io::Cursor::new(bytes)) {
            Ok((found, keep)) => {
                assert!(
                    keep <= bytes.len() as u64,
                    "commit end past the end of the data"
                );
                found.len()
            }
            Err(_) => 0,
        }
    }

    /// Write `records` (kind, header, payload) as a cache file with valid checksums and scan it back, so the
    /// fuzzer reaches the header logic instead of stopping at the CRC. The scan must return exactly the
    /// leading records that are well formed (kind 1-3, header within the cap and valid JSON).
    pub fn cache_scan_records(records: &[(u8, Vec<u8>, Vec<u8>)]) -> usize {
        let mut file = Vec::new();
        for (kind, header, payload) in records {
            crate::cache::write_record(&mut file, *kind, header, payload).expect("write to memory");
        }
        let expected = records
            .iter()
            .take_while(|(kind, header, _)| {
                (1..=3).contains(kind)
                    && header.len() as u64 <= crate::cache::MAX_HEADER as u64
                    && serde_json::from_slice::<serde_json::Value>(header).is_ok()
            })
            .count();
        let found = cache_scan(&file);
        assert_eq!(
            found, expected,
            "scan lost or invented a well-formed record"
        );
        found
    }

    /// Open a frame cache held in memory and read every committed array, as `CacheReader` does with a file:
    /// hostile bytes must end in an error, never a panic or an allocation the headers can't back.
    pub fn cache_read(bytes: &[u8]) -> usize {
        crate::cache::read_all(bytes)
    }

    /// Any bytes through the FBX reader with the settings `fbx_scene` uses.
    pub fn fbx_load(bytes: &[u8]) -> usize {
        crate::fbx::load_only(bytes)
    }

    pub use crate::cache::FuzzPart;

    /// Array parts with valid checksums and fuzzer-chosen `raw`, `row0`, `shuffle`, codec and payload, written
    /// as a cache and read back through `CacheReader::read`'s size checks and decoder.
    pub fn cache_read_records(parts: &[FuzzPart]) -> usize {
        crate::cache::read_records(parts)
    }
}

#[cfg(test)]
mod fuzzing_tests {
    #[test]
    fn cache_scan_survives_garbage_and_truncation() {
        assert_eq!(super::fuzzing::cache_scan(b""), 0);
        assert_eq!(super::fuzzing::cache_scan(&[0xff; 64]), 0);
        // a fixed header that claims a huge payload must stop the scan, not allocate it
        let mut b = Vec::new();
        b.extend_from_slice(b"ORC1");
        b.extend_from_slice(&[1, 0, 0, 0]);
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&u64::MAX.to_le_bytes());
        b.extend_from_slice(b"{}");
        assert_eq!(super::fuzzing::cache_scan(&b), 0);
    }

    #[test]
    fn valid_records_scan_back_until_the_first_bad_one() {
        let ok = (2u8, br#"{"frame": 0}"#.to_vec(), vec![]);
        let bad_json = (1u8, b"{not json".to_vec(), vec![1, 2, 3]);
        let rs = [ok.clone(), ok.clone(), bad_json, ok];
        assert_eq!(super::fuzzing::cache_scan_records(&rs), 2);
    }

    #[test]
    fn cache_read_decodes_good_parts_and_refuses_hostile_sizes() {
        use super::fuzzing::cache_read_records as read;
        let data: Vec<u8> = (0..64u8).collect();
        // raw and zstd parts with their true sizes, each committed: both decode
        assert_eq!(read(&[(0, true, false, 0, 0, 1, data.clone(), true)]), 1);
        assert_eq!(read(&[(1, false, true, 0, 0, 4, data.clone(), true)]), 1);
        // a raw part claiming more than it stores, and a zstd part claiming past the ratio cap: refused
        assert_eq!(read(&[(0, true, false, 65, 0, 1, data.clone(), true)]), 0);
        assert_eq!(read(&[(0, true, true, u32::MAX, 0, 1, vec![1], true)]), 0);
        // a zstd part claiming more than it decompresses to, odd and huge shuffles: errors or exact sizes
        assert_eq!(read(&[(0, true, true, 100, 0, 1, data.clone(), true)]), 0);
        assert_eq!(read(&[(0, true, true, 0, 0, 255, data.clone(), true)]), 1);
        assert_eq!(read(&[(0, true, true, 0, 0, 0, data.clone(), true)]), 1);
        // an uncommitted frame is not read; a continued part (row0 > 0) joins the frame's array
        assert_eq!(read(&[(0, true, false, 0, 0, 1, data.clone(), false)]), 0);
        let two = [
            (2, true, false, 0, 0, 1, data.clone(), false),
            (2, true, false, 0, 1, 1, data, true),
        ];
        assert_eq!(read(&two), 1);
        // garbage and truncation
        assert_eq!(super::fuzzing::cache_read(b"ORC1garbage"), 0);
        assert_eq!(super::fuzzing::cache_read(&[]), 0);
    }
}
