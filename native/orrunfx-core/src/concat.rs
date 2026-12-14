// SPDX-License-Identifier: GPL-3.0-or-later
//! Parallel concatenation for Geometry.merge: arrays copied into one, blocks spread over threads.
//!
//! numpy's concatenate copies on one thread, and on a fresh output most of its time is the first touch of each
//! page; copying blocks in parallel spreads both. Bytes are copied as they are, so the result is bit-identical
//! to `np.concatenate` (the twin in `orrunfx.core.native.concat`).

use crate::guard;
use numpy::{PyReadonlyArray1, PyReadwriteArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

/// Bytes per block handed to one thread.
const BLOCK: usize = 1 << 20;

fn parts_of<'a, T>(out: &'a mut [T], lens: &[usize]) -> Vec<&'a mut [T]> {
    let mut rest = out;
    let mut got = Vec::with_capacity(lens.len());
    for &n in lens {
        let (a, b) = std::mem::take(&mut rest).split_at_mut(n);
        got.push(a);
        rest = b;
    }
    got
}

/// Copy `parts` (contiguous bytes) one after another into `out`, whose length must be their total.
#[pyfunction]
pub fn concat_bytes(
    py: Python<'_>,
    mut out: PyReadwriteArray1<'_, u8>,
    parts: Vec<PyReadonlyArray1<'_, u8>>,
) -> PyResult<()> {
    guard("concat_bytes", || {
        let srcs: Vec<&[u8]> = parts
            .iter()
            .map(|p| {
                p.as_slice()
                    .map_err(|_| PyValueError::new_err("concat: a part is not contiguous"))
            })
            .collect::<PyResult<_>>()?;
        let dst = out
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("concat: the output is not contiguous"))?;
        let lens: Vec<usize> = srcs.iter().map(|s| s.len()).collect();
        if lens.iter().sum::<usize>() != dst.len() {
            return Err(PyValueError::new_err(
                "concat: the output's length is not the parts' total",
            ));
        }
        py.detach(|| {
            let mut jobs: Vec<(&mut [u8], &[u8])> = Vec::new();
            for (d, s) in parts_of(dst, &lens).into_iter().zip(srcs) {
                jobs.extend(d.chunks_mut(BLOCK).zip(s.chunks(BLOCK)));
            }
            jobs.into_par_iter().for_each(|(d, s)| d.copy_from_slice(s));
        });
        Ok(())
    })
}

/// Like `concat_bytes` for int64 parts, adding `offsets[i]` to every value of part i (vertex and primitive
/// numbers shift by the elements of the inputs before it). Wrapping add, as numpy's int64 add.
#[pyfunction]
pub fn concat_offset_i64(
    py: Python<'_>,
    mut out: PyReadwriteArray1<'_, i64>,
    parts: Vec<PyReadonlyArray1<'_, i64>>,
    offsets: Vec<i64>,
) -> PyResult<()> {
    guard("concat_offset_i64", || {
        if offsets.len() != parts.len() {
            return Err(PyValueError::new_err("concat: one offset per part"));
        }
        let srcs: Vec<&[i64]> = parts
            .iter()
            .map(|p| {
                p.as_slice()
                    .map_err(|_| PyValueError::new_err("concat: a part is not contiguous"))
            })
            .collect::<PyResult<_>>()?;
        let dst = out
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("concat: the output is not contiguous"))?;
        let lens: Vec<usize> = srcs.iter().map(|s| s.len()).collect();
        if lens.iter().sum::<usize>() != dst.len() {
            return Err(PyValueError::new_err(
                "concat: the output's length is not the parts' total",
            ));
        }
        py.detach(|| {
            let n = BLOCK / 8;
            let mut jobs: Vec<(&mut [i64], &[i64], i64)> = Vec::new();
            for ((d, s), &o) in parts_of(dst, &lens).into_iter().zip(srcs).zip(&offsets) {
                jobs.extend(d.chunks_mut(n).zip(s.chunks(n)).map(|(a, b)| (a, b, o)));
            }
            jobs.into_par_iter().for_each(|(d, s, o)| {
                for (x, &y) in d.iter_mut().zip(s) {
                    *x = y.wrapping_add(o);
                }
            });
        });
        Ok(())
    })
}
