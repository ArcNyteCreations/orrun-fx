// SPDX-License-Identifier: GPL-3.0-or-later
//! Area-weighted normals at a triangle mesh's points, for everything the live view draws from bare points and triangles.
//! It runs once a frame for what moves, on the window's own thread, so it must be quick and let go of Python's lock.

use crate::guard;
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

const BLOCK: usize = 4096;

/// (n, 3) unit normals; a point no triangle uses gets zeros. The faces are added in their own order, so the answer
/// doesn't depend on the number of threads.
#[pyfunction]
pub fn vertex_normals<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'_, f64>,
    triangles: PyReadonlyArray2<'_, i64>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    guard("vertex_normals", || {
        if points.shape()[1] != 3 || triangles.shape()[1] != 3 {
            return Err(PyValueError::new_err(
                "vertex_normals needs (n, 3) points and (t, 3) triangles",
            ));
        }
        let n = points.shape()[0];
        let bad = |_| PyValueError::new_err("vertex_normals needs contiguous arrays");
        let (p, t) = (
            points.as_slice().map_err(bad)?,
            triangles.as_slice().map_err(bad)?,
        );
        let out = py.detach(|| -> Option<Vec<f32>> {
            if t.par_iter().any(|&i| i < 0 || i as usize >= n) {
                return None;
            }
            let at = |i: i64| {
                let i = 3 * i as usize;
                [p[i], p[i + 1], p[i + 2]]
            };
            let faces: Vec<[f64; 3]> = t
                .par_chunks_exact(3)
                .with_min_len(BLOCK)
                .map(|f| {
                    let (a, b, c) = (at(f[0]), at(f[1]), at(f[2]));
                    let (u, v) = (
                        [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
                        [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
                    );
                    [
                        u[1] * v[2] - u[2] * v[1],
                        u[2] * v[0] - u[0] * v[2],
                        u[0] * v[1] - u[1] * v[0],
                    ]
                })
                .collect();
            let mut sum = vec![[0.0f64; 3]; n];
            for (f, k) in t.as_chunks::<3>().0.iter().zip(&faces) {
                for &i in f {
                    let s = &mut sum[i as usize];
                    s[0] += k[0];
                    s[1] += k[1];
                    s[2] += k[2];
                }
            }
            let mut out = vec![0.0f32; 3 * n];
            out.par_chunks_exact_mut(3)
                .zip(&sum)
                .with_min_len(BLOCK)
                .for_each(|(o, s)| {
                    let l = ((s[0] * s[0] + s[1] * s[1]) + s[2] * s[2])
                        .sqrt()
                        .max(1e-12);
                    for k in 0..3 {
                        o[k] = (s[k] / l) as f32;
                    }
                });
            Some(out)
        });
        let out = out.ok_or_else(|| {
            PyValueError::new_err("vertex_normals: a triangle names a point that isn't there")
        })?;
        let arr = Array2::from_shape_vec((n, 3), out)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    })
}
