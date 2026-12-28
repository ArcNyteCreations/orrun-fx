// SPDX-License-Identifier: GPL-3.0-or-later
//! Closest-point and ray queries on a triangle mesh's BVH (mesh.rs), for the character skin, prop baking and hair
//! growth (orrunfx/unified/meshquery.py; numpy twin there: the same answers up to ties between equally near
//! triangles). They replaced Warp's wp.Mesh queries: everything but the simulations is off Warp.

use std::sync::Arc;

use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::bricks::take_meshes;
use crate::guard;
use crate::mesh::Mesh;

fn rows3(a: &PyReadonlyArray2<'_, f64>, what: &str) -> PyResult<Vec<[f64; 3]>> {
    let a = a.as_array();
    if a.ncols() != 3 {
        return Err(PyValueError::new_err(format!("{what} must have 3 columns")));
    }
    Ok(a.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect())
}

type Hits<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<f64>>,
);

fn pack<'py>(py: Python<'py>, rows: Vec<(f64, i64, [f64; 3])>) -> Hits<'py> {
    let n = rows.len();
    let mut d = Array1::<f64>::zeros(n);
    let mut f = Array1::<i64>::zeros(n);
    let mut b = Array2::<f64>::zeros((n, 3));
    for (i, (x, t, w)) in rows.into_iter().enumerate() {
        d[i] = x;
        f[i] = t;
        for k in 0..3 {
            b[[i, k]] = w[k];
        }
    }
    (d.into_pyarray(py), f.into_pyarray(py), b.into_pyarray(py))
}

/// A triangle mesh's BVH (points (n, 3) float64, triangles (m, 3) int64; welded for a meaningful sign).
#[pyclass(module = "orrunfx_core", frozen)]
pub struct MeshBvh {
    pub(crate) mesh: Arc<Mesh>,
}

#[pymethods]
impl MeshBvh {
    #[new]
    fn new(
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f64>,
        tris: PyReadonlyArray2<'_, i64>,
    ) -> PyResult<Self> {
        guard("MeshBvh", || {
            let mut ms = take_meshes(py, Some(vec![(points, tris)]))?;
            Ok(MeshBvh { mesh: ms.remove(0) })
        })
    }

    /// (signed distance, closest triangle, barycentrics (m, 3)) at points (m, 3); the sign from the closest
    /// feature's angle-weighted pseudonormal. A NaN point gives (NaN, -1, 0).
    fn query<'py>(&self, py: Python<'py>, p: PyReadonlyArray2<'py, f64>) -> PyResult<Hits<'py>> {
        guard("MeshBvh.query", || {
            let pts = rows3(&p, "points")?;
            let m = &self.mesh;
            let rows: Vec<(f64, i64, [f64; 3])> = py.detach(|| {
                pts.par_iter()
                    .map(|&x| {
                        let (d, t, c) = m.query(x);
                        if t == u32::MAX {
                            (d, -1, [0.0; 3])
                        } else {
                            (d, t as i64, m.bary(t, c))
                        }
                    })
                    .collect()
            });
            Ok(pack(py, rows))
        })
    }

    /// First hits of rays o + t d with 0 <= t <= tmax (per ray): (t or -1, triangle or -1, barycentrics (m, 3)).
    fn ray<'py>(
        &self,
        py: Python<'py>,
        o: PyReadonlyArray2<'py, f64>,
        d: PyReadonlyArray2<'py, f64>,
        tmax: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Hits<'py>> {
        guard("MeshBvh.ray", || {
            let (oo, dd) = (rows3(&o, "origins")?, rows3(&d, "directions")?);
            let tm = tmax.as_array().to_vec();
            if dd.len() != oo.len() || tm.len() != oo.len() {
                return Err(PyValueError::new_err(
                    "ray: origins, directions and tmax differ in length",
                ));
            }
            let m = &self.mesh;
            let rows: Vec<(f64, i64, [f64; 3])> = py.detach(|| {
                (0..oo.len())
                    .into_par_iter()
                    .map(|i| match m.ray(oo[i], dd[i], tm[i]) {
                        Some((t, ti, u, v)) => (t, ti as i64, [1.0 - u - v, u, v]),
                        None => (-1.0, -1, [0.0; 3]),
                    })
                    .collect()
            });
            Ok(pack(py, rows))
        })
    }

    /// How many times the mesh goes round each point (m, 3): 1 inside a closed one, 0 outside. Small holes do little
    /// harm. Parts of the mesh further off than three times their size count as one.
    fn winding<'py>(
        &self,
        py: Python<'py>,
        p: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        guard("MeshBvh.winding", || {
            let pts = rows3(&p, "points")?;
            let m = &self.mesh;
            let out: Vec<f64> = py.detach(|| {
                let far = m.far_fields();
                pts.par_iter().map(|&x| m.winding(x, &far, 3.0)).collect()
            });
            Ok(out.into_pyarray(py))
        })
    }

    /// Which triangles (t,) cut through one of the triangles `some`, or are one of `some` and cut: mesh.rs `cut_by`.
    fn cut<'py>(
        &self,
        py: Python<'py>,
        some: PyReadonlyArray1<'py, i64>,
        folded: bool,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        guard("MeshBvh.cut", || {
            let m = &self.mesh;
            let some = some.as_array().to_vec();
            if some.iter().any(|&i| i < 0 || i as usize >= m.t.len()) {
                return Err(PyValueError::new_err("cut: there is no such triangle"));
            }
            let mut out = vec![false; m.t.len()];
            let found: Vec<Vec<u32>> = py.detach(|| {
                some.par_iter()
                    .map(|&i| {
                        let mut hit = Vec::new();
                        m.cut_by(i as u32, folded, &mut hit);
                        hit
                    })
                    .collect()
            });
            for (&i, hit) in some.iter().zip(&found) {
                out[i as usize] |= !hit.is_empty();
                for &j in hit {
                    out[j as usize] = true;
                }
            }
            Ok(out.into_pyarray(py))
        })
    }
}
