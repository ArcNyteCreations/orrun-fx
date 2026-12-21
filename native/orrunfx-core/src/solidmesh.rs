// SPDX-License-Identifier: GPL-3.0-or-later
//! Points and grid cells inside a closed triangle mesh. `winding_inside` seeds fractures
//! (orrunfx/destruction/fracture.py) and `voxel_fill` fills a mesh with cells for modal sound
//! (orrunfx/audio/modal/tetmesh.py). numpy twins there.

use numpy::ndarray::{Array2, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{count, filled, guard};

fn points(a: &ArrayView2<'_, f64>, what: &str) -> PyResult<Vec<[f64; 3]>> {
    if a.ncols() != 3 {
        return Err(PyValueError::new_err(format!("{what} must have 3 columns")));
    }
    Ok(a.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect())
}

fn triangles(a: &ArrayView2<'_, i64>, n: usize) -> PyResult<Vec<[usize; 3]>> {
    if a.ncols() != 3 {
        return Err(PyValueError::new_err("faces must have 3 columns"));
    }
    let mut out = Vec::with_capacity(a.nrows());
    for r in a.rows() {
        let mut t = [0usize; 3];
        for k in 0..3 {
            if r[k] < 0 || r[k] as usize >= n {
                return Err(PyValueError::new_err(format!(
                    "face vertex {} is outside 0..{n}",
                    r[k]
                )));
            }
            t[k] = r[k] as usize;
        }
        out.push(t);
    }
    Ok(out)
}

#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Whether the triangles' solid angles seen from `p` add up to more than half the sphere. Half of each solid
/// angle is atan2(det, den); instead of an atan2 per triangle, the complex numbers den + i det are multiplied (their
/// angles add) and the turns past +-pi are counted, so one atan2 at the end gives the sum.
fn inside(p: [f64; 3], v: &[[f64; 3]], t: &[[usize; 3]], rel: &mut Vec<[f64; 4]>) -> bool {
    rel.clear();
    rel.extend(v.iter().map(|q| {
        let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        [d[0], d[1], d[2], dot(d, d).sqrt()]
    }));
    let (mut re, mut im, mut turns) = (1.0f64, 0.0f64, 0i64);
    for &[i, j, k] in t {
        let (a4, b4, c4) = (rel[i], rel[j], rel[k]);
        let (a, b, c) = (
            [a4[0], a4[1], a4[2]],
            [b4[0], b4[1], b4[2]],
            [c4[0], c4[1], c4[2]],
        );
        let (la, lb, lc) = (a4[3], b4[3], c4[3]);
        let n = [
            b[1] * c[2] - b[2] * c[1],
            b[2] * c[0] - b[0] * c[2],
            b[0] * c[1] - b[1] * c[0],
        ];
        let det = dot(a, n);
        let den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb;
        let size = den.abs() + det.abs();
        if size == 0.0 {
            continue; // the point is on a corner of this triangle: atan2(0, 0) = 0
        }
        let (dr, di) = (den / size, det / size);
        let (r, m) = (re * dr - im * di, re * di + im * dr);
        // both angles on the same side of zero and the sum on the other: it went past half a turn
        if im >= 0.0 && di >= 0.0 && m < 0.0 {
            turns += 1;
        } else if im < 0.0 && di < 0.0 && m >= 0.0 {
            turns -= 1;
        }
        let s = r.abs() + m.abs();
        (re, im) = (r / s, m / s);
    }
    let w = turns as f64 + im.atan2(re) / (2.0 * std::f64::consts::PI);
    w > 0.5
}

/// True where points (n, 3) are inside the closed mesh (generalised winding number > 1/2).
#[pyfunction]
pub fn winding_inside<'py>(
    py: Python<'py>,
    p: PyReadonlyArray2<'py, f64>,
    v: PyReadonlyArray2<'py, f64>,
    f: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    guard("winding_inside", || {
        let pts = points(&p.as_array(), "points")?;
        let verts = points(&v.as_array(), "vertices")?;
        let tris = triangles(&f.as_array(), verts.len())?;
        let out: Vec<bool> = py.detach(|| {
            pts.par_iter()
                .map_init(Vec::new, |rel, &x| inside(x, &verts, &tris, rel))
                .collect()
        });
        Ok(out.into_pyarray(py))
    })
}

/// The largest grid `voxel_fill` walks (4096 cells a side): past it the cells inside would not fit in memory.
const MAX_CELLS: usize = 1 << 36;

/// One triangle ready for rays along +x: its corners' (x, y, z) and twice its area on the yz plane.
struct Wall {
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    det: f64,
}

/// Cells (i, j, k) of the grid lo + (cell + 1/2) h whose centre is inside the closed mesh, by crossing parity of
/// a ray along +x per (j, k). Rows run over j, then k, then i.
#[pyfunction]
pub fn voxel_fill<'py>(
    py: Python<'py>,
    v: PyReadonlyArray2<'py, f64>,
    f: PyReadonlyArray2<'py, i64>,
    lo: [f64; 3],
    h: [f64; 3],
    n: [usize; 3],
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    guard("voxel_fill", || {
        let verts = points(&v.as_array(), "vertices")?;
        let tris = triangles(&f.as_array(), verts.len())?;
        if !verts.iter().flatten().all(|x| x.is_finite()) {
            return Err(PyValueError::new_err("mesh vertices must be finite"));
        }
        if !(lo.iter().all(|x| x.is_finite()) && h.iter().all(|x| x.is_finite() && *x > 0.0)) {
            return Err(PyValueError::new_err(
                "the grid needs a finite corner and positive cells",
            ));
        }
        if count(&n, "voxel_fill grid")? > MAX_CELLS {
            return Err(PyValueError::new_err(
                "voxel_fill: the grid has too many cells",
            ));
        }
        let mut rays: Vec<Vec<u32>> = filled(
            count(&[n[1]], "voxel_fill rows")?,
            Vec::new(),
            "voxel_fill rows",
        )?;
        let rows: Vec<Vec<[i64; 3]>> = py.detach(|| {
            let walls: Vec<Wall> = tris
                .iter()
                .filter_map(|t| {
                    let (a, b, c) = (verts[t[0]], verts[t[1]], verts[t[2]]);
                    let det = (b[1] - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (b[2] - a[2]);
                    (det.abs() > 1e-300).then_some(Wall { a, b, c, det })
                })
                .collect();
            // the rows (j) and columns (k) a triangle can meet, one spare either side
            let span = |t: &Wall, ax: usize| {
                let (x, y, z) = (t.a[ax], t.b[ax], t.c[ax]);
                let cell = |q: f64| (q - lo[ax]) / h[ax] - 0.5;
                let first = (cell(x.min(y).min(z)).floor() - 1.0).max(0.0) as usize;
                let last = (cell(x.max(y).max(z)).ceil() + 1.0).max(-1.0);
                (first, ((last + 1.0) as usize).min(n[ax]))
            };
            for (i, t) in walls.iter().enumerate() {
                let (s, e) = span(t, 1);
                for r in rays.iter_mut().take(e).skip(s) {
                    r.push(i as u32);
                }
            }
            rays.par_iter()
                .enumerate()
                .map(|(j, mine)| {
                    let mut hits: Vec<(usize, f64)> = Vec::new(); // (k, x) of every crossing in this row
                                                                  // a tiny offset keeps rays off shared edges of the grid-aligned meshes we often get
                    let py = lo[1] + (j as f64 + 0.5) * h[1] + 1.234e-7 * h[1];
                    for &i in mine {
                        let t = &walls[i as usize];
                        let Wall { a, b, c, det } = t;
                        let (s, e) = span(t, 2);
                        for k in s..e {
                            let pz = lo[2] + (k as f64 + 0.5) * h[2] + 2.345e-7 * h[2];
                            let u =
                                ((py - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (pz - a[2])) / det;
                            let w =
                                ((b[1] - a[1]) * (pz - a[2]) - (py - a[1]) * (b[2] - a[2])) / det;
                            if u >= 0.0 && w >= 0.0 && u + w <= 1.0 {
                                hits.push((k, a[0] + u * (b[0] - a[0]) + w * (c[0] - a[0])));
                            }
                        }
                    }
                    hits.sort_unstable_by(|p, q| p.0.cmp(&q.0).then(p.1.total_cmp(&q.1)));
                    let mut out = Vec::new();
                    for ray in hits.chunk_by(|p, q| p.0 == q.0) {
                        let mut below = 0;
                        for i in 0..n[0] {
                            let at = lo[0] + (i as f64 + 0.5) * h[0];
                            while below < ray.len() && ray[below].1 < at {
                                below += 1;
                            }
                            if below % 2 == 1 {
                                out.push([i as i64, j as i64, ray[0].0 as i64]);
                            }
                        }
                    }
                    out
                })
                .collect()
        });
        let total: usize = rows.iter().map(Vec::len).sum();
        let mut flat: Vec<i64> = Vec::new();
        flat.try_reserve_exact(count(&[total, 3], "voxel_fill cells")?)
            .map_err(|_| PyValueError::new_err("voxel_fill: not enough memory for the cells"))?;
        flat.extend(rows.into_iter().flatten().flatten());
        let out = Array2::from_shape_vec((total, 3), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(out.into_pyarray(py))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
    const V: [[f64; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];

    #[test]
    fn a_tetrahedron_holds_its_middle_only() {
        let mut rel = Vec::new();
        assert!(inside([0.1, 0.1, 0.1], &V, &T, &mut rel));
        assert!(!inside([0.6, 0.6, 0.6], &V, &T, &mut rel));
        assert!(!inside([-0.1, 0.1, 0.1], &V, &T, &mut rel));
        // wound inwards the winding number is -1: not inside
        let flipped: Vec<[usize; 3]> = T.iter().map(|t| [t[0], t[2], t[1]]).collect();
        assert!(!inside([0.1, 0.1, 0.1], &V, &flipped, &mut rel));
        // two copies wind twice round the middle
        let twice: Vec<[usize; 3]> = T.iter().chain(T.iter()).copied().collect();
        assert!(inside([0.1, 0.1, 0.1], &V, &twice, &mut rel));
    }
}
