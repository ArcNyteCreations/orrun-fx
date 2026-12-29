// SPDX-License-Identifier: GPL-3.0-or-later
//! A field's surface cells drawn as shaded discs into a picture, for the view without a graphics card
//! (orrunfx/app/soft_field.py `splat`). Rows of the picture are drawn in bands beside each other.

use numpy::ndarray::{ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{count, filled, guard};

const BAND: usize = 16; // rows of the picture drawn by one job
const MOST_REACH: i64 = 4096; // pixels each way from a cell's middle

struct Cells<'a> {
    xy: ArrayView2<'a, f64>,
    lean: ArrayView2<'a, f64>,
    squash: ArrayView1<'a, f64>,
    size: ArrayView1<'a, f64>,
    reach: ArrayView1<'a, i64>,
}

impl Cells<'_> {
    /// Calls `f(pixel of the band, how far from the middle: 0 to 1, squared)` for cell `i`'s pixels in rows `y0..y1`.
    #[inline]
    fn each(&self, i: usize, w: usize, y0: usize, y1: usize, mut f: impl FnMut(usize, f64)) {
        let r = self.reach[i];
        let (px, py) = (self.xy[[i, 0]], self.xy[[i, 1]]);
        let (ax, ay) = (px.floor() as i64, py.floor() as i64);
        let (top, end) = (
            ay.saturating_sub(r).max(y0 as i64),
            ay.saturating_add(r + 1).min(y1 as i64),
        );
        let (left, right) = (
            ax.saturating_sub(r).max(0),
            ax.saturating_add(r + 1).min(w as i64),
        );
        let rad = (0.75 * self.size[i]).max(0.75);
        let rad2 = rad * rad;
        let (lx, ly, q) = (self.lean[[i, 0]], self.lean[[i, 1]], self.squash[i]);
        for y in top..end {
            let ey = y as f64 + 0.5 - py;
            let row = (y as usize - y0) * w;
            for x in left..right {
                let ex = x as f64 + 0.5 - px;
                let along = ex * lx + ey * ly;
                let off = ex * ex + ey * ey + q * (along * along);
                if off <= rad2 {
                    f(row + x as usize, off / rad2);
                }
            }
        }
    }
}

/// (shade (w * h * columns), covered (w * h)) of cells at `xy` pixels and depth `z`, `size` pixels and `cell` metres wide.
/// The nearest cells of a pixel, one layer of the surface, share it by how near its middle each is.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn splat_cells<'py>(
    py: Python<'py>,
    xy: PyReadonlyArray2<'_, f64>,
    z: PyReadonlyArray1<'_, f64>,
    size: PyReadonlyArray1<'_, f64>,
    reach: PyReadonlyArray1<'_, i64>,
    lean: PyReadonlyArray2<'_, f64>,
    squash: PyReadonlyArray1<'_, f64>,
    cell: PyReadonlyArray1<'_, f64>,
    shade: PyReadonlyArray2<'_, f64>,
    w: usize,
    h: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<bool>>)> {
    guard("splat_cells", || {
        let (z, cell, shade) = (z.as_array(), cell.as_array(), shade.as_array());
        let c = Cells {
            xy: xy.as_array(),
            lean: lean.as_array(),
            squash: squash.as_array(),
            size: size.as_array(),
            reach: reach.as_array(),
        };
        let (n, k) = shade.dim();
        if c.xy.dim() != (n, 2)
            || c.lean.dim() != (n, 2)
            || [
                z.len(),
                cell.len(),
                c.squash.len(),
                c.size.len(),
                c.reach.len(),
            ] != [n; 5]
        {
            return Err(PyValueError::new_err(
                "splat_cells: one row of everything for each cell",
            ));
        }
        if w == 0 || h == 0 || k == 0 {
            return Err(PyValueError::new_err("splat_cells: an empty picture"));
        }
        if c.reach.iter().any(|r| !(0..=MOST_REACH).contains(r)) {
            return Err(PyValueError::new_err("splat_cells: a reach out of range"));
        }
        let px = count(&[w, h], "splat_cells")?;
        let mut out = filled(count(&[px, k], "splat_cells")?, 0.0f64, "splat_cells")?;
        let mut covered = filled(px, false, "splat_cells")?;
        py.detach(|| {
            out.par_chunks_mut(BAND * w * k)
                .zip(covered.par_chunks_mut(BAND * w))
                .enumerate()
                .for_each(|(b, (out, covered))| {
                    let m = covered.len();
                    let (y0, y1) = (b * BAND, b * BAND + m / w);
                    // the nearest depth, and as thick a layer as the nearest cell is wide
                    let mut near = vec![(f64::INFINITY, f64::INFINITY); m];
                    for i in 0..n {
                        let d = (z[i], cell[i]);
                        c.each(i, w, y0, y1, |p, _| {
                            let at = &mut near[p];
                            if d.0 < at.0 || (d.0 == at.0 && d.1 < at.1) {
                                *at = d;
                            }
                        });
                    }
                    let mut sums = vec![0.0f64; m];
                    for i in 0..n {
                        c.each(i, w, y0, y1, |p, off| {
                            if z[i] <= near[p].0 + 1.5 * near[p].1 {
                                let g = (-2.0 * off).exp();
                                sums[p] += g;
                                for j in 0..k {
                                    out[p * k + j] += g * shade[[i, j]];
                                }
                            }
                        });
                    }
                    for (p, s) in sums.iter().enumerate() {
                        if *s > 0.0 {
                            covered[p] = true;
                            out[p * k..(p + 1) * k].iter_mut().for_each(|v| *v /= s);
                        }
                    }
                });
        });
        Ok((out.into_pyarray(py), covered.into_pyarray(py)))
    })
}
