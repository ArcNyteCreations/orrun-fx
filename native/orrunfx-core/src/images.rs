// SPDX-License-Identifier: GPL-3.0-or-later
//! Images laid on paint samples (orrunfx/paint/fills.py), natively.
//!
//! * `triplanar_read`: an image seen along x, y and z at every sample, mixed by the samples' weights. The same
//!   float64 operations in the same order as the numpy twin (`fills._triplanar`), so the same bits.
//!
//! numpy does this in some hundred steps, and in the app each may wait for the window's thread to let go of the
//! GIL; here it is released once for all of it.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::guard;

/// The image's (u, v) axes seen along x, y and z.
const AXES: [(usize, usize); 3] = [(1, 2), (0, 2), (0, 1)];
/// An axis that shows less than this is not read.
pub const LEAST: f64 = 1e-10;

/// u modulo 1, from 0 up, as numpy's mod.
#[inline]
fn wrap(u: f64) -> f64 {
    let m = u % 1.0;
    if m < 0.0 {
        m + 1.0
    } else {
        m
    }
}

/// Bilinear rgba of `img` (h, w, 4) repeated over the plane, v up.
#[inline]
fn read(img: &[f64], h: usize, w: usize, u: f64, v: f64) -> [f64; 4] {
    let x = wrap(u) * w as f64 - 0.5;
    let y = (1.0 - wrap(v)) * h as f64 - 0.5;
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let xi = |d: i64| (x0 as i64 + d).rem_euclid(w as i64) as usize;
    let yi = |d: i64| (y0 as i64 + d).rem_euclid(h as i64) as usize;
    let at = |xi: usize, yi: usize| &img[(yi * w + xi) * 4..(yi * w + xi) * 4 + 4];
    let (x0, x1, y0, y1) = (xi(0), xi(1), yi(0), yi(1));
    let (a, b, c, d) = (at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1));
    std::array::from_fn(|k| {
        a[k] * (1.0 - fx) * (1.0 - fy)
            + b[k] * fx * (1.0 - fy)
            + c[k] * (1.0 - fx) * fy
            + d[k] * fx * fy
    })
}

type Read<'py> = (Bound<'py, PyArray2<f64>>, Option<Bound<'py, PyArray2<f64>>>);

/// `img` (h, w, 4) float64 at samples `q` (n, 3) (positions in tiles), seen along each axis by the weights `w`
/// (n, 3): rgba (n, 4). With `slope` (x, y) also the bend (n, 3) a normal map gives: its red and green, -1 to 1,
/// times `slope`, along the image's axes.
#[pyfunction]
#[pyo3(signature = (img, q, w, slope=None))]
pub fn triplanar_read<'py>(
    py: Python<'py>,
    img: PyReadonlyArray3<'py, f64>,
    q: PyReadonlyArray2<'py, f64>,
    w: PyReadonlyArray2<'py, f64>,
    slope: Option<(f64, f64)>,
) -> PyResult<Read<'py>> {
    guard("triplanar_read", || {
        let (ih, iw, c) = img.as_array().dim();
        let n = q.as_array().nrows();
        if c != 4 || ih == 0 || iw == 0 || q.as_array().ncols() != 3 || w.as_array().dim() != (n, 3)
        {
            return Err(PyValueError::new_err(
                "triplanar_read: img (h, w, 4), q (n, 3), w (n, 3)",
            ));
        }
        let bad = |_| PyValueError::new_err("triplanar_read: arrays must be C-contiguous");
        let (im, qs, ws) = (
            img.as_slice().map_err(bad)?,
            q.as_slice().map_err(bad)?,
            w.as_slice().map_err(bad)?,
        );
        let mut rgba = vec![0.0f64; n * 4];
        let mut bend = vec![0.0f64; if slope.is_some() { n * 3 } else { 0 }];
        py.detach(|| {
            let one = |i: usize, out: &mut [f64], mut nrm: Option<&mut [f64]>| {
                for (a, &(u, v)) in AXES.iter().enumerate() {
                    let wa = ws[3 * i + a];
                    if wa.is_nan() || wa <= LEAST {
                        continue;
                    }
                    let got = read(im, ih, iw, qs[3 * i + u], qs[3 * i + v]);
                    for k in 0..4 {
                        out[k] += wa * got[k];
                    }
                    if let (Some(t), Some((sx, sy))) = (nrm.as_deref_mut(), slope) {
                        t[u] += wa * ((got[0] * 2.0 - 1.0) * sx);
                        t[v] += wa * ((got[1] * 2.0 - 1.0) * sy);
                    }
                }
            };
            if slope.is_some() {
                rgba.par_chunks_mut(4)
                    .zip(bend.par_chunks_mut(3))
                    .enumerate()
                    .with_min_len(4096)
                    .for_each(|(i, (o, t))| one(i, o, Some(t)));
            } else {
                rgba.par_chunks_mut(4)
                    .enumerate()
                    .with_min_len(4096)
                    .for_each(|(i, o)| one(i, o, None));
            }
        });
        let grid = |v: Vec<f64>, k: usize| {
            Array2::from_shape_vec((n, k), v)
                .expect("shape")
                .into_pyarray(py)
        };
        Ok((grid(rgba, 4), slope.map(|_| grid(bend, 3))))
    })
}
