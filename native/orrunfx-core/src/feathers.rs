// SPDX-License-Identifier: GPL-3.0-or-later
//! Points against bent feather sheets (orrunfx/hair/feather_layers.py `beside`): the same IEEE operations in the same
//! order as the numpy twin, so the result is bit for bit the same.

use numpy::{
    IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{count, filled, guard};

const EPS: f64 = 1e-12;
const OUT: usize = 7; // station, x, height, how far outside, normal

fn mix_unit(a: &[f64], b: &[f64], t: f64) -> [f64; 3] {
    let s = 1.0 - t;
    let v = [
        a[0] * s + b[0] * t,
        a[1] * s + b[1] * t,
        a[2] * s + b[2] * t,
    ];
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(EPS);
    [v[0] / l, v[1] / l, v[2] / l]
}

struct Sheet<'a> {
    p: &'a [f64], // (K, 3)
    t: &'a [f64],
    n: &'a [f64],
    x: &'a [f64],
    wide: &'a [f64], // (2, K)
    cup: f64,
    length: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: &[f64], b: &[f64]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn beside(s: &Sheet, q: &[f64], out: &mut [f64]) {
    let k = s.p.len() / 3;
    let row = |a: &'_ [f64], i: usize| [a[3 * i], a[3 * i + 1], a[3 * i + 2]];
    let (mut best, mut near) = (f64::INFINITY, 0);
    for (i, a) in s.p.as_chunks::<3>().0.iter().enumerate() {
        let d = sub(q, a);
        let d = dot(&d, &d);
        if d < best {
            (best, near) = (d, i);
        }
    }
    let ahead = dot(&sub(q, &row(s.p, near)), &row(s.t, near)) >= 0.0;
    let mut c = if ahead { near } else { near.saturating_sub(1) }.min(k - 2);
    let e = sub(&row(s.p, c + 1), &row(s.p, c));
    let d = sub(q, &row(s.p, c));
    let mut at = c as f64 + dot(&d, &e) / dot(&e, &e).max(EPS);
    if c > 0 && at < c as f64 {
        at = c as f64;
    } else if c < k - 2 && at > c as f64 + 1.0 {
        at = c as f64 + 1.0;
    }
    // the sheet turns and twists along the shaft, so the place straight over a point is not quite where the shaft is nearest
    let (mut w, mut l2, mut x, mut z, mut n) = (0.0, 0.0, 0.0, 0.0, [0.0; 3]);
    for turn in 0..3 {
        c = (at.max(0.0) as usize).min(k - 2);
        w = (at - c as f64).clamp(0.0, 1.0);
        let a = row(s.p, c);
        let e = sub(&row(s.p, c + 1), &a);
        let ee = dot(&e, &e);
        l2 = ee.max(EPS);
        n = mix_unit(&row(s.n, c), &row(s.n, c + 1), w);
        let side = mix_unit(&row(s.x, c), &row(s.x, c + 1), w);
        let r = [
            q[0] - a[0] - w * e[0],
            q[1] - a[1] - w * e[1],
            q[2] - a[2] - w * e[2],
        ];
        x = dot(&r, &side);
        z = dot(&r, &n);
        if turn < 2 {
            let wider = (ee + x * dot(&sub(&row(s.x, c + 1), &row(s.x, c)), &e)).max(0.25 * l2);
            let rest = [
                r[0] - x * side[0] - z * n[0],
                r[1] - x * side[1] - z * n[1],
                r[2] - x * side[2] - z * n[2],
            ];
            at = c as f64 + w + dot(&rest, &e) / wider;
        }
    }
    let past = ((-at).max(0.0) + (at - (k as f64 - 1.0)).max(0.0)) * l2.sqrt();
    let half = &s.wide[if x > 0.0 { k } else { 0 }..];
    let reach = half[c] * (1.0 - w) + half[c + 1] * w;
    let m = x.abs().min(reach);
    out[0] = c as f64 + w;
    out[1] = x;
    out[2] = z + s.cup * (m * m) / s.length;
    out[3] = (x.abs() - reach).max(0.0) + past;
    out[4..7].copy_from_slice(&n);
}

/// Points `q` (m * n, 3), `n` in a row for each sheet named in `which` (m,), against sheets of K stations each: (m * n, 7) rows
/// of station, x, height over the sheet, how far outside it, and its normal there.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn feather_beside<'py>(
    py: Python<'py>,
    p: PyReadonlyArray3<'py, f64>,
    t: PyReadonlyArray3<'py, f64>,
    n: PyReadonlyArray3<'py, f64>,
    x: PyReadonlyArray3<'py, f64>,
    wide: PyReadonlyArray3<'py, f64>,
    cup: PyReadonlyArray1<'py, f64>,
    length: PyReadonlyArray1<'py, f64>,
    which: PyReadonlyArray1<'py, i64>,
    q: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    guard("feather_beside", || {
        let shape = p.shape().to_vec();
        let (s, k) = (shape[0], shape[1]);
        if shape[2] != 3 || k < 2 || t.shape() != shape || n.shape() != shape || x.shape() != shape
        {
            return Err(PyValueError::new_err(
                "feather_beside: p, t, n and x are (S, K, 3) with K >= 2",
            ));
        }
        if wide.shape() != [s, 2, k] || cup.len() != s || length.len() != s {
            return Err(PyValueError::new_err(
                "feather_beside: wide is (S, 2, K), cup and length are (S,)",
            ));
        }
        let m = which.len();
        let rows = q.shape()[0];
        if q.shape()[1] != 3 || (m == 0 && rows != 0) || (m > 0 && rows % m != 0) {
            return Err(PyValueError::new_err("feather_beside: q is (m * n, 3)"));
        }
        let (p, t, n, x) = (p.as_slice()?, t.as_slice()?, n.as_slice()?, x.as_slice()?);
        let (wide, cup, length) = (wide.as_slice()?, cup.as_slice()?, length.as_slice()?);
        let (which, q) = (which.as_slice()?, q.as_slice()?);
        if which.iter().any(|&w| w < 0 || w as usize >= s) {
            return Err(PyValueError::new_err(
                "feather_beside: a sheet number is out of range",
            ));
        }
        let mut out = filled(
            count(&[rows, OUT], "feather_beside")?,
            0.0f64,
            "feather_beside",
        )?;
        let each = rows.checked_div(m).unwrap_or(0);
        if each > 0 {
            py.detach(|| {
                out.par_chunks_mut(each * OUT)
                    .zip(q.par_chunks(each * 3))
                    .zip(which.par_iter())
                    .with_min_len(16)
                    .for_each(|((o, q), &w)| {
                        let w = w as usize;
                        let (a, b) = (3 * k * w, 3 * k * (w + 1));
                        let sheet = Sheet {
                            p: &p[a..b],
                            t: &t[a..b],
                            n: &n[a..b],
                            x: &x[a..b],
                            wide: &wide[2 * k * w..2 * k * (w + 1)],
                            cup: cup[w],
                            length: length[w],
                        };
                        for (o, q) in o
                            .as_chunks_mut::<OUT>()
                            .0
                            .iter_mut()
                            .zip(q.as_chunks::<3>().0)
                        {
                            beside(&sheet, q, o);
                        }
                    });
            });
        }
        let a = numpy::ndarray::Array2::from_shape_vec((rows, OUT), out)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(a.into_pyarray(py))
    })
}
