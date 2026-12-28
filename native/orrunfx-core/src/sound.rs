// SPDX-License-Identifier: GPL-3.0-or-later
//! The sample loops of the modal sounds (orrunfx/audio/modal): modes that ring, bubbles that sing, and how much air moving
//! water folds in. They ran as Warp kernels before. Sums are taken in a fixed order, so a sound is the same on every run.

use numpy::ndarray::Array1;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{filled, guard};

/// Most buffers the modes are summed in.
const PARTS: usize = 16;
/// Below this a mode is silent, and costs nothing until it is struck again.
const SILENT: f64 = 1e-30;
/// Samples of one run of the bubbles' sum.
const RUN: usize = 4_096;
/// A bubble rings until it is 60 dB down: ln(1000).
const RINGS: f64 = 6.91;

fn bad(what: &str) -> PyErr {
    PyValueError::new_err(what.to_string())
}

struct Mode {
    a1: f64,
    a2: f64,
    weight: f64,
    gain: f64,
}

/// `modes` modes, each a two-pole resonator of radius `radius`, `cosine` its cosine times that, summed by `weight`. `hits`: the sample of
/// each strike, in order; `now`, `before`: (hits, modes) what a strike adds to a mode at that sample and the one before.
/// `damp`: per sample, what is left of a swing held by a contact; `drive`: a force per sample that pushes each mode by `gain`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (radius, cosine, weight, hits, now, before, damp, drive=None, gain=None))]
pub fn ring_modes<'py>(
    py: Python<'py>,
    radius: PyReadonlyArray1<'_, f64>,
    cosine: PyReadonlyArray1<'_, f64>,
    weight: PyReadonlyArray1<'_, f64>,
    hits: PyReadonlyArray1<'_, i64>,
    now: PyReadonlyArray2<'_, f64>,
    before: PyReadonlyArray2<'_, f64>,
    damp: PyReadonlyArray1<'_, f64>,
    drive: Option<PyReadonlyArray1<'_, f64>>,
    gain: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    guard("ring_modes", || {
        let (r, c, w) = (radius.as_array(), cosine.as_array(), weight.as_array());
        let k = r.len();
        let hits = hits.as_array().to_vec();
        let damp = damp.as_array().to_vec();
        let n = damp.len();
        let (now, before) = (now.as_array().to_owned(), before.as_array().to_owned());
        let drive = drive.map(|d| d.as_array().to_vec());
        let gain = gain.map(|g| g.as_array().to_vec());
        if c.len() != k || w.len() != k || now.dim() != (hits.len(), k) || before.dim() != now.dim()
        {
            return Err(bad("ring_modes: the modes' arrays don't fit each other"));
        }
        if drive.is_some() != gain.is_some()
            || drive.as_ref().is_some_and(|d| d.len() != n)
            || gain.as_ref().is_some_and(|g| g.len() != k)
        {
            return Err(bad(
                "ring_modes: a drive needs a force per sample and a gain per mode",
            ));
        }
        let modes: Vec<Mode> = (0..k)
            .map(|i| Mode {
                a1: 2.0 * c[i],
                a2: r[i] * r[i],
                weight: w[i],
                gain: gain.as_ref().map_or(0.0, |g| g[i]),
            })
            .collect();
        let each = k.div_ceil(PARTS).max(1);
        let mut sums = Vec::new();
        for _ in 0..k.div_ceil(each) {
            sums.push(filled(n, 0.0f64, "ring_modes")?);
        }
        let ring = |m: &Mode, i: usize, out: &mut [f64]| {
            let (mut y0, mut y1, mut h) = (0.0f64, 0.0f64, 0);
            for s in 0..n {
                while h < hits.len() && hits[h] <= s as i64 {
                    y0 += now[[h, i]];
                    y1 += before[[h, i]];
                    h += 1;
                }
                let f = drive.as_ref().map_or(0.0, |d| m.gain * d[s]);
                if y0.abs() < SILENT && y1.abs() < SILENT && f == 0.0 {
                    (y0, y1) = (0.0, 0.0);
                    if h == hits.len() && drive.is_none() {
                        return;
                    }
                    continue;
                }
                out[s] += m.weight * y0;
                let y2 = damp[s] * (m.a1 * y0 - damp[s] * m.a2 * y1) + f;
                (y1, y0) = (y0, y2);
            }
        };
        let out = py.detach(|| {
            sums.par_iter_mut().enumerate().for_each(|(p, out)| {
                for (i, m) in modes.iter().enumerate().skip(p * each).take(each) {
                    ring(m, i, out);
                }
            });
            let mut sums = sums.into_iter();
            let mut all = sums.next().unwrap_or_else(|| vec![0.0; n]);
            for one in sums {
                all.iter_mut().zip(&one).for_each(|(a, b)| *a += b);
            }
            all
        });
        Ok(Array1::from_vec(out).into_pyarray(py))
    })
}

/// The pressure of bubbles in `samples` samples: (bubbles, 5) birth [s], pitch [Hz], decay [1/s], how fast the pitch rises
/// [1/s] and loudness.
#[pyfunction]
pub fn ring_bubbles<'py>(
    py: Python<'py>,
    bubbles: PyReadonlyArray2<'_, f64>,
    rate: f64,
    samples: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    guard("ring_bubbles", || {
        let b = bubbles.as_array();
        if b.ncols() != 5 || rate.is_nan() || rate <= 0.0 || b.iter().any(|v| !v.is_finite()) {
            return Err(bad(
                "ring_bubbles: needs 5 finite numbers a bubble and a sample rate",
            ));
        }
        if b.column(2).iter().any(|&d| d <= 0.0) {
            return Err(bad("ring_bubbles: a bubble's decay must be above 0"));
        }
        let rows: Vec<[f64; 5]> = b
            .rows()
            .into_iter()
            .map(|r| std::array::from_fn(|i| r[i]))
            .collect();
        let mut out = filled(samples, 0.0f64, "ring_bubbles")?;
        // which bubbles sound in each run of samples, in their order
        let mut heard: Vec<Vec<(u32, usize, usize)>> = vec![Vec::new(); samples.div_ceil(RUN)];
        for (i, r) in rows.iter().enumerate() {
            let from = (r[0] * rate).ceil().max(0.0) as usize;
            let to = from
                .saturating_add((RINGS / r[2] * rate) as usize + 1)
                .min(samples);
            if from >= to {
                continue;
            }
            let runs = heard.iter_mut().enumerate();
            for (run, heard) in runs.take((to - 1) / RUN + 1).skip(from / RUN) {
                heard.push((i as u32, from.max(run * RUN), to.min((run + 1) * RUN)));
            }
        }
        py.detach(|| {
            out.par_chunks_mut(RUN)
                .zip(&heard)
                .enumerate()
                .for_each(|(run, (out, heard))| {
                    for &(i, from, to) in heard {
                        let [born, pitch, decay, rise, loud] = rows[i as usize];
                        let w = std::f64::consts::TAU * pitch;
                        for s in from..to {
                            let t = s as f64 / rate - born;
                            // the pitch rises evenly: its phase is the integral
                            out[s - run * RUN] +=
                                loud * (-decay * t).exp() * (w * (t + 0.5 * rise * t * t)).sin();
                        }
                    }
                });
        });
        Ok(Array1::from_vec(out).into_pyarray(py))
    })
}

type Folded<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>);

/// How fast each particle of water (places and speeds, (n, 3)) moves towards those within `reach` of it, which is how water
/// that folds over itself traps air, and how many there are.
#[pyfunction]
pub fn water_folding<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f64>,
    v: PyReadonlyArray2<'_, f64>,
    reach: f64,
) -> PyResult<Folded<'py>> {
    guard("water_folding", || {
        let (x, v) = (x.as_array(), v.as_array());
        if x.ncols() != 3 || v.dim() != x.dim() || reach.is_nan() || reach <= 0.0 {
            return Err(bad(
                "water_folding: needs a place and a speed each, and a reach above 0",
            ));
        }
        if x.iter().chain(v.iter()).any(|a| !a.is_finite()) {
            return Err(bad(
                "water_folding: a place or a speed is not a finite number",
            ));
        }
        let n = x.nrows();
        let at = |a: &numpy::ndarray::ArrayView2<'_, f64>, i: usize| -> [f64; 3] {
            [a[[i, 0]], a[[i, 1]], a[[i, 2]]]
        };
        let cell = |p: [f64; 3]| -> [i64; 3] { p.map(|c| (c / reach).floor() as i64) };
        let mut order: Vec<([i64; 3], usize)> = (0..n).map(|i| (cell(at(&x, i)), i)).collect();
        order.sort_unstable();
        let points: Vec<([f64; 3], [f64; 3])> =
            order.iter().map(|&(_, i)| (at(&x, i), at(&v, i))).collect();
        let one = |k: usize| -> (f64, i64) {
            let (c, (p, u)) = (order[k].0, points[k]);
            let (mut folding, mut near) = (0.0, 0);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    // cells that differ in the last number only lie next to each other
                    let (a, b) = (
                        [c[0] + dx, c[1] + dy, c[2] - 1],
                        [c[0] + dx, c[1] + dy, c[2] + 1],
                    );
                    let from = order.partition_point(|o| o.0 < a);
                    for (o, (q, w)) in order[from..].iter().zip(&points[from..]) {
                        if o.0 > b {
                            break;
                        }
                        let d: [f64; 3] = std::array::from_fn(|i| p[i] - q[i]);
                        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                        if r >= reach || r < 1e-9 {
                            continue;
                        }
                        near += 1;
                        let e: [f64; 3] = std::array::from_fn(|i| u[i] - w[i]);
                        let s = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
                        if s > 1e-6 {
                            let along = (e[0] * d[0] + e[1] * d[1] + e[2] * d[2]) / r;
                            folding += (s - along) * (1.0 - r / reach);
                        }
                    }
                }
            }
            (folding, near)
        };
        let found: Vec<(f64, i64)> =
            py.detach(|| (0..n).into_par_iter().with_min_len(256).map(one).collect());
        let mut folding = filled(n, 0.0f64, "water_folding")?;
        let mut near = filled(n, 0i64, "water_folding")?;
        for (&(_, i), (f, c)) in order.iter().zip(found) {
            (folding[i], near[i]) = (f, c);
        }
        Ok((
            Array1::from_vec(folding).into_pyarray(py),
            Array1::from_vec(near).into_pyarray(py),
        ))
    })
}
