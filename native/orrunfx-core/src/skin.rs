// SPDX-License-Identifier: GPL-3.0-or-later
//! What an imported skin's fine texels need one by one (orrunfx/character/skin_detail.py, orrunfx/unified/materials.py):
//! skin values that follow a texel's own colour, and normal-map texels turned into a tile's axes. Every texel or tile is
//! worked out alone, so the answer is the same on any number of threads. The GIL is released.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{count, guard};

const DIMS: usize = 6;
const STEP: f64 = 0.12; // of ln(value), for the model's slopes
/// Melanin, blood and epidermis thickness lie on geometric axes.
const LOG: [bool; DIMS] = [true, false, true, false, true, false];

/// The skin model's Lab on a grid of skin values, read linearly between its points.
struct Model<'a> {
    axes: Vec<Vec<f64>>, // as interpolated: ln() of the geometric ones
    ends: [(f64, f64); DIMS],
    stride: [usize; DIMS],
    lab: &'a [f32],
}

impl Model<'_> {
    fn lab(&self, p: &[f64; DIMS]) -> [f32; 3] {
        let mut lo = 0usize;
        let mut up = [(0usize, 0f64); DIMS];
        for k in 0..DIMS {
            let a = &self.axes[k];
            let v = if LOG[k] { p[k].ln() } else { p[k] };
            let i = a.partition_point(|x| *x <= v).clamp(1, a.len() - 1) - 1;
            let f = ((v - a[i]) / (a[i + 1] - a[i])).clamp(0.0, 1.0);
            lo += i * self.stride[k];
            up[k] = (self.stride[k], f);
        }
        // the 64 corners, halved axis by axis from the last
        let mut c = [[0f64; 3]; 64];
        for (n, v) in c.iter_mut().enumerate() {
            let mut at = lo;
            for (k, u) in up.iter().enumerate() {
                if n >> (DIMS - 1 - k) & 1 == 1 {
                    at += u.0;
                }
            }
            for (ch, x) in v.iter_mut().enumerate() {
                *x = self.lab[at * 3 + ch] as f64;
            }
        }
        let mut len = 64;
        for k in (0..DIMS).rev() {
            let f = up[k].1;
            len /= 2;
            for n in 0..len {
                for ch in 0..3 {
                    c[n][ch] = c[2 * n][ch] * (1.0 - f) + c[2 * n + 1][ch] * f;
                }
            }
        }
        std::array::from_fn(|ch| c[0][ch] as f32)
    }
}

fn srgb_to_lab(rgb: &[f32], white: &[f64; 3]) -> [f64; 3] {
    let lin: [f64; 3] = std::array::from_fn(|k| {
        let c = (rgb[k] as f64 / 255.0).clamp(0.0, 1.0);
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    });
    const M: [[f64; 3]; 3] = [
        [0.4124, 0.3576, 0.1805],
        [0.2126, 0.7152, 0.0722],
        [0.0193, 0.1192, 0.9505],
    ];
    let f: [f64; 3] = std::array::from_fn(|j| {
        let t = (M[j][0] * lin[0] + M[j][1] * lin[1] + M[j][2] * lin[2]) / white[j];
        let d = 6.0f64 / 29.0;
        if t > d * d * d {
            t.cbrt()
        } else {
            t / (3.0 * d * d) + 4.0 / 29.0
        }
    });
    [
        116.0 * f[1] - 16.0,
        500.0 * (f[0] - f[1]),
        200.0 * (f[1] - f[2]),
    ]
}

/// One tile of r x r texels: `p` in and out.
fn follow(
    m: &Model<'_>,
    p: &mut [f64],
    rgb: &[f32],
    r: usize,
    rounds: usize,
    bw: f64,
    white: &[f64; 3],
) {
    let row = |p: &[f64], i: usize| -> [f64; DIMS] {
        std::array::from_fn(|k| p[i * DIMS + k].clamp(m.ends[k].0, m.ends[k].1))
    };
    let (lo, hi) = (
        [m.axes[0][0], m.axes[2][0]],
        [
            m.axes[0][m.axes[0].len() - 1],
            m.axes[2][m.axes[2].len() - 1],
        ],
    );
    // the model's slopes, shared by four by four texels
    let few = r / 4;
    let mut slopes = vec![[[0f64; 3]; 2]; few * few];
    for (n, s) in slopes.iter_mut().enumerate() {
        let i = (4 * (n / few) + 1) * r + 4 * (n % few) + 1;
        let q = row(p, i);
        let base = m.lab(&q);
        for (j, k) in [0usize, 2].into_iter().enumerate() {
            let x = q[k].ln();
            let step = if x + STEP < hi[j] { STEP } else { -STEP };
            let mut t = q;
            t[k] = (x + step).exp();
            let got = m.lab(&t);
            s[j] = std::array::from_fn(|ch| (got[ch] - base[ch]) as f64 / step);
        }
    }
    for i in 0..r * r {
        let [j0, j1] = slopes[(i / r / 4) * few + (i % r) / 4];
        let want = srgb_to_lab(&rgb[i * 3..i * 3 + 3], white);
        let mut q = row(p, i);
        let mut x = [q[0].ln(), q[2].ln()];
        let b0 = x[1];
        let dot = |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let (a11, a22, a12) = (dot(&j0, &j0) + 1e-3, dot(&j1, &j1) + bw * bw, dot(&j0, &j1));
        let det = a11 * a22 - a12 * a12;
        for _ in 0..rounds {
            q[0] = x[0].exp();
            q[2] = x[1].exp();
            let now = m.lab(&q);
            let off: [f64; 3] = std::array::from_fn(|ch| want[ch] - now[ch] as f64);
            let (g1, g2) = (dot(&j0, &off), dot(&j1, &off) + bw * bw * (b0 - x[1]));
            let dx = [(a22 * g1 - a12 * g2) / det, (a11 * g2 - a12 * g1) / det];
            for j in 0..2 {
                x[j] = (x[j] + dx[j].clamp(-1.0, 1.0)).clamp(lo[j], hi[j]);
            }
        }
        q[0] = x[0].exp();
        q[2] = x[1].exp();
        p[i * DIMS..(i + 1) * DIMS].copy_from_slice(&q);
    }
}

/// Skin values `p` (n, 6) of whole tiles of r x r texels with melanin and blood moved so that the skin model gives the
/// colours `rgb` (n, 3; sRGB 0..255). `axes`: the six axes of the model's grid; `lab`: its Lab there, flat, the last axis
/// fastest; `blood_w`: the price on blood that leaves its start; `white`: the model's white (XYZ).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn skin_follow<'py>(
    py: Python<'py>,
    p: PyReadonlyArray2<'py, f64>,
    rgb: PyReadonlyArray2<'py, f32>,
    r: usize,
    rounds: usize,
    axes: Vec<Vec<f64>>,
    lab: PyReadonlyArray1<'py, f32>,
    blood_w: f64,
    white: [f64; 3],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    guard("skin_follow", || {
        let bad = |s: &str| PyValueError::new_err(format!("skin_follow: {s}"));
        let n = p.as_array().nrows();
        if p.as_array().ncols() != DIMS || rgb.as_array().dim() != (n, 3) {
            return Err(bad("p (n, 6) and rgb (n, 3)"));
        }
        if r < 4 || !r.is_multiple_of(4) || r > 4096 || !n.is_multiple_of(r * r) {
            return Err(bad("whole tiles of r x r texels, r a multiple of 4"));
        }
        if axes.len() != DIMS
            || axes.iter().any(|a| {
                a.len() < 2
                    || a.iter().any(|v| !v.is_finite())
                    || a.windows(2).any(|w| w[1] <= w[0])
            })
            || (0..DIMS).any(|k| LOG[k] && axes[k][0] <= 0.0)
        {
            return Err(bad(
                "six rising axes of two values or more, positive where geometric",
            ));
        }
        let mut stride = [1usize; DIMS];
        for k in (0..DIMS - 1).rev() {
            stride[k] = count(&[stride[k + 1], axes[k + 1].len()], "skin_follow")?;
        }
        if lab.as_array().len() != count(&[stride[0], axes[0].len(), 3], "skin_follow")? {
            return Err(bad("lab has three values for each point of the axes' grid"));
        }
        let (pv, cv, lv) = (
            p.as_slice().map_err(|_| bad("p must be contiguous"))?,
            rgb.as_slice().map_err(|_| bad("rgb must be contiguous"))?,
            lab.as_slice().map_err(|_| bad("lab must be contiguous"))?,
        );
        if pv.iter().any(|v| !v.is_finite()) {
            return Err(bad("p must be finite"));
        }
        let mut out: Vec<f64> = Vec::new();
        out.try_reserve_exact(pv.len())
            .map_err(|_| bad("out of memory"))?;
        out.extend_from_slice(pv);
        let m = Model {
            ends: std::array::from_fn(|k| (axes[k][0], axes[k][axes[k].len() - 1])),
            axes: axes
                .iter()
                .enumerate()
                .map(|(k, a)| a.iter().map(|v| if LOG[k] { v.ln() } else { *v }).collect())
                .collect(),
            stride,
            lab: lv,
        };
        py.detach(|| {
            out.par_chunks_mut(r * r * DIMS)
                .zip(cv.par_chunks(r * r * 3))
                .for_each(|(q, c)| follow(&m, q, c, r, rounds, blood_w, &white));
        });
        Ok(Array2::from_shape_vec((n, DIMS), out)
            .expect("shape")
            .into_pyarray(py))
    })
}

/// Normal-map texels `values` (m, 3; 0..255) at points of a mesh (triangle `tri`, weights `bary`) turned from its tangent
/// frame into the axes of the tile facing `facing`, 0..255. `normals` (v, 3) and `tangents` (v, 4) are the vertices' own.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn facing_normals<'py>(
    py: Python<'py>,
    tris: PyReadonlyArray2<'py, i64>,
    normals: PyReadonlyArray2<'py, f64>,
    tangents: PyReadonlyArray2<'py, f64>,
    tri: PyReadonlyArray1<'py, i64>,
    bary: PyReadonlyArray2<'py, f64>,
    values: PyReadonlyArray2<'py, f32>,
    facing: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    guard("facing_normals", || {
        let bad = |s: &str| PyValueError::new_err(format!("facing_normals: {s}"));
        let (f, vn, vt, t, w, x, d) = (
            tris.as_array(),
            normals.as_array(),
            tangents.as_array(),
            tri.as_array(),
            bary.as_array(),
            values.as_array(),
            facing.as_array(),
        );
        let (m, nv) = (t.len(), vn.nrows());
        if f.ncols() != 3
            || vn.ncols() != 3
            || vt.dim() != (nv, 4)
            || w.dim() != (m, 3)
            || x.dim() != (m, 3)
            || d.len() != m
        {
            return Err(bad("tris (t, 3), normals (v, 3), tangents (v, 4), tri (m,), bary (m, 3), values (m, 3), facing (m,)"));
        }
        if f.iter().any(|&i| i < 0 || i as usize >= nv)
            || t.iter().any(|&i| i < 0 || i as usize >= f.nrows())
            || d.iter().any(|&i| !(0..6).contains(&i))
        {
            return Err(bad("an index is out of range"));
        }
        let mut out = vec![0f32; count(&[m, 3], "facing_normals")?];
        const AXES: [[usize; 2]; 3] = [[1, 2], [0, 2], [0, 1]];
        let unit = |v: [f64; 3]| {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-30);
            [v[0] / l, v[1] / l, v[2] / l]
        };
        py.detach(|| {
            out.par_chunks_mut(3)
                .with_min_len(4096)
                .enumerate()
                .for_each(|(i, o)| {
                    let c = t[i] as usize;
                    let v: [usize; 3] = std::array::from_fn(|k| f[[c, k]] as usize);
                    let mix = |a: &numpy::ndarray::ArrayView2<'_, f64>| -> [f64; 3] {
                        std::array::from_fn(|j| {
                            w[[i, 0]] * a[[v[0], j]]
                                + w[[i, 1]] * a[[v[1], j]]
                                + w[[i, 2]] * a[[v[2], j]]
                        })
                    };
                    let n = unit(mix(&vn));
                    let g = mix(&vt);
                    let along = g[0] * n[0] + g[1] * n[1] + g[2] * n[2];
                    let g = unit(std::array::from_fn(|j| g[j] - along * n[j]));
                    let s = if vt[[v[0], 3]] < 0.0 { -1.0 } else { 1.0 };
                    let b = [
                        (n[1] * g[2] - n[2] * g[1]) * s,
                        (n[2] * g[0] - n[0] * g[2]) * s,
                        (n[0] * g[1] - n[1] * g[0]) * s,
                    ];
                    let y: [f64; 3] = std::array::from_fn(|j| x[[i, j]] as f64 / 255.0 * 2.0 - 1.0);
                    let r = unit(std::array::from_fn(|j| {
                        y[0] * g[j] + y[1] * b[j] + y[2] * n[j]
                    }));
                    let (a, side) = (d[i] as usize / 2, if d[i] % 2 == 0 { 1.0 } else { -1.0 });
                    let got = [r[AXES[a][0]], r[AXES[a][1]], side * r[a]];
                    for j in 0..3 {
                        o[j] = ((got[j].clamp(-1.0, 1.0) + 1.0) * 127.5) as f32;
                    }
                });
        });
        Ok(Array2::from_shape_vec((m, 3), out)
            .expect("shape")
            .into_pyarray(py))
    })
}
