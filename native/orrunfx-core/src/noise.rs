// SPDX-License-Identifier: GPL-3.0-or-later
//! Rock noise (orrunfx/rocks/noise.py, `_waves`): sums of flat-faced and smooth waves on the tetrahedra of a skewed cube
//! lattice, for rocks and terrain cliffs. Same operations in the same order as the numpy twin, so the same bits.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::guard;

const G: [[f32; 3]; 16] = [
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0],
    [-1.0, 0.0, 1.0],
    [1.0, 0.0, -1.0],
    [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0],
    [0.0, -1.0, 1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, -1.0],
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [0.0, -1.0, 1.0],
    [0.0, -1.0, -1.0],
];

#[inline]
pub(crate) fn hash(c: [i32; 3], add: u32) -> u32 {
    let mut h = (c[0] as u32).wrapping_mul(0x9E37_79B1)
        ^ (c[1] as u32).wrapping_mul(0x85EB_CA77)
        ^ (c[2] as u32).wrapping_mul(0xC2B2_AE3D);
    h = h.wrapping_add(add);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^ (h >> 15)
}

/// Values in [-1, 1] at the lattice corners, flat between them.
#[inline]
fn facets(p: [f32; 3], add: u32) -> f32 {
    let s = (p[0] + p[1] + p[2]) * (1.0f64 / 3.0) as f32;
    let mut f = p.map(|v| v + s);
    let q = f.map(f32::floor);
    for k in 0..3 {
        f[k] -= q[k];
    }
    let mut c = q.map(|v| v as i32);
    let mut o = [0usize, 1, 2]; // largest first, ties in order
    if f[o[1]] > f[o[0]] {
        o.swap(0, 1);
    }
    if f[o[2]] > f[o[1]] {
        o.swap(1, 2);
        if f[o[1]] > f[o[0]] {
            o.swap(0, 1);
        }
    }
    let w = [1.0 - f[o[0]], f[o[0]] - f[o[1]], f[o[1]] - f[o[2]], f[o[2]]];
    let mut out = 0.0f32;
    for n in 0..4 {
        if n > 0 {
            c[o[n - 1]] = c[o[n - 1]].wrapping_add(1);
        }
        out += w[n] * (hash(c, add) as f32 * (1.0f32 / 4_294_967_296.0));
    }
    out * 2.0 - 1.0
}

/// Simplex gradient noise, about in [-1, 1].
#[inline]
pub(crate) fn smooth(p: [f32; 3], add: u32) -> f32 {
    let s = (p[0] + p[1] + p[2]) * (1.0f64 / 3.0) as f32;
    let q = p.map(|v| (v + s).floor());
    let b = q.map(|v| v as i32);
    let u = (q[0] + q[1] + q[2]) * (1.0f64 / 6.0) as f32;
    let x0 = [p[0] - q[0] + u, p[1] - q[1] + u, p[2] - q[2] + u];
    let (xy, xz, yz) = (x0[0] >= x0[1], x0[0] >= x0[2], x0[1] >= x0[2]);
    let rank = [
        xy as i32 + xz as i32,
        !xy as i32 + yz as i32,
        !xz as i32 + !yz as i32,
    ];
    let mut out = 0.0f32;
    for n in 0..4 {
        let o = if n == 0 {
            [0; 3]
        } else {
            rank.map(|r| (r >= 3 - n) as i32)
        };
        let shift = (n as f64 / 6.0) as f32;
        let x: [f32; 3] = std::array::from_fn(|k| x0[k] - o[k] as f32 + shift);
        let t = (0.5 - x[0] * x[0] - x[1] * x[1] - x[2] * x[2]).max(0.0);
        let t = t * t;
        let c = std::array::from_fn(|k| b[k].wrapping_add(o[k]));
        let g = G[(hash(c, add) & 15) as usize];
        out += t * t * (g[0] * x[0] + g[1] * x[1] + g[2] * x[2]);
    }
    out * 76.0
}

/// One wave of a sum: q = p * inv + shift, facet * facets(q) + round * smooth(q).
#[derive(Clone, Copy)]
pub(crate) struct Wave {
    pub inv: f32,
    pub shift: f32,
    pub facet: f32,
    pub round: f32,
    pub adds: [u32; 2],
}

#[inline]
pub(crate) fn waves_at(at: [f32; 3], waves: &[Wave]) -> f32 {
    let mut v = 0.0f32;
    for w in waves {
        let q = at.map(|x| x * w.inv + w.shift);
        if w.facet != 0.0 {
            v += w.facet * facets(q, w.adds[0]);
        }
        if w.round != 0.0 {
            v += w.round * smooth(q, w.adds[1]);
        }
    }
    v
}

/// Per point the sum over waves k of facet[k] * facets(q) + round[k] * smooth(q), q = p * inv[k] + shift[k]; ``adds``
/// (m, 2) are the two hashes' seeds. A wave of size 0 is skipped.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn rock_waves<'py>(
    py: Python<'py>,
    p: PyReadonlyArray2<'_, f32>,
    inv: PyReadonlyArray1<'_, f32>,
    shift: PyReadonlyArray1<'_, f32>,
    facet: PyReadonlyArray1<'_, f32>,
    round: PyReadonlyArray1<'_, f32>,
    adds: PyReadonlyArray2<'_, u32>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    guard("rock_waves", || {
        let (p, inv, shift) = (p.as_array(), inv.as_array(), shift.as_array());
        let (facet, round, adds) = (facet.as_array(), round.as_array(), adds.as_array());
        let m = inv.len();
        if p.ncols() != 3 {
            return Err(PyValueError::new_err("rock_waves: p must have 3 columns"));
        }
        if shift.len() != m || facet.len() != m || round.len() != m || adds.dim() != (m, 2) {
            return Err(PyValueError::new_err(
                "rock_waves: every wave needs inv, shift, facet, round and two adds",
            ));
        }
        let waves: Vec<Wave> = (0..m)
            .map(|k| Wave {
                inv: inv[k],
                shift: shift[k],
                facet: facet[k],
                round: round[k],
                adds: [adds[[k, 0]], adds[[k, 1]]],
            })
            .collect();
        let out: Vec<f32> = py.detach(|| {
            (0..p.nrows())
                .into_par_iter()
                .with_min_len(2048)
                .map(|i| waves_at([p[[i, 0]], p[[i, 1]], p[[i, 2]]], &waves))
                .collect()
        });
        Ok(out.into_pyarray(py))
    })
}
