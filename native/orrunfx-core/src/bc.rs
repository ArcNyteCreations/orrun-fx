// SPDX-License-Identifier: GPL-3.0-or-later
//! GPU block compression for brick tiles (orrunfx/unified/blocks.py), natively: BC7 mode 6 and BC4 encoders
//! and decoders (BC5 is two BC4 blocks; Python joins them). Brick core phase 4.
//!
//! Same bits as the numpy twin: both run the same float32 operations in the same order. The twin sums over
//! a block's 16 texels and 3 channels one element after another (`blocks._seq`, not numpy's pairwise sum or
//! einsum, whose order isn't fixed), and Rust never fuses a multiply and an add. Rounding is numpy's
//! (half to even). Decoders use the D3D11 integer rules. Blocks are encoded in parallel; the GIL is released.

use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{count, guard};

const W4: [i32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

#[inline]
fn round_even(x: f32) -> f32 {
    x.round_ties_even()
}

#[inline]
fn clip(x: f32, lo: f32, hi: f32) -> f32 {
    // np.clip = minimum(maximum(x, lo), hi); inputs here are never NaN
    x.max(lo).min(hi)
}

/// colour_quality._line: ends of the block's principal colour line (power iteration from (0.577, 0.577, 0.577)).
fn line(b: &[[f32; 3]; 16]) -> ([f32; 3], [f32; 3]) {
    let mut mu = [0f32; 3];
    for c in 0..3 {
        let mut s = b[0][c];
        for t in b.iter().skip(1) {
            s += t[c];
        }
        mu[c] = s / 16.0;
    }
    let mut dev = [[0f32; 3]; 16];
    for (k, t) in b.iter().enumerate() {
        for c in 0..3 {
            dev[k][c] = t[c] - mu[c];
        }
    }
    let mut cov = [[0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = dev[0][i] * dev[0][j];
            for d in dev.iter().skip(1) {
                s += d[i] * d[j];
            }
            cov[i][j] = s;
        }
    }
    let mut v = [0.577f32; 3];
    for _ in 0..8 {
        let nv: [f32; 3] =
            std::array::from_fn(|i| (cov[i][0] * v[0] + cov[i][1] * v[1]) + cov[i][2] * v[2]);
        let nrm = ((nv[0] * nv[0] + nv[1] * nv[1]) + nv[2] * nv[2]).sqrt();
        let den = nrm.max(1e-12f32);
        v = std::array::from_fn(|i| nv[i] / den);
    }
    let mut tmin = f32::INFINITY;
    let mut tmax = f32::NEG_INFINITY;
    for d in &dev {
        let t = (d[0] * v[0] + d[1] * v[1]) + d[2] * v[2];
        tmin = tmin.min(t);
        tmax = tmax.max(t);
    }
    (
        std::array::from_fn(|c| mu[c] + tmin * v[c]),
        std::array::from_fn(|c| mu[c] + tmax * v[c]),
    )
}

/// colour_quality._ls_ends: least-squares ends for texels b = (1 - t) e0 + t e1.
fn ls_ends(b: &[[f32; 3]; 16], t: &[f32; 16]) -> ([f32; 3], [f32; 3]) {
    let a: [f32; 16] = std::array::from_fn(|k| 1.0 - t[k]);
    let seq = |f: &dyn Fn(usize) -> f32| {
        let mut s = f(0);
        for k in 1..16 {
            s += f(k);
        }
        s
    };
    let m00 = seq(&|k| a[k] * a[k]);
    let m01 = seq(&|k| a[k] * t[k]);
    let m11 = seq(&|k| t[k] * t[k]);
    let r0: [f32; 3] = std::array::from_fn(|c| seq(&|k| a[k] * b[k][c]));
    let r1: [f32; 3] = std::array::from_fn(|c| seq(&|k| t[k] * b[k][c]));
    let det = m00 * m11 - m01 * m01;
    let ok = det.abs() > 1e-6f32;
    if ok {
        (
            std::array::from_fn(|c| (m11 * r0[c] - m01 * r1[c]) / det),
            std::array::from_fn(|c| (m00 * r1[c] - m01 * r0[c]) / det),
        )
    } else {
        let mean: [f32; 3] = std::array::from_fn(|c| seq(&|k| b[k][c]) / 16.0);
        (mean, mean)
    }
}

/// colour_quality._q7p: 7 bits a channel plus one shared p-bit, as 8-bit values.
fn q7p(e: [f32; 3]) -> [i32; 3] {
    let e: [f32; 3] = std::array::from_fn(|c| clip(e[c], 0.0, 255.0));
    let mut best = [0f32; 3];
    let mut best_err = f32::INFINITY;
    for p in [0f32, 1f32] {
        let v: [f32; 3] =
            std::array::from_fn(|c| clip(round_even((e[c] - p) / 2.0), 0.0, 127.0) * 2.0 + p);
        let d: [f32; 3] = std::array::from_fn(|c| v[c] - e[c]);
        let err = (d[0] * d[0] + d[1] * d[1]) + d[2] * d[2];
        if err < best_err {
            best = v;
            best_err = err;
        }
    }
    std::array::from_fn(|c| best[c] as i32)
}

fn bc7_palette(e0: &[i32; 3], e1: &[i32; 3]) -> [[i32; 3]; 16] {
    std::array::from_fn(|i| {
        std::array::from_fn(|c| ((64 - W4[i]) * e0[c] + W4[i] * e1[c] + 32) >> 6)
    })
}

fn bc7_block(b: &[[f32; 3]; 16]) -> [u8; 16] {
    let wf: [f32; 16] = std::array::from_fn(|i| (W4[i] as f64 / 64.0) as f32);
    let mut best_err = f32::INFINITY;
    let mut be0 = [0i32; 3];
    let mut be1 = [0i32; 3];
    let mut bk = [0usize; 16];
    let (mut e0, mut e1) = line(b);
    for _ in 0..3 {
        let (q0, q1) = (q7p(e0), q7p(e1));
        let pi = bc7_palette(&q0, &q1);
        let pal: [[f32; 3]; 16] = std::array::from_fn(|i| std::array::from_fn(|c| pi[i][c] as f32));
        let mut k = [0usize; 16];
        let mut err = 0f32;
        for (t, tex) in b.iter().enumerate() {
            let mut bi = 0;
            let mut bd = f32::INFINITY;
            for (j, pj) in pal.iter().enumerate() {
                let d: [f32; 3] = std::array::from_fn(|c| tex[c] - pj[c]);
                let dist = (d[0] * d[0] + d[1] * d[1]) + d[2] * d[2];
                if dist < bd {
                    bd = dist;
                    bi = j;
                }
            }
            k[t] = bi;
            let d: [f32; 3] = std::array::from_fn(|c| pal[bi][c] - tex[c]);
            let e = (d[0] * d[0] + d[1] * d[1]) + d[2] * d[2];
            err = if t == 0 { e } else { err + e };
        }
        if err < best_err {
            best_err = err;
            be0 = q0;
            be1 = q1;
            bk = k;
        }
        let tw: [f32; 16] = std::array::from_fn(|t| wf[k[t]]);
        (e0, e1) = ls_ends(b, &tw);
    }
    if bk[0] >= 8 {
        std::mem::swap(&mut be0, &mut be1);
        for v in bk.iter_mut() {
            *v = 15 - *v;
        }
    }
    let a0 = 255 - (1 - (be0[0] & 1));
    let a1 = 255 - (1 - (be1[0] & 1));
    let c0 = [be0[0], be0[1], be0[2], a0];
    let c1 = [be1[0], be1[1], be1[2], a1];
    let mut bits: u128 = 1 << 6;
    let mut pos = 7;
    let mut put = |pos: usize, width: usize, v: i64| {
        bits |= ((v as u128) & ((1u128 << width) - 1)) << pos;
    };
    for ch in 0..4 {
        put(pos, 7, (c0[ch] >> 1) as i64);
        put(pos + 7, 7, (c1[ch] >> 1) as i64);
        pos += 14;
    }
    put(63, 1, (be0[0] & 1) as i64);
    put(64, 1, (be1[0] & 1) as i64);
    put(65, 3, bk[0] as i64);
    for (t, &k) in bk.iter().enumerate().skip(1) {
        put(68 + 4 * (t - 1), 4, k as i64);
    }
    bits.to_le_bytes()
}

fn bc7_decode_block(d: &[u8]) -> Option<[[f32; 3]; 16]> {
    let bits = u128::from_le_bytes(d.try_into().ok()?);
    if bits & 0x7f != 1 << 6 {
        return None;
    }
    let get = |s: usize, w: usize| ((bits >> s) & ((1u128 << w) - 1)) as i32;
    let (p0, p1) = (get(63, 1), get(64, 1));
    let e0: [i32; 3] = std::array::from_fn(|c| (get(7 + 14 * c, 7) << 1) | p0);
    let e1: [i32; 3] = std::array::from_fn(|c| (get(14 + 14 * c, 7) << 1) | p1);
    let pal = bc7_palette(&e0, &e1);
    Some(std::array::from_fn(|t| {
        let k = if t == 0 {
            get(65, 3)
        } else {
            get(68 + 4 * (t - 1), 4)
        } as usize;
        std::array::from_fn(|c| pal[k][c] as f32)
    }))
}

const BC4_T: [f64; 8] = [
    0.0,
    1.0,
    1.0 / 7.0,
    2.0 / 7.0,
    3.0 / 7.0,
    4.0 / 7.0,
    5.0 / 7.0,
    6.0 / 7.0,
];

fn bc4_palette(e0: i32, e1: i32) -> [f32; 8] {
    let (a, b) = (e0 as f32, e1 as f32);
    std::array::from_fn(|i| {
        let fi = i as f32;
        if i == 0 {
            a
        } else if i == 1 {
            b
        } else if e0 > e1 {
            ((8.0 - fi) * a + (fi - 1.0) * b) / 7.0
        } else if i == 6 {
            0.0
        } else if i == 7 {
            255.0
        } else {
            ((6.0 - fi) * a + (fi - 1.0) * b) / 5.0
        }
    })
}

fn bc4_block(b: &[f32; 16]) -> [u8; 8] {
    let tt: [f32; 8] = std::array::from_fn(|i| BC4_T[i] as f32);
    let mut hi = b[0];
    let mut lo = b[0];
    for &v in &b[1..] {
        hi = hi.max(v);
        lo = lo.min(v);
    }
    let mut best_err = f32::INFINITY;
    let (mut be0, mut be1) = (0i32, 0i32);
    let mut bk = [0usize; 16];
    for _ in 0..3 {
        let qa = clip(round_even(hi), 0.0, 255.0) as i32;
        let qb = clip(round_even(lo), 0.0, 255.0) as i32;
        let (mut e0, mut e1) = (qa.max(qb), qa.min(qb));
        if e0 == e1 {
            if e0 < 255 {
                e0 += 1;
            } else {
                e1 = 254;
            }
        }
        let pal = bc4_palette(e0, e1);
        let mut k = [0usize; 16];
        let mut err = 0f32;
        for t in 0..16 {
            let mut bi = 0;
            let mut bd = f32::INFINITY;
            for (j, &pj) in pal.iter().enumerate() {
                let dist = (b[t] - pj).abs();
                if dist < bd {
                    bd = dist;
                    bi = j;
                }
            }
            k[t] = bi;
            let d = pal[bi] - b[t];
            err = if t == 0 { d * d } else { err + d * d };
        }
        if err < best_err {
            best_err = err;
            be0 = e0;
            be1 = e1;
            bk = k;
        }
        let t: [f32; 16] = std::array::from_fn(|i| tt[k[i]]);
        let a: [f32; 16] = std::array::from_fn(|i| 1.0 - t[i]);
        let seq = |f: &dyn Fn(usize) -> f32| {
            let mut s = f(0);
            for i in 1..16 {
                s += f(i);
            }
            s
        };
        let m00 = seq(&|i| a[i] * a[i]);
        let m01 = seq(&|i| a[i] * t[i]);
        let m11 = seq(&|i| t[i] * t[i]);
        let r0 = seq(&|i| a[i] * b[i]);
        let r1 = seq(&|i| t[i] * b[i]);
        let det = m00 * m11 - m01 * m01;
        if det.abs() > 1e-6f32 {
            hi = (m11 * r0 - m01 * r1) / det;
            lo = (m00 * r1 - m01 * r0) / det;
        }
    }
    let mut v: u64 = (be0 as u64 & 0xff) | ((be1 as u64 & 0xff) << 8);
    for (t, &k) in bk.iter().enumerate() {
        v |= (k as u64 & 7) << (16 + 3 * t);
    }
    v.to_le_bytes()
}

fn bc4_decode_block(d: &[u8]) -> [f32; 16] {
    let v = u64::from_le_bytes(d.try_into().expect("8 bytes"));
    let pal = bc4_palette((v & 0xff) as i32, ((v >> 8) & 0xff) as i32);
    std::array::from_fn(|t| pal[((v >> (16 + 3 * t)) & 7) as usize])
}

fn blocks_in(blocks: &PyReadonlyArray3<'_, f32>, what: &str) -> PyResult<Vec<[[f32; 3]; 16]>> {
    let a = blocks.as_array();
    if a.dim().1 != 16 || a.dim().2 != 3 {
        return Err(PyValueError::new_err(format!("{what}: blocks (n, 16, 3)")));
    }
    let s = blocks
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{what}: blocks must be contiguous")))?;
    let mut out = Vec::new();
    out.try_reserve_exact(a.dim().0)
        .map_err(|_| PyValueError::new_err(format!("{what}: out of memory")))?;
    out.extend(
        s.as_chunks::<48>()
            .0
            .iter()
            .map(|c| std::array::from_fn(|t| [c[t * 3], c[t * 3 + 1], c[t * 3 + 2]])),
    );
    Ok(out)
}

/// blocks.bc7_encode: (n, 16, 3) float32 RGB blocks (0..255) to (n, 16) uint8 BC7 mode 6 (alpha opaque).
#[pyfunction]
pub fn bc7_encode<'py>(
    py: Python<'py>,
    blocks: PyReadonlyArray3<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    guard("bc7_encode", || {
        let b = blocks_in(&blocks, "bc7_encode")?;
        let n = b.len();
        count(&[n, 16], "bc7_encode")?;
        let out: Vec<u8> = py.detach(|| b.par_iter().flat_map_iter(bc7_block).collect());
        Ok(Array2::from_shape_vec((n, 16), out)
            .expect("shape")
            .into_pyarray(py))
    })
}

/// blocks.bc7_decode: (n, 16) uint8 BC7 mode 6 blocks to (n, 16, 3) float32. Other modes are refused.
#[pyfunction]
pub fn bc7_decode<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, u8>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    guard("bc7_decode", || {
        let a = data.as_array();
        if a.ncols() != 16 {
            return Err(PyValueError::new_err("bc7_decode: data (n, 16)"));
        }
        let n = a.nrows();
        let s = data
            .as_slice()
            .map_err(|_| PyValueError::new_err("bc7_decode: data must be contiguous"))?;
        count(&[n, 48], "bc7_decode")?;
        let dec: Option<Vec<[[f32; 3]; 16]>> =
            py.detach(|| s.par_chunks_exact(16).map(bc7_decode_block).collect());
        let dec = dec.ok_or_else(|| PyValueError::new_err("not a BC7 mode 6 block"))?;
        let flat: Vec<f32> = dec
            .iter()
            .flat_map(|b| b.iter().flatten().copied())
            .collect();
        Ok(Array3::from_shape_vec((n, 16, 3), flat)
            .expect("shape")
            .into_pyarray(py))
    })
}

/// blocks.bc4_encode: (n, 16) float32 single-channel blocks (0..255) to (n, 8) uint8 BC4.
#[pyfunction]
pub fn bc4_encode<'py>(
    py: Python<'py>,
    blocks: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    guard("bc4_encode", || {
        let a = blocks.as_array();
        if a.ncols() != 16 {
            return Err(PyValueError::new_err("bc4_encode: blocks (n, 16)"));
        }
        let n = a.nrows();
        let s = blocks
            .as_slice()
            .map_err(|_| PyValueError::new_err("bc4_encode: blocks must be contiguous"))?;
        count(&[n, 8], "bc4_encode")?;
        let out: Vec<u8> = py.detach(|| {
            s.par_chunks_exact(16)
                .flat_map_iter(|c| bc4_block(c.try_into().expect("16")))
                .collect()
        });
        Ok(Array2::from_shape_vec((n, 8), out)
            .expect("shape")
            .into_pyarray(py))
    })
}

/// blocks.bc4_decode: (n, 8) uint8 BC4 blocks to (n, 16) float32.
#[pyfunction]
pub fn bc4_decode<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, u8>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    guard("bc4_decode", || {
        let a = data.as_array();
        if a.ncols() != 8 {
            return Err(PyValueError::new_err("bc4_decode: data (n, 8)"));
        }
        let n = a.nrows();
        let s = data
            .as_slice()
            .map_err(|_| PyValueError::new_err("bc4_decode: data must be contiguous"))?;
        count(&[n, 16], "bc4_decode")?;
        let out: Vec<f32> = py.detach(|| {
            s.par_chunks_exact(8)
                .flat_map_iter(bc4_decode_block)
                .collect()
        });
        Ok(Array2::from_shape_vec((n, 16), out)
            .expect("shape")
            .into_pyarray(py))
    })
}
