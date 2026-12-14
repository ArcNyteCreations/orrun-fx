// SPDX-License-Identifier: GPL-3.0-or-later
//! Compact splats (docs/NATIVE_CORE.md "Compact splats"): pack a splat's shape and look into a 20-byte
//! record, and positions into 16-bit steps of their chunk's box.
//!
//! Record (little-endian, 20 bytes): rotation u32 (smallest three: 2-bit index of the largest component,
//! then 3 x 10 bits), log scale 3 x f16, albedo 3 x f16, material u16, opacity u8, flags u8.
//!
//! Twins in `orrunfx.core.native` give the same bits. float16 rounding is done here by hand (round to
//! nearest, ties to even, straight from f64, as numpy's float64 -> float16 cast does), and decoding the
//! log scale looks the exponential up in a table the caller builds with numpy, so no `exp` is compared.

use crate::{count, guard};
use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

pub const RECORD: usize = 20;
const SQRT2: f64 = std::f64::consts::SQRT_2;
const ROT_HALF: f64 = 511.5; // 10 bits: (c * sqrt2 + 1) * 511.5 in 0..1023
const Q16: f64 = 65535.0;
const MIN_LEN: usize = 4096;

/// f64 -> IEEE half bits, round to nearest even (numpy's npy_double_to_half).
pub fn f64_to_f16(x: f64) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 48) & 0x8000) as u16;
    let exp = ((b >> 52) & 0x7ff) as i64;
    let man = b & ((1u64 << 52) - 1);
    if exp == 0x7ff {
        if man == 0 {
            return sign | 0x7c00;
        }
        let r = (0x7c00 + (man >> 42)) as u16;
        return sign | if r == 0x7c00 { r + 1 } else { r };
    }
    let e = exp - 1023;
    if e > 15 {
        return sign | 0x7c00;
    }
    if e < -25 {
        return sign;
    }
    let sig = man | (1u64 << 52);
    let shift = if e >= -14 { 42 } else { 42 + (-14 - e) } as u32;
    let mut r = sig >> shift;
    let rem = sig & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    if rem > half || (rem == half && (r & 1) == 1) {
        r += 1;
    }
    if e >= -14 {
        let h = (((e + 15) as u64) << 10) + (r - 1024);
        if h >= 0x7c00 {
            sign | 0x7c00
        } else {
            sign | h as u16
        }
    } else {
        sign | r as u16
    }
}

/// IEEE half bits -> f32 (exact).
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h & 0x8000) as u32) << 16;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    if e == 0 {
        let v = m as f32 * f32::from_bits(0x3380_0000); // 2^-24
        f32::from_bits(v.to_bits() | s)
    } else if e == 31 {
        f32::from_bits(s | 0x7f80_0000 | (m << 13))
    } else {
        f32::from_bits(s | ((e + 112) << 23) | (m << 13))
    }
}

fn slice<'a, T: numpy::Element>(
    a: &'a PyReadonlyArray2<'_, T>,
    cols: usize,
    n: usize,
    what: &str,
) -> PyResult<&'a [T]> {
    if a.shape()[1] != cols || a.shape()[0] != n {
        return Err(PyValueError::new_err(format!(
            "{what} must be ({n}, {cols}), not {:?}",
            a.shape()
        )));
    }
    a.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{what} must be C-contiguous")))
}

fn slice1<'a, T: numpy::Element>(
    a: &'a PyReadonlyArray1<'_, T>,
    n: usize,
    what: &str,
) -> PyResult<&'a [T]> {
    if a.len() != n {
        return Err(PyValueError::new_err(format!(
            "{what} has {} entries for {n} splats",
            a.len()
        )));
    }
    a.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{what} must be contiguous")))
}

/// Smallest-three rotation: (w, x, y, z), any length above 0, to 32 bits. The twin is native._pack_rot_np.
#[inline]
fn pack_rot(r: &[f32]) -> u32 {
    let q = [r[0] as f64, r[1] as f64, r[2] as f64, r[3] as f64];
    let norm = (((q[0] * q[0] + q[1] * q[1]) + q[2] * q[2]) + q[3] * q[3]).sqrt();
    let mut u = [q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm];
    let mut big = 0usize;
    for i in 1..4 {
        if u[i].abs() > u[big].abs() {
            big = i;
        }
    }
    if u[big] < 0.0 {
        for c in u.iter_mut() {
            *c = -*c;
        }
    }
    let mut bits = (big as u32) << 30;
    let mut slot = 2i32;
    for (i, c) in u.iter().enumerate() {
        if i == big {
            continue;
        }
        let v = ((c * SQRT2 + 1.0) * ROT_HALF)
            .round_ties_even()
            .clamp(0.0, 1023.0) as u32;
        bits |= v << (10 * slot as u32);
        slot -= 1;
    }
    bits
}

#[inline]
fn unpack_rot(bits: u32) -> [f32; 4] {
    let big = (bits >> 30) as usize;
    let mut c = [0.0f64; 3];
    for (k, slot) in (0..3).rev().enumerate() {
        let v = ((bits >> (10 * slot)) & 0x3ff) as f64;
        c[k] = (v / ROT_HALF - 1.0) / SQRT2;
    }
    let rest = 1.0 - ((c[0] * c[0] + c[1] * c[1]) + c[2] * c[2]);
    let mut u = [0.0f64; 4];
    let mut k = 0;
    for (i, out) in u.iter_mut().enumerate() {
        if i == big {
            *out = rest.max(0.0).sqrt();
        } else {
            *out = c[k];
            k += 1;
        }
    }
    let norm = (((u[0] * u[0] + u[1] * u[1]) + u[2] * u[2]) + u[3] * u[3]).sqrt();
    [
        (u[0] / norm) as f32,
        (u[1] / norm) as f32,
        (u[2] / norm) as f32,
        (u[3] / norm) as f32,
    ]
}

/// The 20-byte record of every splat, as a flat uint8 array (n * 20). Scales must be finite and >= 0 (a
/// zero scale, a surfel's normal axis, is stored as log 0 = -inf and comes back as exactly 0); rotations
/// finite and not zero; albedo and opacity finite. Opacity is clamped to 0..1.
#[pyfunction]
pub fn pack_splats<'py>(
    py: Python<'py>,
    scale: PyReadonlyArray2<'py, f32>,
    rot: PyReadonlyArray2<'py, f32>,
    albedo: PyReadonlyArray2<'py, f32>,
    opacity: PyReadonlyArray1<'py, f32>,
    material: PyReadonlyArray1<'py, u16>,
    flags: PyReadonlyArray1<'py, u8>,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    guard("pack_splats", || {
        let n = opacity.len();
        let s = slice(&scale, 3, n, "scale")?;
        let r = slice(&rot, 4, n, "rot")?;
        let a = slice(&albedo, 3, n, "albedo")?;
        let o = slice1(&opacity, n, "opacity")?;
        let m = slice1(&material, n, "material")?;
        let f = slice1(&flags, n, "flags")?;
        let bad = py.detach(|| {
            (0..n).into_par_iter().with_min_len(MIN_LEN).find_any(|&i| {
                let sc = &s[3 * i..3 * i + 3];
                let ro = &r[4 * i..4 * i + 4];
                sc.iter().any(|v| !v.is_finite() || *v < 0.0)
                    || ro.iter().any(|v| !v.is_finite())
                    || ro.iter().all(|v| *v == 0.0)
                    || a[3 * i..3 * i + 3].iter().any(|v| !v.is_finite())
                    || !o[i].is_finite()
            })
        });
        if let Some(i) = bad {
            return Err(PyValueError::new_err(format!(
            "splat {i}: scales must be finite and >= 0, rotations finite and not zero, albedo and opacity finite"
        )));
        }
        let mut out = vec![0u8; count(&[n, RECORD], "pack_splats")?];
        py.detach(|| {
            out.par_chunks_exact_mut(RECORD)
                .with_min_len(MIN_LEN)
                .enumerate()
                .for_each(|(i, rec)| {
                    rec[0..4].copy_from_slice(&pack_rot(&r[4 * i..4 * i + 4]).to_le_bytes());
                    for d in 0..3 {
                        let ls = f64_to_f16((s[3 * i + d] as f64).ln());
                        rec[4 + 2 * d..6 + 2 * d].copy_from_slice(&ls.to_le_bytes());
                        let al = f64_to_f16(a[3 * i + d] as f64);
                        rec[10 + 2 * d..12 + 2 * d].copy_from_slice(&al.to_le_bytes());
                    }
                    rec[16..18].copy_from_slice(&m[i].to_le_bytes());
                    rec[18] = ((o[i] as f64).clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
                    rec[19] = f[i];
                })
        });
        Ok(out.into_pyarray(py))
    })
}

type Unpacked<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<u16>>,
    Bound<'py, PyArray1<u8>>,
);

/// Records back to (scale, rot wxyz, albedo, opacity, material, flags). ``exp_table`` (65536 float32) is
/// exp of every half value, indexed by its bits: the twin builds it with numpy.
#[pyfunction]
pub fn unpack_splats<'py>(
    py: Python<'py>,
    records: PyReadonlyArray1<'py, u8>,
    exp_table: PyReadonlyArray1<'py, f32>,
) -> PyResult<Unpacked<'py>> {
    guard("unpack_splats", || {
        let b = records
            .as_slice()
            .map_err(|_| PyValueError::new_err("records must be contiguous"))?;
        if b.len() % RECORD != 0 {
            return Err(PyValueError::new_err(
                "records must be a whole number of 20-byte records",
            ));
        }
        let t = slice1(&exp_table, 65536, "exp_table")?;
        let n = b.len() / RECORD;
        let (mut sc, mut ro, mut al) = (vec![0f32; 3 * n], vec![0f32; 4 * n], vec![0f32; 3 * n]);
        let (mut op, mut ma, mut fl) = (vec![0f32; n], vec![0u16; n], vec![0u8; n]);
        py.detach(|| {
            sc.par_chunks_exact_mut(3)
                .zip(ro.par_chunks_exact_mut(4))
                .zip(al.par_chunks_exact_mut(3))
                .zip(
                    op.par_iter_mut()
                        .zip(ma.par_iter_mut())
                        .zip(fl.par_iter_mut()),
                )
                .with_min_len(MIN_LEN)
                .enumerate()
                .for_each(|(i, (((s, r), a), ((o, m), f)))| {
                    let rec = &b[i * RECORD..(i + 1) * RECORD];
                    let u16_at = |k: usize| u16::from_le_bytes([rec[k], rec[k + 1]]);
                    r.copy_from_slice(&unpack_rot(u32::from_le_bytes([
                        rec[0], rec[1], rec[2], rec[3],
                    ])));
                    for d in 0..3 {
                        s[d] = t[u16_at(4 + 2 * d) as usize];
                        a[d] = f16_to_f32(u16_at(10 + 2 * d));
                    }
                    *m = u16_at(16);
                    *o = rec[18] as f32 / 255.0f32;
                    *f = rec[19];
                })
        });
        let two = |v: Vec<f32>, c: usize| {
            Array2::from_shape_vec((n, c), v)
                .expect("n x c")
                .into_pyarray(py)
        };
        Ok((
            two(sc, 3),
            two(ro, 4),
            two(al, 3),
            op.into_pyarray(py),
            ma.into_pyarray(py),
            fl.into_pyarray(py),
        ))
    })
}

fn boxes<'a>(
    lo: &'a PyReadonlyArray2<'_, f32>,
    hi: &'a PyReadonlyArray2<'_, f32>,
    k: usize,
) -> PyResult<(&'a [f32], &'a [f32])> {
    Ok((slice(lo, 3, k, "lo")?, slice(hi, 3, k, "hi")?))
}

/// Positions as uint16 steps of their chunk's box (chunk c = rows c*chunk..): q = rint((p - lo) / ext *
/// 65535) with ext = max(hi - lo, 1e-9), clamped to 0..65535 (lod.quantize's encoding). Positions must be
/// finite.
#[pyfunction]
pub fn quantize_chunks<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f32>,
    lo: PyReadonlyArray2<'py, f32>,
    hi: PyReadonlyArray2<'py, f32>,
    chunk: usize,
) -> PyResult<Bound<'py, PyArray2<u16>>> {
    guard("quantize_chunks", || {
        if chunk == 0 {
            return Err(PyValueError::new_err("chunk must be at least 1"));
        }
        let n = points.shape()[0];
        let p = slice(&points, 3, n, "points")?;
        let (l, h) = boxes(&lo, &hi, n.div_ceil(chunk))?;
        if py.detach(|| p.par_iter().with_min_len(MIN_LEN).any(|v| !v.is_finite())) {
            return Err(PyValueError::new_err("positions must be finite"));
        }
        let mut out = vec![0u16; count(&[n, 3], "quantize_chunks")?];
        py.detach(|| {
            out.par_chunks_exact_mut(3)
                .with_min_len(MIN_LEN)
                .enumerate()
                .for_each(|(i, q)| {
                    let c = i / chunk;
                    for d in 0..3 {
                        let lo = l[3 * c + d] as f64;
                        let ext = (h[3 * c + d] as f64 - lo).max(1e-9);
                        q[d] = ((p[3 * i + d] as f64 - lo) / ext * Q16)
                            .round_ties_even()
                            .clamp(0.0, Q16) as u16;
                    }
                })
        });
        Ok(Array2::from_shape_vec((n, 3), out)
            .expect("n x 3")
            .into_pyarray(py))
    })
}

/// uint16 steps back to float32 positions: lo + q * (hi - lo) / 65535 in f64.
#[pyfunction]
pub fn dequantize_chunks<'py>(
    py: Python<'py>,
    q: PyReadonlyArray2<'py, u16>,
    lo: PyReadonlyArray2<'py, f32>,
    hi: PyReadonlyArray2<'py, f32>,
    chunk: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    guard("dequantize_chunks", || {
        if chunk == 0 {
            return Err(PyValueError::new_err("chunk must be at least 1"));
        }
        let n = q.shape()[0];
        let qs = slice(&q, 3, n, "q")?;
        let (l, h) = boxes(&lo, &hi, n.div_ceil(chunk))?;
        let mut out = vec![0f32; count(&[n, 3], "dequantize_chunks")?];
        py.detach(|| {
            out.par_chunks_exact_mut(3)
                .with_min_len(MIN_LEN)
                .enumerate()
                .for_each(|(i, p)| {
                    let c = i / chunk;
                    for d in 0..3 {
                        let lo = l[3 * c + d] as f64;
                        let w = h[3 * c + d] as f64 - lo;
                        p[d] = (lo + qs[3 * i + d] as f64 * w / Q16) as f32;
                    }
                })
        });
        Ok(Array2::from_shape_vec((n, 3), out)
            .expect("n x 3")
            .into_pyarray(py))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_round_trip_of_every_value() {
        for h in 0..=u16::MAX {
            let f = f16_to_f32(h);
            if f.is_nan() {
                continue;
            }
            assert_eq!(f64_to_f16(f as f64), h, "half {h:#06x}");
        }
    }
}
