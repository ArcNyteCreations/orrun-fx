// SPDX-License-Identifier: GPL-3.0-or-later
//! What the terrain generator asks for at millions of places: its seeded noise (orrunfx/terrain/noise.py) and its solved grids
//! read between their samples (orrunfx/terrain/fmath.py). Only + - * / and floor, so a place gets the same bits in any tile.

use numpy::ndarray::Axis;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::guard;

/// 16 unit gradients, k * 22.5 degrees.
const GRAD: [(f64, f64); 16] = {
    const A: f64 = 0.923_879_532_511_286_7;
    const B: f64 = 0.382_683_432_365_089_8;
    const C: f64 = std::f64::consts::FRAC_1_SQRT_2;
    [
        (1.0, 0.0),
        (A, B),
        (C, C),
        (B, A),
        (0.0, 1.0),
        (-B, A),
        (-C, C),
        (-A, B),
        (-1.0, 0.0),
        (-A, -B),
        (-C, -C),
        (-B, -A),
        (0.0, -1.0),
        (B, -A),
        (C, -C),
        (A, -B),
    ]
};

fn hash(ix: i64, iy: i64, add: u32) -> usize {
    let mut h = (ix as u32)
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add((iy as u32).wrapping_mul(0x85EB_CA77))
        .wrapping_add(add);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    (h ^ (h >> 15)) as usize & 15
}

const SKEW: f64 = 0.366_025_403_784_438_65; // (sqrt 3 - 1) / 2
const UNSKEW: f64 = 0.211_324_865_405_187_13; // (3 - sqrt 3) / 6

/// Gradient noise on a lattice of equal triangles, a spread of 0.3 about 0. (On squares its hills and valleys line up with the axes, and
/// so do the ridges of land made from it.)
fn gradient(x: f64, y: f64, add: u32) -> f64 {
    let k = (x + y) * SKEW;
    let (fx, fy) = ((x + k).floor(), (y + k).floor());
    let (ix, iy) = (fx as i64, fy as i64);
    let u = (fx + fy) * UNSKEW;
    let (x0, y0) = (x - (fx - u), y - (fy - u));
    let (i1, j1) = if x0 > y0 { (1, 0) } else { (0, 1) };
    let corner = |dx: i64, dy: i64, px: f64, py: f64| {
        let t = 0.5 - px * px - py * py;
        if t <= 0.0 {
            return 0.0;
        }
        let (a, b) = GRAD[hash(ix + dx, iy + dy, add)];
        t * t * t * t * (a * px + b * py)
    };
    let n = corner(0, 0, x0, y0)
        + corner(i1, j1, x0 - i1 as f64 + UNSKEW, y0 - j1 as f64 + UNSKEW)
        + corner(1, 1, x0 - 1.0 + 2.0 * UNSKEW, y0 - 1.0 + 2.0 * UNSKEW);
    n * 56.0
}

/// Octaves of gradient noise at every (x, y): their sum (about -1 to 1), or with `ridged` sharp crests (0 to 1), each octave
/// weighted by the one before.
#[pyfunction]
#[pyo3(signature = (x, y, seed, octaves, lacunarity, gain, salt, ridged))]
#[allow(clippy::too_many_arguments)]
pub fn land_noise<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    seed: i64,
    octaves: u32,
    lacunarity: f64,
    gain: f64,
    salt: i64,
    ridged: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    guard("land_noise", || {
        let (x, y) = (x.as_slice()?, y.as_slice()?);
        if x.len() != y.len() || !(1..=32).contains(&octaves) {
            return Err(PyValueError::new_err(
                "land_noise: as many x as y, and 1 to 32 octaves",
            ));
        }
        let add: Vec<u32> = (0..octaves as i64)
            .map(|o| {
                let s = salt + o + if ridged { 101 } else { 0 };
                (seed as u32)
                    .wrapping_mul(0xC2B2_AE3D)
                    .wrapping_add((s as u32).wrapping_mul(0x27D4_EB2F))
            })
            .collect();
        let one = |x: f64, y: f64| {
            let (mut total, mut amp, mut norm, mut weight) = (0.0, 1.0, 0.0, 1.0);
            let (mut x, mut y) = (0.85 * x, 0.85 * y); // hills as far apart as `scale` says
            for (o, &a) in add.iter().enumerate() {
                let n = gradient(x + o as f64 * 17.31, y - o as f64 * 9.73, a);
                if ridged {
                    let r = 1.0 - n.abs();
                    let r = r * r * weight;
                    weight = (r * 2.0).clamp(0.0, 1.0);
                    total += amp * r;
                } else {
                    total += amp * n;
                }
                norm += amp;
                amp *= gain;
                // every octave is turned (by a 3-4-5 triangle's angle), so no direction adds up
                (x, y) = (
                    lacunarity * (0.8 * x - 0.6 * y),
                    lacunarity * (0.6 * x + 0.8 * y),
                );
            }
            total / norm
        };
        let mut out = vec![0.0; x.len()];
        py.detach(|| {
            out.par_chunks_mut(4096).enumerate().for_each(|(k, o)| {
                for (i, v) in o.iter_mut().enumerate() {
                    *v = one(x[k * 4096 + i], y[k * 4096 + i]);
                }
            })
        });
        Ok(out.into_pyarray(py))
    })
}

/// Many grids of one size read at the same places (fractional grid coordinates, held at the border): Catmull-Rom where
/// `cubic` says so, else straight between samples. `grids` is (layers, rows, columns); gives (layers, places).
#[pyfunction]
pub fn land_layers<'py>(
    py: Python<'py>,
    grids: PyReadonlyArray3<'_, f64>,
    cubic: Vec<bool>,
    gx: PyReadonlyArray1<'_, f64>,
    gy: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    guard("land_layers", || {
        let g = grids.as_array();
        let (nl, ny, nx) = g.dim();
        let (gx, gy) = (gx.as_slice()?, gy.as_slice()?);
        if cubic.len() != nl || gx.len() != gy.len() || ny < 2 || nx < 2 || nl == 0 {
            return Err(PyValueError::new_err(
                "land_layers: grids of 2 x 2 or more, a kind for each, as many x as y",
            ));
        }
        let n = gx.len();
        let mut out = vec![0.0; nl * n];
        py.detach(|| {
            for (l, o) in out.chunks_mut(n.max(1)).enumerate() {
                let a = g.index_axis(Axis(0), l);
                let cub = cubic[l];
                o.par_chunks_mut(4096).enumerate().for_each(|(k, o)| {
                    for (i, v) in o.iter_mut().enumerate() {
                        let x = gx[k * 4096 + i].max(0.0).min((nx - 1) as f64);
                        let y = gy[k * 4096 + i].max(0.0).min((ny - 1) as f64);
                        let (x0, y0) = ((x as usize).min(nx - 2), (y as usize).min(ny - 2));
                        let (tx, ty) = (x - x0 as f64, y - y0 as f64);
                        *v = if cub {
                            let xs = [x0.saturating_sub(1), x0, x0 + 1, (x0 + 2).min(nx - 1)];
                            let ys = [y0.saturating_sub(1), y0, y0 + 1, (y0 + 2).min(ny - 1)];
                            let mut r = [0.0; 4];
                            for (r, &yy) in r.iter_mut().zip(&ys) {
                                *r = catmull(
                                    a[[yy, xs[0]]],
                                    a[[yy, xs[1]]],
                                    a[[yy, xs[2]]],
                                    a[[yy, xs[3]]],
                                    tx,
                                );
                            }
                            catmull(r[0], r[1], r[2], r[3], ty)
                        } else {
                            let (p, q) = (a[[y0, x0]], a[[y0 + 1, x0]]);
                            let p = p + (a[[y0, x0 + 1]] - p) * tx;
                            let q = q + (a[[y0 + 1, x0 + 1]] - q) * tx;
                            p + (q - p) * ty
                        };
                    }
                });
            }
        });
        let a = out.into_pyarray(py);
        a.reshape([nl, n])
    })
}

fn catmull(p0: f64, p1: f64, p2: f64, p3: f64, t: f64) -> f64 {
    p1 + 0.5
        * t
        * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)))
}

/// One LZW-packed block of a TIFF file, unpacked (TIFF 6.0 section 13: codes of 9 to 12 bits, high bit first). `most`: the bytes
/// it may give; a damaged block gives what could be read before the damage.
#[pyfunction]
pub fn tiff_lzw<'py>(
    py: Python<'py>,
    data: &[u8],
    most: usize,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    guard("tiff_lzw", || {
        if most > 1 << 30 {
            return Err(PyValueError::new_err("tiff_lzw: a block over 1 GB"));
        }
        Ok(py.detach(|| lzw(data, most)).into_pyarray(py))
    })
}

fn lzw(data: &[u8], most: usize) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(most.min(1 << 24));
    // every entry is a stretch of what was already written: (start, length)
    let mut table: Vec<(usize, usize)> = Vec::with_capacity(4096);
    let (mut bits, mut held, mut wide) = (0u32, 0u32, 9u32);
    let mut last: Option<(usize, usize)> = None;
    for &b in data {
        bits = (bits << 8) | b as u32;
        held += 8;
        if held < wide {
            continue;
        }
        held -= wide;
        let code = ((bits >> held) & ((1 << wide) - 1)) as usize;
        match code {
            256 => {
                table.clear();
                wide = 9;
                last = None;
                continue;
            }
            257 => break,
            _ => {}
        }
        let start = out.len();
        if code < 256 {
            out.push(code as u8);
        } else if let Some(&(s, n)) = table.get(code - 258) {
            for k in s..s + n {
                out.push(out[k]);
            }
        } else if let (Some((s, n)), true) = (last, code == 258 + table.len()) {
            for k in s..s + n {
                out.push(out[k]);
            }
            out.push(out[start]);
        } else {
            break;
        }
        // the new entry is the last one and the first byte of this one, which now lie side by side
        if let Some((s, n)) = last {
            if table.len() < 4096 - 258 {
                table.push((s, n + 1));
            }
        }
        last = Some((start, out.len() - start));
        wide = match 258 + table.len() + 1 {
            n if n >= 2048 => 12,
            n if n >= 1024 => 11,
            n if n >= 512 => 10,
            _ => 9,
        };
        if out.len() >= most {
            break;
        }
    }
    out.truncate(most);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lzw_reads_the_example_of_the_tiff_specification() {
        // 7 7 7 8 8 7 7 6 6 -> Clear 7 258 8 8 258 6 6 End, 9 bits each
        let codes = [256u32, 7, 258, 8, 8, 258, 6, 6, 257];
        let mut bytes = vec![0u8; (codes.len() * 9).div_ceil(8)];
        for (i, c) in codes.iter().enumerate() {
            for b in 0..9 {
                if c >> (8 - b) & 1 == 1 {
                    let at = i * 9 + b;
                    bytes[at / 8] |= 0x80 >> (at % 8);
                }
            }
        }
        assert_eq!(lzw(&bytes, 100), [7, 7, 7, 8, 8, 7, 7, 6, 6]);
        assert!(lzw(&[0xFF; 9], 100).len() <= 100);
    }
}
