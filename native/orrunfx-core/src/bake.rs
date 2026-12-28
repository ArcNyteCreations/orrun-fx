// SPDX-License-Identifier: GPL-3.0-or-later
//! The tile bake around the least-squares solve (orrunfx/unified/colour_quality.py `raster`, `Tiles.fit`;
//! orrunfx/unified/colour.py `_dilate`), natively. Brick core phase 4 (docs/NATIVE_CORE.md "Brick core").
//!
//! * `tile_raster`: a part's even bake grid. Python projects each triangle onto its main axis and gives the
//!   grid box it covers; this walks every grid centre in the box, keeps those inside the triangle, and reads
//!   the texture bilinearly there. Same float64 operations in the same order as the numpy twin (Rust never
//!   fuses a multiply and an add), so the same bits, in the same order (triangles in the given order, the
//!   grid's u running fastest).
//! * `tile_fit_prep`: the fit's set-up: tile keys, the texel averages it starts from (sums in sample order,
//!   as numpy's bincount) and every sample's 4 bilinear texels and weights. Same bits.
//! * `tile_dilate`: fills each tile's empty texels from its 4 neighbours (wrapping at the tile's edge, as
//!   numpy's roll does), ring by ring. Same bits.
//!
//! The GIL is released while they run.

use numpy::ndarray::{Array1, Array2, Array4};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray4, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyReadonlyArray4,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{count, guard};

const DIRS: i64 = 6;
// in-plane axes (u, v) of each facing axis, as colour_quality._AX
const AX: [(usize, usize); 3] = [(1, 2), (0, 2), (0, 1)];

/// numpy's float `np.mod(a, 1.0)`: fmod, moved into [0, 1) (and +0.0 for a zero remainder).
#[inline]
fn mod1(a: f64) -> f64 {
    let m = a % 1.0;
    if m != 0.0 {
        if m < 0.0 {
            m + 1.0
        } else {
            m
        }
    } else {
        0.0
    }
}

type RasterOut = (Vec<f32>, Vec<i64>, Vec<f64>, Vec<f32>);

/// A part's even bake grid (colour_quality.raster, one part): per triangle (in the order given) its grid
/// coordinates `gu`, `gv` (m, 3) float64 (the corners projected and scaled, minus 0.5), its box `boxes`
/// (m, 4) int64 (u0, v0, nu, nv) and its triangle number `tri` (m,). `points` (n, 3) and `uv` (n, 2) float64,
/// `tris` (k, 3) int64, `origin` (3,), `texture` (h, w, c) uint8. Returns the points inside their triangle
/// relative to `origin` (s, 3) float32, their triangle (s,) int64, barycentric weights (s, 3) float64 and the
/// texture read bilinearly at their UV (s, c) float32.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn tile_raster<'py>(
    py: Python<'py>,
    gu: PyReadonlyArray2<'py, f64>,
    gv: PyReadonlyArray2<'py, f64>,
    boxes: PyReadonlyArray2<'py, i64>,
    tri: PyReadonlyArray1<'py, i64>,
    points: PyReadonlyArray2<'py, f64>,
    uv: PyReadonlyArray2<'py, f64>,
    tris: PyReadonlyArray2<'py, i64>,
    origin: [f64; 3],
    texture: PyReadonlyArray3<'py, u8>,
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f32>>,
)> {
    guard("tile_raster", || {
        let bad = |m: &str| PyValueError::new_err(format!("tile_raster: {m}"));
        let m = gu.as_array().nrows();
        let (pa, ua, ta, xa) = (
            points.as_array(),
            uv.as_array(),
            tris.as_array(),
            texture.as_array(),
        );
        if gu.as_array().ncols() != 3
            || gv.as_array().dim() != (m, 3)
            || boxes.as_array().dim() != (m, 4)
            || tri.as_array().len() != m
            || pa.ncols() != 3
            || ua.ncols() != 2
            || ua.nrows() != pa.nrows()
            || ta.ncols() != 3
        {
            return Err(bad(
                "gu, gv (m, 3), boxes (m, 4), tri (m,), points (n, 3), uv (n, 2), tris (k, 3)",
            ));
        }
        let (h, w, c) = xa.dim();
        if h == 0 || w == 0 || c == 0 {
            return Err(bad("empty texture"));
        }
        let cont = |e: &str| bad(&format!("{e} must be contiguous"));
        let gu = gu.as_slice().map_err(|_| cont("gu"))?;
        let gv = gv.as_slice().map_err(|_| cont("gv"))?;
        let bx = boxes.as_slice().map_err(|_| cont("boxes"))?;
        let tr = tri.as_slice().map_err(|_| cont("tri"))?;
        let pts = points.as_slice().map_err(|_| cont("points"))?;
        let uvs = uv.as_slice().map_err(|_| cont("uv"))?;
        let tv = tris.as_slice().map_err(|_| cont("tris"))?;
        let tex = texture.as_slice().map_err(|_| cont("texture"))?;
        let (n, k) = (pa.nrows(), ta.nrows());
        // check every reference up front, and that the boxes are sane, so the walk can't fail
        let mut total: u64 = 0;
        for i in 0..m {
            let t = tr[i];
            if t < 0 || t as usize >= k {
                return Err(bad("triangle number out of range"));
            }
            for j in 0..3 {
                let v = tv[t as usize * 3 + j];
                if v < 0 || v as usize >= n {
                    return Err(bad("vertex number out of range"));
                }
            }
            let (nu, nv) = (bx[i * 4 + 2], bx[i * 4 + 3]);
            if nu < 0 || nv < 0 {
                return Err(bad("negative box"));
            }
            total = (nu as u64)
                .checked_mul(nv as u64)
                .and_then(|a| a.checked_add(total))
                .ok_or_else(|| bad("too many grid points"))?;
        }
        if total > (1u64 << 40) {
            return Err(bad("too many grid points"));
        }
        let out: Result<RasterOut, String> = py.detach(|| {
            let chunks: Vec<RasterOut> = (0..m)
                .collect::<Vec<_>>()
                .par_chunks(1024)
                .map(|ids| {
                    let (mut p, mut t, mut wt, mut col) =
                        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                    for &i in ids {
                        let (u0, v0, nu, nv) =
                            (bx[i * 4], bx[i * 4 + 1], bx[i * 4 + 2], bx[i * 4 + 3]);
                        if nu == 0 || nv == 0 {
                            continue;
                        }
                        let (x0, y0) = (gu[i * 3], gv[i * 3]);
                        let (e1x, e1y) = (gu[i * 3 + 1] - x0, gv[i * 3 + 1] - y0);
                        let (e2x, e2y) = (gu[i * 3 + 2] - x0, gv[i * 3 + 2] - y0);
                        let det = e1x * e2y - e1y * e2x;
                        let ti = tr[i] as usize;
                        let c3 = [
                            tv[ti * 3] as usize,
                            tv[ti * 3 + 1] as usize,
                            tv[ti * 3 + 2] as usize,
                        ];
                        for kk in 0..nu * nv {
                            let iu = u0 + kk % nu;
                            let iv = v0 + kk / nu;
                            let px = iu as f64 - x0;
                            let py = iv as f64 - y0;
                            let l1 = (px * e2y - py * e2x) / det;
                            let l2 = (e1x * py - e1y * px) / det;
                            let l0 = 1.0 - l1 - l2;
                            if !(l0 >= 0.0 && l1 >= 0.0 && l2 >= 0.0 && det != 0.0) {
                                continue;
                            }
                            for a in 0..3 {
                                let q = l0 * pts[c3[0] * 3 + a]
                                    + l1 * pts[c3[1] * 3 + a]
                                    + l2 * pts[c3[2] * 3 + a];
                                p.push((q - origin[a]) as f32);
                            }
                            t.push(ti as i64);
                            wt.extend_from_slice(&[l0, l1, l2]);
                            let uu =
                                l0 * uvs[c3[0] * 2] + l1 * uvs[c3[1] * 2] + l2 * uvs[c3[2] * 2];
                            let vv = l0 * uvs[c3[0] * 2 + 1]
                                + l1 * uvs[c3[1] * 2 + 1]
                                + l2 * uvs[c3[2] * 2 + 1];
                            // colour.bilinear: repeat wrap, texel centres at +0.5
                            let x = mod1(uu) * w as f64 - 0.5;
                            let y = mod1(vv) * h as f64 - 0.5;
                            let (xf, yf) = (x.floor(), y.floor());
                            let (fx, fy) = (x - xf, y - yf);
                            let (xi, yi) = (xf as i64, yf as i64);
                            let xa0 = xi.rem_euclid(w as i64) as usize;
                            let xa1 = (xi + 1).rem_euclid(w as i64) as usize;
                            let ya0 = yi.rem_euclid(h as i64) as usize;
                            let ya1 = (yi + 1).rem_euclid(h as i64) as usize;
                            for ch in 0..c {
                                let at = |yy: usize, xx: usize| {
                                    tex[(yy * w + xx) * c + ch] as f32 as f64
                                };
                                let v = (at(ya0, xa0) * (1.0 - fx) + at(ya0, xa1) * fx)
                                    * (1.0 - fy)
                                    + (at(ya1, xa0) * (1.0 - fx) + at(ya1, xa1) * fx) * fy;
                                col.push(v as f32);
                            }
                        }
                    }
                    (p, t, wt, col)
                })
                .collect();
            let s: usize = chunks.iter().map(|x| x.1.len()).sum();
            let (mut p, mut t, mut wt, mut col) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            p.try_reserve_exact(s * 3)
                .map_err(|_| "tile_raster: out of memory".to_string())?;
            t.try_reserve_exact(s)
                .map_err(|_| "tile_raster: out of memory".to_string())?;
            wt.try_reserve_exact(s * 3)
                .map_err(|_| "tile_raster: out of memory".to_string())?;
            col.try_reserve_exact(s * c)
                .map_err(|_| "tile_raster: out of memory".to_string())?;
            for (a, b, d, e) in chunks {
                p.extend(a);
                t.extend(b);
                wt.extend(d);
                col.extend(e);
            }
            Ok((p, t, wt, col))
        });
        let (p, t, wt, col) = out.map_err(PyValueError::new_err)?;
        let s = t.len();
        Ok((
            Array2::from_shape_vec((s, 3), p)
                .expect("shape")
                .into_pyarray(py),
            Array1::from_vec(t).into_pyarray(py),
            Array2::from_shape_vec((s, 3), wt)
                .expect("shape")
                .into_pyarray(py),
            Array2::from_shape_vec((s, c), col)
                .expect("shape")
                .into_pyarray(py),
        ))
    })
}

/// One tile's empty texels filled from filled neighbours, ring by ring (colour._dilate on one tile).
fn dilate_tile(img: &mut [f32], filled: &mut [bool], ry: usize, rx: usize, c: usize) {
    let n = ry * rx;
    let mut acc = vec![0f32; n * c];
    let mut cnt = vec![0f32; n];
    for _ in 0..ry + rx {
        if filled.iter().all(|&f| f) {
            break;
        }
        // neighbours in numpy's order: roll +1 / -1 along y, then +1 / -1 along x (wrapping)
        for y in 0..ry {
            for x in 0..rx {
                let j = y * rx + x;
                if filled[j] {
                    continue;
                }
                let nb = [
                    ((y + ry - 1) % ry) * rx + x,
                    ((y + 1) % ry) * rx + x,
                    y * rx + (x + rx - 1) % rx,
                    y * rx + (x + 1) % rx,
                ];
                let mut cn = 0f32;
                for ch in 0..c {
                    acc[j * c + ch] = 0.0;
                }
                for &q in &nb {
                    let f = if filled[q] { 1f32 } else { 0f32 };
                    for ch in 0..c {
                        acc[j * c + ch] += img[q * c + ch] * f;
                    }
                    cn += f;
                }
                cnt[j] = cn;
            }
        }
        for j in 0..n {
            if !filled[j] && cnt[j] > 0.0 {
                for ch in 0..c {
                    img[j * c + ch] = acc[j * c + ch] / cnt[j];
                }
            }
        }
        for j in 0..n {
            if !filled[j] && cnt[j] > 0.0 {
                filled[j] = true;
            }
        }
    }
}

/// colour._dilate: tiles (t, ry, rx, c) float32 and which texels hold a value (t, ry, rx) bool. Returns the
/// filled tiles and the mask after (a tile with no texel at all stays empty; the caller fills it).
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn tile_dilate<'py>(
    py: Python<'py>,
    img: PyReadonlyArray4<'py, f32>,
    filled: PyReadonlyArray3<'py, bool>,
) -> PyResult<(Bound<'py, PyArray4<f32>>, Bound<'py, numpy::PyArray3<bool>>)> {
    guard("tile_dilate", || {
        let (t, ry, rx, c) = img.as_array().dim();
        if filled.as_array().dim() != (t, ry, rx) {
            return Err(PyValueError::new_err(
                "tile_dilate: img (t, ry, rx, c), filled (t, ry, rx)",
            ));
        }
        let mut im: Vec<f32> = Vec::new();
        im.try_reserve_exact(count(&[t, ry, rx, c], "tile_dilate")?)
            .map_err(|_| PyValueError::new_err("tile_dilate: out of memory"))?;
        let mut fl: Vec<bool> = Vec::new();
        let (ia, fa) = (img.as_array(), filled.as_array());
        let n = ry * rx;
        py.detach(|| {
            im.extend(ia.iter().copied());
            fl.extend(fa.iter().copied());
            if n > 0 && c > 0 {
                im.par_chunks_mut(n * c)
                    .zip(fl.par_chunks_mut(n))
                    .for_each(|(a, f)| dilate_tile(a, f, ry, rx, c));
            }
        });
        Ok((
            Array4::from_shape_vec((t, ry, rx, c), im)
                .expect("shape")
                .into_pyarray(py),
            numpy::ndarray::Array3::from_shape_vec((t, ry, rx), fl)
                .expect("shape")
                .into_pyarray(py),
        ))
    })
}

type PrepOut = (Vec<i64>, Vec<i32>, Vec<f32>, Vec<f32>, Vec<bool>);

/// Tiles.fit's set-up for samples at `p` (n, 3) float32 (relative to the grid origin), facing `d` (n,) int64
/// (facing + 6 x part), values `c` (n, 3) float32, bricks of side `side` (float32) holding r x r tiles:
/// the sorted tile keys (u,), each sample's 4 texel indices (n, 4) int32 (tile * r*r + texel) and bilinear
/// weights (n, 4) float32, the plain average of the samples nearest each texel (u*r*r, 3) float32 and which
/// texels have one (u*r*r,) bool.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn tile_fit_prep<'py>(
    py: Python<'py>,
    p: PyReadonlyArray2<'py, f32>,
    d: PyReadonlyArray1<'py, i64>,
    c: PyReadonlyArray2<'py, f32>,
    side: f32,
    r: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<i32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<bool>>,
)> {
    guard("tile_fit_prep", || {
        let bad = |m: &str| PyValueError::new_err(format!("tile_fit_prep: {m}"));
        let n = p.as_array().nrows();
        if p.as_array().ncols() != 3 || d.as_array().len() != n || c.as_array().dim() != (n, 3) {
            return Err(bad("p (n, 3), d (n,), c (n, 3)"));
        }
        if r == 0 || r > 64 {
            return Err(bad("r must be 1..64"));
        }
        let cont = |e: &str| bad(&format!("{e} must be contiguous"));
        let ps = p.as_slice().map_err(|_| cont("p"))?;
        let ds = d.as_slice().map_err(|_| cont("d"))?;
        let cs = c.as_slice().map_err(|_| cont("c"))?;
        if ds.iter().any(|&x| x < 0) {
            return Err(bad("negative facing"));
        }
        count(&[n, 4], "tile_fit_prep")?;
        let r2 = r * r;
        let out: Result<PrepOut, String> = py.detach(|| {
            let lim = 1i64 << 17;
            // key, tx, ty per sample (numpy: g float32, g - b float64, times r)
            let per: Vec<(i64, f64, f64)> = (0..n)
                .into_par_iter()
                .map(|s| {
                    let mut b = [0i64; 3];
                    let mut local = [0f64; 3];
                    let mut inside = true;
                    for a in 0..3 {
                        let g = ps[s * 3 + a] / side;
                        let f = g.floor();
                        b[a] = f as i64;
                        local[a] = g as f64 - b[a] as f64;
                        inside &= b[a] >= 0 && b[a] < lim;
                    }
                    let dd = ds[s];
                    let key = if inside {
                        (((b[0] << 34) | (b[1] << 17) | b[2]) << 10) | dd
                    } else {
                        -1
                    };
                    let (ua, va) = AX[((dd % DIRS) / 2) as usize];
                    (key, local[ua] * r as f64, local[va] * r as f64)
                })
                .collect();
            if per.iter().any(|x| x.0 < 0) {
                return Err("tile_fit_prep: samples outside the brick grid".to_string());
            }
            let mut keys: Vec<i64> = per.iter().map(|x| x.0).collect();
            keys.par_sort_unstable();
            keys.dedup();
            let m = keys
                .len()
                .checked_mul(r2)
                .ok_or("tile_fit_prep: too many tiles")?;
            if m > i32::MAX as usize {
                return Err("tile_fit_prep: too many texels for int32 indices".to_string());
            }
            let hi = (r - 1) as f64;
            let rows: Vec<([i32; 4], [f32; 4], usize)> = per
                .par_iter()
                .map(|&(key, tx, ty)| {
                    let inv = keys.binary_search(&key).expect("key");
                    let near = inv * r2
                        + (ty.floor().max(0.0).min(hi) as usize) * r
                        + tx.floor().max(0.0).min(hi) as usize;
                    // _bilerp
                    let x = (tx - 0.5).max(0.0).min(hi);
                    let y = (ty - 0.5).max(0.0).min(hi);
                    let (x0, y0) = (x.floor() as i32, y.floor() as i32);
                    let ri = r as i32;
                    let (x1, y1) = ((x0 + 1).min(ri - 1), (y0 + 1).min(ri - 1));
                    let fx = (x - x0 as f64) as f32;
                    let fy = (y - y0 as f64) as f32;
                    let base = (inv * r2) as i32;
                    let idx = [
                        y0 * ri + x0 + base,
                        y0 * ri + x1 + base,
                        y1 * ri + x0 + base,
                        y1 * ri + x1 + base,
                    ];
                    let wt = [
                        (1.0 - fx) * (1.0 - fy),
                        fx * (1.0 - fy),
                        (1.0 - fx) * fy,
                        fx * fy,
                    ];
                    (idx, wt, near)
                })
                .collect();
            drop(per);
            // bincount in sample order, float64
            let mut sum = vec![0f64; m * 3];
            let mut cnt = vec![0f64; m];
            for (s, row) in rows.iter().enumerate() {
                let j = row.2;
                cnt[j] += 1.0;
                for ch in 0..3 {
                    sum[j * 3 + ch] += cs[s * 3 + ch] as f64;
                }
            }
            let mut avg = vec![0f32; m * 3];
            let mut filled = vec![false; m];
            for j in 0..m {
                let cf = cnt[j] as f32;
                let dv = cf.max(1.0) as f64;
                for ch in 0..3 {
                    avg[j * 3 + ch] = (sum[j * 3 + ch] / dv) as f32;
                }
                filled[j] = cf > 0.0;
            }
            let mut idx = Vec::with_capacity(n * 4);
            let mut wt = Vec::with_capacity(n * 4);
            for (i, w, _) in rows {
                idx.extend_from_slice(&i);
                wt.extend_from_slice(&w);
            }
            Ok((keys, idx, wt, avg, filled))
        });
        let (keys, idx, wt, avg, filled) = out.map_err(PyValueError::new_err)?;
        let m = filled.len();
        Ok((
            Array1::from_vec(keys).into_pyarray(py),
            Array2::from_shape_vec((n, 4), idx)
                .expect("shape")
                .into_pyarray(py),
            Array2::from_shape_vec((n, 4), wt)
                .expect("shape")
                .into_pyarray(py),
            Array2::from_shape_vec((m, 3), avg)
                .expect("shape")
                .into_pyarray(py),
            Array1::from_vec(filled).into_pyarray(py),
        ))
    })
}

#[inline]
fn spread(v: u64) -> u64 {
    let mut v = v & 0x1F_FFFF;
    v = (v | (v << 32)) & 0x1F_0000_0000_FFFF;
    v = (v | (v << 16)) & 0x1F_0000_FF00_00FF;
    v = (v | (v << 8)) & 0x100F_00F0_0F00_F00F;
    v = (v | (v << 4)) & 0x10C3_0C30_C30C_30C3;
    (v | (v << 2)) & 0x1249_2492_4924_9249
}

/// bricks.Level.find: the row of each brick coord `b` (m, 3) int64 in a level whose sorted Morton keys are
/// `key` (n,) uint64, -1 where the level has no such brick (or the coord is outside 0..2^21). Same answers.
/// None when `key` isn't sorted (numpy's searchsorted answers depend on its search order then: use the twin).
#[pyfunction]
pub fn brick_rows<'py>(
    py: Python<'py>,
    key: PyReadonlyArray1<'py, u64>,
    b: PyReadonlyArray2<'py, i64>,
) -> PyResult<Option<Bound<'py, PyArray1<i64>>>> {
    guard("brick_rows", || {
        let bad = |m: &str| PyValueError::new_err(format!("brick_rows: {m}"));
        if b.as_array().ncols() != 3 {
            return Err(bad("b (m, 3)"));
        }
        let ks = key.as_slice().map_err(|_| bad("key must be contiguous"))?;
        let bs = b.as_slice().map_err(|_| bad("b must be contiguous"))?;
        if ks.windows(2).any(|w| w[0] > w[1]) {
            return Ok(None);
        }
        let lim = 1i64 << 21;
        let out: Vec<i64> = py.detach(|| {
            bs.par_chunks_exact(3)
                .map(|c| {
                    if !c.iter().all(|&x| (0..lim).contains(&x)) {
                        return -1;
                    }
                    let k = spread(c[0] as u64)
                        | (spread(c[1] as u64) << 1)
                        | (spread(c[2] as u64) << 2);
                    // numpy's searchsorted (left): the first key >= k, a hit when it equals k
                    let i = ks.partition_point(|&x| x < k);
                    if i < ks.len() && ks[i] == k {
                        i as i64
                    } else {
                        -1
                    }
                })
                .collect()
        });
        Ok(Some(Array1::from_vec(out).into_pyarray(py)))
    })
}
