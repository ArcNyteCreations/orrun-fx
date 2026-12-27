// SPDX-License-Identifier: GPL-3.0-or-later
//! Landscape evolution for the terrain generator (orrunfx/terrain/erosion.py, docs/TERRAIN.md "How it works").
//!
//! Rivers cut by the stream power law, `dh/dt = U - K A^m S` (n = 1), solved implicitly from the outlets up (Braun and
//! Willett 2013, reimplemented). What they cut travels down with them and comes to rest where the ground is flatter than
//! gravel's own slope there (the idea of transport-limited fans; the slope falls with the river's size).
//! Slopes steeper than the rock's angle of repose slide into the stream below them, hollows fill to their spill point
//! (basin graph with a minimum spanning tree, the idea of Cordonnier et al. 2019), hillslopes creep.
//!
//! **No grid in the picture.** Water that may only go to one of eight cells at fixed angles draws straight valleys at 45
//! degrees. Here every cell holds one point at a random place inside it, so the directions and lengths to its neighbours
//! differ from cell to cell and no valley can follow the grid. The regular raster that comes out is a local plane fitted
//! through the points round each sample.

use numpy::ndarray::ArrayView2;
use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use crate::{count, filled, guard};

const JITTER: f64 = 1.0; // share of a cell the point may be anywhere in
/// How much more the ways to the corners wander than those to the sides, set so slopes of made land face every way as
/// evenly as those of surveyed land (tests/terrain/test_erosion.py measures it).
const DIAG: f64 = 1.18;
const NB: [(isize, isize); 8] = [
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
];
const NONE: u32 = u32::MAX;
/// A raster with more samples than this is refused (cell numbers are u32).
const MOST: usize = 1 << 28;

fn hash(x: u32, y: u32, add: u32) -> u32 {
    let mut h = x
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add(y.wrapping_mul(0x85EB_CA77))
        .wrapping_add(add);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^ (h >> 15)
}

/// Catmull-Rom sample of a raster at fractional cells, clamped at its edges.
fn bicubic(a: &[f64], ny: usize, nx: usize, x: f64, y: f64) -> f64 {
    let x = x.clamp(0.0, (nx - 1) as f64);
    let y = y.clamp(0.0, (ny - 1) as f64);
    let (ix, iy) = ((x as usize).min(nx - 2), (y as usize).min(ny - 2));
    let (tx, ty) = (x - ix as f64, y - iy as f64);
    let cr = |p0: f64, p1: f64, p2: f64, p3: f64, t: f64| {
        p1 + 0.5
            * t
            * (p2 - p0
                + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)))
    };
    let mut r = [0.0; 4];
    for (k, v) in r.iter_mut().enumerate() {
        let yy = (iy + k).saturating_sub(1).min(ny - 1) * nx;
        *v = cr(
            a[yy + ix.saturating_sub(1)],
            a[yy + ix],
            a[yy + ix + 1],
            a[yy + (ix + 2).min(nx - 1)],
            tx,
        );
    }
    cr(r[0], r[1], r[2], r[3], ty)
}

/// Rock beds: hard and soft layers by height, `spacing` metres thick on average, dipping, with a waviness.
#[derive(Clone, Copy)]
struct Beds {
    spacing: f64,
    contrast: f64, // 0: one rock; 1: hard beds ten times harder than soft ones
    dip: (f64, f64),
    seed: u32,
}

impl Beds {
    /// 0 (soft) to 1 (hard) at a height in the rock's own frame.
    fn hard(&self, z: f64, x: f64, y: f64) -> f64 {
        let u = (z + self.dip.0 * x + self.dip.1 * y) / self.spacing;
        let k = u.floor();
        let v = |k: f64| hash(k as i64 as u32, 77, self.seed) as f64 * (1.0 / 4294967296.0);
        // the bed's boundary lies anywhere in its middle part, so beds have their own thickness
        let edge =
            |k: f64| k + 0.7 * (hash(k as i64 as u32, 78, self.seed) as f64 / 4294967296.0 - 0.5);
        let b = if u < edge(k) {
            k - 1.0
        } else if u >= edge(k + 1.0) {
            k + 1.0
        } else {
            k
        };
        // neighbours alternate, each with its own strength
        let base = if (b as i64).rem_euclid(2) == 0 {
            0.72
        } else {
            0.0
        };
        base + 0.28 * v(b)
    }
}

/// Some rivers with everything that drains into them: cells, each receiver before its donors, and each one's receiver as a place in
/// the same list (its own for the cell where the water leaves). Rivers don't touch each other, so they are followed side by side.
struct Tree {
    cells: Vec<u32>,
    to: Vec<u32>,
}

/// One number a cell, that rivers worked on side by side each write their own cells of.
struct Shared(Vec<AtomicU64>);

impl Shared {
    fn new(n: usize, v: f64) -> Self {
        Shared(
            (0..n)
                .into_par_iter()
                .map(|_| AtomicU64::new(v.to_bits()))
                .collect(),
        )
    }
    fn of(v: &[f64]) -> Self {
        Shared(v.par_iter().map(|v| AtomicU64::new(v.to_bits())).collect())
    }
    fn set(&self, i: usize, v: f64) {
        self.0[i].store(v.to_bits(), Relaxed);
    }
    fn done(self) -> Vec<f64> {
        self.0
            .into_par_iter()
            .map(|v| f64::from_bits(v.into_inner()))
            .collect()
    }
}

/// One piece of land being eroded. `run` moves time on; `result` gives rasters back. Python drives it a few steps at a
/// time, so long work can show how far it is and be stopped.
#[pyclass]
pub struct Erosion {
    ny: usize,
    nx: usize,
    cell: f64,
    px: Vec<f32>, // the point's place in its cell, -0.5 to 0.5
    py: Vec<f32>,
    ground: Vec<f64>, // the land it began with, as it was given
    h0: Vec<f64>,
    h: Vec<f64>,
    rise: Vec<f64>, // how far uplift has carried the rock up
    wear: Vec<f64>,
    soil: Vec<f64>,
    area: Vec<f64>,
    level: Vec<f64>,
    rcv: Vec<u32>,
    dist: Vec<f64>,
    trees: Vec<Tree>, // outlets first, every receiver before its donors
    fixed: Vec<bool>,
    kept: Vec<(f64, f64)>, // heights the ground is kept above and under (empty: none)
    uplift: Vec<f64>,
    push: Vec<f64>, // m a year more, which leaves the beds where they are (empty: none)
    kmul: Vec<f64>,
    rain: Vec<f64>,
    beds: Option<Beds>,
    wander: f64,
}

/// A raster with rows of `nx` samples, with its rows as columns.
fn turned(a: &[f64], nx: usize) -> Vec<f64> {
    let ny = a.len() / nx;
    let mut out = vec![0.0; a.len()];
    out.par_chunks_mut(ny * 16)
        .enumerate()
        .for_each(|(k, rows)| {
            for y in 0..ny {
                for (x, row) in rows.chunks_mut(ny).enumerate() {
                    row[y] = a[y * nx + k * 16 + x];
                }
            }
        });
    out
}

/// One implicit step of diffusion along every row of `nx` samples; `w`: how much at each, 0 at the ends.
fn even_out(h: &mut [f64], w: &[f64], nx: usize) {
    h.par_chunks_mut(nx).zip(w.par_chunks(nx)).for_each_init(
        || vec![0.0; nx],
        |up, (h, w)| {
            up[0] = 0.0;
            for x in 1..nx {
                let q = 1.0 / (1.0 + 2.0 * w[x] - w[x] * up[x - 1]);
                up[x] = w[x] * q;
                h[x] = (h[x] + w[x] * h[x - 1]) * q;
            }
            for x in (0..nx - 1).rev() {
                h[x] += up[x] * h[x + 1];
            }
        },
    );
}

fn raster(a: &PyReadonlyArray2<'_, f64>, ny: usize, nx: usize, what: &str) -> PyResult<Vec<f64>> {
    let v: ArrayView2<f64> = a.as_array();
    if v.dim() != (ny, nx) {
        return Err(PyValueError::new_err(format!(
            "Erosion: {what} must be {ny} x {nx}"
        )));
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "Erosion: {what} must be finite numbers"
        )));
    }
    Ok(v.iter().copied().collect())
}

impl Erosion {
    fn at_points(&self, a: &[f64]) -> Vec<f64> {
        let (ny, nx) = (self.ny, self.nx);
        (0..ny * nx)
            .into_par_iter()
            .map(|i| {
                bicubic(
                    a,
                    ny,
                    nx,
                    (i % nx) as f64 + self.px[i] as f64,
                    (i / nx) as f64 + self.py[i] as f64,
                )
            })
            .collect()
    }

    /// Steepest way down from every point, and how far that is.
    fn receivers(&mut self, wander: f64) {
        let (ny, nx, cell) = (self.ny, self.nx, self.cell);
        let (h, px, py, fixed) = (&self.h, &self.px, &self.py, &self.fixed);
        self.rcv
            .par_chunks_mut(nx)
            .zip(self.dist.par_chunks_mut(nx))
            .enumerate()
            .for_each(|(y, (rr, dd))| {
                for x in 0..nx {
                    let i = y * nx + x;
                    let (mut best, mut to, mut far) = (0.0, i, cell);
                    if !fixed[i] {
                        for (oy, ox) in NB {
                            let (yy, xx) = (y as isize + oy, x as isize + ox);
                            if yy < 0 || xx < 0 || yy >= ny as isize || xx >= nx as isize {
                                continue;
                            }
                            let j = yy as usize * nx + xx as usize;
                            let drop = h[i] - h[j];
                            if drop <= 0.0 {
                                continue;
                            }
                            let dx = ox as f64 + (px[j] - px[i]) as f64;
                            let dy = oy as f64 + (py[j] - py[i]) as f64;
                            let d = (dx * dx + dy * dy).sqrt().max(0.3) * cell;
                            // each way down is a little easier or harder than it looks (after Fairfield and Leymarie
                            // 1991): what bias the eight neighbours leave averages out along a valley
                            let u = hash(i as u32, j as u32, 0x1B56_C4E9) as f64 / 4294967296.0;
                            let s = drop / d
                                * (1.0 - wander * if ox != 0 && oy != 0 { u * DIAG } else { u });
                            if s > best {
                                (best, to, far) = (s, j, d);
                            }
                        }
                    }
                    rr[x] = to as u32;
                    dd[x] = far;
                }
            });
    }

    /// The rivers, from where each leaves the land (or ends in a pit) up to its last sources.
    fn sort(&mut self) {
        let (nx, ny, rcv) = (self.nx, self.ny, &self.rcv);
        let roots: Vec<u32> = (0..self.h.len() as u32)
            .into_par_iter()
            .filter(|&i| rcv[i as usize] == i)
            .collect();
        self.trees = roots
            .par_chunks(16)
            .map(|roots| {
                let (mut cells, mut to) = (Vec::new(), Vec::new());
                // depth first: a river and its side valleys stay close together in memory
                let mut stack: Vec<(u32, u32)> = Vec::new();
                for &r in roots {
                    stack.push((r, cells.len() as u32));
                    while let Some((c, below)) = stack.pop() {
                        let here = cells.len() as u32;
                        cells.push(c);
                        to.push(below);
                        let (y, x) = ((c as usize / nx) as isize, (c as usize % nx) as isize);
                        for (oy, ox) in NB {
                            let (yy, xx) = (y + oy, x + ox);
                            if yy < 0 || xx < 0 || yy >= ny as isize || xx >= nx as isize {
                                continue;
                            }
                            let j = yy as usize * nx + xx as usize;
                            if rcv[j] == c {
                                stack.push((j as u32, here));
                            }
                        }
                    }
                }
                Tree { cells, to }
            })
            .collect();
    }

    /// Water in a hollow leaves over its lowest pass: levels, and receivers that lead out.
    fn drain(&mut self) {
        let (ny, nx, n) = (self.ny, self.nx, self.h.len());
        self.sort();
        self.level
            .par_iter_mut()
            .for_each(|v| *v = f64::NEG_INFINITY);
        // basin 0 is everything that reaches an outlet
        let mut pits = vec![NONE];
        let mut names: Vec<Vec<u32>> = Vec::with_capacity(self.trees.len());
        for t in &self.trees {
            let mut own = Vec::new();
            for (k, (&c, &to)) in t.cells.iter().zip(&t.to).enumerate() {
                if k as u32 == to && !self.fixed[c as usize] {
                    own.push(pits.len() as u32);
                    pits.push(c);
                }
            }
            names.push(own);
        }
        if pits.len() == 1 {
            return;
        }
        let name: Vec<AtomicU32> = (0..n).into_par_iter().map(|_| AtomicU32::new(0)).collect();
        let fixed = &self.fixed;
        self.trees.par_iter().zip(&names).for_each(|(t, own)| {
            let (mut now, mut next) = (0, own.iter());
            // a river's cells lie together, after its own end
            for (k, (&c, &to)) in t.cells.iter().zip(&t.to).enumerate() {
                if k as u32 == to {
                    now = if fixed[c as usize] {
                        0
                    } else {
                        *next.next().unwrap_or(&0)
                    };
                }
                name[c as usize].store(now, Relaxed);
            }
        });
        let basin: Vec<u32> = name.into_par_iter().map(|v| v.into_inner()).collect();
        let h = &self.h;
        let half: [(isize, isize); 4] = [(0, 1), (1, 1), (1, 0), (1, -1)];
        let basin_ = &basin;
        let mut edges: Vec<(f64, u32, u32)> = (0..ny)
            .into_par_iter()
            .flat_map_iter(|y| {
                (0..nx).flat_map(move |x| {
                    half.into_iter().filter_map(move |(oy, ox)| {
                        let (yy, xx) = (y as isize + oy, x as isize + ox);
                        if yy >= ny as isize || xx < 0 || xx >= nx as isize {
                            return None;
                        }
                        let (i, j) = (y * nx + x, yy as usize * nx + xx as usize);
                        (basin_[i] != basin_[j]).then(|| (h[i].max(h[j]), i as u32, j as u32))
                    })
                })
            })
            .collect();
        edges.par_sort_unstable_by(|a, b| {
            a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
        });
        let mut root: Vec<u32> = (0..pits.len() as u32).collect();
        fn find(root: &mut [u32], mut a: u32) -> u32 {
            while root[a as usize] != a {
                root[a as usize] = root[root[a as usize] as usize];
                a = root[a as usize];
            }
            a
        }
        let mut near: Vec<Vec<(u32, u32, f64)>> = vec![Vec::new(); pits.len()];
        let mut left = pits.len() - 1;
        for (z, i, j) in edges {
            let (a, b) = (basin[i as usize], basin[j as usize]);
            let (ra, rb) = (find(&mut root, a), find(&mut root, b));
            if ra != rb {
                root[ra as usize] = rb;
                near[a as usize].push((i, j, z));
                near[b as usize].push((j, i, z));
                left -= 1;
                if left == 0 {
                    break;
                }
            }
        }
        let mut lv = vec![f64::NEG_INFINITY; pits.len()];
        let mut seen = vec![false; pits.len()];
        let mut todo = std::collections::VecDeque::from([0u32]);
        seen[0] = true;
        while let Some(b) = todo.pop_front() {
            for &(own, other, z) in &near[b as usize] {
                let nb = basin[other as usize] as usize;
                if seen[nb] {
                    continue;
                }
                seen[nb] = true;
                lv[nb] = z.max(lv[b as usize]);
                // the way from the pass down to the pit turns round
                let (mut c, mut to) = (other, own);
                let pit = pits[nb];
                loop {
                    let next = self.rcv[c as usize];
                    self.rcv[c as usize] = to;
                    self.dist[c as usize] = self.cell;
                    if c == pit {
                        break;
                    }
                    to = c;
                    c = next;
                }
                todo.push_back(nb as u32);
            }
        }
        self.level
            .par_iter_mut()
            .zip(&basin)
            .for_each(|(v, &b)| *v = lv[b as usize]);
        self.sort();
    }

    fn collect_water(&mut self) {
        let (a, rain) = (self.cell * self.cell, &self.rain);
        let area = Shared::new(self.h.len(), 0.0);
        self.trees.par_iter().for_each(|t| {
            let mut sum: Vec<f64> = t.cells.iter().map(|&c| a * rain[c as usize]).collect();
            for k in (0..sum.len()).rev() {
                let to = t.to[k] as usize;
                if to != k {
                    sum[to] += sum[k];
                }
                area.set(t.cells[k] as usize, sum[k]);
            }
        });
        self.area = area.done();
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        dt: f64,
        k: f64,
        m: f64,
        lay: f64,
        creep: f64,
        talus: f64,
        talus_hard: f64,
        fill: f64,
        sea: f64,
        wander: f64,
        rest: f64,
        sheet: f64,
    ) {
        self.receivers(wander);
        self.drain();
        self.collect_water();
        let n = self.h.len();
        let (nx, cell) = (self.nx, self.cell);
        let beds = self.beds;
        // per point: how strongly its river cuts, and the steepest slope its rock holds
        let cut: Vec<(f64, f64)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let hard = beds.map_or(0.0, |b| {
                    b.hard(
                        self.h[i] - self.rise[i],
                        (i % nx) as f64 * cell,
                        (i / nx) as f64 * cell,
                    )
                });
                let c = beds.map_or(0.0, |b| b.contrast);
                // loose ground is cut more easily than the rock under it, and holds no steep slope
                let loose = (self.soil[i] / 2.0).min(1.0);
                let km = (1.0 - 0.93 * c * hard).max(0.02) * (1.0 - loose) + 1.6 * loose;
                let ang = talus + (talus_hard - talus) * hard * (1.0 - loose);
                // on a slope water runs as a sheet: what counts is what drains through a strip `sheet` metres wide, not
                // through a cell, or finer cells would leave steeper land
                let a = self.area[i];
                let a = a.max((a * sheet / cell).min(10.0 * sheet * sheet));
                let f = k * km * self.kmul[i] * dt * a.powf(m) / self.dist[i];
                (f, ang.to_radians().tan() * self.dist[i])
            })
            .collect();
        let mut base: Vec<f64> = self
            .h
            .par_iter()
            .zip(&self.uplift)
            .map(|(h, u)| h + u * dt)
            .collect();
        if !self.push.is_empty() {
            base.par_iter_mut()
                .zip(&self.push)
                .for_each(|(h, v)| *h += v * dt);
        }
        self.within(&mut base);
        let out = Shared::of(&base);
        let (level, area, fixed, dist) = (&self.level, &self.area, &self.fixed, &self.dist);
        self.trees.par_iter().for_each(|t| {
            let m = t.cells.len();
            let mut new: Vec<f64> = t.cells.iter().map(|&c| base[c as usize]).collect();
            for k in 0..m {
                let (c, r) = (t.cells[k] as usize, t.to[k] as usize);
                if r == k || level[c] > base[c] {
                    continue; // a lake's floor is not cut
                }
                let hr = new[r];
                let (f, slide) = cut[c];
                let v = if base[c] > hr && !(hr < sea && base[c] < sea) {
                    (base[c] + f * hr) / (1.0 + f)
                } else {
                    base[c]
                };
                new[k] = v.min(hr.max(level[t.cells[r] as usize]) + slide);
            }
            if lay > 0.0 {
                // What was cut goes down the rivers. Where the ground is flatter than the slope gravel comes to rest at (less
                // for a big river), it stays there: fans where valleys open, level valley floors, deltas, lakes that silt up.
                let mut load: Vec<f64> = (0..m)
                    .map(|k| {
                        let c = t.cells[k] as usize;
                        if fixed[c] {
                            0.0
                        } else {
                            (base[c] - new[k]).max(0.0) * lay
                        }
                    })
                    .collect();
                for k in (0..m).rev() {
                    let (c, r) = (t.cells[k] as usize, t.to[k] as usize);
                    if r == k {
                        continue;
                    }
                    let lv = level[c];
                    let want = if lv > new[k] {
                        fill * (lv - new[k])
                    } else if new[k] < sea {
                        0.3 * (sea - new[k])
                    } else if load[k] > 0.0 {
                        let rest = rest * (area[c] / 1.0e6).max(1.0e-3).powf(-0.35);
                        (new[r].max(level[t.cells[r] as usize]) + rest.min(0.5) * dist[c] - new[k])
                            .min(0.3 * cell)
                    } else {
                        0.0
                    };
                    let d = want.max(0.0).min(load[k]);
                    new[k] += d;
                    load[r] += load[k] - d;
                }
            }
            for (&c, &v) in t.cells.iter().zip(&new) {
                out.set(c as usize, v);
            }
        });
        let mut new = out.done();
        let (h, uplift) = (&self.h, &self.uplift);
        new.par_iter_mut()
            .zip(&base)
            .zip(self.rise.par_iter_mut())
            .zip(self.soil.par_iter_mut())
            .zip(self.wear.par_iter_mut())
            .enumerate()
            .for_each(|(i, ((((new, base), rise), soil), wear))| {
                if fixed[i] {
                    *new = h[i];
                    return;
                }
                let d = *new - base;
                *rise += uplift[i] * dt;
                if d < 0.0 {
                    let loose = soil.min(-d);
                    *soil -= loose;
                    *wear += -d - loose;
                } else {
                    *soil += d;
                }
            });
        self.h = new;
        if creep > 0.0 {
            self.creep(creep, dt);
        }
        let mut h = std::mem::take(&mut self.h);
        self.within(&mut h);
        self.h = h;
    }

    /// Ground that was asked to stay between two heights.
    fn within(&self, h: &mut [f64]) {
        if !self.kept.is_empty() {
            h.par_iter_mut()
                .zip(&self.kept)
                .for_each(|(h, (lo, hi))| *h = h.max(*lo).min(*hi));
        }
    }

    /// Soil creep rounds hills (not channels), as much whatever the cells' size: solved for the end of the step, along the
    /// rows and then along the columns, in as many parts as keep it as round as creep is.
    fn creep(&mut self, kappa: f64, dt: f64) {
        let (ny, nx) = (self.ny, self.nx);
        let c = kappa * dt / (self.cell * self.cell);
        let parts = ((c / 1.5).ceil() as usize).clamp(1, 8);
        let c = c / parts as f64;
        let w: Vec<f64> = self
            .area
            .par_iter()
            .zip(&self.fixed)
            .enumerate()
            .map(|(i, (&a, &f))| {
                let (x, y) = (i % nx, i / nx);
                if f || x == 0 || y == 0 || x + 1 == nx || y + 1 == ny {
                    0.0
                } else {
                    c / (1.0 + (a / 4.0e4) * (a / 4.0e4))
                }
            })
            .collect();
        let across = turned(&w, nx);
        for _ in 0..parts {
            even_out(&mut self.h, &w, nx);
            let mut h = turned(&self.h, nx);
            even_out(&mut h, &across, ny);
            self.h = turned(&h, ny);
        }
    }

    /// Valley floors: gravel lies `depth` metres deep in the bed of a river that drains `reach` square metres (less in a
    /// smaller one) and level from one side of the valley to the other. `least`: what a stream drains to have a floor.
    fn floors(&mut self, depth: f64, least: f64, reach: f64) {
        self.receivers(self.wander);
        self.drain();
        self.collect_water();
        let n = self.h.len();
        let mut bed = vec![f64::NEG_INFINITY; n]; // the floor's height at the stream each place drains to
        let mut thick = vec![0.0f64; n];
        for &c in self.trees.iter().flat_map(|t| &t.cells) {
            let c = c as usize;
            let r = self.rcv[c] as usize;
            if self.area[c] >= least {
                let d = depth * ((self.area[c] - least) / reach).powf(0.4).min(2.0);
                bed[c] = (self.h[c] + d).max(if r != c { bed[r] } else { f64::NEG_INFINITY });
                thick[c] = d;
            } else if r != c {
                bed[c] = bed[r];
                thick[c] = thick[r];
            }
        }
        let mut laid = vec![false; n];
        for i in 0..n {
            let (d, z) = (thick[i], bed[i]);
            // (a puddle shallower than the gravel is buried by it; a real lake stays)
            if d <= 0.0
                || !z.is_finite()
                || self.level[i] > z
                || self.level[i] > self.h[i] + 2.0 * d
            {
                continue;
            }
            // the floor meets the valley's side in a short curve
            let k = 0.6 * d;
            let t = (0.5 + 0.5 * (z - self.h[i]) / k).clamp(0.0, 1.0);
            let mut v = self.h[i] + (z - self.h[i]) * t + k * t * (1.0 - t);
            if let Some((lo, hi)) = self.kept.get(i) {
                v = v.max(*lo).min(*hi);
            }
            if v > self.h[i] {
                self.soil[i] += v - self.h[i];
                self.h[i] = v;
                laid[i] = t > 0.4;
                if self.level[i] <= v {
                    self.level[i] = f64::NEG_INFINITY;
                }
            }
        }
        // floors of side valleys meet the main one without a step
        let (ny, nx) = (self.ny, self.nx);
        for _ in 0..12 {
            let h = &self.h;
            let next: Vec<f64> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = (i % nx, i / nx);
                    if !laid[i] || x == 0 || y == 0 || x + 1 == nx || y + 1 == ny {
                        return h[i];
                    }
                    let (mut s, mut w) = (h[i], 1.0);
                    for j in [i - 1, i + 1, i - nx, i + nx] {
                        if laid[j] {
                            s += h[j];
                            w += 1.0;
                        }
                    }
                    s / w
                })
                .collect();
            self.h = next;
        }
    }

    /// Values at the points as regular rasters: a plane fitted through the points round each sample.
    fn to_rasters<const N: usize>(&self, a: [&[f64]; N], sigma: f64) -> [Vec<f64>; N] {
        let (ny, nx) = (self.ny as isize, self.nx as isize);
        let q = -0.5 / (sigma * sigma);
        let rows: Vec<[f64; N]> = (0..self.h.len())
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i as isize % nx, i as isize / nx);
                let (mut s, mut sx, mut sy, mut sxx, mut sxy, mut syy) =
                    (0.0, 0.0, 0.0, 1e-9, 0.0, 1e-9);
                let mut z = [[0.0; 3]; N];
                for oy in -2..=2isize {
                    let yy = y + oy;
                    if yy < 0 || yy >= ny {
                        continue;
                    }
                    for ox in -2..=2isize {
                        let xx = x + ox;
                        if xx < 0 || xx >= nx {
                            continue;
                        }
                        let j = (yy * nx + xx) as usize;
                        let dx = ox as f64 + self.px[j] as f64;
                        let dy = oy as f64 + self.py[j] as f64;
                        let w = (q * (dx * dx + dy * dy)).exp();
                        s += w;
                        sx += w * dx;
                        sy += w * dy;
                        sxx += w * dx * dx;
                        sxy += w * dx * dy;
                        syy += w * dy * dy;
                        for (z, a) in z.iter_mut().zip(&a) {
                            let v = w * (a[j] - a[i]);
                            z[0] += v;
                            z[1] += v * dx;
                            z[2] += v * dy;
                        }
                    }
                }
                // normal equations of v = a + b dx + c dy, solved for a
                let (c0, c1, c2) = (
                    sxx * syy - sxy * sxy,
                    sx * syy - sxy * sy,
                    sx * sxy - sxx * sy,
                );
                let det = s * c0 - sx * c1 + sy * c2;
                let mut out = [0.0; N];
                for ((o, z), a) in out.iter_mut().zip(&z).zip(&a) {
                    *o = a[i]
                        + if det.abs() < 1e-12 {
                            z[0] / s
                        } else {
                            (z[0] * c0 - z[1] * c1 + z[2] * c2) / det
                        };
                }
                out
            })
            .collect();
        std::array::from_fn(|k| rows.par_iter().map(|r| r[k]).collect())
    }
}

#[pymethods]
impl Erosion {
    /// `h`: heights in metres; `cell`: metres between samples; `fixed`: 1 where the height is held and water leaves (the
    /// raster's border always does). `uplift` in metres a year; `softness` and `rain` multiply how fast rock is cut and how
    /// much water falls; `soil` is how deep loose ground lies already.
    #[new]
    #[pyo3(signature = (h, cell, uplift, softness, rain, fixed, soil, seed, beds=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        h: PyReadonlyArray2<'_, f64>,
        cell: f64,
        uplift: PyReadonlyArray2<'_, f64>,
        softness: PyReadonlyArray2<'_, f64>,
        rain: PyReadonlyArray2<'_, f64>,
        fixed: PyReadonlyArray2<'_, bool>,
        soil: PyReadonlyArray2<'_, f64>,
        seed: u32,
        beds: Option<(f64, f64, f64, f64)>,
    ) -> PyResult<Self> {
        guard("Erosion", || {
            let (ny, nx) = h.as_array().dim();
            let n = count(&[ny, nx], "Erosion")?;
            if ny < 4 || nx < 4 || n > MOST {
                return Err(PyValueError::new_err(
                    "Erosion: the land must be 4 or more samples a side, 268 million at most",
                ));
            }
            if !(cell.is_finite() && cell > 0.0) {
                return Err(PyValueError::new_err("Erosion: cell must be over 0"));
            }
            if fixed.as_array().dim() != (ny, nx) {
                return Err(PyValueError::new_err(format!(
                    "Erosion: fixed must be {ny} x {nx}"
                )));
            }
            if let Some((s, c, a, b)) = beds {
                if !(s > 0.0
                    && s.is_finite()
                    && (0.0..=1.0).contains(&c)
                    && a.is_finite()
                    && b.is_finite())
                {
                    return Err(PyValueError::new_err(
                        "Erosion: beds are (spacing over 0, contrast 0 to 1, dip x, dip y)",
                    ));
                }
            }
            let ground = raster(&h, ny, nx, "h")?;
            let zero = || filled(n, 0.0f64, "Erosion");
            let border =
                |i: usize| i < nx || i >= n - nx || i.is_multiple_of(nx) || i % nx == nx - 1;
            let shift = |i: usize, salt: u32| {
                if border(i) {
                    return 0.0;
                }
                let u = hash((i % nx) as u32, (i / nx) as u32, seed ^ salt) as f64 / 4294967296.0;
                ((u - 0.5) * JITTER) as f32
            };
            let mut e = Erosion {
                wander: 0.8,
                ny,
                nx,
                cell,
                px: (0..n)
                    .into_par_iter()
                    .map(|i| shift(i, 0x51ED_2701))
                    .collect(),
                py: (0..n)
                    .into_par_iter()
                    .map(|i| shift(i, 0x7F4A_7C15))
                    .collect(),
                ground: Vec::new(),
                h0: Vec::new(),
                h: Vec::new(),
                rise: zero()?,
                wear: zero()?,
                soil: zero()?,
                area: zero()?,
                level: filled(n, f64::NEG_INFINITY, "Erosion")?,
                rcv: filled(n, 0u32, "Erosion")?,
                dist: zero()?,
                trees: Vec::new(),
                fixed: fixed
                    .as_array()
                    .iter()
                    .enumerate()
                    .map(|(i, &f)| f || border(i))
                    .collect(),
                kept: Vec::new(),
                uplift: Vec::new(),
                push: Vec::new(),
                kmul: Vec::new(),
                rain: Vec::new(),
                beds: beds.map(|(spacing, contrast, a, b)| Beds {
                    spacing,
                    contrast,
                    dip: (a, b),
                    seed,
                }),
            };
            e.h = e.at_points(&ground);
            e.h0 = e.h.clone();
            e.ground = ground;
            e.uplift = e.at_points(&raster(&uplift, ny, nx, "uplift")?);
            e.soil = e
                .at_points(&raster(&soil, ny, nx, "soil")?)
                .iter()
                .map(|v| v.max(0.0))
                .collect();
            e.kmul = e
                .at_points(&raster(&softness, ny, nx, "softness")?)
                .iter()
                .map(|v| v.max(0.0))
                .collect();
            e.rain = e
                .at_points(&raster(&rain, ny, nx, "rain")?)
                .iter()
                .map(|v| v.max(0.0))
                .collect();
            Ok(e)
        })
    }

    /// Keep the ground above `least` and under `most` from now on (metres; -inf and inf where it is free): a drawn valley's floor.
    fn keep(
        &mut self,
        least: PyReadonlyArray2<'_, f64>,
        most: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<()> {
        guard("Erosion.keep", || {
            let size = (self.ny, self.nx);
            let (least, most) = (least.as_array(), most.as_array());
            if least.dim() != size
                || most.dim() != size
                || least.iter().chain(most.iter()).any(|v| v.is_nan())
            {
                return Err(PyValueError::new_err(
                    "Erosion.keep: least and most must be numbers, as many as the land has",
                ));
            }
            self.kept = least.iter().copied().zip(most.iter().copied()).collect();
            Ok(())
        })
    }

    /// Push the ground up by `more` metres a year from now on, besides its uplift. The beds in it stay where they are.
    fn push(&mut self, more: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        guard("Erosion.push", || {
            let new = raster(&more, self.ny, self.nx, "more")?;
            self.push = self.at_points(&new);
            Ok(())
        })
    }

    /// `steps` steps of `dt` years. `k`: how fast rivers cut; `m`: how much more a big river cuts; `lay`: the share of
    /// what they cut that is gravel and sand and can come to rest again, `rest`: the slope it rests at where 1 km2 drains; `creep`: m2 a year; `talus`: degrees soft and loose ground holds, `talus_hard` hard
    /// beds; `fill`: share of a lake's depth that silts up a step; `sea`: height under which rivers stop cutting;
    /// `sheet`: m across the strip of a slope whose water counts together (0: a cell).
    #[pyo3(signature = (steps, dt, k, m, lay, creep, talus, talus_hard, fill, sea, wander=0.8, rest=0.05, sheet=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        py: Python<'_>,
        steps: usize,
        dt: f64,
        k: f64,
        m: f64,
        lay: f64,
        creep: f64,
        talus: f64,
        talus_hard: f64,
        fill: f64,
        sea: f64,
        wander: f64,
        rest: f64,
        sheet: f64,
    ) -> PyResult<()> {
        guard("Erosion.run", || {
            if ![dt, k, m, lay, creep, talus, talus_hard, fill]
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
                || sea.is_nan()
                || !(sheet >= 0.0 && sheet.is_finite())
            {
                return Err(PyValueError::new_err(
                    "Erosion.run: numbers must be 0 or more",
                ));
            }
            self.wander = wander.min(0.95);
            py.detach(|| {
                for _ in 0..steps {
                    self.step(
                        dt,
                        k,
                        m,
                        lay,
                        creep,
                        talus.min(89.0),
                        talus_hard.min(89.0),
                        fill.min(1.0),
                        sea,
                        wander,
                        rest,
                        sheet,
                    );
                }
            });
            Ok(())
        })
    }

    /// Lay level valley floors (see `floors`).
    fn valley_floors(
        &mut self,
        py: Python<'_>,
        depth: f64,
        least: f64,
        reach: f64,
    ) -> PyResult<()> {
        guard("Erosion.valley_floors", || {
            if !(depth >= 0.0
                && depth.is_finite()
                && least > 0.0
                && least.is_finite()
                && reach > 0.0
                && reach.is_finite())
            {
                return Err(PyValueError::new_err(
                    "Erosion.valley_floors: depth must be 0 or more, least and reach over 0",
                ));
            }
            py.detach(|| self.floors(depth, least, reach));
            Ok(())
        })
    }

    /// The rivers of the last `result`: every point that drains `least` square metres or more as (x, y in samples, area drained,
    /// the row of the point it runs to, or -1), each after the one it runs to.
    fn channels<'py>(&self, py: Python<'py>, least: f64) -> PyResult<Bound<'py, PyArray2<f64>>> {
        guard("Erosion.channels", || {
            if least.is_nan() || least <= 0.0 {
                return Err(PyValueError::new_err(
                    "Erosion.channels: least must be over 0",
                ));
            }
            let mut out: Vec<f64> = Vec::new();
            let mut row = Vec::new();
            for t in &self.trees {
                row.clear();
                row.resize(t.cells.len(), -1.0);
                for (k, (&c, &to)) in t.cells.iter().zip(&t.to).enumerate() {
                    let c = c as usize;
                    if self.area[c] >= least {
                        row[k] = (out.len() / 4) as f64;
                        let to = if to as usize == k {
                            -1.0
                        } else {
                            row[to as usize]
                        };
                        let (x, y) = ((c % self.nx) as f64, (c / self.nx) as f64);
                        out.extend([
                            x + self.px[c] as f64,
                            y + self.py[c] as f64,
                            self.area[c],
                            to,
                        ]);
                    }
                }
            }
            let n = out.len() / 4;
            out.into_pyarray(py).reshape([n, 4])
        })
    }

    /// Regular rasters: the land's height, its water (area drained, log e), the lake level (or
    /// -inf), rock worn away and loose ground laid down (metres).
    #[allow(clippy::type_complexity)]
    fn result<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
        guard("Erosion.result", || {
            let out = py.detach(|| {
                self.receivers(self.wander);
                self.drain();
                self.collect_water();
                // fine shapes the points are too far apart to hold stay where the ground has hardly changed
                let moved: Vec<f64> = (0..self.h.len())
                    .into_par_iter()
                    .map(|i| {
                        (self.wear[i] + self.soil[i] + self.rise[i].abs())
                            .max((self.h[i] - self.h0[i]).abs())
                    })
                    .collect();
                let la: Vec<f64> = self.area.par_iter().map(|a| a.max(1.0).ln()).collect();
                let [was, now, moved, la, wear, soil] = self.to_rasters(
                    [&self.h0, &self.h, &moved, &la, &self.wear, &self.soil],
                    0.8,
                );
                let d: Vec<f64> = (0..now.len())
                    .into_par_iter()
                    .map(|i| {
                        now[i]
                            + (self.ground[i] - was[i])
                                * (-2.0 * moved[i].max(0.0) / self.cell).exp()
                    })
                    .collect();
                let lv: Vec<f64> = (0..now.len())
                    .map(|i| {
                        if self.level[i] > self.h[i] {
                            self.level[i]
                        } else {
                            f64::NEG_INFINITY
                        }
                    })
                    .collect();
                vec![d, la, lv, wear, soil]
            });
            out.into_iter()
                .map(|v| {
                    let a = v.into_pyarray(py);
                    a.reshape([self.ny, self.nx])
                })
                .collect()
        })
    }
}
