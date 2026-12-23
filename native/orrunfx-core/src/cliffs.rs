// SPDX-License-Identifier: GPL-3.0-or-later
//! Terrain cliffs (orrunfx/terrain/cliffs.py, `Cliffs._cut`): the distance to a lattice of cracked blocks along a
//! terrain's steep ground. Agrees with the numpy twin to rounding (the twin turns points with BLAS and mixes 32- and
//! 64-bit sums array by array).

use std::collections::HashMap;

use numpy::ndarray::ArrayView2;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::guard;
use crate::mesh::Mesh;
use crate::meshq::MeshBvh;
use crate::noise::{hash, smooth, waves_at, Wave};

type P3 = [f64; 3];

/// A block whose middle stands this far before its face (of its own half width) falls out whole.
const SLIVER: f64 = 0.3;

/// The numbers one kind of cliff is made of, in the order `Cliffs._numbers` gives them.
struct Kind {
    g: P3,
    mass: [i64; 3],
    r: [P3; 2], // the lattice's x and y axes over the ground
    irr: f64,
    small: f64,
    deep: f64,
    out: f64,
    core: f64,
    k: f64,
    crack: f64,
    fallen: f64,
    ledge: f64,
    amp: f64,
    cell: f64,
    lap: f64,       // how far whole rock runs past a closed crack
    adds: [u32; 4], // lattice, masses, beds, torn patches
}

impl Kind {
    fn new(v: &[f64], adds: &[u32]) -> Option<Kind> {
        if v.len() != 22 || adds.len() != 4 || v.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let mass = [v[3] as i64, v[4] as i64, v[5] as i64];
        if v[..3].iter().any(|&g| g <= 0.0) || mass.iter().any(|&m| m < 1) || v[11] <= 0.0 {
            return None;
        }
        Some(Kind {
            g: [v[0], v[1], v[2]],
            mass,
            r: [[v[6], v[7], 0.0], [v[8], v[9], 0.0]],
            irr: v[10],
            small: v[11],
            deep: v[12],
            out: v[13],
            core: v[14],
            k: v[15],
            crack: v[16],
            fallen: v[17],
            ledge: v[18],
            amp: v[19],
            cell: v[20],
            lap: v[21],
            adds: [adds[0], adds[1], adds[2], adds[3]],
        })
    }
    /// World to lattice axes.
    #[inline]
    fn turn(&self, p: P3) -> P3 {
        [
            p[0] * self.r[0][0] + p[1] * self.r[0][1],
            p[0] * self.r[1][0] + p[1] * self.r[1][1],
            p[2],
        ]
    }
    #[inline]
    fn back(&self, q: P3) -> P3 {
        [
            q[0] * self.r[0][0] + q[1] * self.r[1][0],
            q[0] * self.r[0][1] + q[1] * self.r[1][1],
            q[2],
        ]
    }
}

#[inline]
fn unit(i: i64, j: i64, k: i64, add: u32) -> f64 {
    (hash([i as i32, j as i32, k as i32], add) as f32 * (1.0f32 / 4_294_967_296.0)) as f64
}

/// How soon the rock round a cliff is as broken as its blocks (as BARE in terrain/cliffs.py).
const BARE: f64 = 4.0;
/// How far round a lip is worn, x the smallest side of a block (the same number as in terrain/cliffs.py).
const LIP: f64 = 0.08;

#[inline]
fn smax(a: f64, b: f64, k: f64) -> f64 {
    if k <= 0.0 {
        return a.max(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.max(b) + h * h * k * 0.25
}

#[derive(Clone, Copy)]
struct Cell {
    i: i64,
    lo: f64,
    hi: f64,
}

/// The cell x is in and its neighbours, the nearer first, how far the edge to the nearer is, and how far the other.
#[inline]
fn cells(c: &Kind, a: usize, x: f64, row: i64) -> ([Cell; 3], f64, f64) {
    let shift = if a < 2 {
        unit(row, 77 + a as i64, 0, c.adds[0])
    } else {
        0.0
    };
    let edge =
        |i: i64| (i as f64 + shift + c.irr * (unit(i, row, a as i64, c.adds[0]) - 0.5)) * c.g[a];
    let mut i = (x / c.g[a] - shift).floor() as i64;
    let (lo, hi) = (edge(i), edge(i + 1));
    i += (x >= hi) as i64 - (x < lo) as i64;
    let (lo, hi) = (edge(i), edge(i + 1));
    let s = if x - lo < hi - x { -1 } else { 1 };
    (
        [i, i + s, i - s].map(|i| Cell {
            i,
            lo: edge(i),
            hi: edge(i + 1),
        }),
        (x - lo).min(hi - x).max(0.0),
        (x - lo).max(hi - x),
    )
}

#[derive(Clone, Copy)]
struct Block {
    mid: P3,
    half: P3,
    n: P3,
    off: f64,
    crack: f64,
}

struct Skin<'a> {
    mesh: &'a Mesh,
    normals: ArrayView2<'a, f64>,
}

/// A block: its cell, its face's normal, how far its middle is behind the face, and its crack's width.
fn block(c: &Kind, s: &Skin, ix: Cell, iy: Cell, iz: Cell) -> Block {
    let mid = [
        (ix.lo + ix.hi) / 2.0,
        (iy.lo + iy.hi) / 2.0,
        (iz.lo + iz.hi) / 2.0,
    ];
    let half = [
        (ix.hi - ix.lo) / 2.0,
        (iy.hi - iy.lo) / 2.0,
        (iz.hi - iz.lo) / 2.0,
    ];
    let u: [f64; 4] = std::array::from_fn(|a| {
        unit(
            ix.i,
            iy.i,
            iz.i.wrapping_mul(16).wrapping_add(a as i64),
            c.adds[0],
        )
    });
    let big = [
        ix.i.div_euclid(c.mass[0]),
        iy.i.div_euclid(c.mass[1]),
        iz.i.div_euclid(c.mass[2]),
    ];
    let m1 = unit(big[0], big[1], big[2].wrapping_mul(16), c.adds[1]);
    let m2 = unit(
        big[0],
        big[1],
        big[2].wrapping_mul(16).wrapping_add(1),
        c.adds[1],
    );
    let at: P3 = std::array::from_fn(|a| (big[a] as f64 + 0.5) * c.mass[a] as f64 * c.g[a]);
    let (_, t, cb) = s.mesh.query(c.back(at));
    let (mut n, mut foot) = ([0.0, 0.0, 1.0], at);
    if t != u32::MAX {
        let b = s.mesh.bary(t, cb);
        let v = s.mesh.t[t as usize];
        let (mut wn, mut wp) = ([0.0; 3], [0.0; 3]);
        for k in 0..3 {
            for a in 0..3 {
                wn[a] += b[k] * s.normals[[v[k] as usize, a]];
                wp[a] += b[k] * s.mesh.v[v[k] as usize][a];
            }
        }
        n = c.turn(wn);
        foot = c.turn(wp);
    }
    let mut a = 0;
    for k in 1..3 {
        if n[k].abs() > n[a].abs() {
            a = k;
        }
    }
    let sign = if n[a] > 0.0 {
        1.0
    } else if n[a] < 0.0 {
        -1.0
    } else {
        0.0
    };
    n[a] += sign * (0.1 + 0.6 * m1 + 0.05 * u[0]);
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    let n = n.map(|x| x / len);
    let dm: f64 = (0..3).map(|k| (mid[k] - foot[k]) * n[k]).sum();
    let w = c.back(mid);
    let lam = 0.22 / c.g[0].max(c.g[1]).max(c.g[2]);
    let torn = smooth(w.map(|x| (x * lam) as f32), c.adds[3]) as f64 * 0.5 + 0.5;
    let gone = u[2] < c.fallen * (2.6 * torn - 0.75).clamp(0.0, 1.4);
    let bed = unit(iz.i, 5, 0, c.adds[2]);
    let lost = if gone { 0.25 + 0.4 * u[3] } else { 0.0 };
    let back = c.deep * (0.4 * m2 + 0.14 * bed * bed + 0.1 * u[1] + lost);
    let width = 0.35 + 1.4 * (2.0 * torn - 0.6).clamp(0.0, 1.0);
    let mut off = dm + back - c.out;
    let reach: f64 = (0..3).map(|k| n[k].abs() * half[k]).sum();
    if off > SLIVER * reach {
        off += 9.0 * c.small; // a thin wedge has fallen too
    }
    Block {
        mid,
        half,
        n,
        off,
        crack: c.crack * u[3] * u[3] * u[3] * width,
    }
}

/// Distance to one block.
#[inline]
fn to_block(c: &Kind, b: &Block, q: P3, d0: f64) -> f64 {
    let (mut face, mut edge) = (b.off, f64::NEG_INFINITY);
    for a in 0..3 {
        let e = q[a] - b.mid[a];
        face += e * b.n[a];
        edge = edge.max(e.abs() - b.half[a]);
    }
    let shut = (-face / (0.6 * c.small) - 0.25).clamp(0.0, 1.0);
    let gap = b.crack - (b.crack + c.lap) * shut;
    smax(edge + gap, face.max(d0 - 1.5 * c.out), c.k)
}

struct Grid<'a> {
    c: f64,
    a: [i64; 3],
    size: [i64; 3],
    slot: &'a [i32],
    got: &'a [f32],
}

impl Grid<'_> {
    /// The chunk a point is in, its cell there and its place in the cell.
    #[inline]
    fn place(&self, p: P3) -> (usize, [usize; 3], [f32; 3]) {
        let (mut i, mut t) = ([0i64; 3], [0f32; 3]);
        for k in 0..3 {
            let q = p[k] / self.c - (self.a[k] * 8) as f64;
            i[k] = (q.floor() as i64).clamp(0, self.size[k] * 8 - 1);
            t[k] = (q - i[k] as f64).clamp(0.0, 1.0) as f32;
        }
        let b = ((i[0] >> 3) * self.size[1] + (i[1] >> 3)) * self.size[2] + (i[2] >> 3);
        (b as usize, i.map(|v| (v & 7) as usize), t)
    }
    #[inline]
    fn read(&self, row: usize, i: [usize; 3], t: [f32; 3]) -> [f64; 8] {
        let mut out = [0f32; 8];
        for k in 0..8 {
            let o = [k >> 2, (k >> 1) & 1, k & 1];
            let mut w = 1f32;
            for a in 0..3 {
                w *= if o[a] == 1 { t[a] } else { 1.0 - t[a] };
            }
            let at = (row * 729 + ((i[0] + o[0]) * 9 + i[1] + o[1]) * 9 + i[2] + o[2]) * 8;
            for (x, g) in out.iter_mut().zip(&self.got[at..at + 8]) {
                *x += w * g;
            }
        }
        out.map(|x| x as f64)
    }
}

type Blocks = HashMap<[i64; 3], Block>;

#[allow(clippy::too_many_arguments)]
fn cut(
    c: &Kind,
    s: &Skin,
    waves: &[Wave],
    v: [f64; 8],
    p: P3,
    ground: f64,
    m: f64,
    have: &mut Blocks,
) -> f64 {
    let d0 = v[4];
    let m = m * v[5];
    let ground = ground + (3.0 * m).min(1.0) * (d0 - ground);
    if m <= 0.0 {
        return ground;
    }
    let q = c.turn([p[0] + v[0], p[1] + v[1], p[2] + v[2]]);
    let mut best = f64::INFINITY;
    let (cz, gz, ez) = cells(c, 2, q[2], 0);
    let mut far = ez;
    for (fz, &iz) in cz.iter().enumerate() {
        if fz > 0 && [0.0, gz, ez][fz] - c.lap >= best {
            break;
        }
        let (cy, gy, ey) = cells(c, 1, q[1], iz.i);
        far = far.min(ey);
        for (fy, &iy) in cy.iter().enumerate() {
            if fy > 0 && [0.0, gy, ey][fy] - c.lap >= best {
                break;
            }
            let (cx, gx, ex) = cells(c, 0, q[0], iz.i.wrapping_mul(8191).wrapping_add(iy.i));
            far = far.min(ex);
            for (fx, &ix) in cx.iter().enumerate() {
                if fx > 0 && [0.0, gx, ex][fx] - c.lap >= best {
                    break;
                }
                let b = have
                    .entry([ix.i, iy.i, iz.i])
                    .or_insert_with(|| block(c, s, ix, iy, iz));
                best = best.min(to_block(c, b, q, d0));
            }
        }
    }
    let mut d = best.min(far.max(0.35 * c.small)).min(d0 + c.core);
    if c.ledge > 0.0 {
        let bz = (q[2] + v[3]) / (c.g[2] * 0.45);
        let i = bz.floor();
        let f = bz - i;
        let soft = unit(i as i64, 11, 0, c.adds[0]);
        let e =
            (f.min(1.0 - f) / 0.25).clamp(0.0, 1.0) * (1.25 + d / (1.2 * c.small)).clamp(0.0, 1.0);
        d += c.ledge * soft * soft * soft * e * e * (3.0 - 2.0 * e);
    }
    // the lip where a hollow meets the ground is worn round, not a knife's edge
    let whole = |d: f64, ground: f64| {
        smax(d, ground - m * v[6] * 2.2 * c.out, LIP * c.small).min(ground + m * 1.3 * c.core)
    };
    let near = 1.5 * c.amp + 4.5 * c.cell;
    let mut ground = ground;
    // the blocks' faces are broken, and so is the bare rock between and below them
    if c.amp > 0.0 && (d.abs() < near || whole(d, ground).abs() < near) {
        let broken = c.amp * waves_at(p.map(|x| x as f32), waves) as f64;
        d -= broken;
        ground -= broken * v[6] * (BARE * m).min(1.0);
    }
    whole(d, ground)
}

type Cut<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>);

/// (the distance at points ``p`` once the cliffs are cut, the chunks of the grid that are still missing). With chunks
/// missing the distances are not worked out: fill them in and call again.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn cliff_cut<'py>(
    py: Python<'py>,
    p: PyReadonlyArray2<'py, f64>,
    ground: PyReadonlyArray1<'py, f64>,
    m: PyReadonlyArray1<'py, f64>,
    kind: Vec<f64>,
    adds: Vec<u32>,
    waves: Vec<(f32, f32, f32, u32, f32, u32)>,
    mesh: PyRef<'py, MeshBvh>,
    normals: PyReadonlyArray2<'py, f64>,
    grid: (f64, [i64; 3], [i64; 3]),
    slot: PyReadonlyArray1<'py, i32>,
    got: PyReadonlyArray1<'py, f32>,
) -> PyResult<Cut<'py>> {
    guard("cliff_cut", || {
        let bad = |w: &str| Err(PyValueError::new_err(format!("cliff_cut: {w}")));
        let n = p.as_array().nrows();
        if p.as_array().ncols() != 3 || ground.len()? != n || m.len()? != n {
            return bad("p must be (n, 3), ground and m (n)");
        }
        let Some(c) = Kind::new(&kind, &adds) else {
            return bad("kind and adds are 22 and 4 finite numbers");
        };
        let mesh = mesh.mesh.clone();
        if normals.as_array().dim() != (mesh.v.len(), 3) {
            return bad("one normal per mesh point");
        }
        let (slot, got) = (slot.as_slice()?, got.as_slice()?);
        let (gc, a, size) = grid;
        let total = crate::count(&size.map(|s| s.max(0) as usize), "cliff_cut grid")?;
        let rows = got.len() / (729 * 8);
        if gc <= 0.0 || total == 0 || slot.len() != total || slot.iter().any(|&s| s >= rows as i32)
        {
            return bad("the grid's chunks don't match");
        }
        let g = Grid {
            c: gc,
            a,
            size,
            slot,
            got,
        };
        let (pp, gr, mm) = (p.as_array(), ground.as_array(), m.as_array());
        let s = Skin {
            mesh: &mesh,
            normals: normals.as_array(),
        };
        let waves: Vec<Wave> = waves
            .iter()
            .map(|&(inv, shift, facet, s0, round, s1)| Wave {
                inv,
                shift,
                facet,
                round,
                adds: [s0, s1],
            })
            .collect();
        let at = |i: usize| [pp[[i, 0]], pp[[i, 1]], pp[[i, 2]]];
        let (out, missing) = py.detach(|| {
            let mut missing: Vec<i64> = (0..n)
                .into_par_iter()
                .with_min_len(4096)
                .fold(Vec::new, |mut v: Vec<i64>, i| {
                    let b = g.place(at(i)).0;
                    if g.slot[b] < 0 && v.last() != Some(&(b as i64)) {
                        v.push(b as i64);
                    }
                    v
                })
                .reduce(Vec::new, |mut a, b| {
                    a.extend(b);
                    a
                });
            missing.sort_unstable();
            missing.dedup();
            if !missing.is_empty() {
                return (Vec::new(), missing);
            }
            let out: Vec<f64> = (0..n.div_ceil(2048))
                .into_par_iter()
                .flat_map_iter(|k| {
                    let mut have = Blocks::new();
                    (k * 2048..((k + 1) * 2048).min(n))
                        .map(|i| {
                            let x = at(i);
                            let (b, o, t) = g.place(x);
                            let v = g.read(g.slot[b] as usize, o, t);
                            cut(&c, &s, &waves, v, x, gr[i], mm[i], &mut have)
                        })
                        .collect::<Vec<f64>>()
                })
                .collect();
            (out, missing)
        });
        Ok((out.into_pyarray(py), missing.into_pyarray(py)))
    })
}
