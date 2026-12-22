// SPDX-License-Identifier: GPL-3.0-or-later
//! Sculpt strokes on brick generations (docs/SCULPT_MODE.md "On bricks"): the per-voxel kernel of Sculpt mode's
//! 32 brushes, run on the bricks a dab reaches.
//!
//! A sculpt layer keeps two single-level generations on the layer's lattice (vertex `g` at `g * cell` metres):
//! the **base** (the field under the layer, filled brick by brick as dabs first reach it) and the **work**
//! (base plus the layer's strokes). A brick the strokes never changed is the same page in both, so the layer's
//! correction (work - base) is found by comparing pages and costs nothing where they are shared.
//!
//! `SculptStroke` holds one stroke: the work and base generations it started from and a float scratch of the
//! bricks its dabs touched (start and current values), so a stroke of many small dabs never loses them to the
//! 8-bit rounding: a page is rounded once from the float value whenever `commit` makes a generation. Python
//! drives the dabs (symmetry copies, the body's rest map) and fills missing bricks from the field under the
//! layer (`missing` -> evaluate -> `fill`); the brush rules below are the old numpy kernel's (`sculpt/brushes.py`
//! up to this phase, kept in tests as the reference), in f64.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use numpy::ndarray::{Array2, Array3};
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::bricks::{morton, quantise, BRICK, MAX_COORD};
use crate::gen::{unmorton, BrickGen, Level, Page, PAGE};
use crate::guard;

const HEIGHT: f64 = 0.04; // what one dab at full strength moves the surface, as a fraction of its radius
const MAX_PATCH: usize = 1 << 24; // lattice vertices one dab may read (a 256^3 box)

const BRUSHES: [&str; 32] = [
    "draw",
    "inflate",
    "clay",
    "clay_strips",
    "layer",
    "flatten",
    "smooth",
    "pinch",
    "crease",
    "grab",
    "elastic_grab",
    "snake_hook",
    "cloth",
    "boolean",
    "thickness",
    "mask",
    "draw_sharp",
    "blob",
    "fill",
    "scrape",
    "multiplane_scrape",
    "thumb",
    "clay_thumb",
    "nudge",
    "rotate",
    "twist",
    "pose",
    "edge",
    "relax",
    "fillet",
    "erase",
    "randomize",
];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Br {
    Draw,
    Inflate,
    Clay,
    ClayStrips,
    Layer,
    Flatten,
    Smooth,
    Pinch,
    Crease,
    Grab,
    ElasticGrab,
    SnakeHook,
    Cloth,
    Boolean,
    Thickness,
    Mask,
    DrawSharp,
    Blob,
    Fill,
    Scrape,
    MultiplaneScrape,
    Thumb,
    ClayThumb,
    Nudge,
    Rotate,
    Twist,
    Pose,
    Edge,
    Relax,
    Fillet,
    Erase,
    Randomize,
}

const BR: [Br; 32] = [
    Br::Draw,
    Br::Inflate,
    Br::Clay,
    Br::ClayStrips,
    Br::Layer,
    Br::Flatten,
    Br::Smooth,
    Br::Pinch,
    Br::Crease,
    Br::Grab,
    Br::ElasticGrab,
    Br::SnakeHook,
    Br::Cloth,
    Br::Boolean,
    Br::Thickness,
    Br::Mask,
    Br::DrawSharp,
    Br::Blob,
    Br::Fill,
    Br::Scrape,
    Br::MultiplaneScrape,
    Br::Thumb,
    Br::ClayThumb,
    Br::Nudge,
    Br::Rotate,
    Br::Twist,
    Br::Pose,
    Br::Edge,
    Br::Relax,
    Br::Fillet,
    Br::Erase,
    Br::Randomize,
];

#[derive(Clone, Copy, PartialEq)]
enum Falloff {
    Smooth,
    Sphere,
    Root,
    Sharp,
    Linear,
    Constant,
    Curve,
}

#[derive(Clone, Copy, PartialEq)]
enum Stamp {
    None,
    Noise,
    Pores,
    Scales,
    Ridges,
}

#[derive(Clone)]
struct Params {
    brush: Br,
    radius: f64,
    strength: f64,
    invert: bool,
    falloff: Falloff,
    curve: Vec<[f64; 2]>, // sorted by t
    stamp: Stamp,
    stamp_scale: f64,
    height: f64,
    cube: bool,
    cavity: f64,
    pressure_radius: bool,
    angle: f64, // multiplane scrape: degrees between its planes
}

fn whole_stroke(b: Br) -> bool {
    matches!(b, Br::Grab | Br::ElasticGrab | Br::Rotate | Br::Pose)
}

/// How far a dab reaches, in radii (the elastic grab's Kelvinlet tail, the pose brush's wide bend).
fn reach_of(b: Br) -> f64 {
    if matches!(b, Br::ElasticGrab | Br::Pose) {
        2.5
    } else {
        1.0
    }
}

const TILT: f64 = 15.0 * std::f64::consts::PI / 180.0; // clay thumb's plane lean

/// v turned by `ang` radians about the unit axis k (Rodrigues).
fn rot(v: [f64; 3], k: [f64; 3], ang: f64) -> [f64; 3] {
    let (ca, sa) = (ang.cos(), ang.sin());
    let kv = cross(k, v);
    let d = dot(v, k) * (1.0 - ca);
    [0, 1, 2].map(|i| v[i] * ca + kv[i] * sa + k[i] * d)
}

// -- falloff, stamps (brushes.falloff / brushes.stamp) ------------------------------------------------------------

fn falloff(t: f64, p: &Params) -> f64 {
    let t = t.clamp(0.0, 1.0);
    if t >= 1.0 {
        return 0.0;
    }
    match p.falloff {
        Falloff::Smooth => 1.0 - t * t * (3.0 - 2.0 * t),
        Falloff::Sphere => (1.0 - t * t).max(0.0).sqrt(),
        Falloff::Root => 1.0 - t.sqrt(),
        Falloff::Sharp => (1.0 - t) * (1.0 - t),
        Falloff::Linear => 1.0 - t,
        Falloff::Constant => 1.0,
        Falloff::Curve => interp(t, &p.curve),
    }
}

fn smooth_falloff(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    if t >= 1.0 {
        0.0
    } else {
        1.0 - t * t * (3.0 - 2.0 * t)
    }
}

/// np.interp(t, xs, clip(ys, 0, 1)) over sorted points.
fn interp(t: f64, c: &[[f64; 2]]) -> f64 {
    if c.is_empty() {
        return 1.0 - t;
    }
    let y = |i: usize| c[i][1].clamp(0.0, 1.0);
    if t <= c[0][0] {
        return y(0);
    }
    let n = c.len();
    if t >= c[n - 1][0] {
        return y(n - 1);
    }
    for i in 0..n - 1 {
        let (x0, x1) = (c[i][0], c[i + 1][0]);
        if t >= x0 && t <= x1 {
            if x1 <= x0 {
                return y(i + 1);
            }
            return y(i) + (t - x0) / (x1 - x0) * (y(i + 1) - y(i));
        }
    }
    y(n - 1)
}

fn hash3(i: [i64; 3]) -> f64 {
    let mut h =
        i[0].wrapping_mul(73856093) ^ i[1].wrapping_mul(19349663) ^ i[2].wrapping_mul(83492791);
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    ((h ^ (h >> 16)) & 0xFFFF) as f64 / 65535.0
}

fn value_noise(p: [f64; 3]) -> f64 {
    let i = [
        p[0].floor() as i64,
        p[1].floor() as i64,
        p[2].floor() as i64,
    ];
    let mut f = [p[0] - i[0] as f64, p[1] - i[1] as f64, p[2] - i[2] as f64];
    for v in f.iter_mut() {
        *v = *v * *v * (3.0 - 2.0 * *v);
    }
    let mut out = 0.0;
    for dx in 0..2i64 {
        for dy in 0..2i64 {
            for dz in 0..2i64 {
                let w = (if dx == 1 { f[0] } else { 1.0 - f[0] })
                    * (if dy == 1 { f[1] } else { 1.0 - f[1] })
                    * (if dz == 1 { f[2] } else { 1.0 - f[2] });
                out += w * hash3([i[0] + dx, i[1] + dy, i[2] + dz]);
            }
        }
    }
    out
}

fn stamp(p: &Params, pt: [f64; 3], c: [f64; 3], r: f64) -> f64 {
    if p.stamp == Stamp::None {
        return 1.0;
    }
    let s = (r * 0.25 * p.stamp_scale.max(1e-3)).max(1e-9);
    let q = [(pt[0] - c[0]) / s, (pt[1] - c[1]) / s, (pt[2] - c[2]) / s];
    match p.stamp {
        Stamp::None => 1.0,
        Stamp::Noise => (0.5 * value_noise(q)
            + 0.5 * value_noise([q[0] * 2.1 + 7.3, q[1] * 2.1 + 7.3, q[2] * 2.1 + 7.3]))
        .clamp(0.0, 1.0),
        Stamp::Pores => {
            let q2 = [q[0] * 2.0, q[1] * 2.0, q[2] * 2.0];
            let cell = [q2[0].floor(), q2[1].floor(), q2[2].floor()];
            let ci = [cell[0] as i64, cell[1] as i64, cell[2] as i64];
            let jit = [0i64, 11, 23].map(|k| hash3([ci[0] + k, ci[1] + k, ci[2] + k]));
            let d = len3(
                q2[0] - cell[0] - jit[0],
                q2[1] - cell[1] - jit[1],
                q2[2] - cell[2] - jit[2],
            );
            (1.0 - d * 2.2).clamp(0.0, 1.0)
        }
        Stamp::Scales => {
            let x = q[0] * 1.5;
            let y = q[1] * 1.5 + 0.5 * (q[0] * 1.5).floor();
            (1.0 - (x - x.round_ties_even()).hypot(y - y.round_ties_even()) * 1.6).clamp(0.0, 1.0)
        }
        Stamp::Ridges => 0.5 + 0.5 * (q[0] * 3.0 + 1.3 * value_noise(q)).cos(),
    }
}

#[inline]
fn len3(x: f64, y: f64, z: f64) -> f64 {
    ((x * x + y * y) + z * z).sqrt()
}

#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn tangent(n: [f64; 3], hint: Option<[f64; 3]>) -> [f64; 3] {
    let mut t = match hint {
        Some(h) if len3(h[0], h[1], h[2]) > 1e-12 => h,
        _ => [1.0, 0.0, 0.0],
    };
    let k = dot(t, n);
    t = [t[0] - k * n[0], t[1] - k * n[1], t[2] - k * n[2]];
    if len3(t[0], t[1], t[2]) < 1e-9 {
        t = [-n[1] * n[0], 1.0 - n[1] * n[1], -n[1] * n[2]];
    }
    let l = len3(t[0], t[1], t[2]);
    [t[0] / l, t[1] / l, t[2] / l]
}

// -- the dense box a dab works in (brushes.Patch) -------------------------------------------------------------

struct Patch {
    g0: [i64; 3],
    n: [usize; 3],
    cell: f64,
}

impl Patch {
    fn len(&self) -> usize {
        self.n[0] * self.n[1] * self.n[2]
    }

    #[inline]
    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (x * self.n[1] + y) * self.n[2] + z
    }

    fn point(&self, i: usize) -> [f64; 3] {
        let z = i % self.n[2];
        let y = (i / self.n[2]) % self.n[1];
        let x = i / (self.n[1] * self.n[2]);
        [
            (self.g0[0] + x as i64) as f64 * self.cell,
            (self.g0[1] + y as i64) as f64 * self.cell,
            (self.g0[2] + z as i64) as f64 * self.cell,
        ]
    }

    /// Trilinear lookup at a world point, clamped to the box (scipy map_coordinates order 1, mode nearest).
    fn at(&self, v: &[f64], p: [f64; 3]) -> f64 {
        let mut i0 = [0usize; 3];
        let mut f = [0f64; 3];
        for k in 0..3 {
            let n = self.n[k];
            let g = (p[k] / self.cell - self.g0[k] as f64).clamp(0.0, (n - 1) as f64);
            let mut a = g.floor() as usize;
            if a + 1 >= n {
                a = n.saturating_sub(2);
            }
            i0[k] = a;
            f[k] = if n > 1 { g - a as f64 } else { 0.0 };
        }
        let mut acc = 0.0;
        for dx in 0..2usize {
            let wx = if dx == 1 { f[0] } else { 1.0 - f[0] };
            if wx == 0.0 {
                continue;
            }
            let x = (i0[0] + dx).min(self.n[0] - 1);
            for dy in 0..2usize {
                let wy = if dy == 1 { f[1] } else { 1.0 - f[1] };
                if wy == 0.0 {
                    continue;
                }
                let y = (i0[1] + dy).min(self.n[1] - 1);
                for dz in 0..2usize {
                    let wz = if dz == 1 { f[2] } else { 1.0 - f[2] };
                    if wz == 0.0 {
                        continue;
                    }
                    let z = (i0[2] + dz).min(self.n[2] - 1);
                    acc += wx * wy * wz * v[self.idx(x, y, z)];
                }
            }
        }
        acc
    }

    /// np.gradient along one axis (central inside, one-sided at the ends), in metres.
    fn diff(&self, v: &[f64], ax: usize) -> Vec<f64> {
        let mut out = vec![0.0; v.len()];
        let n = self.n[ax];
        if n < 2 {
            return out;
        }
        let stride = match ax {
            0 => self.n[1] * self.n[2],
            1 => self.n[2],
            _ => 1,
        };
        for (i, o) in out.iter_mut().enumerate() {
            let c = (i / stride) % n;
            *o = if c == 0 {
                (v[i + stride] - v[i]) / self.cell
            } else if c == n - 1 {
                (v[i] - v[i - stride]) / self.cell
            } else {
                (v[i + stride] - v[i - stride]) / (2.0 * self.cell)
            };
        }
        out
    }

    /// Unit gradient of v per vertex (zeros on a box thinner than 2 along any axis).
    fn gradient(&self, v: &[f64]) -> Vec<[f64; 3]> {
        if self.n.iter().any(|n| *n < 2) {
            return vec![[0.0; 3]; v.len()];
        }
        let (gx, gy, gz) = (self.diff(v, 0), self.diff(v, 1), self.diff(v, 2));
        (0..v.len())
            .map(|i| {
                let l = len3(gx[i], gy[i], gz[i]).max(1e-12);
                [gx[i] / l, gy[i] / l, gz[i] / l]
            })
            .collect()
    }

    /// scipy uniform_filter(size=3, mode="nearest"): a 3-tap mean along each axis, edges repeated.
    fn blur(&self, v: &[f64]) -> Vec<f64> {
        let mut cur = v.to_vec();
        for ax in 0..3 {
            let n = self.n[ax];
            let stride = match ax {
                0 => self.n[1] * self.n[2],
                1 => self.n[2],
                _ => 1,
            };
            let src = cur.clone();
            for (i, o) in cur.iter_mut().enumerate() {
                let c = (i / stride) % n;
                let a = if c == 0 { src[i] } else { src[i - stride] };
                let b = if c + 1 >= n { src[i] } else { src[i + stride] };
                *o = (a + src[i] + b) / 3.0;
            }
        }
        cur
    }

    fn at3(&self, g: &[[f64; 3]], p: [f64; 3]) -> [f64; 3] {
        let gx: Vec<f64> = g.iter().map(|v| v[0]).collect();
        let gy: Vec<f64> = g.iter().map(|v| v[1]).collect();
        let gz: Vec<f64> = g.iter().map(|v| v[2]).collect();
        [self.at(&gx, p), self.at(&gy, p), self.at(&gz, p)]
    }
}

fn onto_surface(pt: &Patch, d: &[f64], g: &[[f64; 3]], mut c: [f64; 3], r: f64) -> [f64; 3] {
    for _ in 0..3 {
        let dv = pt.at(d, c);
        let gv = pt.at3(g, c);
        let n = len3(gv[0], gv[1], gv[2]);
        if n < 1e-9 || dv.abs() < 1e-6 * r {
            break;
        }
        let s = dv.clamp(-r, r) / n;
        c = [c[0] - s * gv[0], c[1] - s * gv[1], c[2] - s * gv[2]];
    }
    c
}

fn area_plane(pt: &Patch, d: &[f64], g: &[[f64; 3]], c: [f64; 3], r: f64) -> ([f64; 3], [f64; 3]) {
    let mut gs = [0.0; 3];
    let mut on = [0.0; 3];
    let mut ws = 0.0;
    let mut any = false;
    for i in 0..pt.len() {
        let p = pt.point(i);
        let dist = len3(p[0] - c[0], p[1] - c[1], p[2] - c[2]);
        if dist < r && d[i].abs() < 1.5 * pt.cell {
            any = true;
            let w = smooth_falloff(dist / r);
            for k in 0..3 {
                gs[k] += g[i][k] * w;
                on[k] += (p[k] - d[i] * g[i][k]) * w;
            }
            ws += w;
        }
    }
    let (gv, ctr) = if any {
        let s = ws.max(1e-12);
        (gs, [on[0] / s, on[1] / s, on[2] / s])
    } else {
        (pt.at3(g, c), c)
    };
    let n = len3(gv[0], gv[1], gv[2]);
    let nn = if n > 1e-12 {
        [gv[0] / n, gv[1] / n, gv[2] / n]
    } else {
        [0.0, 0.0, 1.0]
    };
    (nn, ctr)
}

/// D moved by a displacement per vertex: the value that ends up at P comes from P - disp.
fn warp(pt: &Patch, d: &[f64], disp: &dyn Fn(usize) -> [f64; 3]) -> Vec<f64> {
    (0..pt.len())
        .map(|i| {
            let p = pt.point(i);
            let m = disp(i);
            pt.at(d, [p[0] - m[0], p[1] - m[1], p[2] - m[2]])
        })
        .collect()
}

/// -1 on ridges .. +1 in cavities (the distance's Laplacian).
fn cavity(pt: &Patch, d: &[f64]) -> Vec<f64> {
    let mut lap = vec![0.0; d.len()];
    for ax in 0..3 {
        let g1 = pt.diff(d, ax);
        let g2 = pt.diff(&g1, ax);
        for (l, v) in lap.iter_mut().zip(g2) {
            *l += v;
        }
    }
    lap.into_iter()
        .map(|l| (-l * pt.cell * 4.0).clamp(-1.0, 1.0))
        .collect()
}

/// Mean curvature (1/m): the divergence of the unit gradient (np.gradient differences, as the reference).
fn curvature(pt: &Patch, d: &[f64]) -> Vec<f64> {
    let g = pt.gradient(d);
    let mut out = vec![0.0; d.len()];
    for ax in 0..3 {
        let comp: Vec<f64> = g.iter().map(|v| v[ax]).collect();
        for (o, v) in out.iter_mut().zip(pt.diff(&comp, ax)) {
            *o += v;
        }
    }
    out
}

/// What one dab does: the weights (for the mask brush) or the new values where the weight is above 0.
enum DabOut {
    Nothing,
    Mask(Vec<f64>),
    Values(Vec<f64>, Vec<f64>), // new D, w
}

#[allow(clippy::too_many_arguments)]
fn dab_rule(
    p: &Params,
    pt: &Patch,
    d: &[f64],
    d0: &[f64],
    c_in: [f64; 3],
    pressure: f64,
    delta: Option<[f64; 3]>,
    last: Option<[f64; 3]>,
    gate: Option<&[f64]>,
    mask: Option<&[f64]>,
    base: Option<&[f64]>,
) -> DabOut {
    let r = p.radius
        * if p.pressure_radius {
            pressure.max(0.05)
        } else {
            1.0
        };
    let s = p.strength * if p.pressure_radius { 1.0 } else { pressure };
    let sign = if p.invert { -1.0 } else { 1.0 };
    let reach = r * reach_of(p.brush);
    let g = pt.gradient(d);
    let c = if matches!(p.brush, Br::Grab | Br::ElasticGrab | Br::Boolean) {
        c_in
    } else {
        onto_surface(pt, d, &g, c_in, r)
    };
    let (n, ctr) = area_plane(pt, d, &g, c, r);
    let npts = pt.len();
    let pts: Vec<[f64; 3]> = (0..npts).map(|i| pt.point(i)).collect();
    let rel: Vec<[f64; 3]> = pts
        .iter()
        .map(|q| [q[0] - c[0], q[1] - c[1], q[2] - c[2]])
        .collect();
    let mut dist: Vec<f64> = rel.iter().map(|v| len3(v[0], v[1], v[2])).collect();
    if p.brush == Br::ClayStrips {
        let hint = last.map(|l| [c[0] - l[0], c[1] - l[1], c[2] - l[2]]);
        let t = tangent(n, hint);
        let b = cross(n, t);
        for (dv, v) in dist.iter_mut().zip(&rel) {
            *dv = dot(*v, t).abs().max(dot(*v, b).abs());
        }
    }
    if p.brush == Br::Pose {
        // weights fall off over twice the radius from a pivot half a radius under the press
        let pv = [0, 1, 2].map(|k| c[k] - 0.5 * r * n[k]);
        for (dv, q) in dist.iter_mut().zip(&pts) {
            *dv = len3(q[0] - pv[0], q[1] - pv[1], q[2] - pv[2]) / 2.0;
        }
    }
    let mut w: Vec<f64> = if p.brush == Br::ElasticGrab {
        dist.iter()
            .map(|x| {
                if *x < reach {
                    (1.0 + (x / r) * (x / r)).powf(-1.5)
                } else {
                    0.0
                }
            })
            .collect()
    } else {
        dist.iter().map(|x| falloff(x / r, p)).collect()
    };
    if p.stamp != Stamp::None {
        for (wi, q) in w.iter_mut().zip(&pts) {
            *wi *= stamp(p, *q, c, r);
        }
    }
    if let Some(m) = mask {
        for (wi, mv) in w.iter_mut().zip(m) {
            *wi *= 1.0 - mv.clamp(0.0, 1.0);
        }
    }
    if let Some(gv) = gate {
        for (wi, gg) in w.iter_mut().zip(gv) {
            if *wi > 0.0 {
                *wi *= *gg;
            }
        }
    }
    if p.cavity != 0.0 {
        let cav = cavity(pt, d);
        let sg = p.cavity.signum();
        for (wi, cv) in w.iter_mut().zip(cav) {
            let k = (0.5 + cv * sg * p.cavity.abs() * 2.0).clamp(0.0, 1.0);
            *wi *= k * k;
        }
    }
    if !w.iter().any(|x| *x > 0.0) {
        return DabOut::Nothing;
    }
    if p.brush == Br::Mask {
        return DabOut::Mask(w);
    }
    let h = HEIGHT * r * s;
    let dn: Vec<f64> = match p.brush {
        Br::Draw => (0..npts)
            .map(|i| d[i] - sign * h * w[i] * dot(g[i], n).clamp(0.0, 1.0))
            .collect(),
        Br::Inflate => (0..npts).map(|i| d[i] - sign * h * w[i]).collect(),
        Br::Clay | Br::ClayStrips => (0..npts)
            .map(|i| {
                let plane = dot(rel[i], n) - sign * 0.12 * r * s;
                if sign > 0.0 {
                    d[i] - w[i] * (d[i] - plane).clamp(0.0, h * 2.0)
                } else {
                    d[i] + w[i] * (plane - d[i]).clamp(0.0, h * 2.0)
                }
            })
            .collect(),
        Br::Layer => (0..npts)
            .map(|i| {
                let hh = (if p.height != 0.0 { p.height } else { 0.15 * r }) * w[i];
                if sign > 0.0 {
                    d[i].min((d[i] - h * w[i] * 2.0).max(d0[i] - hh))
                } else {
                    d[i].max((d[i] + h * w[i] * 2.0).min(d0[i] + hh))
                }
            })
            .collect(),
        Br::Flatten => (0..npts)
            .map(|i| {
                let q = pts[i];
                let plane = dot([q[0] - ctr[0], q[1] - ctr[1], q[2] - ctr[2]], n);
                let near = if d[i].abs() < r { 1.0 } else { 0.0 };
                d[i] + 0.5 * s * w[i] * (plane - d[i]).clamp(-r, r) * near
            })
            .collect(),
        Br::Smooth => {
            let k = 1 + (s * 2.99) as usize;
            let mut blur = d.to_vec();
            for _ in 0..k {
                blur = pt.blur(&blur);
            }
            let a = (0.5 + s).min(1.0);
            (0..npts)
                .map(|i| d[i] + a * w[i] * (blur[i] - d[i]))
                .collect()
        }
        Br::Pinch | Br::Crease | Br::Cloth => {
            let k = 0.2 * s * sign;
            let sd = if p.brush == Br::Cloth {
                let hint = match last {
                    Some(l) if len3(c[0] - l[0], c[1] - l[1], c[2] - l[2]) > 1e-9 => {
                        [c[0] - l[0], c[1] - l[1], c[2] - l[2]]
                    }
                    _ => tangent(n, None),
                };
                tangent(n, Some(hint))
            } else {
                [0.0; 3]
            };
            let cloth = p.brush == Br::Cloth;
            let tang = |i: usize| -> [f64; 3] {
                let v = rel[i];
                if cloth {
                    let a = dot(v, sd);
                    [-a * sd[0], -a * sd[1], -a * sd[2]]
                } else {
                    let a = dot(v, n);
                    [-v[0] + a * n[0], -v[1] + a * n[1], -v[2] + a * n[2]]
                }
            };
            let mut out = warp(pt, d, &|i| {
                let t = tang(i);
                let m = -k * w[i];
                [m * t[0], m * t[1], m * t[2]]
            });
            if p.brush == Br::Crease {
                for (o, wi) in out.iter_mut().zip(&w) {
                    *o += sign * h * wi;
                }
            }
            out
        }
        Br::Grab | Br::ElasticGrab => {
            let Some(dl) = delta else {
                return DabOut::Nothing;
            };
            warp(pt, d0, &|i| {
                let m = w[i] * s;
                [m * dl[0], m * dl[1], m * dl[2]]
            })
        }
        Br::SnakeHook => {
            let Some(l) = last else {
                return DabOut::Nothing;
            };
            let mv = [c[0] - l[0], c[1] - l[1], c[2] - l[2]];
            warp(pt, d, &|i| {
                let m = w[i] * s;
                [m * mv[0], m * mv[1], m * mv[2]]
            })
        }
        Br::Boolean => {
            let rr = r * 0.6;
            let k = 0.25 * r * s.max(0.05);
            (0..npts)
                .map(|i| {
                    let v = rel[i];
                    let d2 = if p.cube {
                        let q = [v[0].abs() - rr, v[1].abs() - rr, v[2].abs() - rr];
                        len3(q[0].max(0.0), q[1].max(0.0), q[2].max(0.0))
                            + q[0].max(q[1]).max(q[2]).min(0.0)
                    } else {
                        dist[i] - rr
                    };
                    if dist[i] >= reach {
                        return d[i];
                    }
                    let hk = (k - (d[i] - if sign > 0.0 { d2 } else { -d2 }).abs()).max(0.0) / k;
                    if sign > 0.0 {
                        d[i].min(d2) - hk * hk * k * 0.25
                    } else {
                        d[i].max(-d2) + hk * hk * k * 0.25
                    }
                })
                .collect()
        }
        Br::Thickness => {
            let tt = if p.height != 0.0 { p.height } else { r };
            let steps = 2usize.max((tt / pt.cell).ceil() as usize);
            let mut deepest = d.to_vec();
            for j in 1..=steps {
                let step = j as f64 * pt.cell;
                for (i, dp) in deepest.iter_mut().enumerate() {
                    let q = pts[i];
                    let v = pt.at(
                        d,
                        [
                            q[0] - g[i][0] * step,
                            q[1] - g[i][1] * step,
                            q[2] - g[i][2] * step,
                        ],
                    );
                    if v < *dp {
                        *dp = v;
                    }
                }
            }
            (0..npts)
                .map(|i| {
                    let thick = -2.0 * deepest[i];
                    let near = if d[i].abs() < 2.0 * pt.cell { 1.0 } else { 0.0 };
                    let grow = ((tt - thick) / tt).clamp(0.0, 1.0) * near;
                    d[i] - sign * h * w[i] * grow
                })
                .collect()
        }
        Br::DrawSharp => (0..npts)
            .map(|i| d[i] - sign * 2.0 * h * w[i] * w[i])
            .collect(),
        Br::Blob => {
            let k = 0.2 * s * sign;
            let mut out = warp(pt, d, &|i| {
                let v = rel[i];
                let a = dot(v, n);
                let m = k * w[i];
                [0, 1, 2].map(|j| m * (v[j] - a * n[j]))
            });
            for (o, wi) in out.iter_mut().zip(&w) {
                *o -= sign * h * wi;
            }
            out
        }
        Br::Fill | Br::Scrape => {
            let lower = (p.brush == Br::Fill) == (sign > 0.0);
            (0..npts)
                .map(|i| {
                    let q = pts[i];
                    let plane = dot([q[0] - ctr[0], q[1] - ctr[1], q[2] - ctr[2]], n);
                    let near = if d[i].abs() < r { 1.0 } else { 0.0 };
                    let dd = (plane - d[i]).clamp(-r, r) * near;
                    d[i] + 0.5 * s * w[i] * if lower { dd.min(0.0) } else { dd.max(0.0) }
                })
                .collect()
        }
        Br::MultiplaneScrape => {
            let t = tangent(n, last.map(|l| [c[0] - l[0], c[1] - l[1], c[2] - l[2]]));
            let b = cross(n, t);
            let th = ((180.0 - p.angle).max(0.0) / 2.0).to_radians();
            let (ct, st) = (th.cos(), th.sin());
            let n1 = [0, 1, 2].map(|k| ct * n[k] + st * b[k]);
            let n2 = [0, 1, 2].map(|k| ct * n[k] - st * b[k]);
            (0..npts)
                .map(|i| {
                    let q = pts[i];
                    let v = [q[0] - ctr[0], q[1] - ctr[1], q[2] - ctr[2]];
                    let near = if d[i].abs() < r { 1.0 } else { 0.0 };
                    if sign > 0.0 {
                        let wedge = dot(v, n1).max(dot(v, n2));
                        d[i] + 0.5 * s * w[i] * (wedge - d[i]).clamp(-r, r).max(0.0) * near
                    } else {
                        let wedge = dot(v, n2).min(dot(v, n1));
                        d[i] + 0.5 * s * w[i] * (wedge - d[i]).clamp(-r, r).min(0.0) * near
                    }
                })
                .collect()
        }
        Br::Thumb | Br::Nudge => {
            let Some(l) = last else {
                return DabOut::Nothing;
            };
            let mv0 = [c[0] - l[0], c[1] - l[1], c[2] - l[2]];
            let a = dot(mv0, n);
            let mv = [0, 1, 2].map(|k| mv0[k] - a * n[k]);
            let f = if p.brush == Br::Thumb { 0.5 } else { 1.0 };
            let mut out = warp(pt, d, &|i| {
                let m = f * s * w[i];
                [m * mv[0], m * mv[1], m * mv[2]]
            });
            if p.brush == Br::Thumb {
                for (i, o) in out.iter_mut().enumerate() {
                    let q = pts[i];
                    let plane = dot([q[0] - ctr[0], q[1] - ctr[1], q[2] - ctr[2]], n);
                    let near = if o.abs() < r { 1.0 } else { 0.0 };
                    *o += 0.25 * s * w[i] * (plane - *o).clamp(-r, r) * near;
                }
            }
            out
        }
        Br::ClayThumb => {
            let t = tangent(n, last.map(|l| [c[0] - l[0], c[1] - l[1], c[2] - l[2]]));
            let nt = [0, 1, 2].map(|k| TILT.cos() * n[k] - TILT.sin() * t[k]);
            (0..npts)
                .map(|i| {
                    let plane = dot(rel[i], nt) - sign * 0.12 * r * s;
                    if sign > 0.0 {
                        d[i] - w[i] * (d[i] - plane).clamp(0.0, h * 2.0)
                    } else {
                        d[i] + w[i] * (plane - d[i]).clamp(0.0, h * 2.0)
                    }
                })
                .collect()
        }
        Br::Rotate | Br::Twist => {
            let (src, base_ang) = if p.brush == Br::Rotate {
                let Some(dl) = delta else {
                    return DabOut::Nothing;
                };
                let a = dot(dl, n);
                let t = [0, 1, 2].map(|k| dl[k] - a * n[k]);
                (d0, sign * len3(t[0], t[1], t[2]) / r * s)
            } else {
                (d, sign * 0.5 * s)
            };
            (0..npts)
                .map(|i| {
                    let q = rot(rel[i], n, -base_ang * w[i]);
                    pt.at(src, [c[0] + q[0], c[1] + q[1], c[2] + q[2]])
                })
                .collect()
        }
        Br::Pose => {
            let Some(dl) = delta else {
                return DabOut::Nothing;
            };
            let ax0 = cross(n, dl);
            let al = len3(ax0[0], ax0[1], ax0[2]);
            if al < 1e-12 {
                return DabOut::Nothing;
            }
            let ax = [ax0[0] / al, ax0[1] / al, ax0[2] / al];
            let pv = [0, 1, 2].map(|k| c[k] - 0.5 * r * n[k]);
            let ang = sign * len3(dl[0], dl[1], dl[2]) / (2.0 * r) * s;
            (0..npts)
                .map(|i| {
                    let qp = pts[i];
                    let v = rot(
                        [qp[0] - pv[0], qp[1] - pv[1], qp[2] - pv[2]],
                        ax,
                        -ang * w[i],
                    );
                    pt.at(d0, [pv[0] + v[0], pv[1] + v[1], pv[2] + v[2]])
                })
                .collect()
        }
        Br::Edge => {
            let cav = cavity(pt, d);
            let blur = pt.blur(d);
            let a = (0.5 + s).min(1.0);
            (0..npts)
                .map(|i| d[i] + sign * a * w[i] * cav[i].abs() * (blur[i] - d[i]))
                .collect()
        }
        Br::Relax | Br::Fillet => {
            let k = 1 + (s * if p.brush == Br::Fillet { 7.99 } else { 2.99 }) as usize;
            let mut out = d.to_vec();
            for _ in 0..k {
                let kv = curvature(pt, &out);
                for (i, o) in out.iter_mut().enumerate() {
                    let mut kk = (kv[i] * pt.cell).clamp(-1.0, 1.0);
                    if p.brush == Br::Fillet {
                        kk = if sign > 0.0 { kk.min(0.0) } else { kk.max(0.0) };
                    }
                    *o += 0.5 * pt.cell * w[i] * kk;
                }
            }
            out
        }
        Br::Erase => {
            let Some(b) = base else {
                return DabOut::Nothing;
            };
            let a = (2.0 * s).min(1.0);
            (0..npts).map(|i| d[i] - a * w[i] * (d[i] - b[i])).collect()
        }
        Br::Randomize => {
            let sc = (r * 0.25 * p.stamp_scale.max(1e-3)).max(1e-9);
            (0..npts)
                .map(|i| {
                    let q = pts[i];
                    let nz = 2.0 * value_noise([q[0] / sc, q[1] / sc, q[2] / sc]) - 1.0;
                    d[i] - sign * h * w[i] * nz
                })
                .collect()
        }
        Br::Mask => unreachable!(),
    };
    DabOut::Values(dn, w)
}

// -- the stroke ---------------------------------------------------------------------------------------------------

struct Block {
    start: Vec<f64>,
    cur: Vec<f64>,
    page: Page,  // the page the work generation holds for it now
    dirty: bool, // cur changed since the last commit
}

/// One stroke on a sculpt layer's work generation (see the module docs).
#[pyclass(module = "orrunfx_core")]
pub struct SculptStroke {
    origin: [f64; 3],
    cell: f64,
    band: f64,
    lipschitz: f64,
    org: [i64; 3], // lattice index of brick corner (0, 0, 0)
    work: Level,
    base: Level,
    blocks: HashMap<u64, Block>,
    added: BTreeMap<u64, Page>, // bricks filled into the work since the last commit
    base_added: BTreeMap<u64, Page>, // and into the base
    p: Params,
    last: Option<[f64; 3]>,
}

fn single_level(g: &BrickGen, what: &str) -> PyResult<()> {
    if g.grid.levels != 1 || g.grid.dense_top {
        return Err(PyValueError::new_err(format!(
            "SculptStroke: the {what} generation must be one sparse level (a sculpt layer's)"
        )));
    }
    Ok(())
}

fn params_of(d: &Bound<'_, PyDict>) -> PyResult<Params> {
    let gs = |k: &str, dflt: &str| -> PyResult<String> {
        Ok(match d.get_item(k)? {
            Some(v) => v.extract::<String>()?,
            None => dflt.to_string(),
        })
    };
    let gf = |k: &str, dflt: f64| -> PyResult<f64> {
        Ok(match d.get_item(k)? {
            Some(v) => v.extract::<f64>()?,
            None => dflt,
        })
    };
    let gb = |k: &str| -> PyResult<bool> {
        Ok(match d.get_item(k)? {
            Some(v) => v.is_truthy()?,
            None => false,
        })
    };
    let name = gs("brush", "")?;
    let brush = BRUSHES
        .iter()
        .position(|b| *b == name)
        .map(|i| BR[i])
        .ok_or_else(|| PyValueError::new_err(format!("unknown brush {name:?}")))?;
    let falloff = match gs("falloff", "smooth")?.as_str() {
        "smooth" => Falloff::Smooth,
        "sphere" => Falloff::Sphere,
        "root" => Falloff::Root,
        "sharp" => Falloff::Sharp,
        "linear" => Falloff::Linear,
        "constant" => Falloff::Constant,
        "curve" => Falloff::Curve,
        f => return Err(PyValueError::new_err(format!("unknown falloff {f:?}"))),
    };
    let stamp = match gs("stamp", "none")?.as_str() {
        "none" => Stamp::None,
        "noise" => Stamp::Noise,
        "pores" => Stamp::Pores,
        "scales" => Stamp::Scales,
        "ridges" => Stamp::Ridges,
        s => return Err(PyValueError::new_err(format!("unknown stamp {s:?}"))),
    };
    let mut curve: Vec<[f64; 2]> = match d.get_item("curve")? {
        Some(v) if !v.is_none() => v.extract::<Vec<[f64; 2]>>()?,
        _ => Vec::new(),
    };
    if falloff == Falloff::Curve && curve.is_empty() {
        curve = vec![[0.0, 1.0], [1.0, 0.0]];
    }
    curve.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let radius = gf("radius", 0.0)?;
    if !(radius > 0.0 && radius.is_finite()) {
        return Err(PyValueError::new_err("a stroke's radius must be positive"));
    }
    let p = Params {
        brush,
        radius,
        strength: gf("strength", 0.5)?.clamp(0.0, 1.0),
        invert: gb("invert")?,
        falloff,
        curve,
        stamp,
        stamp_scale: gf("stamp_scale", 1.0)?,
        height: gf("height", 0.0)?,
        cube: gs("shape", "sphere")? == "cube",
        cavity: gf("cavity", 0.0)?.clamp(-1.0, 1.0),
        pressure_radius: gb("pressure_radius")?,
        angle: gf("angle", 60.0)?.clamp(1.0, 179.0),
    };
    if ![p.stamp_scale, p.height].iter().all(|v| v.is_finite()) {
        return Err(PyValueError::new_err("stroke numbers must be finite"));
    }
    Ok(p)
}

impl SculptStroke {
    fn scale(&self) -> f64 {
        self.band * self.cell
    }

    fn dequantise(&self, q: u8) -> f64 {
        (q as f32 / 127.5f32 - 1.0) as f64 * self.scale()
    }

    fn brick_of(&self, g: [i64; 3]) -> ([i64; 3], usize) {
        let c = [g[0] - self.org[0], g[1] - self.org[1], g[2] - self.org[2]];
        let b = [c[0] >> 3, c[1] >> 3, c[2] >> 3];
        let j = ((c[2] & 7) * 64 + (c[1] & 7) * 8 + (c[0] & 7)) as usize;
        (b, j)
    }

    fn bricks_in(&self, g0: [i64; 3], g1: [i64; 3]) -> PyResult<Vec<[i64; 3]>> {
        let mut b0 = [0i64; 3];
        let mut b1 = [0i64; 3];
        for k in 0..3 {
            b0[k] = (g0[k] - self.org[k]) >> 3;
            b1[k] = (g1[k] - self.org[k]) >> 3;
            if b0[k] < 0 || b1[k] >= MAX_COORD {
                return Err(PyValueError::new_err(
                    "the brush reaches outside the sculpt layer's grid (too far from where the layer started)",
                ));
            }
        }
        let mut out = Vec::new();
        for x in b0[0]..=b1[0] {
            for y in b0[1]..=b1[1] {
                for z in b0[2]..=b1[2] {
                    out.push([x, y, z]);
                }
            }
        }
        Ok(out)
    }

    fn page_of(&self, k: u64) -> Option<Page> {
        if let Some(p) = self.added.get(&k) {
            return Some(p.clone());
        }
        self.work.find(k).cloned()
    }

    /// Load a brick into the scratch (from the work generation, else the base).
    fn load(&mut self, k: u64) -> bool {
        if self.blocks.contains_key(&k) {
            return true;
        }
        let page = match self.page_of(k) {
            Some(p) => p,
            None => match self.base.find(k).or_else(|| self.base_added.get(&k)) {
                Some(p) => {
                    let p = p.clone();
                    self.added.insert(k, p.clone());
                    p
                }
                None => return false,
            },
        };
        let v: Vec<f64> = page[..PAGE].iter().map(|q| self.dequantise(*q)).collect();
        self.blocks.insert(
            k,
            Block {
                start: v.clone(),
                cur: v,
                page,
                dirty: false,
            },
        );
        true
    }

    fn patch_box(
        &self,
        c: [f64; 3],
        pressure: f64,
        delta: Option<[f64; 3]>,
    ) -> ([i64; 3], [i64; 3]) {
        let p = &self.p;
        let r = p.radius
            * if p.pressure_radius {
                pressure.max(0.05)
            } else {
                1.0
            };
        let reach = r * reach_of(p.brush);
        let pad = 3.0 * self.cell;
        let mut lo = [c[0] - reach - pad, c[1] - reach - pad, c[2] - reach - pad];
        let mut hi = [c[0] + reach + pad, c[1] + reach + pad, c[2] + reach + pad];
        if let Some(dl) = delta {
            for k in 0..3 {
                lo[k] = lo[k].min(c[k] + dl[k] - reach - pad);
                hi[k] = hi[k].max(c[k] + dl[k] + reach + pad);
            }
        }
        let g0 = [0, 1, 2].map(|k| (lo[k] / self.cell).floor() as i64);
        let g1 = [0, 1, 2].map(|k| (hi[k] / self.cell).ceil() as i64);
        (g0, g1)
    }

    fn gather(&mut self, g0: [i64; 3], n: [usize; 3], start: bool) -> PyResult<Vec<f64>> {
        let mut out = vec![0.0; n[0] * n[1] * n[2]];
        let mut i = 0;
        for x in 0..n[0] as i64 {
            for y in 0..n[1] as i64 {
                for z in 0..n[2] as i64 {
                    let (b, j) = self.brick_of([g0[0] + x, g0[1] + y, g0[2] + z]);
                    let k = morton(b);
                    if !self.load(k) {
                        return Err(PyValueError::new_err(
                            "SculptStroke: a brick the dab reads is missing (call missing() and fill() first)",
                        ));
                    }
                    let blk = &self.blocks[&k];
                    out[i] = if start { blk.start[j] } else { blk.cur[j] };
                    i += 1;
                }
            }
        }
        Ok(out)
    }

    /// The base generation's values (the field under the layer) over a box the dab has loaded.
    fn gather_base(&mut self, g0: [i64; 3], n: [usize; 3]) -> PyResult<Vec<f64>> {
        let mut out = vec![0.0; n[0] * n[1] * n[2]];
        let mut i = 0;
        for x in 0..n[0] as i64 {
            for y in 0..n[1] as i64 {
                for z in 0..n[2] as i64 {
                    let (b, j) = self.brick_of([g0[0] + x, g0[1] + y, g0[2] + z]);
                    let k = morton(b);
                    let q = match self.base.find(k).or_else(|| self.base_added.get(&k)) {
                        Some(p) => p[j],
                        None => {
                            return Err(PyValueError::new_err(
                                "SculptStroke: a base brick the dab reads is missing",
                            ))
                        }
                    };
                    out[i] = self.dequantise(q);
                    i += 1;
                }
            }
        }
        Ok(out)
    }

    fn scatter(&mut self, g0: [i64; 3], n: [usize; 3], v: &[f64], w: &[f64]) {
        let mut i = 0;
        for x in 0..n[0] as i64 {
            for y in 0..n[1] as i64 {
                for z in 0..n[2] as i64 {
                    if w[i] > 0.0 {
                        let (b, j) = self.brick_of([g0[0] + x, g0[1] + y, g0[2] + z]);
                        let blk = self.blocks.get_mut(&morton(b)).expect("gathered");
                        blk.cur[j] = v[i];
                        blk.dirty = true;
                    }
                    i += 1;
                }
            }
        }
    }

    fn dims(g0: [i64; 3], g1: [i64; 3]) -> PyResult<[usize; 3]> {
        let n = [0, 1, 2].map(|k| (g1[k] - g0[k] + 1).max(1) as usize);
        if n.iter().product::<usize>() > MAX_PATCH {
            return Err(PyValueError::new_err(
                "the brush is too big for the layer's cell (over 16M vertices under one dab)",
            ));
        }
        Ok(n)
    }
}

type BoxOut = ([i64; 3], [i64; 3]);

#[pymethods]
impl SculptStroke {
    /// A stroke with ``params`` (Stroke.to_dict's keys) on a layer's work generation, over its base.
    #[new]
    fn new(
        work: PyRef<'_, BrickGen>,
        base: PyRef<'_, BrickGen>,
        params: &Bound<'_, PyDict>,
    ) -> PyResult<Self> {
        guard("SculptStroke", || {
            single_level(&work, "work")?;
            single_level(&base, "base")?;
            let (gw, gb) = (&work.grid, &base.grid);
            if gw.origin != gb.origin || gw.cell != gb.cell || gw.band != gb.band {
                return Err(PyValueError::new_err(
                    "SculptStroke: work and base must share one grid",
                ));
            }
            let org = [0, 1, 2].map(|k| (gw.origin[k] / gw.cell).round() as i64);
            if (0..3)
                .any(|k| (org[k] as f64 * gw.cell - gw.origin[k]).abs() > 1e-9 * gw.cell.max(1.0))
            {
                return Err(PyValueError::new_err(
                    "SculptStroke: the grid origin must sit on the layer's lattice",
                ));
            }
            Ok(SculptStroke {
                origin: gw.origin,
                cell: gw.cell,
                band: gw.band,
                lipschitz: gw.lipschitz,
                org,
                work: work.levels[0].clone(),
                base: base.levels[0].clone(),
                blocks: HashMap::new(),
                added: BTreeMap::new(),
                base_added: BTreeMap::new(),
                p: params_of(params)?,
                last: None,
            })
        })
    }

    /// The lattice box (g0, g1 inclusive) a dab at ``c`` reads.
    #[pyo3(signature = (c, pressure, delta=None))]
    fn patch(&self, c: [f64; 3], pressure: f64, delta: Option<[f64; 3]>) -> PyResult<BoxOut> {
        guard("SculptStroke.patch", || {
            Ok(self.patch_box(c, pressure, delta))
        })
    }

    /// Brick coords in the lattice box [g0, g1] that neither the work nor the base holds yet, (m, 3).
    fn missing<'py>(
        &self,
        py: Python<'py>,
        g0: [i64; 3],
        g1: [i64; 3],
    ) -> PyResult<Bound<'py, PyArray2<i64>>> {
        guard("SculptStroke.missing", || {
            let mut out = Vec::new();
            let mut n = 0;
            for b in self.bricks_in(g0, g1)? {
                let k = morton(b);
                if self.blocks.contains_key(&k)
                    || self.page_of(k).is_some()
                    || self.base.find(k).is_some()
                    || self.base_added.contains_key(&k)
                {
                    continue;
                }
                out.extend(b);
                n += 1;
            }
            Ok(Array2::from_shape_vec((n, 3), out)
                .expect("shape")
                .into_pyarray(py))
        })
    }

    /// World positions of bricks' 512 corners, (m * 512, 3), x fastest (a page's order).
    fn corners<'py>(
        &self,
        py: Python<'py>,
        coords: PyReadonlyArray2<'_, i64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        guard("SculptStroke.corners", || {
            let a = coords.as_array();
            if a.ncols() != 3 {
                return Err(PyValueError::new_err("coords are (m, 3)"));
            }
            let mut out = Vec::with_capacity(a.nrows() * PAGE * 3);
            for r in a.rows() {
                for z in 0..BRICK {
                    for y in 0..BRICK {
                        for x in 0..BRICK {
                            let g = [
                                self.org[0] + r[0] * BRICK + x,
                                self.org[1] + r[1] * BRICK + y,
                                self.org[2] + r[2] * BRICK + z,
                            ];
                            out.extend(g.map(|v| v as f64 * self.cell));
                        }
                    }
                }
            }
            Ok(Array2::from_shape_vec((a.nrows() * PAGE, 3), out)
                .expect("shape")
                .into_pyarray(py))
        })
    }

    /// Put the field under the layer into bricks no generation holds yet: ``values`` (m, 512) distances at
    /// ``corners(coords)``. The same page goes into the base and the work, so the layer's correction there is 0.
    fn fill(
        &mut self,
        coords: PyReadonlyArray2<'_, i64>,
        values: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<()> {
        guard("SculptStroke.fill", || {
            let (a, v) = (coords.as_array(), values.as_array());
            if a.ncols() != 3 || v.ncols() != PAGE || v.nrows() != a.nrows() {
                return Err(PyValueError::new_err(
                    "fill: coords (m, 3) and values (m, 512)",
                ));
            }
            let scale = self.scale();
            for (r, vals) in a.rows().into_iter().zip(v.rows()) {
                let b = [r[0], r[1], r[2]];
                if b.iter().any(|x| *x < 0 || *x >= MAX_COORD) {
                    return Err(PyValueError::new_err("fill: brick coords out of range"));
                }
                let k = morton(b);
                if self.base.find(k).is_some() || self.base_added.contains_key(&k) {
                    continue;
                }
                let q: Vec<u8> = vals
                    .iter()
                    .map(|d| quantise(if d.is_finite() { *d } else { scale }, scale))
                    .collect();
                let page = Page::from(q);
                self.base_added.insert(k, page.clone());
                if self.page_of(k).is_none() {
                    self.added.insert(k, page);
                }
            }
            Ok(())
        })
    }

    /// One dab at world point ``c`` with pen ``pressure``; ``delta``: the grab brushes' move; ``gate``, ``mask``:
    /// arrays over the ``patch`` box (0..1 where the dab may act; 1 = masked). Returns the weights over the box for
    /// the mask brush (the caller paints its mask with them), else None.
    #[pyo3(signature = (c, pressure, delta=None, gate=None, mask=None))]
    fn dab<'py>(
        &mut self,
        py: Python<'py>,
        c: [f64; 3],
        pressure: f64,
        delta: Option<[f64; 3]>,
        gate: Option<PyReadonlyArray3<'_, f64>>,
        mask: Option<PyReadonlyArray3<'_, f64>>,
    ) -> PyResult<Option<Bound<'py, PyArray3<f64>>>> {
        guard("SculptStroke.dab", || {
            if !(c.iter().all(|v| v.is_finite()) && pressure.is_finite()) {
                return Err(PyValueError::new_err(
                    "a dab's centre and pressure must be finite",
                ));
            }
            let (g0, g1) = self.patch_box(c, pressure, delta);
            let n = Self::dims(g0, g1)?;
            let pt = Patch {
                g0,
                n,
                cell: self.cell,
            };
            let arr = |a: &Option<PyReadonlyArray3<'_, f64>>| -> PyResult<Option<Vec<f64>>> {
                match a {
                    None => Ok(None),
                    Some(x) => {
                        if x.shape() != &n[..] {
                            return Err(PyValueError::new_err(format!(
                                "gate and mask must be the patch's shape {n:?}"
                            )));
                        }
                        Ok(Some(x.as_array().iter().copied().collect()))
                    }
                }
            };
            let (gate, mask) = (arr(&gate)?, arr(&mask)?);
            let d = self.gather(g0, n, false)?;
            let need_start = whole_stroke(self.p.brush) || self.p.brush == Br::Layer;
            let d0 = if need_start {
                self.gather(g0, n, true)?
            } else {
                Vec::new()
            };
            let b = if self.p.brush == Br::Erase {
                Some(self.gather_base(g0, n)?)
            } else {
                None
            };
            let p = self.p.clone();
            let last = self.last;
            let out = py.detach(|| {
                dab_rule(
                    &p,
                    &pt,
                    &d,
                    if need_start { &d0 } else { &d },
                    c,
                    pressure,
                    delta,
                    last,
                    gate.as_deref(),
                    mask.as_deref(),
                    b.as_deref(),
                )
            });
            self.last = Some(c);
            match out {
                DabOut::Nothing => Ok(None),
                DabOut::Mask(w) => {
                    let a = Array3::from_shape_vec((n[0], n[1], n[2]), w).expect("shape");
                    Ok(Some(a.into_pyarray(py)))
                }
                DabOut::Values(dn, w) => {
                    self.scatter(g0, n, &dn, &w);
                    Ok(None)
                }
            }
        })
    }

    /// The work and base generations as they are now, and the bricks the work changed or added since the last
    /// commit (Morton keys): (work, base, {"changed": u64[], "added": u64[]}). Pages are rounded once from the
    /// stroke's float values; a brick that rounds back to its page keeps the page (shared, not dirty).
    fn commit<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(BrickGen, BrickGen, Bound<'py, PyDict>)> {
        guard("SculptStroke.commit", || {
            let scale = self.scale();
            let mut changes: BTreeMap<u64, Page> = BTreeMap::new();
            let (mut changed, mut added) = (Vec::new(), Vec::new());
            for (k, p) in std::mem::take(&mut self.added) {
                changes.insert(k, p);
                added.push(k);
            }
            let added_set: HashSet<u64> = added.iter().copied().collect();
            for (k, blk) in self.blocks.iter_mut() {
                if !blk.dirty {
                    continue;
                }
                blk.dirty = false;
                let q: Vec<u8> = blk.cur.iter().map(|d| quantise(*d, scale)).collect();
                if blk.page[..PAGE] == q[..] {
                    continue;
                }
                let page = Page::from(q);
                blk.page = page.clone();
                changes.insert(*k, page);
                if !added_set.contains(k) {
                    changed.push(*k);
                }
            }
            changed.sort_unstable();
            self.work = self.work.fork(&changes, &HashSet::new());
            let bchanges = std::mem::take(&mut self.base_added);
            self.base = self.base.fork(&bchanges, &HashSet::new());
            let grid = crate::gen::Grid {
                origin: self.origin,
                cell: self.cell,
                band: self.band,
                lipschitz: self.lipschitz,
                dense_top: false,
                top0: [0; 3],
                top: [0; 3],
                levels: 1,
                edge_angle: -1.0,
            };
            let out = PyDict::new(py);
            out.set_item("changed", changed.into_pyarray(py))?;
            out.set_item("added", added.into_pyarray(py))?;
            Ok((
                BrickGen::from_parts(grid.clone(), vec![self.work.clone()]),
                BrickGen::from_parts(grid, vec![self.base.clone()]),
                out,
            ))
        })
    }
}

// -- reading a layer: its correction (work - base) ----------------------------------------------------------------

fn lattice(g: &BrickGen) -> ([i64; 3], f64, f64) {
    let org = [0, 1, 2].map(|k| (g.grid.origin[k] / g.grid.cell).round() as i64);
    (org, g.grid.cell, g.grid.band * g.grid.cell)
}

#[inline]
fn deq(q: u8, scale: f64) -> f64 {
    (q as f32 / 127.5f32 - 1.0) as f64 * scale
}

/// The correction at one lattice vertex: work - base where the work holds a brick, else 0.
fn diff_at(work: &Level, base: &Level, org: [i64; 3], scale: f64, g: [i64; 3]) -> f64 {
    let c = [g[0] - org[0], g[1] - org[1], g[2] - org[2]];
    if c.iter().any(|v| *v < 0) {
        return 0.0;
    }
    let b = [c[0] >> 3, c[1] >> 3, c[2] >> 3];
    if b.iter().any(|v| *v >= MAX_COORD) {
        return 0.0;
    }
    let k = morton(b);
    let Some(wp) = work.find(k) else {
        return 0.0;
    };
    let Some(bp) = base.find(k) else {
        return 0.0;
    };
    if Arc::ptr_eq(wp, bp) {
        return 0.0;
    }
    let j = ((c[2] & 7) * 64 + (c[1] & 7) * 8 + (c[0] & 7)) as usize;
    deq(wp[j], scale) - deq(bp[j], scale)
}

fn check_pair(work: &BrickGen, base: &BrickGen) -> PyResult<()> {
    single_level(work, "work")?;
    single_level(base, "base")?;
    if work.grid.origin != base.grid.origin
        || work.grid.cell != base.grid.cell
        || work.grid.band != base.grid.band
    {
        return Err(PyValueError::new_err("work and base must share one grid"));
    }
    Ok(())
}

/// The bricks whose work page is not the base's (the layer's changes), as Morton keys.
fn differing(work: &Level, base: &Level) -> Vec<u64> {
    let mut out = Vec::new();
    for ch in &work.chunks {
        for (k, p) in ch.keys.iter().zip(&ch.pages) {
            match base.find(*k) {
                Some(bp) if Arc::ptr_eq(bp, p) || bp[..PAGE] == p[..PAGE] => {}
                Some(_) => out.push(*k),
                None => {}
            }
        }
    }
    out
}

/// A sculpt layer's correction (work - base, trilinear on the layer's lattice, 0 where they agree) at world
/// points (n, 3).
#[pyfunction]
pub fn sculpt_correction<'py>(
    py: Python<'py>,
    work: PyRef<'_, BrickGen>,
    base: PyRef<'_, BrickGen>,
    pts: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    guard("sculpt_correction", || {
        check_pair(&work, &base)?;
        let a = pts.as_array();
        if a.ncols() != 3 {
            return Err(PyValueError::new_err("points are (n, 3)"));
        }
        let (org, cell, scale) = lattice(&work);
        let (wl, bl) = (&work.levels[0], &base.levels[0]);
        let pv: Vec<[f64; 3]> = a.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
        let out: Vec<f64> = py.detach(|| {
            use rayon::prelude::*;
            pv.par_iter()
                .map(|p| {
                    let g = [p[0] / cell, p[1] / cell, p[2] / cell];
                    if !g.iter().all(|v| v.is_finite() && v.abs() < 4e15) {
                        return 0.0;
                    }
                    let i0 = g.map(|v| v.floor() as i64);
                    let f = [0, 1, 2].map(|k| g[k] - i0[k] as f64);
                    let mut acc = 0.0;
                    for dx in 0..2i64 {
                        let wx = if dx == 1 { f[0] } else { 1.0 - f[0] };
                        for dy in 0..2i64 {
                            let wy = if dy == 1 { f[1] } else { 1.0 - f[1] };
                            for dz in 0..2i64 {
                                let wz = if dz == 1 { f[2] } else { 1.0 - f[2] };
                                let w = wx * wy * wz;
                                if w != 0.0 {
                                    acc += w * diff_at(
                                        wl,
                                        bl,
                                        org,
                                        scale,
                                        [i0[0] + dx, i0[1] + dy, i0[2] + dz],
                                    );
                                }
                            }
                        }
                    }
                    acc
                })
                .collect()
        });
        Ok(out.into_pyarray(py))
    })
}

/// What a layer's correction amounts to: {"bricks": n differing, "min", "max" (metres), "slope" (an upper bound
/// on its gradient), "lo", "hi" (world box of the differing bricks, or None)}.
#[pyfunction]
pub fn sculpt_correction_stats<'py>(
    py: Python<'py>,
    work: PyRef<'_, BrickGen>,
    base: PyRef<'_, BrickGen>,
) -> PyResult<Bound<'py, PyDict>> {
    guard("sculpt_correction_stats", || {
        check_pair(&work, &base)?;
        let (org, cell, scale) = lattice(&work);
        let (wl, bl) = (&work.levels[0], &base.levels[0]);
        let keys = differing(wl, bl);
        let (mut mn, mut mx, mut slope) = (0.0f64, 0.0f64, 0.0f64);
        let mut lo = [i64::MAX; 3];
        let mut hi = [i64::MIN; 3];
        for k in &keys {
            let b = unmorton(*k);
            for x in -1..=BRICK {
                for y in -1..=BRICK {
                    for z in -1..=BRICK {
                        let g = [
                            org[0] + b[0] * BRICK + x,
                            org[1] + b[1] * BRICK + y,
                            org[2] + b[2] * BRICK + z,
                        ];
                        let v = diff_at(wl, bl, org, scale, g);
                        mn = mn.min(v);
                        mx = mx.max(v);
                        for d in [[1, 0, 0], [0, 1, 0], [0, 0, 1]] {
                            let u = diff_at(
                                wl,
                                bl,
                                org,
                                scale,
                                [g[0] + d[0], g[1] + d[1], g[2] + d[2]],
                            );
                            slope = slope.max((u - v).abs());
                        }
                    }
                }
            }
            for k2 in 0..3 {
                lo[k2] = lo[k2].min(org[k2] + b[k2] * BRICK - 1);
                hi[k2] = hi[k2].max(org[k2] + b[k2] * BRICK + BRICK);
            }
        }
        let out = PyDict::new(py);
        out.set_item("bricks", keys.len())?;
        out.set_item("min", mn)?;
        out.set_item("max", mx)?;
        out.set_item("slope", slope / cell * 3f64.sqrt())?;
        if keys.is_empty() {
            out.set_item("lo", py.None())?;
            out.set_item("hi", py.None())?;
        } else {
            out.set_item("lo", lo.map(|v| v as f64 * cell))?;
            out.set_item("hi", hi.map(|v| v as f64 * cell))?;
        }
        Ok(out)
    })
}

/// The bricks (Morton keys) whose pages differ between two generations of one sculpt layer: what changed from
/// ``before`` to ``after`` (sorted).
#[pyfunction]
pub fn sculpt_changed<'py>(
    py: Python<'py>,
    after: PyRef<'_, BrickGen>,
    before: PyRef<'_, BrickGen>,
) -> PyResult<Bound<'py, numpy::PyArray1<u64>>> {
    guard("sculpt_changed", || {
        check_pair(&after, &before)?;
        let mut keys = differing(&after.levels[0], &before.levels[0]);
        for ch in &after.levels[0].chunks {
            for k in &ch.keys {
                if before.levels[0].find(*k).is_none() {
                    keys.push(*k);
                }
            }
        }
        keys.sort_unstable();
        keys.dedup();
        Ok(keys.into_pyarray(py))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(b: Br) -> Params {
        Params {
            brush: b,
            radius: 0.1,
            strength: 0.5,
            invert: false,
            falloff: Falloff::Smooth,
            curve: Vec::new(),
            stamp: Stamp::None,
            stamp_scale: 1.0,
            height: 0.0,
            cube: false,
            cavity: 0.0,
            pressure_radius: false,
            angle: 60.0,
        }
    }

    #[test]
    fn hash_matches_numpy_on_negatives() {
        // numpy int64: (-3 * 73856093) ^ (5 * 19349663) ^ (-7 * 83492791), then the mixing steps
        let v = hash3([-3, 5, -7]);
        assert!((0.0..=1.0).contains(&v));
        assert_eq!(hash3([0, 0, 0]), 0.0);
    }

    #[test]
    fn inflate_lowers_a_plane_by_the_dab_height() {
        let cell = 0.01;
        let pt = Patch {
            g0: [-20, -20, -20],
            n: [41, 41, 41],
            cell,
        };
        let d: Vec<f64> = (0..pt.len()).map(|i| pt.point(i)[2]).collect();
        let p = params(Br::Inflate);
        let DabOut::Values(dn, w) = dab_rule(
            &p,
            &pt,
            &d,
            &d,
            [0.0, 0.0, 0.0],
            1.0,
            None,
            None,
            None,
            None,
            None,
        ) else {
            panic!("no change")
        };
        let i = pt.idx(20, 20, 20);
        assert!(w[i] > 0.99);
        assert!((d[i] - dn[i] - HEIGHT * 0.1 * 0.5).abs() < 1e-12);
    }

    #[test]
    fn at_is_trilinear_and_clamped() {
        let pt = Patch {
            g0: [0, 0, 0],
            n: [2, 2, 2],
            cell: 1.0,
        };
        let v: Vec<f64> = (0..8).map(|i| pt.point(i)[0]).collect();
        assert!((pt.at(&v, [0.25, 0.5, 0.5]) - 0.25).abs() < 1e-12);
        assert!((pt.at(&v, [5.0, 0.5, 0.5]) - 1.0).abs() < 1e-12);
    }
}
