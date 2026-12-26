// SPDX-License-Identifier: GPL-3.0-or-later
//! Deforms, curve sweeps, weld beads and NURBS surfaces for field programs (sdf.rs): the numpy code of
//! orrunfx.fields.core `deform`, `sweep`, `weld` and `nurbs`, point by point. Everything worked out once per node (frames,
//! samples, slopes) comes ready from Python (orrunfx/unified/sdf_native.py), so the two can only differ in the
//! arithmetic per point; tests/unified/test_native_warps.py holds them to 1e-9.

use serde_json::Value;

type V3 = [f64; 3];

#[inline]
fn dot(a: V3, b: V3) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline]
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn len(a: V3) -> f64 {
    dot(a, a).sqrt()
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

// -- reading the program ------------------------------------------------------------------------------------------

fn miss(k: &str) -> String {
    format!("sdf program: missing or bad {k:?}")
}

fn num(v: &Value, k: &str) -> Result<f64, String> {
    v.get(k).and_then(Value::as_f64).ok_or_else(|| miss(k))
}

fn int(v: &Value, k: &str) -> Result<usize, String> {
    v.get(k)
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .ok_or_else(|| miss(k))
}

fn flag(v: &Value, k: &str) -> bool {
    v.get(k).and_then(Value::as_bool).unwrap_or(false)
}

fn nums(v: &Value, k: &str) -> Result<Vec<f64>, String> {
    v.get(k)
        .and_then(Value::as_array)
        .ok_or_else(|| miss(k))?
        .iter()
        .map(|x| x.as_f64().ok_or_else(|| miss(k)))
        .collect()
}

/// A flat list of numbers as rows of N.
fn rows<const N: usize>(v: &Value, k: &str) -> Result<Vec<[f64; N]>, String> {
    let a = nums(v, k)?;
    if a.len() % N != 0 {
        return Err(miss(k));
    }
    Ok(a.as_chunks::<N>().0.to_vec())
}

fn one<const N: usize>(v: &Value, k: &str) -> Result<[f64; N], String> {
    nums(v, k)?.try_into().map_err(|_| miss(k))
}

fn axis(v: &Value, k: &str) -> Result<usize, String> {
    int(v, k).ok().filter(|a| *a < 3).ok_or_else(|| miss(k))
}

// -- nearest points -----------------------------------------------------------------------------------------------

/// A k-d tree over points: `order` holds their indices so that each half of a range lies on one side of its middle.
#[derive(Clone)]
struct Kd {
    p: Vec<V3>,
    order: Vec<u32>,
    split: Vec<u8>, // the axis each range's middle splits
}

const LEAF: usize = 8;

impl Kd {
    fn new(p: Vec<V3>) -> Kd {
        let mut k = Kd {
            order: (0..p.len() as u32).collect(),
            split: vec![0; p.len()],
            p,
        };
        k.build(0, k.p.len());
        k
    }

    fn build(&mut self, lo: usize, hi: usize) {
        if hi - lo <= LEAF {
            return;
        }
        let (mut a, mut b) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for i in &self.order[lo..hi] {
            for k in 0..3 {
                a[k] = a[k].min(self.p[*i as usize][k]);
                b[k] = b[k].max(self.p[*i as usize][k]);
            }
        }
        let w = sub(b, a);
        let ax = if w[0] >= w[1] && w[0] >= w[2] {
            0
        } else if w[1] >= w[2] {
            1
        } else {
            2
        };
        let mid = (lo + hi) / 2;
        let p = &self.p;
        self.order[lo..hi].select_nth_unstable_by(mid - lo, |x, y| {
            p[*x as usize][ax]
                .total_cmp(&p[*y as usize][ax])
                .then(x.cmp(y))
        });
        self.split[mid] = ax as u8;
        self.build(lo, mid);
        self.build(mid + 1, hi);
    }

    /// The k nearest points, nearest first: (squared distance, index).
    fn nearest(&self, q: V3, k: usize, out: &mut Vec<(f64, u32)>) {
        out.clear();
        self.walk(q, k, 0, self.p.len(), out);
    }

    fn take(&self, q: V3, k: usize, i: u32, out: &mut Vec<(f64, u32)>) {
        let e = sub(self.p[i as usize], q);
        let d = dot(e, e);
        if out.len() == k && (d, i) >= *out.last().expect("k > 0") {
            return;
        }
        let at = out.partition_point(|x| *x < (d, i));
        if out.len() == k {
            out.pop();
        }
        out.insert(at, (d, i));
    }

    fn walk(&self, q: V3, k: usize, lo: usize, hi: usize, out: &mut Vec<(f64, u32)>) {
        if hi - lo <= LEAF {
            for j in lo..hi {
                self.take(q, k, self.order[j], out);
            }
            return;
        }
        let mid = (lo + hi) / 2;
        let ax = self.split[mid] as usize;
        let i = self.order[mid];
        let d = q[ax] - self.p[i as usize][ax];
        let (near, far) = if d < 0.0 {
            ((lo, mid), (mid + 1, hi))
        } else {
            ((mid + 1, hi), (lo, mid))
        };
        self.walk(q, k, near.0, near.1, out);
        self.take(q, k, i, out);
        if out.len() < k || d * d <= out.last().expect("k > 0").0 {
            self.walk(q, k, far.0, far.1, out);
        }
    }
}

// -- sweeps ---------------------------------------------------------------------------------------------------------

#[derive(Clone)]
enum Profile {
    Circle,
    Rect { half: [f64; 2], round: f64 },
    Custom(Vec<[f64; 2]>),
}

#[derive(Clone)]
pub struct Sweep {
    p: Vec<V3>,
    r: Vec<f64>,
    tilt: Vec<f64>,
    l: Vec<f64>,
    t: Vec<V3>,
    n: Vec<V3>,
    b: Vec<V3>,
    profile: Profile,
    radius: f64,
    flat: bool, // open flat ends
    h: f64,
    reach: f64,
    lip: f64,
    k: usize,
    tree: Kd,
    seg: Vec<u32>,
}

impl Sweep {
    pub fn parse(v: &Value) -> Result<Sweep, String> {
        let p = rows::<3>(v, "p")?;
        let t = rows::<3>(v, "t")?;
        let l = nums(v, "l")?;
        let (n, b) = (rows::<3>(v, "n")?, rows::<3>(v, "b")?);
        let (r, tilt) = (nums(v, "r")?, nums(v, "tilt")?);
        let m = l.len();
        let mid = rows::<3>(v, "mid")?;
        let seg: Vec<u32> = nums(v, "seg")?.iter().map(|x| *x as u32).collect();
        let k = int(v, "k")?;
        if m == 0
            || p.len() != m + 1
            || [t.len(), n.len(), b.len()] != [m; 3]
            || r.len() != m + 1
            || tilt.len() != m + 1
            || seg.len() != mid.len()
            || seg.iter().any(|s| *s as usize >= m)
            || k == 0
            || k > mid.len()
        {
            return Err("sdf program: a sweep's lists do not fit together".into());
        }
        let profile = match v.get("profile").and_then(Value::as_str) {
            Some("circle") => Profile::Circle,
            Some("rect") => Profile::Rect {
                half: one::<2>(v, "half")?,
                round: num(v, "round")?,
            },
            Some("custom") => {
                let s = rows::<2>(v, "shape")?;
                if s.len() < 3 {
                    return Err(miss("shape"));
                }
                Profile::Custom(s)
            }
            _ => return Err(miss("profile")),
        };
        Ok(Sweep {
            p,
            r,
            tilt,
            l,
            t,
            n,
            b,
            profile,
            radius: num(v, "radius")?,
            flat: flag(v, "flat"),
            h: num(v, "h")?,
            reach: num(v, "reach")?,
            lip: num(v, "lip")?,
            k,
            tree: Kd::new(mid),
            seg,
        })
    }

    fn section(&self, u: f64, v: f64, r: f64) -> f64 {
        match &self.profile {
            Profile::Circle => u.hypot(v) - self.radius * r,
            Profile::Rect { half, round } => {
                let q = [
                    u.abs() - (half[0] * r - round),
                    v.abs() - (half[1] * r - round),
                ];
                q[0].max(0.0).hypot(q[1].max(0.0)) + q[0].max(q[1]).min(0.0) - round
            }
            Profile::Custom(s) => {
                let g = r.max(1e-12);
                polygon([u / g, v / g], s) * r
            }
        }
    }

    pub fn distance(&self, q: V3) -> f64 {
        let mut near = Vec::with_capacity(self.k + 1);
        self.tree.nearest(q, self.k, &mut near);
        let last = self.l.len() - 1;
        let dk = if self.k < self.seg.len() {
            near[self.k - 1].0.sqrt()
        } else {
            f64::INFINITY
        };
        let mut cand: Vec<u32> = near.iter().map(|x| self.seg[x.1 as usize]).collect();
        for i in 0..2.min(near.len()) {
            // the nearest middles can miss a long segment beside short ones: each one's neighbours too
            let j = cand[i];
            cand.push(j.saturating_sub(1));
            cand.push((j + 1).min(last as u32));
        }
        cand.sort_unstable();
        cand.dedup();
        let round_tube = matches!(self.profile, Profile::Circle) && !self.flat;
        let mut best = f64::INFINITY;
        for j in cand {
            let j = j as usize;
            let rel = sub(q, self.p[j]);
            let t = dot(rel, self.t[j]);
            let (olo, ohi) = (j == 0 && self.flat, j == last && self.flat);
            let tc = t
                .max(if olo { f64::NEG_INFINITY } else { 0.0 })
                .min(if ohi { f64::INFINITY } else { self.l[j] });
            let f = (tc / self.l[j]).clamp(0.0, 1.0);
            let r = self.r[j] + (self.r[j + 1] - self.r[j]) * f;
            let off = [0, 1, 2].map(|k| rel[k] - tc * self.t[j][k]);
            let d = if round_tube {
                len(off) - self.radius * r
            } else {
                let ang = self.tilt[j] + (self.tilt[j + 1] - self.tilt[j]) * f;
                let (a, b) = (dot(off, self.n[j]), dot(off, self.b[j]));
                let (sn, cs) = ang.sin_cos();
                let d = self.section(cs * a + sn * b, -sn * a + cs * b, r);
                let mut ax = f64::NEG_INFINITY; // past the segment's ends: the axial overshoot
                if olo || t < 0.0 {
                    ax = -t;
                }
                if ohi || t > self.l[j] {
                    ax = ax.max(t - self.l[j]);
                }
                if ax.is_finite() {
                    d.max(0.0).hypot(ax.max(0.0)) + d.max(ax).min(0.0)
                } else {
                    d
                }
            };
            best = best.min(d);
        }
        best.min(dk - 0.5 * self.h - self.reach) / self.lip
    }
}

/// Signed distance to a closed outline (sweep._polygon).
fn polygon(q: [f64; 2], poly: &[[f64; 2]]) -> f64 {
    let (mut d, mut s) = (f64::INFINITY, 1.0);
    let n = poly.len();
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + n - 1) % n]);
        let e = [b[0] - a[0], b[1] - a[1]];
        let w = [q[0] - a[0], q[1] - a[1]];
        let t =
            ((w[0] * e[0] + w[1] * e[1]) / (e[0] * e[0] + e[1] * e[1]).max(1e-24)).clamp(0.0, 1.0);
        let v = [w[0] - t * e[0], w[1] - t * e[1]];
        d = d.min(v[0] * v[0] + v[1] * v[1]);
        let c = [q[1] >= a[1], q[1] < b[1], e[0] * w[1] > e[1] * w[0]];
        if c == [true; 3] || c == [false; 3] {
            s = -s;
        }
    }
    s * d.sqrt()
}

// -- deforms --------------------------------------------------------------------------------------------------------

#[derive(Clone)]
enum Op {
    Same,
    Bend {
        r: f64,
        to: usize,
    },
    Twist {
        rate: f64,
    },
    Taper {
        t: f64,
    },
    Stretch {
        sc: V3,
    },
    Wave {
        a: f64,
        w: f64,
        phase: f64,
        to: usize,
    },
    Lattice {
        c: [usize; 3],
        lo: V3,
        hi: V3,
        off: Vec<V3>,
        steps: usize,
        stretch: f64,
    },
    Curve {
        p: Vec<V3>,
        t: Vec<V3>,
        n: Vec<V3>,
        b: Vec<V3>,
        s0: Vec<f64>,
        l: Vec<f64>,
        bend: f64,
    },
    Noise {
        a: f64,
        scale: f64,
        octaves: usize,
        seed: i64,
    },
    Image {
        a: f64,
        w: usize,
        h: usize,
        px: Vec<f64>,
        extent: f64,
        slope: f64,
    },
}

#[derive(Clone)]
pub struct Deform {
    op: Op,
    ax: usize,
}

fn shear(c: f64) -> f64 {
    0.5 * (c + (c * c + 4.0).sqrt())
}

impl Deform {
    pub fn parse(v: &Value) -> Result<Deform, String> {
        let ax = axis(v, "axis")?;
        let op = match v.get("op").and_then(Value::as_str).unwrap_or("") {
            "same" => Op::Same,
            "bend" => Op::Bend {
                r: num(v, "r")?,
                to: axis(v, "toward")?,
            },
            "twist" => Op::Twist {
                rate: num(v, "rate")?,
            },
            "taper" => Op::Taper {
                t: num(v, "amount")?,
            },
            "stretch" => Op::Stretch {
                sc: one::<3>(v, "scale")?,
            },
            "wave" => Op::Wave {
                a: num(v, "amplitude")?,
                w: num(v, "w")?,
                phase: num(v, "phase")?,
                to: axis(v, "toward")?,
            },
            "lattice" => {
                let c = one::<3>(v, "counts")?.map(|x| x as usize);
                let off = rows::<3>(v, "offsets")?;
                if c.iter().any(|x| !(2..=4).contains(x)) || off.len() != c[0] * c[1] * c[2] {
                    return Err(miss("offsets"));
                }
                Op::Lattice {
                    c,
                    lo: one::<3>(v, "lo")?,
                    hi: one::<3>(v, "hi")?,
                    off,
                    steps: int(v, "steps")?.min(64),
                    stretch: num(v, "stretch")?,
                }
            }
            "curve" => {
                let p = rows::<3>(v, "p")?;
                let (t, n, b) = (rows::<3>(v, "t")?, rows::<3>(v, "n")?, rows::<3>(v, "b")?);
                let (s0, l) = (nums(v, "s0")?, nums(v, "l")?);
                let m = l.len();
                if m == 0 || p.len() != m + 1 || [t.len(), n.len(), b.len(), s0.len()] != [m; 4] {
                    return Err("sdf program: a curve's lists do not fit together".into());
                }
                Op::Curve {
                    p,
                    t,
                    n,
                    b,
                    s0,
                    l,
                    bend: num(v, "bend")?,
                }
            }
            "noise" => Op::Noise {
                a: num(v, "amplitude")?,
                scale: num(v, "scale")?,
                octaves: int(v, "octaves")?.min(16),
                seed: v
                    .get("seed")
                    .and_then(Value::as_i64)
                    .ok_or_else(|| miss("seed"))?,
            },
            "image" => {
                let (w, h, px) = (int(v, "w")?, int(v, "h")?, nums(v, "px")?);
                if w < 2 || h < 2 || w.checked_mul(h) != Some(px.len()) {
                    return Err(miss("px"));
                }
                Op::Image {
                    a: num(v, "amplitude")?,
                    w,
                    h,
                    px,
                    extent: num(v, "extent")?,
                    slope: num(v, "slope")?,
                }
            }
            _ => return Err(miss("op")),
        };
        Ok(Deform { op, ax })
    }

    /// Whether the points stay put and only the distance changes (noise, image).
    pub fn displaces(&self) -> bool {
        matches!(self.op, Op::Noise { .. } | Op::Image { .. })
    }

    /// The child point a world point comes from, and what the child's distance is divided by.
    pub fn inverse(&self, p: V3) -> (V3, f64) {
        let ax = self.ax;
        let (u, v) = ((ax + 1) % 3, (ax + 2) % 3);
        let mut q = p;
        match &self.op {
            Op::Same | Op::Noise { .. } | Op::Image { .. } => (p, 1.0),
            Op::Bend { r, to } => {
                let (a, t, sg) = (p[ax], p[*to], r.signum());
                let d = a.hypot(r - t);
                q[ax] = (a * sg).atan2((r - t) * sg) * r;
                q[*to] = r - sg * d;
                (q, (r.abs() / d.max(1e-12)).max(1.0))
            }
            Op::Twist { rate } => {
                let (s, c) = (-rate * p[ax]).sin_cos();
                q[u] = c * p[u] - s * p[v];
                q[v] = s * p[u] + c * p[v];
                (q, shear(rate.abs() * p[u].hypot(p[v])))
            }
            Op::Taper { t } => {
                let s = (1.0 + t * p[ax]).max(0.05);
                q[u] = p[u] / s;
                q[v] = p[v] / s;
                let rad = q[u].hypot(q[v]);
                (
                    q,
                    (shear(t.abs() * rad / s) * (1.0 / s).max(1.0)).max(1.0 / s),
                )
            }
            Op::Stretch { sc } => {
                let m = (1.0 / sc[0]).max(1.0 / sc[1]).max(1.0 / sc[2]);
                ([p[0] / sc[0], p[1] / sc[1], p[2] / sc[2]], m)
            }
            Op::Wave { a, w, phase, to } => {
                q[*to] = p[*to] - a * (w * p[ax] + phase).sin();
                (q, shear(a.abs() * w))
            }
            Op::Lattice {
                c,
                lo,
                hi,
                off,
                steps,
                stretch,
            } => {
                for _ in 0..*steps {
                    let b = [0, 1, 2].map(|k| bern(c[k], (q[k] - lo[k]) / (hi[k] - lo[k])));
                    let mut d = [0.0; 3];
                    for k in 0..c[2] {
                        for j in 0..c[1] {
                            for i in 0..c[0] {
                                let w = b[0][i] * b[1][j] * b[2][k];
                                let o = off[(k * c[1] + j) * c[0] + i];
                                for (e, x) in d.iter_mut().zip(o) {
                                    *e += w * x;
                                }
                            }
                        }
                    }
                    q = sub(p, d);
                }
                (q, *stretch)
            }
            Op::Curve {
                p: pts,
                t,
                n,
                b,
                s0,
                l,
                bend,
            } => {
                let last = l.len() - 1;
                let mut best = f64::INFINITY;
                for i in 0..=last {
                    let rel = sub(p, pts[i]);
                    let along = dot(rel, t[i]);
                    let tc = along
                        .max(if i == 0 { f64::NEG_INFINITY } else { 0.0 })
                        .min(if i == last { f64::INFINITY } else { l[i] });
                    let off = [0, 1, 2].map(|k| rel[k] - tc * t[i][k]);
                    let d2 = dot(off, off);
                    if d2 < best {
                        best = d2;
                        q[ax] = s0[i] + tc;
                        q[u] = dot(off, n[i]);
                        q[v] = dot(off, b[i]);
                    }
                }
                (q, 1.0 / (1.0 - bend * best.sqrt()).max(0.1))
            }
        }
    }

    /// noise and image: the distance pushed out by the height at p.
    pub fn displace(&self, p: V3, d: f64) -> f64 {
        match &self.op {
            Op::Noise {
                a,
                scale,
                octaves,
                seed,
            } if *a != 0.0 => {
                let (mut h, mut amp, mut norm, mut slope) = (0.0, 1.0, 0.0, 0.0);
                let mut f = 1.0 / scale;
                for o in 0..*octaves {
                    h += amp * value_noise(p.map(|x| x * f), seed.wrapping_add(17 * o as i64));
                    norm += amp;
                    slope += amp * f * 1.5 * 3f64.sqrt();
                    amp *= 0.5;
                    f *= 2.0;
                }
                (d - a * (h / norm)) / (1.0 + a.abs() * (slope / norm))
            }
            Op::Image {
                a,
                w,
                h,
                px,
                extent,
                slope,
            } if *a != 0.0 => {
                let (i, j) = match self.ax {
                    0 => (1, 2),
                    1 => (0, 2),
                    _ => (0, 1),
                };
                let x = (p[i] / extent + 0.5).clamp(0.0, 1.0) * (w - 1) as f64;
                let y = (p[j] / extent + 0.5).clamp(0.0, 1.0) * (h - 1) as f64;
                let (x0, y0) = ((x as usize).min(w - 2), (y as usize).min(h - 2));
                let (fx, fy) = (x - x0 as f64, y - y0 as f64);
                let at = |yy: usize, xx: usize| px[yy * w + xx];
                let v = at(y0, x0) * (1.0 - fx) * (1.0 - fy)
                    + at(y0, x0 + 1) * fx * (1.0 - fy)
                    + at(y0 + 1, x0) * (1.0 - fx) * fy
                    + at(y0 + 1, x0 + 1) * fx * fy;
                (d - a * v) / (1.0 + a.abs() * slope)
            }
            _ => d,
        }
    }
}

/// The Bernstein weights of n points (2..=4) at t.
fn bern(n: usize, t: f64) -> [f64; 4] {
    let t = t.clamp(0.0, 1.0);
    let s = 1.0 - t;
    match n {
        2 => [s, t, 0.0, 0.0],
        3 => [s * s, 2.0 * t * s, t * t, 0.0],
        _ => [s * s * s, 3.0 * t * s * s, 3.0 * t * t * s, t * t * t],
    }
}

fn hash(i: [i64; 3], seed: i64) -> f64 {
    let mut h = i[0].wrapping_mul(73856093)
        ^ i[1].wrapping_mul(19349663)
        ^ i[2].wrapping_mul(83492791)
        ^ seed.wrapping_mul(2654435761);
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    h ^= h >> 16;
    (h & 0xFFFFFF) as f64 / 0xFFFFFF as f64 * 2.0 - 1.0
}

fn value_noise(x: V3, seed: i64) -> f64 {
    let i = x.map(|v| v.floor() as i64);
    let u = [0, 1, 2].map(|k| {
        let f = x[k] - i[k] as f64;
        f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
    });
    let mut out = 0.0;
    for n in 0..8i64 {
        let o = [n >> 2, (n >> 1) & 1, n & 1];
        let mut w = 1.0;
        for k in 0..3 {
            w *= if o[k] == 1 { u[k] } else { 1.0 - u[k] };
        }
        out += w * hash([0, 1, 2].map(|k| i[k].wrapping_add(o[k])), seed);
    }
    out
}

// -- weld beads -----------------------------------------------------------------------------------------------------

#[derive(Clone)]
pub struct Weld {
    s: Vec<V3>,
    l: Vec<f64>,
    t: Vec<V3>,
    s0: Vec<f64>,
    tree: Kd,
    leg: f64,
    conv: f64,
    pitch: f64,
    ripple: f64,
    crater: f64,
    ramp: f64,
    reach: f64,
    slope: f64,
}

impl Weld {
    pub fn parse(v: &Value) -> Result<Weld, String> {
        let s = rows::<3>(v, "s")?;
        let (l, t, s0) = (nums(v, "l")?, rows::<3>(v, "t")?, nums(v, "s0")?);
        let m = l.len();
        if m == 0 || s.len() != m + 1 || t.len() != m || s0.len() != m + 1 {
            return Err("sdf program: a weld's lists do not fit together".into());
        }
        Ok(Weld {
            tree: Kd::new(s.clone()),
            s,
            l,
            t,
            s0,
            leg: num(v, "leg")?,
            conv: num(v, "convexity")?,
            pitch: num(v, "pitch")?,
            ripple: num(v, "ripple")?,
            crater: num(v, "crater")?,
            ramp: num(v, "ramp")?,
            reach: num(v, "reach")?,
            slope: num(v, "slope")?,
        })
    }

    /// (arc length along the seam, going on past its ends; distance from the seam's tube).
    pub fn param(&self, p: V3) -> (f64, f64) {
        let mut near = Vec::with_capacity(2);
        self.tree.nearest(p, 1, &mut near);
        let i = near[0].1 as usize;
        let last = self.l.len() - 1;
        let (mut best, mut s) = (f64::INFINITY, 0.0);
        for j in [i.saturating_sub(1).min(last), i.min(last)] {
            let rel = sub(p, self.s[j]);
            let tc = dot(rel, self.t[j])
                .max(if j == 0 { f64::NEG_INFINITY } else { 0.0 })
                .min(if j == last { f64::INFINITY } else { self.l[j] });
            let d = len([0, 1, 2].map(|k| rel[k] - tc * self.t[j][k]));
            if d < best {
                best = d;
                s = self.s0[j] + tc;
            }
        }
        (s, best - self.reach)
    }

    pub fn near(&self, tube: f64) -> bool {
        tube < 0.25 * self.leg
    }

    /// The step the parts' gradients are taken with.
    pub fn step(&self) -> f64 {
        1e-5 * self.leg.max(1e-3) * 10.0
    }

    /// The bead where it is near: `a` and `b` are the parts' distances at the point and at +x, +y, +z, -x, -y, -z.
    pub fn bead(&self, s: f64, tube: f64, a: [f64; 7], b: [f64; 7]) -> f64 {
        let h = self.step();
        let g = [0, 1, 2]
            .map(|k| (a[1 + k] - a[4 + k]) / (2.0 * h) + (b[1 + k] - b[4 + k]) / (2.0 * h));
        let norm = len(g).max(1.0);
        let (a, b) = (a[0], b[0]);
        let size = if self.ramp <= 0.0 {
            1.0
        } else {
            let x = (s / self.ramp).clamp(0.0, 1.0);
            0.35 + 0.65 * x * x * (3.0 - 2.0 * x)
        };
        let leg = self.leg * size;
        let (ap, bp) = (a.max(0.0), b.max(0.0));
        let x = (ap / (ap + bp).max(1e-12)).clamp(0.0, 1.0);
        let w = (ap - bp) / std::f64::consts::SQRT_2;
        let across = 4.0 * x * (1.0 - x);
        let mut lift = self.conv * across;
        if self.ripple > 0.0 {
            let phase = (s + 0.6 * w * w / self.leg.max(1e-9)) / self.pitch;
            lift += self.ripple * (0.5 + 0.5 * (2.0 * std::f64::consts::PI * phase).cos()) * across;
        }
        let total = self.s0[self.l.len()];
        if self.crater > 0.0 {
            let e = (1.0 - (total - s) / self.leg.max(1e-9)).clamp(0.0, 1.0);
            lift -= self.crater * e * e * across;
        }
        let face = (a + b - leg - lift * std::f64::consts::SQRT_2) / (norm * (1.0 + self.slope));
        let d = (-a).max(-b).max(face).max((-s).max(s - total));
        tube.max(d.min(0.25 * self.leg))
    }
}

// -- band corrections (orrunfx.fields.core.band) -------------------------------------------------------------------------

const TILE: usize = 8;

#[derive(Clone, Copy)]
enum BandOp {
    Add,
    Min,
    Max,
    Set,
}

/// Which tile a key is: a table over the tiles' own box, or a hash when that box is mostly empty.
#[derive(Clone)]
enum TileMap {
    Table {
        lo: [i64; 3],
        dims: [i64; 3],
        at: Vec<u32>,
    },
    Hash(std::collections::HashMap<[i64; 3], usize>),
}

impl TileMap {
    fn new(keys: &[[i64; 3]]) -> TileMap {
        let mut lo = [i64::MAX; 3];
        let mut hi = [i64::MIN; 3];
        for k in keys {
            for a in 0..3 {
                lo[a] = lo[a].min(k[a]);
                hi[a] = hi[a].max(k[a]);
            }
        }
        let dims = [0, 1, 2].map(|a| hi[a].saturating_sub(lo[a]).saturating_add(1).max(0));
        let size = dims
            .iter()
            .try_fold(1i64, |n, &d| n.checked_mul(d))
            .unwrap_or(i64::MAX);
        if keys.is_empty() || size > (1i64 << 20).max(64 * keys.len() as i64) {
            return TileMap::Hash(keys.iter().enumerate().map(|(i, &k)| (k, i)).collect());
        }
        let mut at = vec![u32::MAX; size as usize];
        for (i, k) in keys.iter().enumerate() {
            let c = [0, 1, 2].map(|a| k[a] - lo[a]);
            at[((c[0] * dims[1] + c[1]) * dims[2] + c[2]) as usize] = i as u32;
        }
        TileMap::Table { lo, dims, at }
    }

    #[inline]
    fn get(&self, k: [i64; 3]) -> Option<usize> {
        match self {
            TileMap::Table { lo, dims, at } => {
                let c = [0, 1, 2].map(|a| k[a].wrapping_sub(lo[a]));
                if (0..3).any(|a| c[a] < 0 || c[a] >= dims[a]) {
                    return None;
                }
                let i = at[((c[0] * dims[1] + c[1]) * dims[2] + c[2]) as usize];
                (i != u32::MAX).then_some(i as usize)
            }
            TileMap::Hash(m) => m.get(&k).copied(),
        }
    }
}

/// Sparse 8 x 8 x 8 vertex tiles of a distance correction; 0 outside them.
#[derive(Clone)]
pub struct Band {
    cell: f64,
    op: BandOp,
    at: TileMap,
    v: Vec<f64>,
    /// Where a min or max stops, on the same grid.
    ends: Option<Box<Band>>,
}

impl Band {
    pub fn parse(v: &Value) -> Result<Band, String> {
        let (keys, vals) = (rows::<3>(v, "keys")?, nums(v, "vals")?);
        let cell = num(v, "cell")?;
        if vals.len() != keys.len() * TILE * TILE * TILE || cell.is_nan() || cell <= 0.0 {
            return Err("sdf program: a band's tiles do not fit its keys".into());
        }
        let keys: Vec<[i64; 3]> = keys.iter().map(|k| k.map(|x| x as i64)).collect();
        let at = TileMap::new(&keys);
        let op = match v.get("op").and_then(Value::as_str).unwrap_or("add") {
            "add" => BandOp::Add,
            "min" => BandOp::Min,
            "max" => BandOp::Max,
            "set" => BandOp::Set,
            _ => return Err("sdf program: a band's op is add, min, max or set".into()),
        };
        Ok(Band {
            cell,
            op,
            at,
            v: vals,
            ends: match v.get("ends") {
                Some(e) => Some(Box::new(Band::parse(e)?)),
                None => None,
            },
        })
    }

    /// The child's distance d at p joined with the tiles' (the field core's ``band.join``).
    pub fn apply(&self, d: f64, p: V3) -> f64 {
        let mut s = self.sample(p);
        if let (Some(v), Some(e)) = (s, self.ends.as_ref().and_then(|e| e.sample(p))) {
            s = Some(if matches!(self.op, BandOp::Min) {
                v.max(e)
            } else {
                v.min(e)
            });
        }
        match (s, self.op) {
            (None, _) => d,
            (Some(s), BandOp::Add) => d + s,
            (Some(s), BandOp::Min) => d.min(s),
            (Some(s), BandOp::Max) => d.max(s),
            (Some(s), BandOp::Set) => s,
        }
    }

    fn sample(&self, p: V3) -> Option<f64> {
        const SPAN: f64 = (TILE - 1) as f64;
        let g = p.map(|x| x / self.cell);
        let t = g.map(|x| (x / SPAN).floor());
        let i = self.at.get(t.map(|x| x as i64))?;
        let l = [0, 1, 2].map(|k| g[k] - t[k] * SPAN);
        let c = l.map(|x| x.floor().clamp(0.0, SPAN - 1.0));
        let f = [0, 1, 2].map(|k| l[k] - c[k]);
        let o =
            i * TILE * TILE * TILE + (c[0] as usize * TILE + c[1] as usize) * TILE + c[2] as usize;
        let edge = |dy: usize, dz: usize| {
            let a = o + dy * TILE + dz;
            self.v[a] * (1.0 - f[0]) + self.v[a + TILE * TILE] * f[0]
        };
        Some(
            (edge(0, 0) * (1.0 - f[1]) + edge(1, 0) * f[1]) * (1.0 - f[2])
                + (edge(0, 1) * (1.0 - f[1]) + edge(1, 1) * f[1]) * f[2],
        )
    }
}

// -- NURBS surfaces -------------------------------------------------------------------------------------------------

const MAX_ORDER: usize = 6;
const STARTS: usize = 4;
const NEAR: usize = 48;
const STEPS: usize = 40;

#[derive(Clone)]
pub struct Nurbs {
    h: Vec<[f64; 4]>, // homogeneous points, v fastest
    n: [usize; 2],
    k: [usize; 2],
    u: [Vec<f64>; 2],
    last: [usize; 2], // the last knot span with any length
    lo: [f64; 2],
    hi: [f64; 2],
    wrap: [bool; 2],
    step: [f64; 2],
    uv: Vec<[f64; 2]>,
    tree: Kd,
    solid: bool,
    out: f64,
    half: f64,
}

/// The basis functions of one order that are not zero at t, for each derivative up to 2.
fn basis(u: &[f64], order: usize, t: f64, span: usize) -> [[f64; MAX_ORDER]; 3] {
    // low[d]: the d-th derivatives of the order below
    let mut cur = [[0.0; MAX_ORDER]; 3];
    cur[0][0] = 1.0;
    for k in 2..=order {
        let p = k - 1;
        let low = cur;
        cur = [[0.0; MAX_ORDER]; 3];
        for j in 0..p {
            let i = span + 1 + j - p;
            let (a, b) = (u[i], u[i + p]);
            if b <= a {
                continue;
            }
            let w = low[0][j] / (b - a);
            cur[0][j] += (b - t) * w;
            cur[0][j + 1] += (t - a) * w;
            for d in 1..3 {
                let w = low[d - 1][j] / (b - a) * p as f64;
                cur[d][j] -= w;
                cur[d][j + 1] += w;
            }
        }
    }
    cur
}

/// The second derivatives [a, b, c] with every downward curvature turned up (nurbs.py `_uphill`), so a step from
/// them always goes down and leaves a saddle or a ridge fast.
fn uphill([a, b, c]: V3, uu: f64, vv: f64) -> V3 {
    let ridge = 1e-9 * (uu + vv) + 1e-300;
    let (su, sv) = ((uu + ridge).sqrt(), (vv + ridge).sqrt());
    let (x, y, z) = (a / (su * su), b / (su * sv), c / (sv * sv));
    let (m, h) = (0.5 * (x + z), (0.5 * (x - z)).hypot(y));
    let (mut p, mut q) = (1.0, 0.0);
    if m - h <= 1e-9 {
        let (hi, lo) = ((m + h).abs().max(1e-9), (m - h).abs().max(1e-9));
        p = if h > 0.0 { (hi - lo) / (2.0 * h) } else { 0.0 };
        q = if h > 0.0 { hi - p * (m + h) } else { hi };
    }
    [
        (p * x + q) * su * su,
        p * y * su * sv,
        (p * z + q) * sv * sv,
    ]
}

impl Nurbs {
    pub fn parse(v: &Value) -> Result<Nurbs, String> {
        let h = rows::<4>(v, "h")?;
        let n = [int(v, "nu")?, int(v, "nv")?];
        let k = [int(v, "ku")?, int(v, "kv")?];
        let u = [nums(v, "uu")?, nums(v, "uv")?];
        let uv = rows::<2>(v, "start_uv")?;
        let starts = rows::<3>(v, "starts")?;
        if n[0].checked_mul(n[1]) != Some(h.len()) || uv.len() != starts.len() || uv.is_empty() {
            return Err("sdf program: a NURBS surface's lists do not fit together".into());
        }
        let mut last = [0; 2];
        for a in 0..2 {
            if !(2..=MAX_ORDER).contains(&k[a])
                || k[a] > n[a]
                || u[a].len() != n[a] + k[a]
                || u[a].windows(2).any(|w| w[1] < w[0])
            {
                return Err("sdf program: bad NURBS order or knots".into());
            }
            let end = u[a][n[a]];
            last[a] = u[a].partition_point(|x| *x < end).max(k[a]) - 1;
        }
        Ok(Nurbs {
            h,
            n,
            k,
            u,
            last,
            lo: one::<2>(v, "lo")?,
            hi: one::<2>(v, "hi")?,
            wrap: one::<2>(v, "wrap")?.map(|x| x != 0.0),
            step: one::<2>(v, "step")?,
            uv,
            tree: Kd::new(starts),
            solid: flag(v, "solid"),
            out: num(v, "out")?,
            half: num(v, "half")?,
        })
    }

    /// S, Su, Sv, Suu, Suv, Svv at (u, v).
    fn at(&self, t: [f64; 2]) -> [V3; 6] {
        let span = [0, 1].map(|a| {
            let s = self.u[a].partition_point(|x| *x <= t[a]);
            s.saturating_sub(1).clamp(self.k[a] - 1, self.last[a])
        });
        let b = [0, 1].map(|a| basis(&self.u[a], self.k[a], t[a], span[a]));
        const D: [[usize; 2]; 6] = [[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]];
        let mut sum = [[0.0; 4]; 6];
        let (i0, j0) = (span[0] + 1 - self.k[0], span[1] + 1 - self.k[1]);
        for i in 0..self.k[0] {
            let mut row = [[0.0; 4]; 3]; // the v sums of this row, per v derivative
            for j in 0..self.k[1] {
                let c = &self.h[(i0 + i) * self.n[1] + j0 + j];
                for (r, bv) in row.iter_mut().zip(&b[1]) {
                    for (x, y) in r.iter_mut().zip(c) {
                        *x += bv[j] * y;
                    }
                }
            }
            for (s, d) in sum.iter_mut().zip(D) {
                let w = b[0][d[0]][i];
                for (x, y) in s.iter_mut().zip(&row[d[1]]) {
                    *x += w * y;
                }
            }
        }
        let w = sum[0][3];
        let s = [0, 1, 2].map(|c| sum[0][c] / w);
        let su = [0, 1, 2].map(|c| (sum[1][c] - sum[1][3] * s[c]) / w);
        let sv = [0, 1, 2].map(|c| (sum[2][c] - sum[2][3] * s[c]) / w);
        let suu = [0, 1, 2].map(|c| (sum[3][c] - 2.0 * sum[1][3] * su[c] - sum[3][3] * s[c]) / w);
        let suv = [0, 1, 2]
            .map(|c| (sum[4][c] - sum[1][3] * sv[c] - sum[2][3] * su[c] - sum[4][3] * s[c]) / w);
        let svv = [0, 1, 2].map(|c| (sum[5][c] - 2.0 * sum[2][3] * sv[c] - sum[5][3] * s[c]) / w);
        [s, su, sv, suu, suv, svv]
    }

    fn hold(&self, t: [f64; 2]) -> [f64; 2] {
        [0, 1].map(|a| {
            if self.wrap[a] {
                self.lo[a] + (t[a] - self.lo[a]).rem_euclid(self.hi[a] - self.lo[a])
            } else {
                t[a].clamp(self.lo[a], self.hi[a])
            }
        })
    }

    fn newton(&self, p: V3, start: [f64; 2]) -> (f64, [f64; 2]) {
        let (mut cur, mut d2) = (start, f64::INFINITY);
        let (mut tried, mut mv, mut lam) = (start, [0.0; 2], 1.0);
        for it in 0..STEPS {
            let [s, su, sv, suu, suv, svv] = self.at(tried);
            let r = sub(s, p);
            let e = dot(r, r);
            if e <= d2 {
                (cur, d2, lam) = (tried, e, 1.0);
                let g = [dot(r, su), dot(r, sv)];
                let (uu, uv, vv) = (dot(su, su), dot(su, sv), dot(sv, sv));
                let hess = [uu + dot(r, suu), uv + dot(r, suv), vv + dot(r, svv)];
                let [a, b, c] = uphill(hess, uu, vv);
                let stop = [0, 1].map(|k| {
                    !self.wrap[k]
                        && ((tried[k] <= self.lo[k] && g[k] > 0.0)
                            || (tried[k] >= self.hi[k] && g[k] < 0.0))
                });
                let det = a * c - b * b;
                let mut st = [-(c * g[0] - b * g[1]) / det, -(a * g[1] - b * g[0]) / det];
                if stop[1] {
                    st = [-g[0] / a, 0.0];
                }
                if stop[0] {
                    st = [0.0, if stop[1] { 0.0 } else { -g[1] / c }];
                }
                mv = [0, 1].map(|k| st[k].clamp(-2.0 * self.step[k], 2.0 * self.step[k]));
            } else {
                lam *= 0.25;
            }
            if it > 0 && (0..2).all(|k| (lam * mv[k]).abs() <= 1e-14 * (self.hi[k] - self.lo[k])) {
                break;
            }
            tried = self.hold([cur[0] + lam * mv[0], cur[1] + lam * mv[1]]);
        }
        (d2, cur)
    }

    pub fn distance(&self, p: V3) -> f64 {
        let mut near = Vec::with_capacity(NEAR + 1);
        self.tree.nearest(p, NEAR.min(self.uv.len()), &mut near);
        let (mut d2, mut at) = (f64::INFINITY, [0.0; 2]);
        let mut used: Vec<[f64; 2]> = Vec::with_capacity(STARTS);
        for (_, i) in &near {
            let t = self.uv[*i as usize];
            // the nearest sample, then the nearest that lie apart from those already started from
            let apart = used.iter().all(|s| {
                (0..2).any(|a| {
                    let mut g = (t[a] - s[a]).abs();
                    if self.wrap[a] {
                        g = g.min(self.hi[a] - self.lo[a] - g);
                    }
                    g > 2.5 * self.step[a]
                })
            });
            if !apart {
                continue;
            }
            used.push(t);
            let (d, t) = self.newton(p, t);
            if d < d2 {
                (d2, at) = (d, t);
            }
            if used.len() == STARTS {
                break;
            }
        }
        let mut d = d2.sqrt();
        if self.solid {
            let mut n = [0.0; 3];
            for su in [-1e-5, 1e-5] {
                for sv in [-1e-5, 1e-5] {
                    let t = self.hold([
                        at[0] + su * (self.hi[0] - self.lo[0]),
                        at[1] + sv * (self.hi[1] - self.lo[1]),
                    ]);
                    let s = self.at(t);
                    let c = cross(s[1], s[2]);
                    let l = len(c);
                    if l > 0.0 {
                        n = [0, 1, 2].map(|k| n[k] + c[k] / l);
                    }
                }
            }
            if dot(sub(p, self.at(at)[0]), n) * self.out < 0.0 {
                d = -d;
            }
        }
        d - self.half
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_points_are_the_nearest() {
        let p: Vec<V3> = (0..500)
            .map(|i| {
                let t = i as f64;
                [(t * 0.7).sin(), (t * 1.3).cos(), (t * 0.11).sin()]
            })
            .collect();
        let kd = Kd::new(p.clone());
        let mut out = Vec::new();
        for i in 0..40 {
            let q = [i as f64 * 0.05 - 1.0, 0.1, -0.2];
            kd.nearest(q, 5, &mut out);
            let mut all: Vec<(f64, u32)> = p
                .iter()
                .enumerate()
                .map(|(i, x)| (dot(sub(*x, q), sub(*x, q)), i as u32))
                .collect();
            all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            assert_eq!(out, all[..5]);
        }
    }

    #[test]
    fn bad_nodes_are_errors() {
        let v = serde_json::json!({"p": [0, 0, 0], "l": []});
        assert!(Sweep::parse(&v).is_err());
        assert!(Weld::parse(&v).is_err());
        assert!(Nurbs::parse(&v).is_err());
        assert!(Deform::parse(&serde_json::json!({"op": "bend", "axis": 7})).is_err());
    }
}
