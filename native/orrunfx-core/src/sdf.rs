// SPDX-License-Identifier: GPL-3.0-or-later
//! Field recipes (orrunfx.fields.core.recipe) evaluated natively: the primitive SDF tree the brick build samples.
//!
//! Python compiles a recipe into a flat program (orrunfx/unified/sdf_native.py `compile_model`): one JSON
//! node per recipe node, children by index, transforms as the recipe's own rotation matrices, and the
//! culling margins and boxes the recipe would compute. This module evaluates it the way the recipe's numpy
//! code does, batch for batch: a boolean evaluates a child only on the points its culling keeps, and its
//! culling switches on at 256 points of the subset it was handed, so the culled values (bounds of the right
//! sign deep inside or far away) are the recipe's too. Shapes then run per point in parallel.
//!
//! Twin tier: "within rounding" (docs/NATIVE_CORE.md). The recipe rotates points with a BLAS matmul and
//! sums squares with einsum, whose order and fused multiply-adds depend on the CPU, so no fixed order can
//! give its bits on every machine. Here every sum is ((a + b) + c), never fused.

use std::sync::Arc;

use rayon::prelude::*;
use serde_json::Value;

use crate::mesh::Mesh;
use crate::warp::{Band, Deform, Nurbs, Sweep, Weld};

/// Below this many points a parallel loop costs more than it saves.
const PAR_MIN: usize = 8_192;
/// The recipe culls children only for batches of at least this many points.
const CULL_MIN: usize = 256;
/// Points in one run of a big evaluation: well over CULL_MIN, so that far parts are skipped as in one piece.
const RUN: usize = 4_096;
const SQRT_HALF: f64 = std::f64::consts::FRAC_1_SQRT_2;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Blend {
    Sharp,
    Smooth,
    Round,
    Chamfer,
    Columns(u32),
    Stairs(u32),
    Pipe,
    Engrave,
    Groove,
    Tongue,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum BoolOp {
    Union,
    Intersect,
    Subtract,
}

#[derive(Clone, Debug)]
pub struct Xf {
    t: [f64; 3],
    r: Option<[[f64; 3]; 3]>,
    s: f64,
}

#[derive(Clone)]
pub enum Shape {
    /// a welded triangle mesh (mesh.rs), given beside the program
    Mesh(Arc<Mesh>),
    Sweep(std::boxed::Box<Sweep>),
    Nurbs(Box<Nurbs>),
    Box {
        half: [f64; 3],
        r: f64,
        /// r bevels the edges instead of rounding them.
        flat: bool,
    },
    Sphere {
        radius: f64,
    },
    Cylinder {
        radius: f64,
        height: f64,
        r: f64,
        flat: bool,
    },
    Torus {
        major: f64,
        minor: f64,
    },
    Capsule {
        a: [f64; 3],
        ba: [f64; 3],
        bb: f64,
        radius: f64,
    },
    Cone {
        r1: f64,
        r2: f64,
        h: f64,
        k1: [f64; 2],
        k2: [f64; 2],
        k2k2: f64,
    },
    Halfspace {
        n: [f64; 3],
        offset: f64,
    },
    Extrude {
        verts: Vec<[f64; 2]>,
        depth: f64,
        r: f64,
    },
    Revolve {
        verts: Vec<[f64; 2]>,
    },
    Polyline {
        a: Vec<[f64; 3]>,
        ab: Vec<[f64; 3]>,
        ll: Vec<f64>,
        radius: f64,
    },
    Lattice {
        pattern: u8,
        cell: f64,
        thickness: f64,
    },
}

#[derive(Clone)]
pub enum Node {
    Shape(Shape),
    Bool {
        op: BoolOp,
        blend: Blend,
        r: f64,
        kids: Vec<usize>,
        margin: f64,
        /// padded boxes of kids[1..] when the recipe's box culler applies (subtract with 3+ children)
        boxes: Option<Vec<([f64; 3], [f64; 3])>>,
    },
    Morph {
        a: usize,
        b: usize,
        t: f64,
        shift: f64,
    },
    Groove {
        a: usize,
        b: usize,
        depth: f64,
        width: f64,
    },
    Shell {
        child: usize,
        half: f64,
    },
    Offset {
        child: usize,
        amount: f64,
    },
    Displace {
        child: usize,
        amplitude: f64,
        scale: f64,
        pattern: u8,
    },
    Mirror {
        child: usize,
        axis: usize,
    },
    Array {
        child: usize,
        steps: Vec<[f64; 3]>,
    },
    Radial {
        child: usize,
        mats: Vec<[[f64; 3]; 3]>,
    },
    Deform {
        child: usize,
        warp: Box<Deform>,
    },
    Band {
        child: usize,
        band: Box<Band>,
    },
    Weld {
        a: usize,
        b: usize,
        bead: Box<Weld>,
    },
}

#[derive(Clone)]
pub struct Program {
    nodes: Vec<(Node, Option<Xf>)>,
    root: usize,
}

fn err(s: impl Into<String>) -> String {
    s.into()
}

fn f(v: &Value, k: &str) -> Result<f64, String> {
    v.get(k)
        .and_then(Value::as_f64)
        .ok_or_else(|| err(format!("sdf program: missing number {k:?}")))
}

fn fv<const N: usize>(v: &Value) -> Result<[f64; N], String> {
    let a = v
        .as_array()
        .ok_or_else(|| err("sdf program: expected a list"))?;
    if a.len() != N {
        return Err(err(format!("sdf program: expected {N} numbers")));
    }
    let mut out = [0.0; N];
    for (o, x) in out.iter_mut().zip(a) {
        *o = x
            .as_f64()
            .ok_or_else(|| err("sdf program: expected a number"))?;
    }
    Ok(out)
}

fn list<T>(
    v: &Value,
    k: &str,
    each: impl Fn(&Value) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    v.get(k)
        .and_then(Value::as_array)
        .ok_or_else(|| err(format!("sdf program: missing list {k:?}")))?
        .iter()
        .map(each)
        .collect()
}

fn mat(v: &Value) -> Result<[[f64; 3]; 3], String> {
    let a = v
        .as_array()
        .ok_or_else(|| err("sdf program: expected a 3x3 matrix"))?;
    if a.len() != 3 {
        return Err(err("sdf program: expected a 3x3 matrix"));
    }
    Ok([fv::<3>(&a[0])?, fv::<3>(&a[1])?, fv::<3>(&a[2])?])
}

fn idx(v: &Value, k: &str, n: usize) -> Result<usize, String> {
    let i = v
        .get(k)
        .and_then(Value::as_u64)
        .ok_or_else(|| err(format!("sdf program: missing index {k:?}")))? as usize;
    if i >= n {
        return Err(err("sdf program: child index out of range"));
    }
    Ok(i)
}

fn blend(s: Option<&str>, steps: u32) -> Result<Blend, String> {
    Ok(match s.unwrap_or("sharp") {
        "sharp" => Blend::Sharp,
        "smooth" => Blend::Smooth,
        "round" => Blend::Round,
        "chamfer" => Blend::Chamfer,
        "columns" => Blend::Columns(steps.max(1)),
        "stairs" => Blend::Stairs(steps.max(1)),
        "pipe" => Blend::Pipe,
        "engrave" => Blend::Engrave,
        "groove" => Blend::Groove,
        "tongue" => Blend::Tongue,
        b => return Err(err(format!("sdf program: unknown blend {b:?}"))),
    })
}

fn pattern(s: &str) -> Result<u8, String> {
    Ok(match s {
        "knurl" => 0,
        "ripples" => 1,
        "bumps" => 2,
        "gyroid" => 3,
        "schwarz_p" => 4,
        "cubic" => 5,
        p => return Err(err(format!("sdf program: unknown pattern {p:?}"))),
    })
}

/// Whether a box's or cylinder's edges are bevelled flat instead of rounded.
fn flat(n: &Value) -> bool {
    n.get("flat").and_then(Value::as_bool).unwrap_or(false)
}

impl Program {
    /// Parse the JSON program `orrunfx.unified.sdf_native.compile_model` writes. Children come before their
    /// parents, so a program can't loop.
    pub fn parse(text: &str, meshes: &[Arc<Mesh>]) -> Result<Program, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| err(format!("sdf program: {e}")))?;
        let arr = v
            .get("nodes")
            .and_then(Value::as_array)
            .ok_or_else(|| err("sdf program: no nodes"))?;
        let mut nodes = Vec::with_capacity(arr.len());
        for (i, n) in arr.iter().enumerate() {
            let kind = n.get("kind").and_then(Value::as_str).unwrap_or("");
            let xf = match n.get("xf") {
                Some(x) if !x.is_null() => Some(Xf {
                    t: fv::<3>(x.get("t").ok_or_else(|| err("sdf program: xf.t"))?)?,
                    r: match x.get("r") {
                        Some(r) if !r.is_null() => Some(mat(r)?),
                        _ => None,
                    },
                    s: f(x, "s")?,
                }),
                _ => None,
            };
            let node = match kind {
                "box" => Node::Shape(Shape::Box {
                    half: fv::<3>(&n["half"])?,
                    r: f(n, "r")?,
                    flat: flat(n),
                }),
                "sphere" => Node::Shape(Shape::Sphere {
                    radius: f(n, "radius")?,
                }),
                "mesh" => {
                    let k = n
                        .get("mesh")
                        .and_then(Value::as_u64)
                        .ok_or_else(|| err("sdf program: mesh index"))?;
                    let m = meshes
                        .get(k as usize)
                        .ok_or_else(|| err("sdf program: no such mesh"))?;
                    Node::Shape(Shape::Mesh(Arc::clone(m)))
                }
                "cylinder" => Node::Shape(Shape::Cylinder {
                    radius: f(n, "radius")?,
                    height: f(n, "height")?,
                    r: f(n, "r")?,
                    flat: flat(n),
                }),
                "torus" => Node::Shape(Shape::Torus {
                    major: f(n, "major")?,
                    minor: f(n, "minor")?,
                }),
                "capsule" => {
                    let a = fv::<3>(&n["a"])?;
                    let b = fv::<3>(&n["b"])?;
                    let ba = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                    let bb = ((ba[0] * ba[0] + ba[1] * ba[1]) + ba[2] * ba[2]).max(1e-18);
                    Node::Shape(Shape::Capsule {
                        a,
                        ba,
                        bb,
                        radius: f(n, "radius")?,
                    })
                }
                "cone" => {
                    let r1 = f(n, "radius1")?;
                    let r2 = f(n, "radius2")?;
                    let h = 0.5 * f(n, "height")?;
                    let k1 = [r2, h];
                    let k2 = [r2 - r1, 2.0 * h];
                    Node::Shape(Shape::Cone {
                        r1,
                        r2,
                        h,
                        k1,
                        k2,
                        k2k2: k2[0] * k2[0] + k2[1] * k2[1],
                    })
                }
                "halfspace" => Node::Shape(Shape::Halfspace {
                    n: fv::<3>(&n["n"])?,
                    offset: f(n, "offset")?,
                }),
                "extrude" => Node::Shape(Shape::Extrude {
                    verts: list(n, "points", fv::<2>)?,
                    depth: f(n, "depth")?,
                    r: f(n, "r")?,
                }),
                "revolve" => Node::Shape(Shape::Revolve {
                    verts: list(n, "points", fv::<2>)?,
                }),
                "polyline" => {
                    let mut v = list(n, "points", fv::<3>)?;
                    if n.get("closed").and_then(Value::as_bool).unwrap_or(false) && !v.is_empty() {
                        v.push(v[0]);
                    }
                    if v.len() < 2 {
                        return Err(err("sdf program: a polyline needs 2 points"));
                    }
                    let a: Vec<[f64; 3]> = v[..v.len() - 1].to_vec();
                    let ab: Vec<[f64; 3]> = v
                        .windows(2)
                        .map(|w| [w[1][0] - w[0][0], w[1][1] - w[0][1], w[1][2] - w[0][2]])
                        .collect();
                    let ll = ab
                        .iter()
                        .map(|e| ((e[0] * e[0] + e[1] * e[1]) + e[2] * e[2]).max(1e-30))
                        .collect();
                    Node::Shape(Shape::Polyline {
                        a,
                        ab,
                        ll,
                        radius: f(n, "radius")?,
                    })
                }
                "lattice" => Node::Shape(Shape::Lattice {
                    pattern: pattern(n.get("pattern").and_then(Value::as_str).unwrap_or("gyroid"))?,
                    cell: f(n, "cell")?,
                    thickness: f(n, "thickness")?,
                }),
                "union" | "intersect" | "subtract" => {
                    let kids = list(n, "children", |c| {
                        let j = c.as_u64().ok_or_else(|| err("sdf program: child index"))? as usize;
                        if j >= i {
                            return Err(err("sdf program: children must come first"));
                        }
                        Ok(j)
                    })?;
                    if kids.is_empty() {
                        return Err(err("sdf program: a boolean needs children"));
                    }
                    let boxes = match n.get("boxes") {
                        Some(b) if !b.is_null() => Some(list(n, "boxes", |x| {
                            let a = x.as_array().ok_or_else(|| err("sdf program: box"))?;
                            if a.len() != 2 {
                                return Err(err("sdf program: box"));
                            }
                            Ok((fv::<3>(&a[0])?, fv::<3>(&a[1])?))
                        })?),
                        _ => None,
                    };
                    if let Some(b) = &boxes {
                        if b.len() + 1 != kids.len() {
                            return Err(err("sdf program: one box per cutter"));
                        }
                    }
                    Node::Bool {
                        op: match kind {
                            "union" => BoolOp::Union,
                            "intersect" => BoolOp::Intersect,
                            _ => BoolOp::Subtract,
                        },
                        blend: blend(
                            n.get("blend").and_then(Value::as_str),
                            n.get("steps").and_then(Value::as_u64).unwrap_or(4).min(64) as u32,
                        )?,
                        r: f(n, "radius")?,
                        kids,
                        margin: f(n, "margin")?,
                        boxes,
                    }
                }
                "sweep" => Node::Shape(Shape::Sweep(Box::new(Sweep::parse(n)?))),
                "nurbs" => Node::Shape(Shape::Nurbs(Box::new(Nurbs::parse(n)?))),
                "deform" => Node::Deform {
                    child: idx(n, "child", i)?,
                    warp: Box::new(Deform::parse(n)?),
                },
                "band" => Node::Band {
                    child: idx(n, "child", i)?,
                    band: Box::new(Band::parse(n)?),
                },
                "weld" => Node::Weld {
                    a: idx(n, "a", i)?,
                    b: idx(n, "b", i)?,
                    bead: Box::new(Weld::parse(n)?),
                },
                "morph" | "groove" => {
                    let k = list(n, "children", |c| {
                        c.as_u64().map(|x| x as usize).ok_or_else(|| err("child"))
                    })?;
                    if k.len() != 2 || k[0] >= i || k[1] >= i {
                        return Err(err("sdf program: morph and groove take 2 earlier children"));
                    }
                    if kind == "morph" {
                        Node::Morph {
                            a: k[0],
                            b: k[1],
                            t: f(n, "amount")?,
                            shift: f(n, "shift")?,
                        }
                    } else {
                        Node::Groove {
                            a: k[0],
                            b: k[1],
                            depth: f(n, "depth")?,
                            width: f(n, "width")?,
                        }
                    }
                }
                "shell" => Node::Shell {
                    child: idx(n, "child", i)?,
                    half: f(n, "half")?,
                },
                "offset" => Node::Offset {
                    child: idx(n, "child", i)?,
                    amount: f(n, "amount")?,
                },
                "displace" => Node::Displace {
                    child: idx(n, "child", i)?,
                    amplitude: f(n, "amplitude")?,
                    scale: f(n, "scale")?,
                    pattern: pattern(n.get("pattern").and_then(Value::as_str).unwrap_or("bumps"))?,
                },
                "mirror" => {
                    let axis = n.get("axis").and_then(Value::as_u64).unwrap_or(0) as usize;
                    if axis > 2 {
                        return Err(err("sdf program: mirror axis"));
                    }
                    Node::Mirror {
                        child: idx(n, "child", i)?,
                        axis,
                    }
                }
                "array" => Node::Array {
                    child: idx(n, "child", i)?,
                    steps: list(n, "steps", fv::<3>)?,
                },
                "radial" => Node::Radial {
                    child: idx(n, "child", i)?,
                    mats: list(n, "mats", mat)?,
                },
                k => return Err(err(format!("sdf program: unknown kind {k:?}"))),
            };
            nodes.push((node, xf));
        }
        if nodes.is_empty() {
            return Err(err("sdf program: no nodes"));
        }
        let root = match v.get("root").and_then(Value::as_u64) {
            Some(r) if (r as usize) < nodes.len() => r as usize,
            _ => return Err(err("sdf program: bad root")),
        };
        Ok(Program { nodes, root })
    }

    /// Distances at `p` as the recipe gives them for one call with this batch.
    ///
    /// Many points are shared out over the processors in runs, each run through the whole recipe: a recipe of many
    /// small parts (a panel and its bolt holes) has few points left at each part, too few to share out there.
    pub fn eval(&self, p: &[[f64; 3]]) -> Vec<f64> {
        if p.len() < 2 * RUN {
            return self.node(self.root, p);
        }
        let mut out = vec![0.0; p.len()];
        out.par_chunks_mut(RUN)
            .zip(p.par_chunks(RUN))
            .for_each(|(o, q)| o.copy_from_slice(&self.node(self.root, q)));
        out
    }

    fn node(&self, i: usize, p: &[[f64; 3]]) -> Vec<f64> {
        let (n, xf) = &self.nodes[i];
        match (n, xf) {
            (Node::Shape(s), xf) => par_map(p, |q| {
                let (l, sc) = to_local(q, xf.as_ref());
                shape(s, &l) * sc
            }),
            (_, Some(x)) => {
                let q: Vec<[f64; 3]> = par_map(p, |q| to_local(q, Some(x)).0);
                let mut d = self.op(n, &q);
                let s = x.s;
                d.iter_mut().for_each(|v| *v *= s);
                d
            }
            (_, None) => self.op(n, p),
        }
    }

    fn op(&self, n: &Node, p: &[[f64; 3]]) -> Vec<f64> {
        match n {
            Node::Shape(_) => unreachable!(),
            Node::Bool {
                op,
                blend,
                r,
                kids,
                margin,
                boxes,
            } => {
                let mut cur = self.node(kids[0], p);
                let big = p.len() >= CULL_MIN;
                for (ci, &c) in kids[1..].iter().enumerate() {
                    if let (Some(bx), true) = (boxes, big) {
                        let (lo, hi) = bx[ci];
                        let near: Vec<bool> =
                            par_map(p, |q| (0..3).all(|k| q[k] >= lo[k] && q[k] <= hi[k]));
                        if !near.iter().all(|&x| x) {
                            for (v, &k) in cur.iter_mut().zip(&near) {
                                if !k {
                                    *v = v.max(-*margin);
                                }
                            }
                            self.combine_on(*op, *blend, *r, c, p, &mut cur, &near);
                            continue;
                        }
                    }
                    if big {
                        let live: Vec<bool> = cur
                            .iter()
                            .map(|&d| {
                                if *op == BoolOp::Union {
                                    d >= -*margin
                                } else {
                                    d <= *margin
                                }
                            })
                            .collect();
                        self.combine_on(*op, *blend, *r, c, p, &mut cur, &live);
                        continue;
                    }
                    let d2 = self.node(c, p);
                    for (a, b) in cur.iter_mut().zip(d2) {
                        *a = boolean(*op, *blend, *r, *a, b);
                    }
                }
                cur
            }
            Node::Morph { a, b, t, shift } => {
                let da = self.node(*a, p);
                let db = self.node(*b, p);
                da.iter()
                    .zip(db)
                    .map(|(&x, y)| ((1.0 - t) * x + t * y) - shift)
                    .collect()
            }
            Node::Groove { a, b, depth, width } => {
                let da = self.node(*a, p);
                let db = self.node(*b, p);
                da.iter()
                    .zip(db)
                    .map(|(&x, y)| x.max((x + depth).min(width - y.abs())))
                    .collect()
            }
            Node::Shell { child, half } => {
                let mut d = self.node(*child, p);
                d.iter_mut().for_each(|v| *v = v.abs() - half);
                d
            }
            Node::Offset { child, amount } => {
                let mut d = self.node(*child, p);
                d.iter_mut().for_each(|v| *v -= amount);
                d
            }
            Node::Displace {
                child,
                amplitude,
                scale,
                pattern,
            } => {
                let mut d = self.node(*child, p);
                let pt = par_map(p, |q| {
                    let s = [q[0] / scale, q[1] / scale, q[2] / scale];
                    displace(*pattern, &s)
                });
                for (v, w) in d.iter_mut().zip(pt) {
                    *v -= amplitude * w;
                }
                d
            }
            Node::Mirror { child, axis } => {
                let q: Vec<[f64; 3]> = par_map(p, |q| {
                    let mut o = *q;
                    o[*axis] = o[*axis].abs();
                    o
                });
                self.node(*child, &q)
            }
            Node::Array { child, steps } => {
                let mut best: Option<Vec<f64>> = None;
                for st in steps {
                    let q: Vec<[f64; 3]> =
                        par_map(p, |q| [q[0] - st[0], q[1] - st[1], q[2] - st[2]]);
                    let d = self.node(*child, &q);
                    best = Some(match best {
                        None => d,
                        Some(b) => b
                            .iter()
                            .zip(d)
                            .map(|(&x, y)| if y < x { y } else { x })
                            .collect(),
                    });
                }
                best.unwrap_or_else(|| vec![f64::INFINITY; p.len()])
            }
            Node::Deform { child, warp } => {
                if warp.displaces() {
                    let mut d = self.node(*child, p);
                    let out = |(v, q): (&mut f64, &[f64; 3])| *v = warp.displace(*q, *v);
                    if p.len() >= PAR_MIN {
                        d.par_iter_mut().zip(p).for_each(out);
                    } else {
                        d.iter_mut().zip(p).for_each(out);
                    }
                    return d;
                }
                let (q, by): (Vec<[f64; 3]>, Vec<f64>) =
                    par_map(p, |q| warp.inverse(*q)).into_iter().unzip();
                let mut d = self.node(*child, &q);
                d.iter_mut().zip(by).for_each(|(v, s)| *v /= s);
                d
            }
            Node::Band { child, band } => {
                let mut d = self.node(*child, p);
                let add = |(v, q): (&mut f64, &[f64; 3])| *v = band.apply(*v, *q);
                if p.len() >= PAR_MIN {
                    d.par_iter_mut().zip(p).for_each(add);
                } else {
                    d.iter_mut().zip(p).for_each(add);
                }
                d
            }
            Node::Weld { a, b, bead } => {
                let along = par_map(p, |q| bead.param(*q));
                let mut d: Vec<f64> = along.iter().map(|x| x.1).collect();
                let near: Vec<usize> = (0..p.len()).filter(|i| bead.near(d[*i])).collect();
                if near.is_empty() {
                    return d;
                }
                // each point with its six neighbours, for the parts' gradients
                let (h, m) = (bead.step(), near.len());
                let mut q = Vec::with_capacity(7 * m);
                for e in 0..7usize {
                    let s = if e < 4 { h } else { -h };
                    q.extend(near.iter().map(|i| {
                        let mut x = p[*i];
                        if e > 0 {
                            x[(e - 1) % 3] += s;
                        }
                        x
                    }));
                }
                let (da, db) = (self.node(*a, &q), self.node(*b, &q));
                for (j, i) in near.iter().enumerate() {
                    let at = |v: &[f64]| std::array::from_fn(|e| v[e * m + j]);
                    d[*i] = bead.bead(along[*i].0, d[*i], at(&da), at(&db));
                }
                d
            }
            Node::Radial { child, mats } => {
                let mut best: Option<Vec<f64>> = None;
                for m in mats {
                    // q = p @ m.T: row r of the result is p . m[r]
                    let q: Vec<[f64; 3]> = par_map(p, |q| {
                        let mut o = [0.0; 3];
                        for (r, v) in o.iter_mut().enumerate() {
                            *v = (q[0] * m[r][0] + q[1] * m[r][1]) + q[2] * m[r][2];
                        }
                        o
                    });
                    let d = self.node(*child, &q);
                    best = Some(match best {
                        None => d,
                        Some(b) => b
                            .iter()
                            .zip(d)
                            .map(|(&x, y)| if y < x { y } else { x })
                            .collect(),
                    });
                }
                best.unwrap_or_else(|| vec![f64::INFINITY; p.len()])
            }
        }
    }

    /// Combine child `c`, evaluated only on the points where `mask` holds, into `cur`.
    #[allow(clippy::too_many_arguments)]
    fn combine_on(
        &self,
        op: BoolOp,
        b: Blend,
        r: f64,
        c: usize,
        p: &[[f64; 3]],
        cur: &mut [f64],
        mask: &[bool],
    ) {
        let sel: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter(|(_, &k)| k)
            .map(|(j, _)| j)
            .collect();
        if sel.is_empty() {
            return;
        }
        if sel.len() == p.len() {
            let d2 = self.node(c, p);
            for (a, y) in cur.iter_mut().zip(d2) {
                *a = boolean(op, b, r, *a, y);
            }
            return;
        }
        let sub: Vec<[f64; 3]> = sel.iter().map(|&j| p[j]).collect();
        let d2 = self.node(c, &sub);
        for (&j, y) in sel.iter().zip(d2) {
            cur[j] = boolean(op, b, r, cur[j], y);
        }
    }
}

fn par_map<T: Send, F: Fn(&[f64; 3]) -> T + Sync + Send>(p: &[[f64; 3]], f: F) -> Vec<T> {
    if p.len() >= PAR_MIN {
        p.par_iter().with_min_len(PAR_MIN / 4).map(f).collect()
    } else {
        p.iter().map(f).collect()
    }
}

#[inline]
fn to_local(p: &[f64; 3], xf: Option<&Xf>) -> ([f64; 3], f64) {
    let Some(x) = xf else { return (*p, 1.0) };
    let q = [p[0] - x.t[0], p[1] - x.t[1], p[2] - x.t[2]];
    let q = match &x.r {
        // q @ R: column c of R
        Some(m) => {
            let mut o = [0.0; 3];
            for (c, v) in o.iter_mut().enumerate() {
                *v = (q[0] * m[0][c] + q[1] * m[1][c]) + q[2] * m[2][c];
            }
            o
        }
        None => q,
    };
    ([q[0] / x.s, q[1] / x.s, q[2] / x.s], x.s)
}

#[inline]
fn len3(v: [f64; 3]) -> f64 {
    ((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]).sqrt()
}

#[inline]
fn len2(a: f64, b: f64) -> f64 {
    (a * a + b * b).sqrt()
}

#[inline]
pub fn boolean(op: BoolOp, b: Blend, r: f64, a: f64, d2: f64) -> f64 {
    match op {
        BoolOp::Union => union(a, d2, b, r),
        BoolOp::Intersect => intersect(a, d2, b, r),
        BoolOp::Subtract => intersect(a, -d2, b, r),
    }
}

#[inline]
fn fmod(x: f64, m: f64) -> f64 {
    x - m * (x / m).floor()
}

/// hg_sdf fOpUnionStairs.
fn union_stairs(a: f64, b: f64, r: f64, n: u32) -> f64 {
    let s = r / n as f64;
    let u = b - r;
    a.min(b)
        .min(0.5 * (u + a + (fmod(u - a + s, 2.0 * s) - s).abs()))
}

/// hg_sdf fOpUnionColumns.
fn union_columns(a: f64, b: f64, r: f64, n: u32) -> f64 {
    if n < 2 {
        return union_stairs(a, b, r, 1);
    }
    let s2 = std::f64::consts::SQRT_2;
    let cr = r * s2 / ((n - 1) as f64 * 2.0 + s2);
    let px = (a + b) * SQRT_HALF - s2 / 2.0 * r + cr * s2;
    let mut py = (b - a) * SQRT_HALF;
    if n % 2 == 1 {
        py += cr;
    }
    py = fmod(py + cr, 2.0 * cr) - cr;
    let col = (len2(px, py) - cr).min(px) * SQRT_HALF; // scaled: 1-Lipschitz
    a.min(b).min(col.max(a.max(b) - r)) // clamped instead of hg_sdf's jump at a, b = r
}

/// hg_sdf fOpDifferenceColumns: a minus b.
fn diff_columns(a0: f64, b: f64, r: f64, n: u32) -> f64 {
    if n < 2 {
        return -union_stairs(-a0, b, r, 1);
    }
    let a = -a0;
    let s2 = std::f64::consts::SQRT_2;
    let cr = r * s2 / ((n - 1) as f64 * 2.0 + s2);
    let px = (a + b) * SQRT_HALF - s2 / 2.0 * r - cr * s2 / 2.0;
    let mut py = (b - a) * SQRT_HALF + cr;
    if n % 2 == 1 {
        py += cr;
    }
    py = fmod(py + cr, 2.0 * cr) - cr;
    let col = (-len2(px, py) + cr).max(px) * SQRT_HALF;
    -(a.min(b).min(col.max(a.max(b) - r)))
}

/// The guide-line seams: B's surface marks A (engrave, groove, tongue).
fn guide(a: f64, b: f64, bl: Blend, r: f64) -> f64 {
    match bl {
        Blend::Engrave => a.max((a + r - b.abs()) * 0.5), // 0.5 keeps it 1-Lipschitz
        Blend::Groove => a.max((a + r).min(r - b.abs())),
        _ => a.min((a - r).max(b.abs() - r)),
    }
}

#[inline]
fn union(a: f64, b: f64, bl: Blend, r: f64) -> f64 {
    if bl == Blend::Sharp || r <= 0.0 {
        return a.min(b);
    }
    match bl {
        Blend::Columns(n) => union_columns(a, b, r, n),
        Blend::Stairs(n) => union_stairs(a, b, r, n),
        Blend::Pipe => a.min(b).min(len2(a, b) - r),
        Blend::Engrave | Blend::Groove | Blend::Tongue => guide(a, b, bl, r),
        Blend::Smooth => {
            let h = (r - (a - b).abs()).max(0.0) / r;
            a.min(b) - h * h * r * 0.25
        }
        Blend::Round => r.max(a.min(b)) - len2((r - a).max(0.0), (r - b).max(0.0)),
        Blend::Chamfer => a.min(b).min((a - r + b) * SQRT_HALF),
        Blend::Sharp => unreachable!(),
    }
}

#[inline]
fn intersect(a: f64, b: f64, bl: Blend, r: f64) -> f64 {
    if bl == Blend::Sharp || r <= 0.0 {
        return a.max(b);
    }
    match bl {
        Blend::Columns(n) => diff_columns(a, -b, r, n),
        Blend::Stairs(n) => -union_stairs(-a, -b, r, n),
        Blend::Pipe => a.max(b).max(r - len2(a, b)),
        Blend::Engrave | Blend::Groove | Blend::Tongue => guide(a, b, bl, r),
        Blend::Smooth => {
            let h = (r - (a - b).abs()).max(0.0) / r;
            a.max(b) + h * h * r * 0.25
        }
        Blend::Round => (-r).min(a.max(b)) + len2((r + a).max(0.0), (r + b).max(0.0)),
        Blend::Chamfer => a.max(b).max((a + r + b) * SQRT_HALF),
        Blend::Sharp => unreachable!(),
    }
}

fn polygon2d(q: [f64; 2], v: &[[f64; 2]]) -> f64 {
    let w0 = [q[0] - v[0][0], q[1] - v[0][1]];
    let mut d = w0[0] * w0[0] + w0[1] * w0[1];
    let mut s = 1.0f64;
    let n = v.len();
    for i in 0..n {
        let a = v[i];
        let b = v[(i + n - 1) % n];
        let e = [b[0] - a[0], b[1] - a[1]];
        let w = [q[0] - a[0], q[1] - a[1]];
        let t = ((w[0] * e[0] + w[1] * e[1]) / (e[0] * e[0] + e[1] * e[1])).clamp(0.0, 1.0);
        let bb = [w[0] - t * e[0], w[1] - t * e[1]];
        d = d.min(bb[0] * bb[0] + bb[1] * bb[1]);
        let c1 = q[1] >= a[1];
        let c2 = q[1] < b[1];
        let c3 = e[0] * w[1] > e[1] * w[0];
        if (c1 && c2 && c3) || (!c1 && !c2 && !c3) {
            s = -s;
        }
    }
    s * d.sqrt()
}

fn shape(s: &Shape, p: &[f64; 3]) -> f64 {
    match s {
        Shape::Mesh(m) => m.distance(*p),
        Shape::Sweep(s) => s.distance(*p),
        Shape::Nurbs(s) => s.distance(*p),
        Shape::Box {
            half,
            r,
            flat: true,
        } if *r > 0.0 => {
            let q = [0, 1, 2].map(|a| p[a].abs() - half[a]);
            let cut = (q[0] + q[1]).max(q[1] + q[2]).max(q[0] + q[2]) + r;
            q[0].max(q[1])
                .max(q[2])
                .max(cut * std::f64::consts::FRAC_1_SQRT_2)
        }
        Shape::Box { half, r, .. } => {
            let q = [
                p[0].abs() - (half[0] - r),
                p[1].abs() - (half[1] - r),
                p[2].abs() - (half[2] - r),
            ];
            len3([q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)]) + q[0].max(q[1]).max(q[2]).min(0.0)
                - r
        }
        Shape::Sphere { radius } => len3(*p) - radius,
        Shape::Cylinder {
            radius,
            height,
            r,
            flat: true,
        } if *r > 0.0 => {
            let (a, b) = (len2(p[0], p[1]) - radius, p[2].abs() - 0.5 * height);
            a.max(b).max((a + b + r) * std::f64::consts::FRAC_1_SQRT_2)
        }
        Shape::Cylinder {
            radius, height, r, ..
        } => {
            let d = [
                len2(p[0], p[1]) - (radius - r),
                p[2].abs() - (0.5 * height - r),
            ];
            d[0].max(d[1]).min(0.0) + len2(d[0].max(0.0), d[1].max(0.0)) - r
        }
        Shape::Torus { major, minor } => len2(len2(p[0], p[1]) - major, p[2]) - minor,
        Shape::Capsule { a, ba, bb, radius } => {
            let pa = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
            let h = (((pa[0] * ba[0] + pa[1] * ba[1]) + pa[2] * ba[2]) / bb).clamp(0.0, 1.0);
            len3([pa[0] - h * ba[0], pa[1] - h * ba[1], pa[2] - h * ba[2]]) - radius
        }
        Shape::Cone {
            r1,
            r2,
            h,
            k1,
            k2,
            k2k2,
        } => {
            let q = [len2(p[0], p[1]), p[2]];
            let ca = [
                q[0] - q[0].min(if q[1] < 0.0 { *r1 } else { *r2 }),
                q[1].abs() - h,
            ];
            let t = (((k1[0] - q[0]) * k2[0] + (k1[1] - q[1]) * k2[1]) / k2k2).clamp(0.0, 1.0);
            let cb = [q[0] - k1[0] + t * k2[0], q[1] - k1[1] + t * k2[1]];
            let s = if cb[0] < 0.0 && ca[1] < 0.0 {
                -1.0
            } else {
                1.0
            };
            s * (ca[0] * ca[0] + ca[1] * ca[1])
                .min(cb[0] * cb[0] + cb[1] * cb[1])
                .sqrt()
        }
        Shape::Halfspace { n, offset } => ((p[0] * n[0] + p[1] * n[1]) + p[2] * n[2]) - offset,
        Shape::Extrude { verts, depth, r } => {
            let d2 = polygon2d([p[0], p[1]], verts);
            let w = [d2 + r, p[2].abs() - (0.5 * depth - r)];
            w[0].max(w[1]).min(0.0) + len2(w[0].max(0.0), w[1].max(0.0)) - r
        }
        Shape::Revolve { verts } => polygon2d([len2(p[0], p[1]), p[2]], verts),
        Shape::Polyline { a, ab, ll, radius } => {
            let mut best = f64::INFINITY;
            for ((a, e), l) in a.iter().zip(ab).zip(ll) {
                let pa = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
                let h = (((pa[0] * e[0] + pa[1] * e[1]) + pa[2] * e[2]) / l).clamp(0.0, 1.0);
                best = best.min(len3([pa[0] - h * e[0], pa[1] - h * e[1], pa[2] - h * e[2]]));
            }
            best - radius
        }
        Shape::Lattice {
            pattern,
            cell,
            thickness,
        } => {
            if *pattern == 5 {
                let m = |x: f64| {
                    let v = (x + 0.5 * cell).rem_euclid(*cell);
                    (v - 0.5 * cell).abs()
                };
                let q = [m(p[0]), m(p[1]), m(p[2])];
                return q[1].hypot(q[2]).min(q[0].hypot(q[2])).min(q[0].hypot(q[1]))
                    - 0.5 * thickness;
            }
            let k = 2.0 * std::f64::consts::PI / cell;
            let (x, y, z) = (p[0] * k, p[1] * k, p[2] * k);
            let (g, slope) = if *pattern == 3 {
                (
                    (x.sin() * y.cos() + y.sin() * z.cos()) + z.sin() * x.cos(),
                    1.5,
                )
            } else {
                ((x.cos() + y.cos()) + z.cos(), 1.6)
            };
            g.abs() / (slope * k) - 0.5 * thickness
        }
    }
}

fn displace(pattern: u8, q: &[f64; 3]) -> f64 {
    let tau = 2.0 * std::f64::consts::PI;
    match pattern {
        0 => {
            let a = (tau * (q[0] + q[2]) * 0.5).sin().abs();
            let b = (tau * (q[1] - q[2]) * 0.5).sin().abs();
            a.min(b) * 2.0 - 1.0
        }
        1 => (tau * q[2]).sin(),
        _ => (tau * q[0]).sin() * (tau * q[1]).sin() * (tau * q[2]).sin(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_minus_box_with_culling() {
        let prog = r#"{"root": 2, "nodes": [
            {"kind": "sphere", "radius": 1.0},
            {"kind": "box", "half": [0.2, 0.2, 2.0], "r": 0.0},
            {"kind": "subtract", "children": [0, 1], "blend": "sharp", "radius": 0.0, "margin": 0.05}
        ]}"#;
        let p = Program::parse(prog, &[]).unwrap();
        let pts: Vec<[f64; 3]> = (0..1000)
            .map(|i| [i as f64 / 500.0 - 1.0, 0.0, 0.0])
            .collect();
        let d = p.eval(&pts);
        // the bore: inside the box the field is positive (outside the solid)
        assert!(d[500] > 0.0);
        // in the solid, away from the bore and the sphere's skin
        assert!(d[200] < 0.0);
        // a tiny batch is evaluated without culling, a big one with it: both are right near the surface
        let small = p.eval(&pts[200..210]);
        assert!((small[0] - d[200]).abs() < 1e-12 || d[200] <= -0.05);
    }

    #[test]
    fn bad_programs_are_errors() {
        assert!(Program::parse("{}", &[]).is_err());
        assert!(Program::parse(r#"{"root": 0, "nodes": [{"kind": "union", "children": [0], "radius": 0, "margin": 0}]}"#, &[]).is_err());
        assert!(Program::parse(
            r#"{"root": 3, "nodes": [{"kind": "sphere", "radius": 1}]}"#,
            &[]
        )
        .is_err());
    }
}
