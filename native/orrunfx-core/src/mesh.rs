// SPDX-License-Identifier: GPL-3.0-or-later
//! Exact signed distance to a triangle mesh: a bounding volume hierarchy over the triangles, the closest point
//! by Ericson's region test, and the sign from the angle-weighted pseudonormal of the closest feature (face,
//! edge or vertex; Baerentzen and Aanaes 2005), so open or double-sided meshes take the sign of the side they
//! face. The mesh must be welded (one index per position: orrunfx.unified.meshsdf.weld), or seams of a UV
//! split read as open edges. numpy twin: orrunfx.unified.meshsdf.distance_np, same operations in the same
//! order (same bits, up to which of two equally near triangles is picked, which gives the same distance).

use std::collections::HashMap;
use std::sync::OnceLock;

const LEAF: usize = 4;
/// a ray this close past a triangle's edge (share of the triangle) still hits it, or rays slip between two of them
const SEAM: f64 = 1.0e-9;

#[derive(Clone, Copy)]
struct Node {
    lo: [f64; 3],
    hi: [f64; 3],
    /// leaf: first triangle in `order`; inner: index of the right child (the left is the next node)
    a: u32,
    /// leaf: triangle count; inner: 0
    n: u32,
}

struct Normals {
    /// unit face normals
    face: Vec<[f64; 3]>,
    /// pseudonormals per triangle edge (v0v1, v1v2, v2v0)
    edge: Vec<[[f64; 3]; 3]>,
    /// vertex pseudonormals
    vert: Vec<[f64; 3]>,
}

pub struct Mesh {
    pub(crate) v: Vec<[f64; 3]>,
    pub(crate) t: Vec<[u32; 3]>,
    /// worked out by the first query that needs a sign
    normals: OnceLock<Normals>,
    order: Vec<u32>,
    nodes: Vec<Node>,
}

#[inline]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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
#[inline]
fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn unit(a: [f64; 3]) -> [f64; 3] {
    let l = dot(a, a).sqrt();
    if l > 0.0 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0; 3]
    }
}

/// Feature of a triangle the closest point lies on: 0 face, 1..=3 edge k-1, 4..=6 vertex k-4.
#[inline]
pub fn closest(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> ([f64; 3], u8) {
    // Ericson, Real-Time Collision Detection 5.1.5
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, 4);
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, 5);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (add(a, scale(ab, v)), 1);
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, 6);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (add(a, scale(ac, w)), 3);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (add(b, scale(sub(c, b), w)), 2);
    }
    let denom = 1.0 / ((va + vb) + vc);
    let v = vb * denom;
    let w = vc * denom;
    (add(add(a, scale(ab, v)), scale(ac, w)), 0)
}

impl Mesh {
    pub fn new(v: Vec<[f64; 3]>, t: Vec<[u32; 3]>) -> Result<Mesh, String> {
        if t.is_empty() {
            return Err("mesh distance: no triangles".into());
        }
        let nv = v.len() as u32;
        if t.iter().any(|tri| tri.iter().any(|&i| i >= nv)) {
            return Err("mesh distance: a triangle refers to a missing point".into());
        }
        let mut m = Mesh {
            v,
            t,
            normals: OnceLock::new(),
            order: Vec::new(),
            nodes: Vec::new(),
        };
        m.build();
        Ok(m)
    }

    fn signs(&self) -> &Normals {
        self.normals.get_or_init(|| {
            let (v, t) = (&self.v, &self.t);
            let fnrm: Vec<[f64; 3]> = t
                .iter()
                .map(|x| {
                    unit(cross(
                        sub(v[x[1] as usize], v[x[0] as usize]),
                        sub(v[x[2] as usize], v[x[0] as usize]),
                    ))
                })
                .collect();
            // edge pseudonormal: the sum of the unit normals of the faces on that edge
            let mut esum: HashMap<(u32, u32), [f64; 3]> = HashMap::with_capacity(t.len() * 2);
            for (i, x) in t.iter().enumerate() {
                for k in 0..3 {
                    let (p, q) = (x[k], x[(k + 1) % 3]);
                    let key = (p.min(q), p.max(q));
                    let e = esum.entry(key).or_insert([0.0; 3]);
                    *e = add(*e, fnrm[i]);
                }
            }
            let enrm = t
                .iter()
                .map(|x| {
                    let mut o = [[0.0; 3]; 3];
                    for (k, e) in o.iter_mut().enumerate() {
                        let (p, q) = (x[k], x[(k + 1) % 3]);
                        *e = esum[&(p.min(q), p.max(q))];
                    }
                    o
                })
                .collect();
            // vertex pseudonormal: incident face normals weighted by the face's angle at the vertex
            let mut vnrm = vec![[0.0; 3]; v.len()];
            for (i, x) in t.iter().enumerate() {
                for k in 0..3 {
                    let o = v[x[k] as usize];
                    let e1 = unit(sub(v[x[(k + 1) % 3] as usize], o));
                    let e2 = unit(sub(v[x[(k + 2) % 3] as usize], o));
                    let ang = dot(e1, e2).clamp(-1.0, 1.0).acos();
                    vnrm[x[k] as usize] = add(vnrm[x[k] as usize], scale(fnrm[i], ang));
                }
            }
            Normals {
                face: fnrm,
                edge: enrm,
                vert: vnrm,
            }
        })
    }

    fn tri_box(&self, i: u32) -> ([f64; 3], [f64; 3]) {
        let x = self.t[i as usize];
        let (a, b, c) = (
            self.v[x[0] as usize],
            self.v[x[1] as usize],
            self.v[x[2] as usize],
        );
        let mut lo = a;
        let mut hi = a;
        for p in [b, c] {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        (lo, hi)
    }

    fn build(&mut self) {
        let n = self.t.len();
        self.order = (0..n as u32).collect();
        let boxes: Vec<([f64; 3], [f64; 3])> = (0..n as u32).map(|i| self.tri_box(i)).collect();
        let cent: Vec<[f64; 3]> = boxes
            .iter()
            .map(|(lo, hi)| {
                [
                    0.5 * (lo[0] + hi[0]),
                    0.5 * (lo[1] + hi[1]),
                    0.5 * (lo[2] + hi[2]),
                ]
            })
            .collect();
        self.nodes.reserve(2 * n / LEAF + 1);
        let mut order = std::mem::take(&mut self.order);
        self.split(&mut order, 0, &boxes, &cent);
        self.order = order;
    }

    fn split(
        &mut self,
        order: &mut [u32],
        first: usize,
        boxes: &[([f64; 3], [f64; 3])],
        cent: &[[f64; 3]],
    ) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut clo = [f64::INFINITY; 3];
        let mut chi = [f64::NEG_INFINITY; 3];
        for &i in order.iter() {
            let (a, b) = boxes[i as usize];
            let c = cent[i as usize];
            for k in 0..3 {
                lo[k] = lo[k].min(a[k]);
                hi[k] = hi[k].max(b[k]);
                clo[k] = clo[k].min(c[k]);
                chi[k] = chi[k].max(c[k]);
            }
        }
        let me = self.nodes.len();
        self.nodes.push(Node {
            lo,
            hi,
            a: first as u32,
            n: order.len() as u32,
        });
        if order.len() <= LEAF {
            return;
        }
        let ax = (0..3)
            .max_by(|&a, &b| {
                (chi[a] - clo[a])
                    .partial_cmp(&(chi[b] - clo[b]))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(0);
        if chi[ax] - clo[ax] <= 0.0 {
            return; // every centroid in one place: a leaf, however many
        }
        let mid = order.len() / 2;
        order.select_nth_unstable_by(mid, |&a, &b| {
            cent[a as usize][ax]
                .partial_cmp(&cent[b as usize][ax])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let (l, r) = order.split_at_mut(mid);
        self.split(l, first, boxes, cent);
        let right = self.nodes.len();
        self.split(r, first + mid, boxes, cent);
        self.nodes[me].a = right as u32;
        self.nodes[me].n = 0;
    }

    #[inline]
    fn box_d2(p: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> f64 {
        let mut d = 0.0;
        for k in 0..3 {
            let e = (lo[k] - p[k]).max(0.0).max(p[k] - hi[k]);
            d += e * e;
        }
        d
    }

    /// Signed distance at `p`, negative behind the closest feature's pseudonormal.
    pub fn distance(&self, p: [f64; 3]) -> f64 {
        self.query(p).0
    }

    /// (signed distance, closest triangle, closest point) at `p`; (NaN, u32::MAX, p) for a NaN or infinite point.
    pub fn query(&self, p: [f64; 3]) -> (f64, u32, [f64; 3]) {
        let mut best = f64::INFINITY;
        let mut bt = u32::MAX;
        let mut bc = [0.0; 3];
        let mut bf = 0u8;
        let mut stack: [u32; 64] = [0; 64];
        let mut sp = 1usize;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let ni = stack[sp] as usize;
            let nd = self.nodes[ni];
            if Self::box_d2(p, nd.lo, nd.hi) > best {
                continue;
            }
            if nd.n > 0 {
                for &ti in &self.order[nd.a as usize..(nd.a + nd.n) as usize] {
                    let x = self.t[ti as usize];
                    let (c, f) = closest(
                        p,
                        self.v[x[0] as usize],
                        self.v[x[1] as usize],
                        self.v[x[2] as usize],
                    );
                    let d = sub(p, c);
                    let d2 = dot(d, d);
                    // ties go to the lower triangle index, as the twin's argmin does
                    if d2 < best || (d2 == best && ti < bt) {
                        best = d2;
                        bt = ti;
                        bc = c;
                        bf = f;
                    }
                }
                continue;
            }
            let (l, r) = (ni + 1, nd.a as usize);
            let dl = Self::box_d2(p, self.nodes[l].lo, self.nodes[l].hi);
            let dr = Self::box_d2(p, self.nodes[r].lo, self.nodes[r].hi);
            // nearer child on top of the stack; the stack is deep enough for any median-split tree of < 2^60
            if sp + 2 > stack.len() {
                continue;
            }
            if dl <= dr {
                stack[sp] = r as u32;
                stack[sp + 1] = l as u32;
            } else {
                stack[sp] = l as u32;
                stack[sp + 1] = r as u32;
            }
            sp += 2;
        }
        if bt == u32::MAX {
            return (f64::NAN, u32::MAX, p); // a NaN or infinite point (or mesh): nothing compared nearer
        }
        let t = bt as usize;
        let n = match bf {
            0 => self.signs().face[t],
            1..=3 => self.signs().edge[t][(bf - 1) as usize],
            _ => self.signs().vert[self.t[t][(bf - 4) as usize] as usize],
        };
        let s = if dot(sub(p, bc), n) < 0.0 { -1.0 } else { 1.0 };
        (s * best.sqrt(), bt, bc)
    }

    /// Barycentric weights of point `c` (on triangle `tri`) for its three corners, in float64.
    pub fn bary(&self, tri: u32, c: [f64; 3]) -> [f64; 3] {
        let x = self.t[tri as usize];
        let (a, b, cc) = (
            self.v[x[0] as usize],
            self.v[x[1] as usize],
            self.v[x[2] as usize],
        );
        let (v0, v1, v2) = (sub(b, a), sub(cc, a), sub(c, a));
        let (d00, d01, d11) = (dot(v0, v0), dot(v0, v1), dot(v1, v1));
        let (d20, d21) = (dot(v2, v0), dot(v2, v1));
        let den = d00 * d11 - d01 * d01;
        if den == 0.0 {
            return [1.0, 0.0, 0.0]; // a degenerate triangle: its first corner
        }
        let v = (d11 * d20 - d01 * d21) / den;
        let w = (d00 * d21 - d01 * d20) / den;
        [1.0 - v - w, v, w]
    }

    #[inline]
    fn box_hit(o: [f64; 3], inv: [f64; 3], lo: [f64; 3], hi: [f64; 3], tmax: f64) -> f64 {
        let mut tn = 0.0f64;
        let mut tf = tmax;
        for k in 0..3 {
            if inv[k].is_infinite() {
                // along the slab, its planes included: one plane alone would give 0 * inf
                if o[k] < lo[k] || o[k] > hi[k] {
                    return f64::INFINITY;
                }
                continue;
            }
            let t0 = (lo[k] - o[k]) * inv[k];
            let t1 = (hi[k] - o[k]) * inv[k];
            let (a, b) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
            if a > tn {
                tn = a;
            }
            if b < tf {
                tf = b;
            }
        }
        if tn <= tf {
            tn
        } else {
            f64::INFINITY
        }
    }

    /// First hit of the ray o + t d, 0 <= t <= tmax (either side of a triangle): (t, triangle, u, v) with the
    /// hit at (1 - u - v) a + u b + v c (Moller-Trumbore), or None. Ties go to the lower triangle index.
    pub fn ray(&self, o: [f64; 3], d: [f64; 3], tmax: f64) -> Option<(f64, u32, f64, f64)> {
        let inv = [1.0 / d[0], 1.0 / d[1], 1.0 / d[2]];
        let mut best = tmax;
        let mut hit: Option<(f64, u32, f64, f64)> = None;
        let mut stack: [u32; 64] = [0; 64];
        let mut sp = 1usize;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let ni = stack[sp] as usize;
            let nd = self.nodes[ni];
            let tb = Self::box_hit(o, inv, nd.lo, nd.hi, best);
            if tb == f64::INFINITY || tb > best {
                continue; // a miss is infinite, and so is best before the first hit: test it on its own
            }
            if nd.n > 0 {
                for &ti in &self.order[nd.a as usize..(nd.a + nd.n) as usize] {
                    let x = self.t[ti as usize];
                    let a = self.v[x[0] as usize];
                    let e1 = sub(self.v[x[1] as usize], a);
                    let e2 = sub(self.v[x[2] as usize], a);
                    let pv = cross(d, e2);
                    let det = dot(e1, pv);
                    if det == 0.0 {
                        continue;
                    }
                    let id = 1.0 / det;
                    let tv = sub(o, a);
                    let u = dot(tv, pv) * id;
                    if !(-SEAM..=1.0 + SEAM).contains(&u) {
                        continue;
                    }
                    let qv = cross(tv, e1);
                    let v = dot(d, qv) * id;
                    if v < -SEAM || u + v > 1.0 + SEAM {
                        continue;
                    }
                    let t = dot(e2, qv) * id;
                    let better = match hit {
                        None => t <= best,
                        Some((bt, bti, _, _)) => t < bt || (t == bt && ti < bti),
                    };
                    if t >= 0.0 && better {
                        best = t;
                        hit = Some((t, ti, u, v));
                    }
                }
                continue;
            }
            if sp + 2 > stack.len() {
                continue;
            }
            stack[sp] = nd.a;
            stack[sp + 1] = (ni + 1) as u32;
            sp += 2;
        }
        hit
    }

    /// For [`Mesh::winding`]: per node the middle of its triangles by area, their area vectors added up, and how far
    /// from that middle the node's box reaches.
    pub fn far_fields(&self) -> Vec<([f64; 3], [f64; 3], f64)> {
        let mut sums = vec![([0.0; 3], [0.0; 3], 0.0); self.nodes.len()]; // area x middle, area vector, area
        for (ni, nd) in self.nodes.iter().enumerate().rev() {
            sums[ni] = if nd.n > 0 {
                let mut s = ([0.0; 3], [0.0; 3], 0.0);
                for &ti in &self.order[nd.a as usize..(nd.a + nd.n) as usize] {
                    let [a, b, c] = self.t[ti as usize].map(|i| self.v[i as usize]);
                    let n = scale(cross(sub(b, a), sub(c, a)), 0.5);
                    let area = dot(n, n).sqrt();
                    s.0 = add(s.0, scale(add(add(a, b), c), area / 3.0));
                    s.1 = add(s.1, n);
                    s.2 += area;
                }
                s
            } else {
                let (l, r) = (sums[ni + 1], sums[nd.a as usize]); // children come after their parent
                (add(l.0, r.0), add(l.1, r.1), l.2 + r.2)
            };
        }
        sums.iter()
            .zip(&self.nodes)
            .map(|(&(m, n, area), nd)| {
                let c = if area > 0.0 {
                    scale(m, 1.0 / area)
                } else {
                    scale(add(nd.lo, nd.hi), 0.5)
                };
                let far = [0, 1, 2].map(|k| (c[k] - nd.lo[k]).max(nd.hi[k] - c[k]));
                (c, n, dot(far, far).sqrt())
            })
            .collect()
    }

    /// How many times the mesh goes round `p` (1 inside a closed one, 0 outside; in between near a hole), with
    /// `far` from [`Mesh::far_fields`]: parts further off than `wide` times their size count as one dipole (Barill
    /// et al. 2018, "Fast winding numbers for soups and clouds").
    pub fn winding(&self, p: [f64; 3], far: &[([f64; 3], [f64; 3], f64)], wide: f64) -> f64 {
        let mut sum = 0.0;
        let mut stack: [u32; 64] = [0; 64];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let ni = stack[sp] as usize;
            let (nd, (c, n, size)) = (self.nodes[ni], far[ni]);
            let d = sub(c, p);
            let r = dot(d, d).sqrt();
            if r > wide * size {
                sum += dot(n, d) / (r * r * r);
            } else if nd.n == 0 && sp + 2 <= stack.len() {
                stack[sp] = nd.a;
                stack[sp + 1] = (ni + 1) as u32;
                sp += 2;
            } else {
                for &ti in &self.order[nd.a as usize..(nd.a + nd.n) as usize] {
                    let [a, b, c] = self.t[ti as usize].map(|i| sub(self.v[i as usize], p));
                    let (la, lb, lc) = (dot(a, a).sqrt(), dot(b, b).sqrt(), dot(c, c).sqrt());
                    let den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb;
                    sum += 2.0 * dot(a, cross(b, c)).atan2(den);
                }
            }
        }
        sum / (4.0 * std::f64::consts::PI)
    }

    /// The triangles that cut through triangle `i`, or that it cuts through, are added to `out`; as near as touching
    /// counts. Triangles that share a corner with it are passed over, unless `folded`: then only edges that share no
    /// corner with the triangle they meet count, which also finds a triangle folded onto the one beside it.
    pub fn cut_by(&self, i: u32, folded: bool, out: &mut Vec<u32>) {
        const ROOM: f64 = 1.0e-5;
        let t = self.t[i as usize];
        let at = |x: [u32; 3]| x.map(|k| self.v[k as usize]);
        let here = at(t);
        let (mut lo, mut hi) = self.tri_box(i);
        for k in 0..3 {
            lo[k] -= ROOM;
            hi[k] += ROOM;
        }
        let mut stack: [u32; 64] = [0; 64];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let ni = stack[sp] as usize;
            let nd = self.nodes[ni];
            if (0..3).any(|k| nd.lo[k] > hi[k] || nd.hi[k] < lo[k]) {
                continue;
            }
            if nd.n == 0 && sp + 2 <= stack.len() {
                stack[sp] = nd.a;
                stack[sp + 1] = (ni + 1) as u32;
                sp += 2;
                continue;
            }
            for &j in &self.order[nd.a as usize..(nd.a + nd.n) as usize] {
                let o = self.t[j as usize];
                if j == i || (!folded && o.iter().any(|k| t.contains(k))) {
                    continue;
                }
                let there = at(o);
                let meets = |e: [u32; 3], p: [[f64; 3]; 3], f: [u32; 3], q: [[f64; 3]; 3]| {
                    (0..3).any(|k| {
                        let l = (k + 1) % 3;
                        !f.contains(&e[k]) && !f.contains(&e[l]) && goes_through(p[k], p[l], q)
                    })
                };
                if meets(t, here, o, there) || meets(o, there, t, here) {
                    out.push(j);
                }
            }
        }
    }
}

/// Whether the edge p q goes through the triangle; as near as touching counts.
fn goes_through(p: [f64; 3], q: [f64; 3], [a, b, c]: [[f64; 3]; 3]) -> bool {
    let n = cross(sub(b, a), sub(c, a));
    let (dp, dq) = (dot(sub(p, a), n), dot(sub(q, a), n));
    if dp * dq > 0.0 {
        return false;
    }
    let h = if dp != dq {
        add(p, scale(sub(q, p), dp / (dp - dq)))
    } else {
        p
    };
    let tol = -1.0e-3 * dot(n, n);
    [(a, b), (b, c), (c, a)]
        .iter()
        .all(|&(u, v)| dot(cross(sub(v, u), sub(h, u)), n) >= tol)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube() -> Mesh {
        let v: Vec<[f64; 3]> = (0..8)
            .map(|i| [(i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64])
            .collect();
        // outward winding
        let q = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let mut t = Vec::new();
        for f in q {
            t.push([f[0], f[1], f[2]]);
            t.push([f[0], f[2], f[3]]);
        }
        Mesh::new(v, t).unwrap()
    }

    #[test]
    fn unit_cube_distances() {
        let m = cube();
        assert!((m.distance([0.5, 0.5, 0.5]) + 0.5).abs() < 1e-12);
        assert!((m.distance([2.0, 0.5, 0.5]) - 1.0).abs() < 1e-12);
        // past a corner: the vertex pseudonormal gives the sign
        assert!((m.distance([2.0, 2.0, 2.0]) - 3f64.sqrt()).abs() < 1e-12);
        // past an edge
        assert!((m.distance([-1.0, -1.0, 0.5]) - 2f64.sqrt()).abs() < 1e-12);
        assert!(m.distance([0.9, 0.95, 0.1]) < 0.0);
    }

    #[test]
    fn closest_triangle_and_ray() {
        let m = cube();
        let (d, t, c) = m.query([0.5, 0.5, -1.0]);
        assert!((d - 1.0).abs() < 1e-12 && t < 2 && (c[2]).abs() < 1e-12);
        let w = m.bary(t, c);
        assert!((w[0] + w[1] + w[2] - 1.0).abs() < 1e-12);
        let (th, ti, u, v) = m.ray([0.25, 0.5, -1.0], [0.0, 0.0, 1.0], 10.0).unwrap();
        assert!((th - 1.0).abs() < 1e-12 && ti < 2 && u >= 0.0 && v >= 0.0);
        assert!(m.ray([0.25, 0.5, -1.0], [0.0, 0.0, -1.0], 10.0).is_none());
        assert!(m.ray([0.25, 0.5, -1.0], [0.0, 0.0, 1.0], 0.5).is_none());
    }

    #[test]
    fn a_ray_through_a_corner_or_along_a_side_still_meets_the_mesh() {
        let m = cube();
        for x in [0.0, 0.5, 1.0] {
            for y in [0.0, 0.5, 1.0] {
                let (t, _, _, _) = m.ray([x, y, -1.0], [0.0, 0.0, 1.0], 10.0).unwrap();
                assert!((t - 1.0).abs() < 1e-12);
                let (t, _, _, _) = m.ray([x, y, 3.0], [0.0, 0.0, -1.0], 10.0).unwrap();
                assert!((t - 2.0).abs() < 1e-12);
            }
        }
        assert!(m.ray([1.1, 0.5, -1.0], [0.0, 0.0, 1.0], 10.0).is_none());
    }
}
