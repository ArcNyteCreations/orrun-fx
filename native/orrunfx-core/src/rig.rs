// SPDX-License-Identifier: GPL-3.0-or-later
//! A character's joint limits for many poses at once (orrunfx/character/core/rig/limits.py), and the smooth union of the
//! round cones its skin is grown from (rig/field_eval.py). Both ran as Warp kernels before.

use numpy::ndarray::{Array1, Array2};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{count, filled, guard};

type V3 = [f64; 3];
type M3 = [V3; 3];

/// Below this many values a batch is worked out on the calling thread.
const PAR_VALUES: usize = 4_096;
/// Points in one run of a fold.
const RUN: usize = 512;
/// How deep bone has to sink past the tolerance for its value to go up by one [m].
const BONE_SPAN: f64 = 0.01;

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

fn apply(m: &M3, v: V3) -> V3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

/// The transpose of `m` on `v`.
fn unapply(m: &M3, v: V3) -> V3 {
    add(add(scale(m[0], v[0]), scale(m[1], v[1])), scale(m[2], v[2]))
}

fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j])
    })
}

/// The rotation by `angle` [rad] about the unit `axis`.
fn turn([x, y, z]: V3, angle: f64) -> M3 {
    let (s, c) = angle.sin_cos();
    let t = 1.0 - c;
    [
        [c + t * x * x, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, c + t * y * y, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, c + t * z * z],
    ]
}

fn sign(x: f64) -> f64 {
    if x < 0.0 {
        -1.0
    } else {
        1.0
    }
}

fn unit_or(v: V3, other: V3) -> V3 {
    let n = norm(v);
    if n > 1e-12 {
        scale(v, 1.0 / n)
    } else {
        other
    }
}

struct Cone {
    a: V3,
    b: V3,
    ra: f64,
    rb: f64,
}

impl Cone {
    /// The exact distance to the cone (character/core/muscles.py `round_cone_sdf`) and which way it grows.
    fn distance(&self, p: V3) -> (f64, V3) {
        let up = [0.0, 0.0, 1.0];
        let ba = sub(self.b, self.a);
        let l2 = dot(ba, ba);
        let rr = self.ra - self.rb;
        let a2 = l2 - rr * rr;
        let (pa, pb) = (sub(p, self.a), sub(p, self.b));
        if l2 < 1e-16 || a2 <= 1e-16 {
            return if self.ra >= self.rb {
                (norm(pa) - self.ra, unit_or(pa, up))
            } else {
                (norm(pb) - self.rb, unit_or(pb, up))
            };
        }
        let il2 = 1.0 / l2;
        let y = dot(pa, ba);
        let z = y - l2;
        let q = sub(scale(pa, l2), scale(ba, y));
        let x2 = dot(q, q);
        let (y2, z2) = (y * y * l2, z * z * l2);
        let k = sign(rr) * rr * rr * x2;
        if sign(z) * a2 * z2 > k {
            return ((x2 + z2).sqrt() * il2 - self.rb, unit_or(pb, up));
        }
        if sign(y) * a2 * y2 < k {
            return ((x2 + y2).sqrt() * il2 - self.ra, unit_or(pa, up));
        }
        let d = ((x2 * a2 * il2).sqrt() + y * rr) * il2 - self.ra;
        let g = add(
            scale(unit_or(q, up), (a2 * il2).sqrt()),
            scale(ba, rr * il2),
        );
        (d, g)
    }
}

/// A path through points held by joints: a ligament, or a muscle with its tendon.
struct Path {
    points: Vec<(usize, V3)>,
    scale: f64,
    shift: f64,
}

/// A place in a moving bone that must stay out of the bones `cones` of the joint `parent`.
struct Sample {
    joint: usize,
    parent: usize,
    at: V3,
    radius: f64,
    cones: std::ops::Range<usize>,
}

#[pyclass(module = "orrunfx_core", frozen)]
pub struct PoseLimits {
    parents: Vec<i64>,
    rest: Vec<(M3, V3)>,
    dofs: Vec<std::ops::Range<usize>>, // per joint
    axes: Vec<V3>,
    paths: Vec<Path>,
    samples: Vec<Sample>,
    cones: Vec<Cone>,
    tolerance: f64,
    range: Vec<(f64, f64)>, // middle and half width
}

impl PoseLimits {
    /// Each joint's rotation and place in one pose (degrees).
    fn place(&self, q: &[f64], world: &mut [(M3, V3)]) {
        for j in 0..self.parents.len() {
            let (mut r, t) = self.rest[j];
            for k in self.dofs[j].clone() {
                if q[k] != 0.0 {
                    r = mul(&r, &turn(self.axes[k], q[k].to_radians()));
                }
            }
            world[j] = match usize::try_from(self.parents[j]) {
                Ok(p) => {
                    let (rp, tp) = world[p];
                    (mul(&rp, &r), add(tp, apply(&rp, t)))
                }
                Err(_) => (r, t),
            };
        }
    }

    fn value(&self, c: usize, q: &[f64], world: &[(M3, V3)]) -> f64 {
        let at = |j: usize, o: V3| add(apply(&world[j].0, o), world[j].1);
        if let Some(path) = self.paths.get(c) {
            let long: f64 = path
                .points
                .windows(2)
                .map(|w| norm(sub(at(w[1].0, w[1].1), at(w[0].0, w[0].1))))
                .sum();
            return (long - path.shift) * path.scale;
        }
        let c = c - self.paths.len();
        if let Some(s) = self.samples.get(c) {
            let (rp, tp) = &world[s.parent];
            let x = unapply(rp, sub(at(s.joint, s.at), *tp));
            let d = self.cones[s.cones.clone()]
                .iter()
                .fold(f64::INFINITY, |d, cone| d.min(cone.distance(x).0));
            return 1.0 + (s.radius - d - self.tolerance) / BONE_SPAN;
        }
        let k = c - self.samples.len();
        (q[k] - self.range[k].0).abs() / self.range[k].1
    }

    fn columns(&self) -> usize {
        self.paths.len() + self.samples.len() + self.range.len()
    }
}

fn vec3(a: &PyReadonlyArray2<'_, f64>, what: &str) -> PyResult<Vec<V3>> {
    let a = a.as_array();
    if a.ncols() != 3 {
        return Err(PyValueError::new_err(format!("{what} must have 3 columns")));
    }
    Ok(a.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect())
}

fn cones(
    a: &PyReadonlyArray2<'_, f64>,
    b: &PyReadonlyArray2<'_, f64>,
    radii: &PyReadonlyArray2<'_, f64>,
) -> PyResult<Vec<Cone>> {
    let (a, b, r) = (vec3(a, "a")?, vec3(b, "b")?, radii.as_array());
    if a.len() != b.len() || r.dim() != (a.len(), 2) {
        return Err(PyValueError::new_err(
            "cones need two ends and two radii each",
        ));
    }
    Ok((0..a.len())
        .map(|i| Cone {
            a: a[i],
            b: b[i],
            ra: r[[i, 0]],
            rb: r[[i, 1]],
        })
        .collect())
}

#[pymethods]
impl PoseLimits {
    /// `rest`: (J, 3, 4) each joint in its parent. `dof_joint`, `axes`: the angles of a pose, those of one joint in a row.
    /// `path_ptr`, `path_joint`, `path_at`: the points of each path; `path_scale` (length - `path_shift`) is its value.
    /// `sample_of`: (S, 4) joint, its parent, and the first and one past the last of the parent's cones; `sample_at`: (S, 4)
    /// place and radius. `range`: (D, 2) middle and half width of each angle.
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        parents: PyReadonlyArray1<'_, i64>,
        rest: PyReadonlyArray3<'_, f64>,
        dof_joint: PyReadonlyArray1<'_, i64>,
        axes: PyReadonlyArray2<'_, f64>,
        path_ptr: PyReadonlyArray1<'_, i64>,
        path_joint: PyReadonlyArray1<'_, i64>,
        path_at: PyReadonlyArray2<'_, f64>,
        path_scale: PyReadonlyArray1<'_, f64>,
        path_shift: PyReadonlyArray1<'_, f64>,
        sample_of: PyReadonlyArray2<'_, i64>,
        sample_at: PyReadonlyArray2<'_, f64>,
        cone_a: PyReadonlyArray2<'_, f64>,
        cone_b: PyReadonlyArray2<'_, f64>,
        cone_r: PyReadonlyArray2<'_, f64>,
        tolerance: f64,
        range: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Self> {
        guard("PoseLimits", || {
            let bad = |what: &str| PyValueError::new_err(format!("PoseLimits: {what}"));
            let parents = parents.as_array().to_vec();
            let j = parents.len();
            if parents.iter().enumerate().any(|(i, &p)| p >= i as i64) {
                return Err(bad("a joint must come after its parent"));
            }
            let rest = rest.as_array();
            if rest.dim() != (j, 3, 4) {
                return Err(bad("rest must be (joints, 3, 4)"));
            }
            let rest = (0..j)
                .map(|i| {
                    let r = std::array::from_fn(|a| std::array::from_fn(|b| rest[[i, a, b]]));
                    (r, std::array::from_fn(|a| rest[[i, a, 3]]))
                })
                .collect();
            let joint = |i: i64| {
                usize::try_from(i)
                    .ok()
                    .filter(|&i| i < j)
                    .ok_or_else(|| bad("no such joint"))
            };
            let (dof_joint, axes, range) =
                (dof_joint.as_array(), vec3(&axes, "axes")?, range.as_array());
            if axes.len() != dof_joint.len() || range.dim() != (axes.len(), 2) {
                return Err(bad("each angle needs a joint, an axis and a range"));
            }
            let mut dofs = vec![0..0; j];
            for (k, &i) in dof_joint.iter().enumerate() {
                let d: &mut std::ops::Range<usize> = &mut dofs[joint(i)?];
                if d.start == d.end {
                    *d = k..k + 1;
                } else if d.end == k {
                    d.end = k + 1;
                } else {
                    return Err(bad("a joint's degrees of freedom must be listed together"));
                }
            }
            let (ptr, pj, pa) = (
                path_ptr.as_array(),
                path_joint.as_array(),
                vec3(&path_at, "path_at")?,
            );
            let (ps, pd) = (path_scale.as_array(), path_shift.as_array());
            if ptr.len() != ps.len() + 1 || ps.len() != pd.len() || pj.len() != pa.len() {
                return Err(bad("the paths' arrays don't fit each other"));
            }
            let mut paths = Vec::new();
            for c in 0..ps.len() {
                let span = usize::try_from(ptr[c])
                    .ok()
                    .zip(usize::try_from(ptr[c + 1]).ok());
                let (a, b) = span
                    .filter(|&(a, b)| a <= b && b <= pa.len())
                    .ok_or_else(|| bad("a path's points are out of range"))?;
                let points = (a..b)
                    .map(|i| Ok((joint(pj[i])?, pa[i])))
                    .collect::<PyResult<_>>()?;
                paths.push(Path {
                    points,
                    scale: ps[c],
                    shift: pd[c],
                });
            }
            let cones = cones(&cone_a, &cone_b, &cone_r)?;
            let (of, at) = (sample_of.as_array(), sample_at.as_array());
            if of.ncols() != 4 || at.dim() != of.dim() {
                return Err(bad("sample_of and sample_at must be (samples, 4)"));
            }
            let mut samples = Vec::new();
            for i in 0..of.nrows() {
                let span = usize::try_from(of[[i, 2]])
                    .ok()
                    .zip(usize::try_from(of[[i, 3]]).ok());
                let (a, b) = span
                    .filter(|&(a, b)| a <= b && b <= cones.len())
                    .ok_or_else(|| bad("a sample's cones are out of range"))?;
                samples.push(Sample {
                    joint: joint(of[[i, 0]])?,
                    parent: joint(of[[i, 1]])?,
                    at: [at[[i, 0]], at[[i, 1]], at[[i, 2]]],
                    radius: at[[i, 3]],
                    cones: a..b,
                });
            }
            Ok(Self {
                parents,
                rest,
                dofs,
                axes,
                paths,
                samples,
                cones,
                tolerance,
                range: range.rows().into_iter().map(|r| (r[0], r[1])).collect(),
            })
        })
    }

    /// (N, C) how near each pose (N, D, degrees) is to each limit: 1 is at it. Paths first, then bone samples, then ranges;
    /// `cols` picks some.
    #[pyo3(signature = (poses, cols=None))]
    fn values<'py>(
        &self,
        py: Python<'py>,
        poses: PyReadonlyArray2<'_, f64>,
        cols: Option<PyReadonlyArray1<'_, i64>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        guard("PoseLimits.values", || {
            let poses = poses.as_array();
            let (n, d) = poses.dim();
            if d != self.axes.len() {
                return Err(PyValueError::new_err(format!(
                    "a pose has {} angles, not {d}",
                    self.axes.len()
                )));
            }
            let q: Vec<f64> = poses.iter().copied().collect();
            let cols: Vec<usize> = match cols {
                None => (0..self.columns()).collect(),
                Some(c) => c
                    .as_array()
                    .iter()
                    .map(|&c| {
                        usize::try_from(c)
                            .ok()
                            .filter(|&c| c < self.columns())
                            .ok_or_else(|| PyValueError::new_err(format!("no column {c}")))
                    })
                    .collect::<PyResult<_>>()?,
            };
            let m = cols.len();
            let mut out = filled(count(&[n, m], "PoseLimits")?, 0.0, "PoseLimits")?;
            if n > 0 && m > 0 {
                let row = |world: &mut Vec<(M3, V3)>, (i, out): (usize, &mut [f64])| {
                    let q = &q[i * d..(i + 1) * d];
                    self.place(q, world);
                    for (v, &c) in out.iter_mut().zip(&cols) {
                        *v = self.value(c, q, world);
                    }
                };
                let room = || vec![([[0.0; 3]; 3], [0.0; 3]); self.parents.len()];
                py.detach(|| {
                    if n * m < PAR_VALUES {
                        let mut world = room();
                        out.chunks_mut(m)
                            .enumerate()
                            .for_each(|one| row(&mut world, one));
                    } else {
                        out.par_chunks_mut(m).enumerate().for_each_init(room, row);
                    }
                });
            }
            Ok(Array2::from_shape_vec((n, m), out)
                .expect("n x m")
                .into_pyarray(py))
        })
    }
}

type Fold<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

/// The smooth union of round cones, folded in their order with the polynomial smooth minimum of width `blend`: the distance
/// at each point and which way it grows. A cone too far away to change the fold is skipped.
#[pyfunction]
pub fn cone_fold<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'_, f64>,
    a: PyReadonlyArray2<'_, f64>,
    b: PyReadonlyArray2<'_, f64>,
    radii: PyReadonlyArray2<'_, f64>,
    blend: PyReadonlyArray1<'_, f64>,
) -> PyResult<Fold<'py>> {
    guard("cone_fold", || {
        let p = vec3(&points, "points")?;
        let cones = cones(&a, &b, &radii)?;
        let k = blend.as_array().to_vec();
        if k.len() != cones.len() || k.iter().any(|&k| k.is_nan() || k <= 0.0) {
            return Err(PyValueError::new_err(
                "cone_fold: each cone needs a blend width above 0",
            ));
        }
        let ball: Vec<(V3, f64)> = cones
            .iter()
            .map(|c| {
                let half = 0.5 * norm(sub(c.b, c.a));
                (scale(add(c.a, c.b), 0.5), half + c.ra.max(c.rb))
            })
            .collect();
        let n = p.len();
        let mut d = filled(n, f64::INFINITY, "cone_fold")?;
        let mut g = filled(count(&[n, 3], "cone_fold")?, 0.0, "cone_fold")?;
        let one = |p: V3| {
            let mut fold: Option<(f64, V3)> = None;
            for (i, cone) in cones.iter().enumerate() {
                let Some((d, g)) = fold else {
                    fold = Some(cone.distance(p));
                    continue;
                };
                if norm(sub(p, ball[i].0)) - ball[i].1 >= d + k[i] {
                    continue;
                }
                let (di, gi) = cone.distance(p);
                let h = (0.5 + 0.5 * (d - di) / k[i]).clamp(0.0, 1.0);
                fold = Some((
                    d * (1.0 - h) + di * h - k[i] * h * (1.0 - h),
                    add(scale(g, 1.0 - h), scale(gi, h)),
                ));
            }
            let (d, g) = fold.unwrap_or((f64::INFINITY, [0.0, 0.0, 1.0]));
            (d, unit_or(g, g))
        };
        py.detach(|| {
            d.par_chunks_mut(RUN)
                .zip(g.par_chunks_mut(3 * RUN))
                .zip(p.par_chunks(RUN))
                .for_each(|((d, g), p)| {
                    for i in 0..p.len() {
                        let (di, gi) = one(p[i]);
                        d[i] = di;
                        g[3 * i..3 * i + 3].copy_from_slice(&gi);
                    }
                });
        });
        Ok((
            Array1::from_vec(d).into_pyarray(py),
            Array2::from_shape_vec((n, 3), g)
                .expect("n x 3")
                .into_pyarray(py),
        ))
    })
}
