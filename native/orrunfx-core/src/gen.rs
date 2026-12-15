// SPDX-License-Identifier: GPL-3.0-or-later
//! Copy-on-write generations of a brick store's shape and the edit kernel on the bricks an edit dirties
//! (docs/BRICK_EDITS.md). numpy twin: orrunfx.unified.gen (same pages, dirty lists, hashes and byte counts).
//!
//! A generation is immutable: per level a page table of canonical chunks (bricks whose Morton key shares
//! `key >> CHUNK_SHIFT`), each with sorted keys and one ref-counted page per brick (512 u8 distances, then at
//! level 0 the brick's sharp-edge records, u16 local cell + 10 plane bytes). An edit makes a new generation that
//! shares every chunk and page it did not change. This is the brick data the GPU rebuilds from after a driver
//! crash: the renderer gets bytes + a dirty list + the generation, never a handle into the device.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::bricks::{morton, quantise, BRICK, MAX_COORD};
use crate::guard;

pub const CHUNK_SHIFT: u32 = 9;
pub const ENTRY_BYTES: usize = 16;
pub const PAGE: usize = 512;
const EDGE_BYTES: usize = 10;
const EDGE_REC: usize = 2 + EDGE_BYTES;
const HASH_TAG: &[u8] = b"orrunfx-bricks-gen/1";
/// Top-level bricks an edit may reach or grow the dense top grid to (gen.MAX_TOP).
const MAX_TOP: f64 = (1u64 << 22) as f64;
const TOO_FAR: &str = "the brush reaches too far for this object (over 4M top-level bricks)";

pub(crate) type Page = Arc<[u8]>;

pub struct Chunk {
    pub(crate) keys: Vec<u64>,
    pub(crate) pages: Vec<Page>,
    digest: OnceLock<[u8; 32]>,
}

impl Chunk {
    fn new(keys: Vec<u64>, pages: Vec<Page>) -> Self {
        Chunk {
            keys,
            pages,
            digest: OnceLock::new(),
        }
    }

    fn digest(&self) -> [u8; 32] {
        *self
            .digest
            .get_or_init(|| Sha256::digest(self.raw()).into())
    }

    fn find(&self, k: u64) -> Option<&Page> {
        self.keys.binary_search(&k).ok().map(|i| &self.pages[i])
    }

    /// The chunk as stored on disk and hashed: u64 count, keys, u32 page lengths, pages.
    fn raw(&self) -> Vec<u8> {
        let n = self.keys.len();
        let mut out =
            Vec::with_capacity(8 + 12 * n + self.pages.iter().map(|p| p.len()).sum::<usize>());
        out.extend((n as u64).to_le_bytes());
        for k in &self.keys {
            out.extend(k.to_le_bytes());
        }
        for p in &self.pages {
            out.extend((p.len() as u32).to_le_bytes());
        }
        for p in &self.pages {
            out.extend_from_slice(p);
        }
        out
    }

    fn from_raw(raw: &[u8], cid: u64) -> Result<Chunk, String> {
        let short = || "a brick chunk is cut short".to_string();
        let n = u64::from_le_bytes(raw.get(..8).ok_or_else(short)?.try_into().unwrap()) as usize;
        let head = n
            .checked_mul(12)
            .and_then(|x| x.checked_add(8))
            .ok_or_else(short)?;
        if n == 0 || raw.len() < head {
            return Err(short());
        }
        let keys: Vec<u64> = (0..n)
            .map(|i| u64::from_le_bytes(raw[8 + 8 * i..16 + 8 * i].try_into().unwrap()))
            .collect();
        let lens: Vec<usize> = (0..n)
            .map(|i| {
                let a = 8 + 8 * n + 4 * i;
                u32::from_le_bytes(raw[a..a + 4].try_into().unwrap()) as usize
            })
            .collect();
        let total: usize = lens.iter().sum();
        if lens
            .iter()
            .any(|l| *l < PAGE || !(l - PAGE).is_multiple_of(EDGE_REC))
            || head + total != raw.len()
        {
            return Err("a brick chunk's pages do not add up".into());
        }
        if keys.windows(2).any(|w| w[1] <= w[0]) || keys.iter().any(|k| k >> CHUNK_SHIFT != cid) {
            return Err("a brick chunk's keys are out of order or outside the chunk".into());
        }
        if keys.iter().any(|k| *k >= 1u64 << 63) {
            return Err("a brick chunk's keys are out of range".into());
        }
        let mut at = head;
        let pages = lens
            .iter()
            .map(|l| {
                let p = Page::from(&raw[at..at + l]);
                at += l;
                p
            })
            .collect();
        Ok(Chunk::new(keys, pages))
    }
}

#[derive(Clone, Default)]
pub struct Level {
    pub(crate) cids: Vec<u64>,
    pub(crate) chunks: Vec<Arc<Chunk>>,
}

impl Level {
    pub(crate) fn find(&self, k: u64) -> Option<&Page> {
        let cid = k >> CHUNK_SHIFT;
        let j = self.cids.binary_search(&cid).ok()?;
        self.chunks[j].find(k)
    }

    pub(crate) fn count(&self) -> usize {
        self.chunks.iter().map(|c| c.keys.len()).sum()
    }

    /// (key, coords) of the bricks inside the box c0..=c1, looked up by chunk (a chunk is an 8^3 block).
    fn in_box(&self, c0: [i64; 3], c1: [i64; 3]) -> Vec<(u64, [i64; 3])> {
        let mut out = Vec::new();
        if (0..3).any(|k| c1[k] < c0[k] || c1[k] < 0) {
            return out;
        }
        let b0 = [c0[0].max(0) >> 3, c0[1].max(0) >> 3, c0[2].max(0) >> 3];
        let b1 = [
            c1[0].min(MAX_COORD - 1) >> 3,
            c1[1].min(MAX_COORD - 1) >> 3,
            c1[2].min(MAX_COORD - 1) >> 3,
        ];
        let blocks = (0..3)
            .map(|k| (b1[k] - b0[k] + 1) as u128)
            .product::<u128>();
        let mut take = |c: &Chunk| {
            for k in &c.keys {
                let p = unmorton(*k);
                if in_box(p, c0, c1) {
                    out.push((*k, p));
                }
            }
        };
        if blocks > self.cids.len() as u128 {
            for (cid, c) in self.cids.iter().zip(&self.chunks) {
                if in_box(unmorton(*cid), b0, b1) {
                    take(c);
                }
            }
        } else {
            for x in b0[0]..=b1[0] {
                for y in b0[1]..=b1[1] {
                    for z in b0[2]..=b1[2] {
                        if let Ok(j) = self.cids.binary_search(&morton([x, y, z])) {
                            take(&self.chunks[j]);
                        }
                    }
                }
            }
        }
        out
    }

    fn keys(&self) -> Vec<u64> {
        self.chunks
            .iter()
            .flat_map(|c| c.keys.iter().copied())
            .collect()
    }

    fn from_sorted(keys: Vec<u64>, pages: Vec<Page>) -> Level {
        let mut out = Level::default();
        let mut a = 0;
        while a < keys.len() {
            let cid = keys[a] >> CHUNK_SHIFT;
            let mut b = a + 1;
            while b < keys.len() && keys[b] >> CHUNK_SHIFT == cid {
                b += 1;
            }
            out.cids.push(cid);
            out.chunks.push(Arc::new(Chunk::new(
                keys[a..b].to_vec(),
                pages[a..b].to_vec(),
            )));
            a = b;
        }
        out
    }

    /// The page table with `changes` (key -> page) written and `removed` taken out; untouched chunks shared.
    pub(crate) fn fork(&self, changes: &BTreeMap<u64, Page>, removed: &HashSet<u64>) -> Level {
        let mut touched: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        for k in changes.keys().chain(removed.iter()) {
            touched.entry(k >> CHUNK_SHIFT).or_default().push(*k);
        }
        let mut out = Level::default();
        let tc: Vec<u64> = touched.keys().copied().collect();
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.cids.len() || j < tc.len() {
            if j >= tc.len() || (i < self.cids.len() && self.cids[i] < tc[j]) {
                out.cids.push(self.cids[i]);
                out.chunks.push(self.chunks[i].clone());
                i += 1;
                continue;
            }
            let cid = tc[j];
            let old = if i < self.cids.len() && self.cids[i] == cid {
                Some(&self.chunks[i])
            } else {
                None
            };
            let mut m: BTreeMap<u64, Page> = BTreeMap::new();
            if let Some(o) = old {
                for (k, p) in o.keys.iter().zip(&o.pages) {
                    m.insert(*k, p.clone());
                }
            }
            for k in &touched[&cid] {
                if removed.contains(k) {
                    m.remove(k);
                } else {
                    m.insert(*k, changes[k].clone());
                }
            }
            let same = old.is_some_and(|o| {
                m.len() == o.keys.len()
                    && o.keys
                        .iter()
                        .zip(&o.pages)
                        .all(|(k, p)| m.get(k).is_some_and(|q| Arc::ptr_eq(p, q)))
            });
            if same {
                out.cids.push(cid);
                out.chunks.push(old.unwrap().clone());
            } else if !m.is_empty() {
                let (ks, ps): (Vec<u64>, Vec<Page>) = m.into_iter().unzip();
                out.cids.push(cid);
                out.chunks.push(Arc::new(Chunk::new(ks, ps)));
            }
            if old.is_some() {
                i += 1;
            }
            j += 1;
        }
        out
    }
}

#[derive(Clone)]
pub struct Grid {
    pub(crate) origin: [f64; 3],
    pub(crate) cell: f64,
    pub(crate) band: f64,
    pub(crate) lipschitz: f64,
    pub(crate) dense_top: bool,
    pub(crate) top0: [i64; 3],
    pub(crate) top: [i64; 3],
    pub(crate) levels: usize,
    pub(crate) edge_angle: f64, // -1: none
}

impl Grid {
    fn cell_at(&self, lv: usize) -> f64 {
        self.cell * (1u64 << lv) as f64
    }

    fn header(&self) -> Vec<u8> {
        let mut h = HASH_TAG.to_vec();
        for v in self.origin {
            h.extend(v.to_le_bytes());
        }
        for v in [self.cell, self.band, self.lipschitz, self.edge_angle] {
            h.extend(v.to_le_bytes());
        }
        h.push(self.dense_top as u8);
        for v in self.top0.iter().chain(&self.top) {
            h.extend(v.to_le_bytes());
        }
        h.extend((self.levels as u32).to_le_bytes());
        h
    }
}

/// Inverse of `bricks::spread`.
fn compact(v: u64) -> u64 {
    let mut v = v & 0x1249_2492_4924_9249;
    v = (v | (v >> 2)) & 0x10C3_0C30_C30C_30C3;
    v = (v | (v >> 4)) & 0x100F_00F0_0F00_F00F;
    v = (v | (v >> 8)) & 0x1F_0000_FF00_00FF;
    v = (v | (v >> 16)) & 0x1F_0000_0000_FFFF;
    (v | (v >> 32)) & 0x1F_FFFF
}

pub fn unmorton(k: u64) -> [i64; 3] {
    [
        compact(k) as i64,
        compact(k >> 1) as i64,
        compact(k >> 2) as i64,
    ]
}

// -- brushes ----------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Sphere,
    Box,
    Capsule,
}

#[derive(Clone, Copy)]
struct Brush {
    kind: Kind,
    c: [f64; 3], // sphere/box centre, capsule a
    b: [f64; 3], // box half sizes, capsule b
    radius: f64, // sphere/capsule radius, box rounding
}

#[inline]
fn len3(x: f64, y: f64, z: f64) -> f64 {
    ((x * x + y * y) + z * z).sqrt()
}

impl Brush {
    fn segment(&self, p: [f64; 3]) -> f64 {
        let (a, b) = (self.c, self.b);
        let (bx, by, bz) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        let (px, py, pz) = (p[0] - a[0], p[1] - a[1], p[2] - a[2]);
        let bb = (bx * bx + by * by) + bz * bz;
        let h = if bb > 0.0 {
            (((px * bx + py * by) + pz * bz) / bb).clamp(0.0, 1.0)
        } else {
            0.0
        };
        len3(px - bx * h, py - by * h, pz - bz * h)
    }

    fn distance(&self, p: [f64; 3]) -> f64 {
        match self.kind {
            Kind::Sphere => {
                len3(p[0] - self.c[0], p[1] - self.c[1], p[2] - self.c[2]) - self.radius
            }
            Kind::Box => {
                let r = self.radius;
                let q = [
                    (p[0] - self.c[0]).abs() - (self.b[0] - r),
                    (p[1] - self.c[1]).abs() - (self.b[1] - r),
                    (p[2] - self.c[2]).abs() - (self.b[2] - r),
                ];
                let out = len3(q[0].max(0.0), q[1].max(0.0), q[2].max(0.0));
                out + q[0].max(q[1].max(q[2])).min(0.0) - r
            }
            Kind::Capsule => self.segment(p) - self.radius,
        }
    }

    fn falloff(&self, p: [f64; 3]) -> f64 {
        let r = match self.kind {
            Kind::Sphere => len3(p[0] - self.c[0], p[1] - self.c[1], p[2] - self.c[2]),
            _ => self.segment(p),
        };
        let t = (1.0 - r / self.radius).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        let mut lo = [0.0; 3];
        let mut hi = [0.0; 3];
        for k in 0..3 {
            match self.kind {
                Kind::Sphere => {
                    lo[k] = self.c[k] - self.radius;
                    hi[k] = self.c[k] + self.radius;
                }
                Kind::Box => {
                    lo[k] = self.c[k] - self.b[k];
                    hi[k] = self.c[k] + self.b[k];
                }
                Kind::Capsule => {
                    lo[k] = self.c[k].min(self.b[k]) - self.radius;
                    hi[k] = self.c[k].max(self.b[k]) + self.radius;
                }
            }
        }
        (lo, hi)
    }
}

fn get3(d: &Bound<'_, PyDict>, k: &str) -> PyResult<[f64; 3]> {
    let v: Vec<f64> = d
        .get_item(k)?
        .ok_or_else(|| PyValueError::new_err(format!("brush needs {k}")))?
        .extract()?;
    if v.len() != 3 || v.iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "brush {k} must be 3 finite numbers"
        )));
    }
    Ok([v[0], v[1], v[2]])
}

fn get1(d: &Bound<'_, PyDict>, k: &str, default: Option<f64>) -> PyResult<f64> {
    match d.get_item(k)? {
        Some(v) => v.extract(),
        None => default.ok_or_else(|| PyValueError::new_err(format!("brush needs {k}"))),
    }
}

fn brush_of(d: &Bound<'_, PyDict>) -> PyResult<Brush> {
    let kind: String = d
        .get_item("kind")?
        .ok_or_else(|| PyValueError::new_err("brush needs kind"))?
        .extract()?;
    let bad = || {
        PyValueError::new_err(format!(
            "brush kind must be one of ('sphere', 'box', 'capsule'), got {kind:?}"
        ))
    };
    let b = match kind.as_str() {
        "sphere" => Brush {
            kind: Kind::Sphere,
            c: get3(d, "centre")?,
            b: [0.0; 3],
            radius: get1(d, "radius", None)?,
        },
        "capsule" => Brush {
            kind: Kind::Capsule,
            c: get3(d, "a")?,
            b: get3(d, "b")?,
            radius: get1(d, "radius", None)?,
        },
        "box" => {
            let half = get3(d, "half")?;
            let r = get1(d, "round", Some(0.0))?;
            if half.iter().any(|h| *h <= 0.0) {
                return Err(PyValueError::new_err("box half sizes must be positive"));
            }
            if !(0.0..=half[0].min(half[1]).min(half[2])).contains(&r) {
                return Err(PyValueError::new_err(
                    "box round must be between 0 and its smallest half size",
                ));
            }
            Brush {
                kind: Kind::Box,
                c: get3(d, "centre")?,
                b: half,
                radius: r,
            }
        }
        _ => return Err(bad()),
    };
    if b.kind != Kind::Box && !(b.radius.is_finite() && b.radius > 0.0) {
        return Err(PyValueError::new_err("brush radius must be positive"));
    }
    Ok(b)
}

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Union,
    Subtract,
    Intersect,
    Offset,
}

#[inline]
fn smin(a: f64, b: f64, k: f64) -> f64 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[inline]
fn combine(op: Op, d: f64, p: [f64; 3], br: &Brush, k: f64, strength: f64) -> f64 {
    if op == Op::Offset {
        return d - strength * br.falloff(p);
    }
    let e = br.distance(p);
    match op {
        Op::Union => {
            if k > 0.0 {
                smin(d, e, k)
            } else {
                d.min(e)
            }
        }
        Op::Subtract => {
            if k > 0.0 {
                -smin(-d, e, k)
            } else {
                d.max(-e)
            }
        }
        _ => {
            if k > 0.0 {
                -smin(-d, -e, k)
            } else {
                d.max(e)
            }
        }
    }
}

// -- reads of a generation (bricks::Shape's corner and level, found by key) -------------------------------------

struct Reader<'a> {
    g: &'a Grid,
    levels: &'a [Level],
}

impl Reader<'_> {
    fn dequantise(&self, q: u8, lv: usize) -> f32 {
        (q as f32 / 127.5f32 - 1.0) * (self.g.band * self.g.cell_at(lv)) as f32
    }

    fn page(&self, lv: usize, b: [i64; 3]) -> Option<&Page> {
        if b.iter().any(|x| *x < 0 || *x >= MAX_COORD) {
            return None;
        }
        self.levels[lv].find(morton(b))
    }

    fn corner(&self, mut c: [i64; 3], lv: usize, absent: f32) -> f32 {
        let top = self.g.levels - 1;
        if lv == top && self.g.dense_top {
            for k in 0..3 {
                let t0 = self.g.top0[k] * BRICK;
                c[k] = c[k].clamp(t0, t0 + self.g.top[k] * BRICK - 1);
            }
        }
        if let Some(p) = self.page(lv, [c[0] >> 3, c[1] >> 3, c[2] >> 3]) {
            let j = ((c[2] & 7) * 64 + (c[1] & 7) * 8 + (c[0] & 7)) as usize;
            return self.dequantise(p[j], lv);
        }
        if lv < top {
            let cl = self.g.cell_at(lv);
            let o = self.g.origin;
            let p = [
                o[0] + c[0] as f64 * cl,
                o[1] + c[1] as f64 * cl,
                o[2] + c[2] as f64 * cl,
            ];
            return self.level(p, lv + 1, absent);
        }
        absent
    }

    fn level(&self, p: [f64; 3], lv: usize, absent: f32) -> f32 {
        let top = self.g.levels - 1;
        let cl = self.g.cell_at(lv);
        let o = self.g.origin;
        let g = [(p[0] - o[0]) / cl, (p[1] - o[1]) / cl, (p[2] - o[2]) / cl];
        let i0 = [
            g[0].floor() as i64,
            g[1].floor() as i64,
            g[2].floor() as i64,
        ];
        if (lv < top || !self.g.dense_top)
            && self
                .page(lv, [i0[0] >> 3, i0[1] >> 3, i0[2] >> 3])
                .is_none()
        {
            return if lv < top {
                self.level(p, lv + 1, absent)
            } else {
                absent
            };
        }
        let f = [
            (g[0] - i0[0] as f64) as f32,
            (g[1] - i0[1] as f64) as f32,
            (g[2] - i0[2] as f64) as f32,
        ];
        let mut acc = 0.0f32;
        for dx in 0..2i64 {
            let wx = if dx == 1 { f[0] } else { 1.0 - f[0] };
            for dy in 0..2i64 {
                let wy = if dy == 1 { f[1] } else { 1.0 - f[1] };
                for dz in 0..2i64 {
                    let wz = if dz == 1 { f[2] } else { 1.0 - f[2] };
                    let v = self.corner([i0[0] + dx, i0[1] + dy, i0[2] + dz], lv, absent);
                    acc += ((wx * wy) * wz) * v;
                }
            }
        }
        acc
    }
}

const KIDS: [[i64; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

pub struct Dirty {
    pub changed: Vec<u64>,
    pub added: Vec<u64>,
    pub removed: Vec<u64>,
}

fn in_box(c: [i64; 3], c0: [i64; 3], c1: [i64; 3]) -> bool {
    (0..3).all(|k| c[k] >= c0[k] && c[k] <= c1[k])
}

fn box_bricks(c0: [i64; 3], c1: [i64; 3]) -> Vec<[i64; 3]> {
    let mut out = Vec::new();
    if (0..3).any(|k| c1[k] < c0[k]) {
        return out;
    }
    for x in c0[0]..=c1[0] {
        for y in c0[1]..=c1[1] {
            for z in c0[2]..=c1[2] {
                out.push([x, y, z]);
            }
        }
    }
    out
}

/// New levels, top box (top0, top) and dirty lists of an edit.
type Edited = (Vec<Level>, [i64; 3], [i64; 3], Vec<Dirty>);

/// The edit (numpy twin: gen.BrickGen.edit, same bits). Returns the new levels, top box and dirty lists.
fn edit(
    g: &Grid,
    levels: &[Level],
    br: &Brush,
    op: Op,
    blend: f64,
    strength: f64,
    keep: f64,
) -> Result<Edited, String> {
    let nl = g.levels;
    if nl == 0 {
        return Ok((Vec::new(), g.top0, g.top, Vec::new()));
    }
    let top = nl - 1;
    let reader = Reader { g, levels };
    let far = (g.band * g.cell_at(top)) as f32;
    let (lo, hi) = br.bounds();
    let mut new_levels: Vec<Level> = vec![Level::default(); nl];
    let mut dirty: Vec<Option<Dirty>> = (0..nl).map(|_| None).collect();
    let (mut new_top0, mut new_top) = (g.top0, g.top);
    let mut removed_above: Vec<u64> = Vec::new();
    for lv in (0..nl).rev() {
        let cl = g.cell_at(lv);
        let side = BRICK as f64 * cl;
        let pad = if op == Op::Offset {
            0.0
        } else {
            g.band * cl + blend
        };
        let mut c0 = [0i64; 3];
        let mut c1 = [0i64; 3];
        for k in 0..3 {
            c0[k] = (((lo[k] - pad - g.origin[k]) / side).floor() as i64).clamp(0, MAX_COORD - 1);
            c1[k] = (((hi[k] + pad - g.origin[k]) / side).floor() as i64).clamp(-1, MAX_COORD - 1);
        }
        let dense = lv == top && g.dense_top;
        let mut todo: Vec<[i64; 3]>;
        let mut removed_cascade: Vec<u64> = Vec::new();
        if dense {
            let okeys = levels[lv].keys();
            let t0 = g.top0;
            let t1 = [
                t0[0] + g.top[0] - 1,
                t0[1] + g.top[1] - 1,
                t0[2] + g.top[2] - 1,
            ];
            let (mut t0n, mut t1n) = (t0, t1);
            if (op == Op::Union || op == Op::Offset) && (0..3).all(|k| c1[k] >= c0[k]) {
                for k in 0..3 {
                    t0n[k] = t0[k].min(c0[k]);
                    t1n[k] = t1[k].max(c1[k]);
                }
            }
            new_top0 = t0n;
            new_top = [
                t1n[0] - t0n[0] + 1,
                t1n[1] - t0n[1] + 1,
                t1n[2] - t0n[2] + 1,
            ];
            if new_top.iter().map(|x| *x as f64).product::<f64>() > MAX_TOP {
                return Err(TOO_FAR.into());
            }
            let was: HashSet<u64> = okeys.iter().copied().collect();
            todo = box_bricks(t0n, t1n)
                .into_iter()
                .filter(|c| op == Op::Intersect || in_box(*c, c0, c1) || !was.contains(&morton(*c)))
                .collect();
        } else {
            // the old bricks the edit reaches (every one for intersect), found by chunk, not by a full scan
            let old: Vec<(u64, [i64; 3])> = if op == Op::Intersect {
                levels[lv]
                    .keys()
                    .into_iter()
                    .map(|k| (k, unmorton(k)))
                    .collect()
            } else {
                levels[lv].in_box(c0, c1)
            };
            let parent_ok = |c: [i64; 3]| {
                lv == top
                    || new_levels[lv + 1]
                        .find(morton([c[0] >> 1, c[1] >> 1, c[2] >> 1]))
                        .is_some()
            };
            todo = Vec::with_capacity(old.len());
            for (k, c) in &old {
                if parent_ok(*c) {
                    todo.push(*c);
                } else {
                    removed_cascade.push(*k);
                }
            }
            // a brick whose parent this edit removed goes with it, wherever it is
            for pk in &removed_above {
                let p = unmorton(*pk);
                for d in KIDS {
                    let c = [p[0] * 2 + d[0], p[1] * 2 + d[1], p[2] * 2 + d[2]];
                    let k = morton(c);
                    if levels[lv].find(k).is_some() && (op == Op::Intersect || !in_box(c, c0, c1)) {
                        removed_cascade.push(k);
                    }
                }
            }
            let new_c: Vec<[i64; 3]> = if lv == top {
                if (0..3).all(|k| c1[k] >= c0[k])
                    && (0..3).map(|k| (c1[k] - c0[k] + 1) as f64).product::<f64>() > MAX_TOP
                {
                    return Err(TOO_FAR.into());
                }
                box_bricks(c0, c1)
            } else {
                let mut out = Vec::new();
                let p0 = [c0[0] >> 1, c0[1] >> 1, c0[2] >> 1];
                let p1 = [c1[0] >> 1, c1[1] >> 1, c1[2] >> 1];
                for (_, p) in new_levels[lv + 1].in_box(p0, p1) {
                    for d in KIDS {
                        let c = [p[0] * 2 + d[0], p[1] * 2 + d[1], p[2] * 2 + d[2]];
                        if in_box(c, c0, c1) {
                            out.push(c);
                        }
                    }
                }
                out
            };
            todo.extend(
                new_c
                    .into_iter()
                    .filter(|c| levels[lv].find(morton(*c)).is_none()),
            );
        }
        let mut tk: Vec<(u64, [i64; 3])> = todo.iter().map(|c| (morton(*c), *c)).collect();
        tk.sort_unstable_by_key(|x| x.0);
        let scale = g.band * cl;
        // recompute the bricks in reach: the old read, the edit, quantise, the keep rule
        let results: Vec<Option<Vec<u8>>> = tk
            .par_iter()
            .map(|(_, b)| {
                let mut q = vec![0u8; PAGE];
                let mut dmin = f64::INFINITY;
                for z in 0..8i64 {
                    for y in 0..8i64 {
                        for x in 0..8i64 {
                            let c = [b[0] * BRICK + x, b[1] * BRICK + y, b[2] * BRICK + z];
                            let d = reader.corner(c, lv, far) as f64;
                            let p = [
                                g.origin[0] + c[0] as f64 * cl,
                                g.origin[1] + c[1] as f64 * cl,
                                g.origin[2] + c[2] as f64 * cl,
                            ];
                            let nd = combine(op, d, p, br, blend, strength);
                            dmin = dmin.min(nd.abs());
                            q[(z * 64 + y * 8 + x) as usize] = quantise(nd, scale);
                        }
                    }
                }
                if dense || dmin <= keep * cl {
                    Some(q)
                } else {
                    None
                }
            })
            .collect();
        let mut changes: BTreeMap<u64, Page> = BTreeMap::new();
        let (mut changed, mut added, mut removed) = (Vec::new(), Vec::new(), Vec::new());
        for ((k, _), r) in tk.iter().zip(results) {
            let prev = levels[lv].find(*k);
            match r {
                None => {
                    if prev.is_some() {
                        removed.push(*k);
                    }
                }
                Some(q) => {
                    let page = match prev {
                        Some(p) if p[..PAGE] == q[..] => p.clone(),
                        _ => {
                            if prev.is_some() {
                                changed.push(*k);
                            } else {
                                added.push(*k);
                            }
                            Page::from(q)
                        }
                    };
                    changes.insert(*k, page);
                }
            }
        }
        removed.extend(removed_cascade);
        removed.sort_unstable();
        removed.dedup();
        removed_above = removed.clone();
        let rset: HashSet<u64> = removed.iter().copied().collect();
        new_levels[lv] = levels[lv].fork(&changes, &rset);
        dirty[lv] = Some(Dirty {
            changed,
            added,
            removed,
        });
    }
    Ok((
        new_levels,
        new_top0,
        new_top,
        dirty.into_iter().map(|d| d.unwrap()).collect(),
    ))
}

// -- the Python class -------------------------------------------------------------------------------------------

/// One immutable version of a brick store's shape (numpy twin: orrunfx.unified.gen.BrickGen).
#[pyclass(module = "orrunfx_core", frozen, weakref)]
pub struct BrickGen {
    pub(crate) grid: Grid,
    pub(crate) levels: Vec<Level>,
    pub(crate) hash: OnceLock<String>,
}

impl BrickGen {
    pub(crate) fn from_parts(grid: Grid, levels: Vec<Level>) -> BrickGen {
        BrickGen {
            grid,
            levels,
            hash: OnceLock::new(),
        }
    }
}

impl BrickGen {
    fn level_ref(&self, lv: usize) -> PyResult<&Level> {
        self.levels
            .get(lv)
            .ok_or_else(|| PyValueError::new_err(format!("BrickGen: no level {lv}")))
    }
}

type LevelOut<'py> = (Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<u8>>);
type EdgesOut<'py> = (Bound<'py, PyArray1<u32>>, Bound<'py, PyArray2<u8>>);

#[pymethods]
impl BrickGen {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        origin: [f64; 3],
        cell: f64,
        band: f64,
        lipschitz: f64,
        dense_top: bool,
        top0: [i64; 3],
        top: [i64; 3],
        edge_angle: f64,
        coords: Vec<PyReadonlyArray2<'_, i32>>,
        sdf: Vec<PyReadonlyArray2<'_, u8>>,
        edge_cell: PyReadonlyArray1<'_, u32>,
        edge_planes: PyReadonlyArray2<'_, u8>,
    ) -> PyResult<Self> {
        guard("BrickGen", || {
            if coords.len() != sdf.len() {
                return Err(PyValueError::new_err("BrickGen: one sdf array per level"));
            }
            let grid = Grid {
                origin,
                cell,
                band,
                lipschitz,
                dense_top,
                top0,
                top,
                levels: coords.len(),
                edge_angle,
            };
            let ec = edge_cell
                .as_slice()
                .map_err(|_| PyValueError::new_err("edge_cell must be contiguous"))?;
            let ep = edge_planes
                .as_slice()
                .map_err(|_| PyValueError::new_err("edge_planes must be contiguous"))?;
            if ep.len() != ec.len() * EDGE_BYTES {
                return Err(PyValueError::new_err(
                    "BrickGen: edge_planes must be (len(edge_cell), 10)",
                ));
            }
            let mut levels = Vec::with_capacity(coords.len());
            for (lv, (c, s)) in coords.iter().zip(&sdf).enumerate() {
                let a = c.as_array();
                let sv = s
                    .as_slice()
                    .map_err(|_| PyValueError::new_err("sdf must be contiguous"))?;
                if a.ncols() != 3 || s.shape()[1] != PAGE || s.shape()[0] != a.nrows() {
                    return Err(PyValueError::new_err(
                        "BrickGen: coords (n, 3) and sdf (n, 512) per level",
                    ));
                }
                let mut keys = Vec::with_capacity(a.nrows());
                for r in a.rows() {
                    let b = [r[0] as i64, r[1] as i64, r[2] as i64];
                    if b.iter().any(|x| *x < 0 || *x >= MAX_COORD) {
                        return Err(PyValueError::new_err("BrickGen: brick coords out of range"));
                    }
                    keys.push(morton(b));
                }
                if keys.windows(2).any(|w| w[1] <= w[0]) {
                    return Err(PyValueError::new_err(format!(
                        "level {lv}: bricks must be in Morton order without repeats"
                    )));
                }
                let mut pages: Vec<Vec<u8>> = sv.chunks(PAGE).map(|x| x.to_vec()).collect();
                if lv == 0 {
                    for (i, cell) in ec.iter().enumerate() {
                        let b = (*cell >> 9) as usize;
                        if b >= pages.len() || (i > 0 && ec[i - 1] >= *cell) {
                            return Err(PyValueError::new_err(
                                "BrickGen: edge cells must be sorted and in range",
                            ));
                        }
                        pages[b].extend(((*cell & 511) as u16).to_le_bytes());
                        pages[b].extend(&ep[i * EDGE_BYTES..(i + 1) * EDGE_BYTES]);
                    }
                }
                let pages: Vec<Page> = pages.into_iter().map(Page::from).collect();
                levels.push(py.detach(|| Level::from_sorted(keys, pages)));
            }
            Ok(BrickGen {
                grid,
                levels,
                hash: OnceLock::new(),
            })
        })
    }

    #[getter]
    fn origin(&self) -> [f64; 3] {
        self.grid.origin
    }
    #[getter]
    fn cell(&self) -> f64 {
        self.grid.cell
    }
    #[getter]
    fn band(&self) -> f64 {
        self.grid.band
    }
    #[getter]
    fn lipschitz(&self) -> f64 {
        self.grid.lipschitz
    }
    #[getter]
    fn dense_top(&self) -> bool {
        self.grid.dense_top
    }
    #[getter]
    fn top0(&self) -> [i64; 3] {
        self.grid.top0
    }
    #[getter]
    fn top(&self) -> [i64; 3] {
        self.grid.top
    }
    #[getter]
    fn levels(&self) -> usize {
        self.grid.levels
    }
    #[getter]
    fn edge_angle(&self) -> Option<f64> {
        (self.grid.edge_angle >= 0.0).then_some(self.grid.edge_angle)
    }

    fn count(&self, lv: usize) -> PyResult<usize> {
        Ok(self.level_ref(lv)?.count())
    }

    fn keys<'py>(&self, py: Python<'py>, lv: usize) -> PyResult<Bound<'py, PyArray1<u64>>> {
        Ok(self.level_ref(lv)?.keys().into_pyarray(py))
    }

    /// (coords (n, 3) int32, sdf (n, 512) uint8) of a level in Morton order: the bytes a GPU uploads.
    fn level<'py>(&self, py: Python<'py>, lv: usize) -> PyResult<LevelOut<'py>> {
        let l = self.level_ref(lv)?;
        let n = l.count();
        let mut c = Vec::with_capacity(n * 3);
        let mut s = Vec::with_capacity(n * PAGE);
        for ch in &l.chunks {
            for (k, p) in ch.keys.iter().zip(&ch.pages) {
                let b = unmorton(*k);
                c.extend([b[0] as i32, b[1] as i32, b[2] as i32]);
                s.extend_from_slice(&p[..PAGE]);
            }
        }
        let c = numpy::ndarray::Array2::from_shape_vec((n, 3), c).expect("shape");
        let s = numpy::ndarray::Array2::from_shape_vec((n, PAGE), s).expect("shape");
        Ok((c.into_pyarray(py), s.into_pyarray(py)))
    }

    /// Level 0's sharp-edge records as Level.edge_cell (brick * 512 + cell) and edge_planes (m, 10).
    fn edges<'py>(&self, py: Python<'py>) -> PyResult<EdgesOut<'py>> {
        let mut cells = Vec::new();
        let mut planes = Vec::new();
        if let Some(l) = self.levels.first() {
            let mut i = 0u32;
            for ch in &l.chunks {
                for p in &ch.pages {
                    for r in p[PAGE..].chunks(EDGE_REC) {
                        cells.push(i * 512 + u16::from_le_bytes([r[0], r[1]]) as u32);
                        planes.extend_from_slice(&r[2..]);
                    }
                    i += 1;
                }
            }
        }
        let m = cells.len();
        let planes =
            numpy::ndarray::Array2::from_shape_vec((m, EDGE_BYTES), planes).expect("shape");
        Ok((cells.into_pyarray(py), planes.into_pyarray(py)))
    }

    /// Content hash `sha256:<hex>`: the same bricks give the same hash however they were made.
    fn hash(&self, py: Python<'_>) -> String {
        if let Some(h) = self.hash.get() {
            return h.clone();
        }
        let h = py.detach(|| {
            for l in &self.levels {
                l.chunks.par_iter().for_each(|c| {
                    c.digest();
                });
            }
            let mut h = Sha256::new();
            h.update(self.grid.header());
            for (lv, l) in self.levels.iter().enumerate() {
                h.update((lv as u32).to_le_bytes());
                h.update((l.cids.len() as u64).to_le_bytes());
                for (cid, c) in l.cids.iter().zip(&l.chunks) {
                    h.update(cid.to_le_bytes());
                    h.update(c.digest());
                }
            }
            let d = h.finalize();
            let mut s = String::from("sha256:");
            for b in d {
                s.push_str(&format!("{b:02x}"));
            }
            s
        });
        self.hash.get_or_init(|| h).clone()
    }

    /// (chunk id, sha256 hex digest) of each chunk of a level, in order: a store's manifest.
    fn chunk_list(&self, py: Python<'_>, lv: usize) -> PyResult<Vec<(u64, String)>> {
        let l = self.level_ref(lv)?;
        Ok(py.detach(|| {
            l.chunks
                .par_iter()
                .zip(l.cids.par_iter())
                .map(|(c, cid)| {
                    (
                        *cid,
                        c.digest().iter().map(|b| format!("{b:02x}")).collect(),
                    )
                })
                .collect()
        }))
    }

    /// Chunk `i` of a level as stored on disk (its digest is the sha256 of these bytes).
    fn chunk_bytes<'py>(
        &self,
        py: Python<'py>,
        lv: usize,
        i: usize,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let c = self
            .level_ref(lv)?
            .chunks
            .get(i)
            .ok_or_else(|| PyValueError::new_err(format!("BrickGen: no chunk {i}")))?;
        Ok(pyo3::types::PyBytes::new(py, &c.raw()))
    }

    /// A generation from its grid and, per level, [(chunk id, raw bytes)] in order (chunk_bytes).
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn from_chunks(
        origin: [f64; 3],
        cell: f64,
        band: f64,
        lipschitz: f64,
        dense_top: bool,
        top0: [i64; 3],
        top: [i64; 3],
        edge_angle: Option<f64>,
        levels: Vec<Vec<(u64, pyo3::pybacked::PyBackedBytes)>>,
    ) -> PyResult<BrickGen> {
        guard("BrickGen.from_chunks", || {
            let mut out = Vec::with_capacity(levels.len());
            for lv in &levels {
                if lv.windows(2).any(|w| w[1].0 <= w[0].0) {
                    return Err(PyValueError::new_err("brick chunks must be in order"));
                }
                let mut l = Level::default();
                for (cid, raw) in lv {
                    l.cids.push(*cid);
                    l.chunks.push(Arc::new(
                        Chunk::from_raw(raw, *cid).map_err(PyValueError::new_err)?,
                    ));
                }
                out.push(l);
            }
            let grid = Grid {
                origin,
                cell,
                band,
                lipschitz,
                dense_top,
                top0,
                top,
                levels: out.len(),
                edge_angle: edge_angle.filter(|a| *a >= 0.0).unwrap_or(-1.0),
            };
            Ok(BrickGen {
                grid,
                levels: out,
                hash: OnceLock::new(),
            })
        })
    }

    /// Bytes of pages and page-table entries this generation holds (shared or not).
    fn nbytes(&self) -> usize {
        self.levels
            .iter()
            .flat_map(|l| &l.chunks)
            .map(|c| c.pages.iter().map(|p| p.len()).sum::<usize>() + ENTRY_BYTES * c.keys.len())
            .sum()
    }

    /// Bytes of the chunks and pages this generation holds and none of `others` does (by identity).
    fn bytes_alone(&self, others: Vec<Option<PyRef<'_, BrickGen>>>) -> usize {
        let me = self as *const BrickGen;
        let others: Vec<&BrickGen> = others
            .iter()
            .flatten()
            .map(|o| &**o)
            .filter(|o| !std::ptr::eq(*o, me))
            .collect();
        let mut total = 0usize;
        for (lv, l) in self.levels.iter().enumerate() {
            let theirs: Vec<HashMap<u64, &Arc<Chunk>>> = others
                .iter()
                .map(|o| {
                    o.levels
                        .get(lv)
                        .map(|ol| ol.cids.iter().copied().zip(&ol.chunks).collect())
                        .unwrap_or_default()
                })
                .collect();
            for (cid, c) in l.cids.iter().zip(&l.chunks) {
                let same: Vec<&Arc<Chunk>> =
                    theirs.iter().filter_map(|t| t.get(cid).copied()).collect();
                if same.iter().any(|s| Arc::ptr_eq(s, c)) {
                    continue;
                }
                total += ENTRY_BYTES * c.keys.len();
                let held: HashSet<*const u8> = same
                    .iter()
                    .flat_map(|s| s.pages.iter().map(|p| p.as_ptr()))
                    .collect();
                total += c
                    .pages
                    .iter()
                    .filter(|p| !held.contains(&p.as_ptr()))
                    .map(|p| p.len())
                    .sum::<usize>();
            }
        }
        total
    }

    /// CSG or a sculpt dab on the bricks the brush can reach (gen.BrickGen.edit). Returns the new generation
    /// and the dirty list {"levels": [{"changed", "added", "removed"}], "top0", "top"}.
    #[pyo3(signature = (brush, op="union", blend=0.0, strength=0.0, keep=1.8))]
    fn edit<'py>(
        &self,
        py: Python<'py>,
        brush: &Bound<'py, PyDict>,
        op: &str,
        blend: f64,
        strength: f64,
        keep: f64,
    ) -> PyResult<(BrickGen, Bound<'py, PyDict>)> {
        let br = brush_of(brush)?;
        let op = match op {
            "union" => Op::Union,
            "subtract" => Op::Subtract,
            "intersect" => Op::Intersect,
            "offset" => Op::Offset,
            _ => {
                return Err(PyValueError::new_err(format!(
                "edit op must be one of ('union', 'subtract', 'intersect', 'offset'), got {op:?}"
            )))
            }
        };
        if blend < 0.0 || !blend.is_finite() || !strength.is_finite() {
            return Err(PyValueError::new_err(
                "blend must be >= 0 and strength finite",
            ));
        }
        let (levels, top0, top, dirty) = guard("BrickGen.edit", || {
            py.detach(|| edit(&self.grid, &self.levels, &br, op, blend, strength, keep))
                .map_err(PyValueError::new_err)
        })?;
        let mut grid = self.grid.clone();
        grid.top0 = top0;
        grid.top = top;
        let out = PyDict::new(py);
        let lst = pyo3::types::PyList::empty(py);
        for d in dirty {
            let e = PyDict::new(py);
            e.set_item("changed", d.changed.into_pyarray(py))?;
            e.set_item("added", d.added.into_pyarray(py))?;
            e.set_item("removed", d.removed.into_pyarray(py))?;
            lst.append(e)?;
        }
        out.set_item("levels", lst)?;
        out.set_item("top0", top0)?;
        out.set_item("top", top)?;
        Ok((
            BrickGen {
                grid,
                levels,
                hash: OnceLock::new(),
            },
            out,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unmorton_inverts_morton() {
        for c in [[0, 0, 0], [1, 2, 3], [2_097_151, 5, 77], [12345, 54321, 1]] {
            assert_eq!(unmorton(morton(c)), c);
        }
    }

    #[test]
    fn in_box_finds_what_a_scan_finds() {
        let mut keys: Vec<u64> = Vec::new();
        for x in 0..40i64 {
            for y in 0..40i64 {
                for z in [3i64, 17, 30] {
                    keys.push(morton([x, y, z + (x * y) % 5]));
                }
            }
        }
        keys.sort_unstable();
        keys.dedup();
        let pages: Vec<Page> = keys.iter().map(|_| Page::from(vec![0u8; PAGE])).collect();
        let l = Level::from_sorted(keys.clone(), pages);
        // a small box (chunk lookups) and a big one (a pass over the chunks)
        for (c0, c1) in [
            ([5, 6, 2], [11, 9, 19]),
            ([0, 0, 0], [500, 500, 500]),
            ([9, 9, 9], [8, 20, 20]),
        ] {
            let mut got: Vec<u64> = l.in_box(c0, c1).into_iter().map(|x| x.0).collect();
            got.sort_unstable();
            let want: Vec<u64> = keys
                .iter()
                .copied()
                .filter(|k| in_box(unmorton(*k), c0, c1))
                .collect();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn a_fork_shares_untouched_chunks() {
        let keys: Vec<u64> = (0..10_000u64).map(|i| i * 3).collect();
        let pages: Vec<Page> = keys.iter().map(|_| Page::from(vec![1u8; PAGE])).collect();
        let l = Level::from_sorted(keys, pages);
        let mut ch = BTreeMap::new();
        ch.insert(30u64, Page::from(vec![2u8; PAGE]));
        let f = l.fork(&ch, &HashSet::new());
        assert_eq!(f.count(), l.count());
        let shared = f
            .chunks
            .iter()
            .zip(&l.chunks)
            .filter(|(a, b)| Arc::ptr_eq(a, b))
            .count();
        assert_eq!(shared, l.chunks.len() - 1);
    }
}
