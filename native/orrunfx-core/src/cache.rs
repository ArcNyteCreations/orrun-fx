// SPDX-License-Identifier: GPL-3.0-or-later
//! The frame cache: an append-only file of checksummed records that survives a crash or a kill at any
//! moment (docs/NATIVE_CORE.md, "Frame cache"). The pure-Python twin is orrunfx/core/framecache.py; both
//! write the same bytes for the raw codec and read each other's files.
//!
//! Record layout (little-endian):
//!   b"ORC1" | kind u8 | 0u8 0u8 0u8 | header_len u32 | payload_len u64 | header (JSON) | payload | crc32 u32
//! The crc covers everything from `kind` to the end of the payload.
//! kind 1 = array part, 2 = commit (a frame is complete), 3 = meta (free JSON, no payload).
//! A reader keeps only frames with a commit record and stops at the first damaged or cut-off record.
//! A writer opened on an existing file cuts it back to the end of its last commit, then appends.
//! Arrays are split into parts of at most `chunk_rows` rows; parts compress in parallel with the GIL
//! released.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

use numpy::ndarray::Array1;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use serde_json::{json, Value};

const MAGIC: &[u8; 4] = b"ORC1";
const KIND_ARRAY: u8 = 1;
const KIND_COMMIT: u8 = 2;
const KIND_META: u8 = 3;
const FIXED: usize = 4 + 4 + 4 + 8; // magic, kind + pad, header_len, payload_len
pub(crate) const MAX_HEADER: u32 = 1 << 20;
// zstd turns a 128 KiB block of one byte into a few bytes; real cache parts stay far below this ratio
const MAX_ZSTD_RATIO: usize = 1 << 16;

fn io_err(e: std::io::Error, path: &std::path::Path) -> PyErr {
    PyIOError::new_err(format!("{}: {e}", path.display()))
}

fn record_bytes_prefix(kind: u8, header: &[u8], payload_len: u64) -> Vec<u8> {
    let mut b = Vec::with_capacity(FIXED + header.len());
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&[kind, 0, 0, 0]);
    b.extend_from_slice(&(header.len() as u32).to_le_bytes());
    b.extend_from_slice(&payload_len.to_le_bytes());
    b.extend_from_slice(header);
    b
}

pub(crate) fn write_record(
    w: &mut impl Write,
    kind: u8,
    header: &[u8],
    payload: &[u8],
) -> std::io::Result<()> {
    let prefix = record_bytes_prefix(kind, header, payload.len() as u64);
    let mut crc = crc32fast::Hasher::new();
    crc.update(&prefix[4..]);
    crc.update(payload);
    w.write_all(&prefix)?;
    w.write_all(payload)?;
    w.write_all(&crc.finalize().to_le_bytes())
}

/// Item size from a numpy dtype string such as "<f4" or "|u1" (1 when unknown).
fn item_size(dtype: &str) -> usize {
    dtype
        .trim_start_matches(['<', '>', '|', '='])
        .get(1..)
        .and_then(|n| n.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(1)
}

/// Byte shuffle: byte j of every item goes together (all first bytes, then all second bytes, ...). Floats
/// of a smooth sim then compress several times better. Lengths that are not a whole number of items are
/// left as they are.
fn shuffle(src: &[u8], k: usize) -> Vec<u8> {
    if k <= 1 || !src.len().is_multiple_of(k) {
        return src.to_vec();
    }
    let n = src.len() / k;
    let mut out = vec![0u8; src.len()];
    for (i, item) in src.chunks_exact(k).enumerate() {
        for (j, &b) in item.iter().enumerate() {
            out[j * n + i] = b;
        }
    }
    out
}

fn unshuffle(src: &[u8], k: usize, dst: &mut [u8]) {
    if k <= 1 || !src.len().is_multiple_of(k) {
        dst.copy_from_slice(src);
        return;
    }
    let n = src.len() / k;
    for (i, item) in dst.chunks_exact_mut(k).enumerate() {
        for (j, b) in item.iter_mut().enumerate() {
            *b = src[j * n + i];
        }
    }
}

/// One record found by a scan: its kind, parsed header, and where its payload sits in the file.
pub(crate) struct Found {
    kind: u8,
    header: Value,
    payload_at: u64,
    payload_len: u64,
    end: u64,
}

/// Read records from the start until the file ends or a record is damaged. Returns the records and the
/// end offset of the last commit record (everything after it belongs to an unfinished frame).
/// Generic over the reader so the fuzz target (fuzz/, `crate::fuzzing`) can feed it bytes from memory.
pub(crate) fn scan<F: Read + Seek>(file: &mut F) -> std::io::Result<(Vec<Found>, u64)> {
    let len = file.seek(SeekFrom::End(0))?;
    file.seek(SeekFrom::Start(0))?;
    let mut r = std::io::BufReader::with_capacity(1 << 20, file);
    let mut at = 0u64;
    let mut out = Vec::new();
    let mut last_commit_end = 0u64;
    let mut fixed = [0u8; FIXED];
    let mut buf = Vec::new();
    loop {
        if at + FIXED as u64 > len || r.read_exact(&mut fixed).is_err() {
            break;
        }
        if &fixed[..4] != MAGIC {
            break;
        }
        let kind = fixed[4];
        let hlen = u32::from_le_bytes(fixed[8..12].try_into().unwrap());
        let plen = u64::from_le_bytes(fixed[12..20].try_into().unwrap());
        // saturating: a hostile payload length near u64::MAX must fail the `end > len` check below, not
        // overflow (a panic in debug builds, a wrapped and passing check in release)
        let end = (at + FIXED as u64 + hlen as u64)
            .saturating_add(plen)
            .saturating_add(4);
        if !(KIND_ARRAY..=KIND_META).contains(&kind) || hlen > MAX_HEADER || end > len {
            break;
        }
        let mut crc = crc32fast::Hasher::new();
        crc.update(&fixed[4..]);
        let mut header = vec![0u8; hlen as usize];
        if r.read_exact(&mut header).is_err() {
            break;
        }
        crc.update(&header);
        // stream the payload through the checksum in 1 MiB pieces
        let mut left = plen;
        let mut ok = true;
        while left > 0 {
            let n = left.min(1 << 20) as usize;
            buf.resize(n, 0);
            if r.read_exact(&mut buf).is_err() {
                ok = false;
                break;
            }
            crc.update(&buf);
            left -= n as u64;
        }
        let mut tail = [0u8; 4];
        if !ok || r.read_exact(&mut tail).is_err() || u32::from_le_bytes(tail) != crc.finalize() {
            break;
        }
        let Ok(header) = serde_json::from_slice::<Value>(&header) else {
            break;
        };
        out.push(Found {
            kind,
            header,
            payload_at: at + FIXED as u64 + hlen as u64,
            payload_len: plen,
            end,
        });
        if kind == KIND_COMMIT {
            last_commit_end = end;
        }
        at = end;
    }
    Ok((out, last_commit_end))
}

/// Writes frames to a cache file. Opening an existing file keeps its committed frames and drops any
/// unfinished one, so a recording can carry on after a crash.
#[pyclass(module = "orrunfx_core")]
pub struct CacheWriter {
    path: PathBuf,
    out: Option<BufWriter<File>>,
    codec: String,
    level: i32,
    chunk_rows: usize,
    /// bytes written to disk, after compression
    #[pyo3(get)]
    bytes_written: u64,
    /// frames kept from an existing file when it was opened
    #[pyo3(get)]
    kept_frames: Vec<i64>,
}

#[pymethods]
impl CacheWriter {
    #[new]
    #[pyo3(signature = (path, codec="zstd", level=1, chunk_rows=65536))]
    fn new(path: PathBuf, codec: &str, level: i32, chunk_rows: usize) -> PyResult<Self> {
        if codec != "raw" && codec != "zstd" {
            return Err(PyValueError::new_err(format!(
                "codec must be raw or zstd, not {codec:?}"
            )));
        }
        if chunk_rows == 0 {
            return Err(PyValueError::new_err("chunk_rows must be above 0"));
        }
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|e| io_err(e, &path))?;
        let (found, keep) = scan(&mut f).map_err(|e| io_err(e, &path))?;
        f.set_len(keep).map_err(|e| io_err(e, &path))?;
        f.seek(SeekFrom::Start(keep))
            .map_err(|e| io_err(e, &path))?;
        let kept_frames = found
            .iter()
            .filter(|r| r.kind == KIND_COMMIT && r.end <= keep)
            .filter_map(|r| r.header.get("frame").and_then(Value::as_i64))
            .collect();
        Ok(CacheWriter {
            path,
            out: Some(BufWriter::with_capacity(8 << 20, f)),
            codec: codec.to_string(),
            level,
            chunk_rows,
            bytes_written: keep,
            kept_frames,
        })
    }

    /// Append one array to `frame`. `data` is the array's bytes (C order); `shape[0]` rows are split into
    /// parts of at most chunk_rows. Nothing counts until commit(frame).
    #[pyo3(signature = (frame, name, dtype, shape, data))]
    fn write(
        &mut self,
        py: Python<'_>,
        frame: i64,
        name: &str,
        dtype: &str,
        shape: Vec<usize>,
        data: PyReadonlyArray1<'_, u8>,
    ) -> PyResult<()> {
        let bytes = data
            .as_slice()
            .map_err(|_| PyValueError::new_err("data must be contiguous bytes"))?;
        // rows of the first axis (a scalar or 0-d array is one row); empty arrays are one empty part
        let nrows = if shape.is_empty() { 1 } else { shape[0] };
        if nrows > 0 && bytes.len() % nrows != 0 {
            return Err(PyValueError::new_err(format!(
                "{} bytes do not split into {nrows} rows",
                bytes.len()
            )));
        }
        let row_bytes = bytes.len().checked_div(nrows).unwrap_or(0);
        let parts = nrows.div_ceil(self.chunk_rows).max(1);
        let (codec, level, chunk_rows) = (self.codec.clone(), self.level, self.chunk_rows);
        let path = self.path.clone();
        let out = self
            .out
            .as_mut()
            .ok_or_else(|| PyIOError::new_err("the cache is closed"))?;
        let name = name.to_string();
        let dtype = dtype.to_string();
        let item = item_size(&dtype);
        let written = py.detach(|| -> std::io::Result<u64> {
            let spans: Vec<(usize, usize)> = (0..parts)
                .map(|p| { let r0 = p * chunk_rows; (r0, (nrows - r0).min(chunk_rows)) })
                .map(|(r0, n)| if nrows == 0 { (0, 0) } else { (r0, n) })
                .collect();
            let packed: Vec<std::io::Result<Vec<u8>>> = if codec == "zstd" {
                spans.par_iter().map(|&(r0, n)| {
                    let src = if nrows == 0 { bytes } else { &bytes[r0 * row_bytes..(r0 + n) * row_bytes] };
                    zstd::bulk::compress(&shuffle(src, item), level)
                }).collect()
            } else {
                Vec::new()
            };
            let mut written = 0u64;
            for (p, &(r0, n)) in spans.iter().enumerate() {
                let raw: &[u8] = if nrows == 0 { bytes } else { &bytes[r0 * row_bytes..(r0 + n) * row_bytes] };
                let payload: &[u8] = if codec == "zstd" {
                    match &packed[p] { Ok(v) => v, Err(e) => return Err(std::io::Error::other(e.to_string())) }
                } else {
                    raw
                };
                let shuf = if codec == "zstd" && item > 1 && raw.len().is_multiple_of(item) { item } else { 1 };
                let header = json!({"codec": codec, "dtype": dtype, "shuffle": shuf, "frame": frame, "name": name, "part": p,
                                    "parts": parts, "raw": raw.len(), "row0": r0, "rows": n, "shape": shape});
                let h = serde_json::to_vec(&header).expect("json");
                write_record(out, KIND_ARRAY, &h, payload)?;
                written += (FIXED + h.len() + payload.len() + 4) as u64;
            }
            Ok(written)
        }).map_err(|e| io_err(e, &path))?;
        self.bytes_written += written;
        Ok(())
    }

    /// Mark `frame` complete and push it to disk (flush and fsync). A crash after this keeps it.
    fn commit(&mut self, py: Python<'_>, frame: i64) -> PyResult<()> {
        let path = self.path.clone();
        let out = self
            .out
            .as_mut()
            .ok_or_else(|| PyIOError::new_err("the cache is closed"))?;
        let h = serde_json::to_vec(&json!({"frame": frame})).expect("json");
        let n = (FIXED + h.len() + 4) as u64;
        py.detach(|| -> std::io::Result<()> {
            write_record(out, KIND_COMMIT, &h, &[])?;
            out.flush()?;
            out.get_ref().sync_data()
        })
        .map_err(|e| io_err(e, &path))?;
        self.bytes_written += n;
        Ok(())
    }

    /// Append a meta record (any JSON text: fps, names of faces, scene info). Kept with the next commit.
    fn meta(&mut self, json_text: &str) -> PyResult<()> {
        let v: Value =
            serde_json::from_str(json_text).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let h = serde_json::to_vec(&v).expect("json");
        let path = self.path.clone();
        let out = self
            .out
            .as_mut()
            .ok_or_else(|| PyIOError::new_err("the cache is closed"))?;
        write_record(out, KIND_META, &h, &[]).map_err(|e| io_err(e, &path))?;
        self.bytes_written += (FIXED + h.len() + 4) as u64;
        Ok(())
    }

    fn close(&mut self) -> PyResult<()> {
        if let Some(mut out) = self.out.take() {
            out.flush().map_err(|e| io_err(e, &self.path))?;
        }
        Ok(())
    }
}

struct Part {
    payload_at: u64,
    payload_len: u64,
    codec: String,
    raw: usize,
    row0: usize,
    shuffle: usize,
}

struct Entry {
    dtype: String,
    shape: Vec<usize>,
    parts: Vec<Part>,
}

/// Committed arrays and meta records of a scan, as `CacheReader` holds them (records past `keep`, the end of
/// the last commit, belong to an unfinished frame and are dropped).
type Frames = BTreeMap<i64, BTreeMap<String, Entry>>;

fn index(found: Vec<Found>, keep: u64) -> (Frames, Vec<String>) {
    let committed: BTreeSet<i64> = found
        .iter()
        .filter(|r| r.kind == KIND_COMMIT)
        .filter_map(|r| r.header.get("frame").and_then(Value::as_i64))
        .collect();
    let mut frames: BTreeMap<i64, BTreeMap<String, Entry>> = BTreeMap::new();
    let mut metas = Vec::new();
    for r in found.into_iter().filter(|r| r.end <= keep) {
        match r.kind {
            KIND_META => metas.push(r.header.to_string()),
            KIND_ARRAY => {
                let h = &r.header;
                let (Some(frame), Some(name)) = (h["frame"].as_i64(), h["name"].as_str()) else {
                    continue;
                };
                if !committed.contains(&frame) {
                    continue;
                }
                let shape: Vec<usize> = h["shape"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_u64().map(|x| x as usize))
                            .collect()
                    })
                    .unwrap_or_default();
                let part = Part {
                    payload_at: r.payload_at,
                    payload_len: r.payload_len,
                    codec: h["codec"].as_str().unwrap_or("raw").to_string(),
                    raw: h["raw"].as_u64().unwrap_or(0) as usize,
                    row0: h["row0"].as_u64().unwrap_or(0) as usize,
                    shuffle: h["shuffle"].as_u64().unwrap_or(1) as usize,
                };
                let e = frames
                    .entry(frame)
                    .or_default()
                    .entry(name.to_string())
                    .or_insert_with(|| Entry {
                        dtype: h["dtype"].as_str().unwrap_or("|u1").to_string(),
                        shape,
                        parts: Vec::new(),
                    });
                if part.row0 == 0 {
                    e.parts.clear(); // the same name written again in a frame: the last one wins
                }
                e.parts.push(part);
            }
            _ => {}
        }
    }
    (frames, metas)
}

/// Reads the committed frames of a cache file (written by CacheWriter or the Python twin).
#[pyclass(module = "orrunfx_core")]
pub struct CacheReader {
    path: PathBuf,
    frames: Frames,
    metas: Vec<String>,
}

#[pymethods]
impl CacheReader {
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let mut f = File::open(&path).map_err(|e| io_err(e, &path))?;
        let (found, keep) = py.detach(|| scan(&mut f)).map_err(|e| io_err(e, &path))?;
        let (frames, metas) = index(found, keep);
        Ok(CacheReader {
            path,
            frames,
            metas,
        })
    }

    /// Committed frames, in order.
    fn frames(&self) -> Vec<i64> {
        self.frames.keys().copied().collect()
    }

    /// Array names stored for `frame`.
    fn names(&self, frame: i64) -> Vec<String> {
        self.frames
            .get(&frame)
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// Meta records, as JSON text, in file order.
    fn metas(&self) -> Vec<String> {
        self.metas.clone()
    }

    /// (dtype, shape) of one array.
    fn info(&self, frame: i64, name: &str) -> PyResult<(String, Vec<usize>)> {
        let e = self.entry(frame, name)?;
        Ok((e.dtype.clone(), e.shape.clone()))
    }

    /// The raw bytes of one array (decompressed in parallel, GIL released).
    fn read<'py>(
        &self,
        py: Python<'py>,
        frame: i64,
        name: &str,
    ) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let e = self.entry(frame, name)?;
        let total = parts_total(e).map_err(|why| {
            PyValueError::new_err(format!(
                "{name} at frame {frame}: {why} (damaged or crafted file)"
            ))
        })?;
        let path = self.path.clone();
        let out = py
            .detach(|| decode(e, total, || File::open(&path)))
            .map_err(|err| io_err(err, &self.path))?;
        Ok(Array1::from_vec(out).into_pyarray(py))
    }
}

/// The bytes an entry's parts add up to, after checking each part's claimed size against what its stored bytes
/// can hold. The sizes come from the file, so they are checked before anything is allocated: a crafted or
/// damaged file is an error, never an allocation abort that takes the app down (review 2026-12-13, SEC-14).
fn parts_total(e: &Entry) -> Result<usize, String> {
    let mut total: usize = 0;
    for p in &e.parts {
        let max = if p.codec == "zstd" {
            (p.payload_len as usize).saturating_mul(MAX_ZSTD_RATIO)
        } else {
            p.payload_len as usize
        };
        if p.raw > max {
            return Err(format!(
                "a part claims {} bytes from {} stored bytes",
                p.raw, p.payload_len
            ));
        }
        total = total
            .checked_add(p.raw)
            .ok_or_else(|| "the parts' sizes overflow".to_string())?;
    }
    Ok(total)
}

/// Decode an entry's parts (in parallel) into one buffer of `total` bytes (from `parts_total`). `open` gives a
/// fresh reader of the file per part: the file itself, or the bytes in memory for the fuzz target.
fn decode<R: Read + Seek>(
    e: &Entry,
    total: usize,
    open: impl Fn() -> std::io::Result<R> + Sync,
) -> std::io::Result<Vec<u8>> {
    // probe first: an allocation the system refuses is an error here, not an abort; then a zeroed
    // allocation, whose pages are only mapped when written, so memory is spent only on bytes that
    // really decompress (a part that comes out short is an error below)
    Vec::<u8>::new().try_reserve_exact(total).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::OutOfMemory,
            "not enough memory for this array",
        )
    })?;
    let mut out = vec![0u8; total];
    let mut slices: Vec<&mut [u8]> = Vec::with_capacity(e.parts.len());
    let mut rest: &mut [u8] = &mut out;
    for p in &e.parts {
        let (a, b) = rest.split_at_mut(p.raw);
        slices.push(a);
        rest = b;
    }
    e.parts
        .par_iter()
        .zip(slices.into_par_iter())
        .try_for_each(|(p, dst)| -> std::io::Result<()> {
            let mut f = open()?;
            f.seek(SeekFrom::Start(p.payload_at))?;
            let mut buf = vec![0u8; p.payload_len as usize];
            f.read_exact(&mut buf)?;
            if p.codec == "zstd" {
                let plain = zstd::bulk::decompress(&buf, p.raw)?;
                if plain.len() != p.raw {
                    return Err(std::io::Error::other(
                        "a part decompressed to the wrong size",
                    ));
                }
                unshuffle(&plain, p.shuffle, dst);
            } else {
                if buf.len() != p.raw {
                    return Err(std::io::Error::other("a raw part has the wrong size"));
                }
                dst.copy_from_slice(&buf);
            }
            Ok(())
        })?;
    Ok(out)
}

impl CacheReader {
    fn entry(&self, frame: i64, name: &str) -> PyResult<&Entry> {
        self.frames
            .get(&frame)
            .and_then(|m| m.get(name))
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "no {name:?} in frame {frame} of {}",
                    self.path.display()
                ))
            })
    }
}

/// Fuzzing entry point (`crate::fuzzing::cache_read`): open a cache held in memory as `CacheReader` opens a
/// file, then read every committed array. Returns how many arrays decoded. Whatever the bytes, it must end in
/// an error or a buffer of exactly the size the checked headers add up to: never a panic, and never an
/// allocation larger than the headers that `parts_total` accepted.
pub(crate) fn read_all(bytes: &[u8]) -> usize {
    let Ok((found, keep)) = scan(&mut std::io::Cursor::new(bytes)) else {
        return 0;
    };
    let (frames, _metas) = index(found, keep);
    let mut decoded = 0;
    for entries in frames.values() {
        for e in entries.values() {
            let Ok(total) = parts_total(e) else { continue };
            if let Ok(out) = decode(e, total, || Ok(std::io::Cursor::new(bytes))) {
                assert_eq!(
                    out.len(),
                    total,
                    "decoded size differs from the checked total"
                );
                decoded += 1;
            }
        }
    }
    decoded
}

/// One array record of `crate::fuzzing::cache_read_records`, as fields the fuzzer picks.
pub type FuzzPart = (u8, bool, bool, u32, u8, u8, Vec<u8>, bool);

/// Write fuzzer-chosen array parts (frame, name, zstd, claimed raw size or 0 for the true one, row0 step,
/// shuffle, payload, commit after it) as a cache with valid checksums and well-formed headers, so hostile
/// `raw`, `row0` and `shuffle` values reach `CacheReader::read`'s logic, then read it all back.
pub(crate) fn read_records(parts: &[FuzzPart]) -> usize {
    let mut file = Vec::new();
    for (frame, name, zstd_, raw, row0, shuffle, payload, commit) in parts {
        let frame = (frame % 4) as i64;
        let stored = if *zstd_ {
            zstd::bulk::compress(payload, 1).expect("compress in memory")
        } else {
            payload.clone()
        };
        let raw = if *raw == 0 {
            payload.len() as u64
        } else {
            *raw as u64
        };
        let h = json!({"codec": if *zstd_ { "zstd" } else { "raw" }, "dtype": "<f4", "shuffle": shuffle,
                       "frame": frame, "name": if *name { "P" } else { "v" }, "part": 0,
                       "row0": (*row0 % 3) as u64 * 16, "raw": raw, "shape": [payload.len() / 4]});
        let h = serde_json::to_vec(&h).expect("json");
        write_record(&mut file, KIND_ARRAY, &h, &stored).expect("write to memory");
        if *commit {
            let c = serde_json::to_vec(&json!({"frame": frame})).expect("json");
            write_record(&mut file, KIND_COMMIT, &c, &[]).expect("write to memory");
        }
    }
    read_all(&file)
}
