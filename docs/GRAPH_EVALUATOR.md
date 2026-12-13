# The graph evaluator (parallel, headless)

Code: `orrunfx/core/evaluator.py` (the evaluator), `orrunfx/core/graphcli.py` (`orrunfx-graph`).
`Graph.cook` and `Graph.evaluate` run through it, so the app, MCP and scripts all cook the same way.

## What it does

- **Branches cook side by side.** A node is ready when everything it reads has cooked. Ready geometry nodes go
  to a thread pool; numpy and the Rust core release the GIL, so independent branches really run at once. A lone
  ready node (a chain) cooks on the calling thread, with no hand-off cost.
- **Same answer as the one-at-a-time walk.** Keys, values, `cooked` and `reused` (in order) match the serial
  walk in `nodegraph._Run`. When several nodes fail, the error raised is the one the serial walk would hit
  first. `tests/core/test_evaluator.py` checks this against `_Run` with 1, 2 and 4 threads.
- **No recursion.** Keys and the plan use explicit stacks; a 5000-node chain cooks (the old walk stopped near
  Python's recursion limit, about 1000 deep).
- **Cancel, progress, timings.** `Evaluator(cancel=threading.Event(), on_node=callback)`; a cancelled cook
  raises `CookCancelled` and adds nothing to the cache. `Evaluator.profile()` gives wall, busy and
  critical-path seconds and seconds per node.
- **Memory.** `retain="targets"` frees each value once every node that reads it has cooked, so a long chain
  over huge geometry holds a few values at a time instead of one per node.

Threads: `workers=` on `Graph.cook` / `Graph.evaluate` / `Evaluator`, else `ORRUNFX_GRAPH_WORKERS`, else up to
8. `ORRUNFX_GRAPH_WORKERS=1` gives the old one-at-a-time cook. A cook started inside a pool thread (an asset
node cooking its inner graph) runs on that thread, so the pool never waits on itself.

## Which nodes run on the pool

Only node types whose cook is known to be safe side by side: everything in `core/geo_nodes.py`
(`PARALLEL_MODULES`), plus types added with `evaluator.parallel_safe(name)`. A node is safe when it never
changes its inputs (copy first: `Geometry.copy` is copy-on-write) and touches no shared state (Warp devices,
global RNGs, files). Other nodes (fields, hair, assets, objects and solvers) cook on the calling thread, one at
a time, in plan order, while pool nodes run beside them.

Reading an input: use `g.read(cls, name)`, `g.P` or `g.select(...)`. `g.attrib()` and `g.group()` *take* an
array for writing, which copies it into the geometry it came from; never call them on an input.

## Headless use

```
orrunfx-graph cook scene.orrun --node scatter1 --frames 1-240 --out cooked/ --workers 8
orrunfx-graph cook scene.orrun --frames 1-240 --out cooked/ --resume      # after a crash or a kill
orrunfx-graph profile scene.orrun --node merge1 --top 20
```

`cook` writes `OUT/<node>/<node>.<frame>.npz` (`attrib/<class>/<name>`, `group/<class>/<name>`,
`vertex_point`, `prim_start`, `prim_closed`; strings as text, no pickles) and one JSON line per frame to
`OUT/cook.jsonl`. Files go to a temporary name, are synced and then renamed, and a frame enters the journal only
after its files are complete, so `--resume` redoes exactly the frames a crash cut. Unchanged nodes are reused
from frame to frame (`--low-memory` keeps only the named nodes). Nothing imports Qt.

MCP / commands: `profile_graph(node, frame, workers, top)` cooks from scratch and reports where the time goes.

## Disk cache (results that survive a restart)

Code: `orrunfx/core/nodecache.py`. The app (scene cooks, the spreadsheet and display-flag cooks) and
`orrunfx-graph cook` keep slow geometry nodes on disk, so reopening a scene, restarting after a crash or a second
command-line run gets them back instead of cooking again.

- **What goes to disk.** Nodes whose outputs are all geometry and whose type is pure: every node in
  `core/geo_nodes.py`, Field to Mesh, and types added with `nodecache.disk_cacheable(name)` (the cook may read
  only its parameters and inputs). A node is written when its cook took at least 0.05 s
  (`ORRUNFX_NODE_CACHE_MIN_S`). Objects, fields, solvers and assets stay in memory only, and so does any node
  with an asset or a plugin node upstream (their definitions are not in the key, so they could change under it).
- **Lookup.** The memory cache first; on a miss the evaluator checks disk *while planning*, so a hit also skips
  everything upstream of it. A disk hit counts as reused.
- **Names.** File name = SHA-1 of the node's content key plus a fingerprint of the code (orrunfx and splatchar
  sources, the compiled core, numpy version). Editing or updating the code starts fresh files; old ones age out
  of the budget.
- **Crash safe.** Temporary name, fsync, atomic rename: a file is whole or absent. The header has a CRC and every
  array has one (checked on read for files up to 64 MB); a damaged file is a miss and is deleted. Temporary files
  a crash left are removed on the next start. A write error or a full disk (2 GB free is kept) never fails a cook.
- **Out of core.** Arrays of 16 MB or more are memory-mapped read-only rather than read: a huge value costs no RAM
  until a node reads it. Values come back copy-on-write, so a node that changes one gets its own copy.
- **Bounded.** 20 GB by default (`ORRUNFX_NODE_CACHE_GB`); least recently used files are deleted first. Several
  processes can share the folder; files another process wrote are picked up by a rescan (at most every 10 s,
  so the cook path makes no file system call per node).
- **Background writes.** One writer thread; cooks never wait for the disk. A value waits 1 s and a newer value
  of the same node at the same frame replaces it, so dragging a slider writes only where it stops. At exit,
  waiting values get up to 5 s.

Where: `ORRUNFX_NODE_CACHE_DIR`, else `%LOCALAPPDATA%\orrun-fx\nodes` (Windows), `~/Library/Caches/orrun-fx/nodes`
(macOS), `$XDG_CACHE_HOME/orrun-fx/nodes` or `~/.cache/orrun-fx/nodes` (Linux). `ORRUNFX_NODE_CACHE=0` turns it
off. MCP / commands: `node_cache_info`, `clear_node_cache`. Command line: `--node-cache DIR`, `--no-node-cache`.
Tests run with it off (conftest) unless `ORRUNFX_NODE_CACHE=1`; `tests/core/test_nodecache.py` covers it.

File format (`.onc`, version 1): 8-byte magic, header length (u64), header CRC32 (u32), the JSON header (per
output, per array: role, class, name, dtype, shape, offset, bytes, CRC32; text attributes as a list of distinct
strings plus int32 codes), then the arrays, each 64-byte aligned.

## Numbers (4-core cloud CPU, Dec 13 2026)

| Graph | Before | After |
|---|---|---|
| 10k rigid boxes, cold cook (`graph_from_scene`) | 450 ms | 160 ms (`Bundle.merge` was quadratic) |
| same, warm (everything cached) | 500 ms | 85 ms |
| 4 branches x 1M points (grid, transform, randomize, transform), merged | 760 ms | 410-450 ms, 4 threads |
| same graph, Merge node alone | 150 ms | 45-50 ms (parallel concatenation in the Rust core) |
| same graph after a restart (disk cache, values memory-mapped) | 350-470 ms (cooks again) | 3-5 ms; first full read of P 8-40 ms |
| 3000-node transform chain | RecursionError | 210 ms |

The 4-branch graph is bound by its critical path: one branch plus the final merge. `Geometry.merge` now copies
through `native.concat` / `native.concat_offset` (blocks of 1 MB over rayon threads from 32 MB on, the same bytes as
`np.concatenate`): 4M points with P, v and pscale merge in 33-37 ms instead of 66 ms.

## Row spans (one huge geometry across threads)

The pool above runs *branches* side by side; a single chain over 10M points still cooked one node at a time on
one core. `core/rows.py` splits the work *inside* a node: point-wise work is cut into spans of `SPAN` = 262,144
rows (4 `ChunkTable` chunks, so spans line up with chunks) and the spans run on a row pool of their own.

- **Same bits.** Each span writes only its rows of a preallocated output with the one-piece arithmetic, so the
  answer does not depend on the thread count. `tests/core/test_rows.py` cooks 15 node cases (with and without
  the Rust core) one piece, span by span on one thread, and on 4 threads, and compares bytes; the outputs were
  also checked against the code before this change. No node changed behaviour, so no node versions.
- **Small temporaries.** numpy temporaries are one span long. Attribute Randomize (vector) on 10M points peaked at
  1.05 GB extra before, 0.35-0.41 GB now (0.24 GB of that is the output itself).
- **Where it is used:** Attribute Randomize, Group Create (bounding box on points/vertices, random), Attribute
  Create (masked fill), `Geometry.delete` / Blast (parallel compress: per-span counts, then each span copies its
  kept rows to its offset, `rows.compress`), and the numpy twins of `transform_points` / `unit_rows` when the Rust
  core is missing (the Rust versions are already rayon-parallel).
- **Settings.** `ORRUNFX_ROW_WORKERS` (default one per CPU, at most 32; 1 = calling thread only, still span by
  span). Jobs under `MIN_ROWS` (2 spans) run in one piece. A span never starts spans (nested `run` is inline), and
  the row pool is separate from the branch pool, so a branch waiting on its spans cannot deadlock it. Errors: the
  first failing span in row order is raised.
- **Out-of-core path.** A span is also the unit a streaming store (`chunks.ChunkedArray`) can page in and out;
  outputs are still whole in-RAM arrays today.

| 10M points, 4-core cloud CPU | Before | Row spans, 4 threads |
|---|---|---|
| Attribute Randomize (vector) | 1047 ms | 188 ms |
| Group Create (bounding box) | 328 ms | 83 ms |
| Blast (6 attributes, 5 groups) | 944 ms | 404 ms |
| 9-node point chain (transform, groups, randomize, create, blast) | 3.2 s | 1.23 s |

## Bigger than RAM (spill) and the rest of the row spans

`core/spill.py` lets one node's result be bigger than RAM. Nodes that write their output span by span ask
`spill.empty` / `spill.zeros` / `spill.copy` for it. While RAM is plentiful that is an ordinary array. When the
array would push free RAM (MemAvailable) under the reserve, it is a view of a memory-mapped scratch file
instead, so the operating system pages spans in and out and only the span being written needs RAM. Everything
downstream (numpy, the Rust core, the disk node cache, pickling) sees a plain `np.ndarray`.

- **Crash safe.** Scratch files have no name (POSIX) or are delete-on-close (Windows): a crash leaves nothing.
- **Full disk is an error, not a crash.** Blocks are reserved when the array is made (`posix_fallocate`), so a
  full disk raises `SpillError` (a `MemoryError`) with the reason instead of SIGBUS later; 2 GB stay free.
- **Where it is used:** a geometry's copy-on-write take (`_CowDict`), new attributes (`add_attrib`),
  `rows.compress` (Blast, delete), Attribute Randomize, Attribute Promote, prim centres, Scatter v2,
  `transform_points` (the Rust core span by span into a spilled output) and `native.concat` (Merge).
- **Settings.** `ORRUNFX_SPILL` (`0` never, `force` every array from `ORRUNFX_SPILL_MIN_MB`, default auto),
  `ORRUNFX_SPILL_DIR` (default the user's cache folder), `ORRUNFX_SPILL_RESERVE_GB` (RAM kept free, default the
  larger of 2 GB and a tenth of RAM), `ORRUNFX_SPILL_MIN_MB` (default 64). `spill.stats()` counts what spilled.
- **Size limit.** Geometry stays capped at 50 million elements (the typo guard) except for nodes that write
  every output span by span into spill: Scatter v2 goes to 2^31 - 1 points (Warp's per-array cap). Too much for
  RAM and disk fails cleanly in spill.
- **Containers.** Free RAM is capped by the cgroup limit, and big RAM arrays handed out but not yet written count
  as used. The default spill folder is the user's cache folder (`.../orrun-fx/spill`), never `/tmp`, which is
  RAM-backed tmpfs on many Linux systems. Without `posix_fallocate` (macOS) zeros are written up front.

Also on row spans now (same bits as before, `tests/core/test_rows.py` with and without the Rust core, and with
every array forced to disk):

- **Prim centres** (Group Create by bounding box on prims): corner k of every prim is added in turn, which is the
  same order as the old `np.add.at`, prims split into spans across threads.
- **Attribute Promote.** Points to prims: a span of prims owns a contiguous run of vertices, so spans run across
  threads. Prims to points and anything to detail: one pass over the elements, span after span, folding into
  the output in element order with the new `segment_reduce_into` (Rust, numpy twin `ufunc.at`), so the gathered
  values are one span long. Detail to elements fills span by span.
- **Scatter version 2** (new nodes get it; version 1 is unchanged and old scenes keep it, corpus file
  `format2-scatter-v1.orrun`). Up to 2^31 - 1 points (v1: 5 million). Each block of 65,536 points has its own
  random stream (seed, block number) and picks triangles by area with a binary search in the running area, so
  the points depend only on the seed and the faces, never on threads or span size. Outputs go through spill.
- **Copy to Points** is not on spans: it makes at most 20,000 rigid bodies (Python objects for the rigid
  solver), so it is never big. A geometry Copy to Points (instances as geometry) would be a new node.

| 4-core cloud CPU | Before | After |
|---|---|---|
| Scatter 5M points (v1 -> v2) | 1419 ms | 332 ms |
| Scatter v2, 20M points | (v1 refuses past 5M) | 1.35 s |
| Promote point -> prim average, 4M quads | 1372 ms | 426 ms |
| Promote prim -> point sum, 4M quads | 284 ms | 197 ms |
| Group Create prim bounding box, 4M quads | 1772 ms | 813 ms |
| Scatter v2 50M points + Transform, spill forced | 4.9 GB extra RAM (anonymous) | 0.08 GB extra RAM, 2.6 GB per node on disk |

Spilling costs disk speed: the forced 50M run took 7.0 s + 5.0 s against 4.0 s + 0.8 s in RAM, so auto mode
spills only when RAM is short.

## Not yet (next phases)

- Done since: huge or spilled point results are drawn through a streamed LOD (`core/stream.py`,
  docs/NATIVE_CORE.md "Streamed results"). Still to do: huge meshes (triangles on spans, a mesh LOD) and keeping
  a streamed LOD next to the disk node cache so a restart doesn't rebuild it.
- Spans for `Geometry.triangles` and the topology builders (`add_prims`), and Merge on spans for spilled inputs.
- Running the field and hair nodes on the pool once each is checked thread safe.
- A Rust scheduler only if profiles show scheduling cost; today the cost is in the nodes, not the scheduler
  (10k nodes schedule in a few ms).
