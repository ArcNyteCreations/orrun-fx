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

## Numbers (4-core cloud CPU, Dec 13 2026)

| Graph | Before | After |
|---|---|---|
| 10k rigid boxes, cold cook (`graph_from_scene`) | 450 ms | 160 ms (`Bundle.merge` was quadratic) |
| same, warm (everything cached) | 500 ms | 85 ms |
| 4 branches x 1M points (grid, transform, randomize, transform), merged | 760 ms | 410-450 ms, 4 threads |
| 3000-node transform chain | RecursionError | 210 ms |

The 4-branch graph is now bound by its critical path: the final merge (about 150 ms, one thread) plus one
branch. Speeding up `Geometry.merge` (a parallel concatenation in the Rust core) is the next lever there.

## Not yet (next phases)

- A content-addressed disk cache for node outputs (cook once, reuse after a restart; out-of-core values for
  10B-element graphs), built on the chunked store (`core/chunks.py`).
- Chunked evaluation of point-wise nodes (one geometry split by `ChunkTable` chunks across threads).
- Running the field and hair nodes on the pool once each is checked thread safe.
- A Rust scheduler only if profiles show scheduling cost; today the cost is in the nodes, not the scheduler
  (10k nodes schedule in a few ms).
- Merge and Copy to Points now read their inputs instead of taking them (no hidden copy per input attribute).
