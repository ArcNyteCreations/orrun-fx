# Cache and stream formats: which are stable (PRE_RELEASE 2.4)

Files Orrun FX writes besides the scene (docs/SCENE_FORMAT.md). **Stable** means: within one major app version a
newer build reads every file an older one wrote, and a change to the layout gets a new version string or magic
(the old one stays readable). **Internal** means: a cache the app rebuilds by itself when its version changes, so
nobody should keep or ship it. **Experimental** means: works, but the layout may change in a minor release.

| Format | Where | Status for 0.1.0-rc.1 | Version mark | Why |
| --- | --- | --- | --- | --- |
| Frame cache `.orc` | `core/framecache.py`, `native/orrunfx-core/src/cache.rs` (layout in NATIVE_CORE.md "Frame cache") | **Stable** | magic `ORC1` | Bakes, checkpoints and crash recovery read it back; a bake from rc.1 must open in later builds. |
| Streamed points / splats / bricks `orrunfx.stream/1` | `core/stream.py` (`FORMAT`), folders with `meta.json` | **Stable** | `meta.json` `format` | Orrun Render reads these folders without importing Orrun FX, and the U1 `bricks` kind ships in the candidate (PRE_RELEASE 2.4). A new kind is a minor change; a changed file layout is `stream/2`. |
| Brick store manifests and chunks `orrunfx-brick-store` | `unified/genstore.py` (`MANIFEST`, `MANIFEST_VERSION`), `<scene>.bricks/` | **Stable** | manifest `version` 2 (1 still opens) | Scenes name their brick objects' stores by content hash; version 2 adds per-chunk summaries for out-of-core readers ([COMPOSITION.md](COMPOSITION.md)). Chunks are named by their sha256 and never change. |
| Streamed meshes `orrunfx.meshstream/1` | `core/meshstream.py` (`FORMAT`) | **Internal** | `meta.json` `format` | The viewport's level-of-detail cache for huge meshes, rebuilt from the mesh whenever it is missing or its format differs. |
| Node cache `ORNC` format 1 | `core/nodecache.py` (`MAGIC`) | **Internal** | magic `ORNC\x00\x01` | Cooked node results; keyed by the app build, thrown away and recooked otherwise. |
| USD caches (`export_cache`, Export menu) | `core/usd_out.py` | **Experimental** | none (USD itself is stable) | The files are standard USD and open anywhere. The prim paths and attribute names may still change while the renderer promotion (2.7, FR6 Blender pass names) lands; they are frozen at 1.0. |
| VDB gas exports | `export_gas_vdb` / `export_gas_sequence` (`solvers/gas.py` `write_vdb`, `gas/vdb.py`) | **Stable** | OpenVDB file version | Standard OpenVDB. Grids are named after the gas channels (`density`, `temperature`, plus `fuel` and `flame` when it burns) and `velocity`; the names are kept within a major version. |

`tests/test_cache_formats.py` checks that the version marks in the code are the ones this page lists, so a
format change cannot slip in without this page (and a reader for the old version) changing with it.
