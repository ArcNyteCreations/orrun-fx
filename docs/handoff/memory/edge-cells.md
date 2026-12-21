---
name: edge-cells
description: Read before touching find_edges or crease readers
---
Status: merged (PR 449, 2026-12-15)
- find_edges pass 3 borrows planes for neighbours of edge cells; an edge record now means "read this cell by its planes" and can be a face cell beside a crease.
- Topology readers (views DC, quadmesh, GL Wire) must filter with bricks.crease_through (CREASE_SLACK 0.25).
- Limit: knife pocket saddle corners need >3 planes; stay trilinear. Cost: edge bytes 6.4 to 16.9 B/brick. Gate tests/unified/test_edge_coverage.py.
