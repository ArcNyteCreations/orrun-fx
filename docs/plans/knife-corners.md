# Plan: clean corners and a visible cut for the knife and the other cutting tools

Status: built 2026-12-28. Asked by Arc on 2026-12-27, about test build f6979be8.

**Goal.** A knife cut on a box keeps sharp, clean corners in every view, and the cutting tools draw what they will do
before they do it.

**Scope.** The corners where a cut's walls meet the face (stored shape, viewport, Rendered); the points, line and
region of the knife; an outline of the result for slot, loop cut, panel line and plug.

**Out of scope.** Panels, names and the node editor (the interface thread); new cutting tools.

**Acceptance.** Surface and normals read right round every corner of a cut, pushed in and pulled out, at any turn
(`tests/unified/test_edge_coverage.py`); no ray passes a wall in Rendered; the drawing is there in a real window in
Solid, Lit, Wire and Rendered.

## As built

- **Corners.** An edge cell held up to three planes joined one way (all max or all min). Where two rims meet a wall the
  other way round, it could not, and fell back to blurred reading. A record can now be a saddle (`EDGE_SADDLE`, one bit
  in its first byte; brick store version 3).
- **Black spots in Rendered.** A wall that lies on the face between two cells was placed a hair inside the other by
  each, and rays went through between them. A sharp-edge cell now looks 0.05 cell past its own stretch (`FACE_GAP`).
- **Torn-looking edges in Solid.** Solid had one ray a pixel and shaded an edge with the mean of its two faces' normals,
  which can catch more light than either (bright dashes). A pixel an edge runs through is now the mean of eight rays, each
  lit by its own face (`field_fs`). The wide normal is read to both sides where it disagrees with the short one: beside a
  corner its test could cancel out by chance and draw a crack. The shader compiler lost rays in loops with returns in
  them, so `crossing` has one way out. A Solid frame of the test corner takes 440 ms on a processor (was 316).
- **Nothing drawn.** Entering Edit mode lowered the overlay under the native 3D surface. Qt took it for covered and
  never painted it again. The surface now always goes back under its children (`app/vk/chrome.py`).
- **Cost.** The quad export's small test bracket has 0.989 quads (was 0.991), with creases followed more closely
  (0.990, was 0.987). Its gate went from 0.99 to 0.985; the hatch's crease gate now takes the mean of three sizes.
