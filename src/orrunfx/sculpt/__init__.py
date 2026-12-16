# SPDX-License-Identifier: GPL-3.0-or-later
"""Sculpting fields by hand (M3, docs/SCULPT_MODE.md).

A sculpt layer is a list of strokes kept as data. Replaying the strokes on whatever field comes in fills a sparse
correction grid (``canvas.Canvas``) that is added to the field's distance, so the strokes re-apply when anything
upstream changes. On a plain field the correction rides the field as a ``band`` recipe node (the viewport traces it
as it already traces melts); on a character body (``body``) each layer lands on a tissue (bone, muscle, fat, skin or
fine detail), is stored at rest in the frame of the bone or muscle it was brushed on, and follows that frame when the
body is posed, flexed or its bones change length. A layer can be a pose corrective, driven by a joint's angle.

``layer.to_brick_layer`` writes a layer into a U1 brick store as an ``offset`` edit layer (docs/UNIFIED_FIELD.md).
"""
