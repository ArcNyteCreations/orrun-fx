---
name: fr7-grown-finger
description: Read for FR7 finger gate state and GPU dispatch rules
---
Status: parked (owner stopped finger work 2026-12-19); branch 8z4ecl merged via PR 453 line
- Gate = 3 film shots of a posed grown finger vs 3 Commons photos with look_gate stat envelopes (ROI 6 mm crops). Not a finished gate: looks fail (ridges too regular, no b* mottling).
- Owner rules: NO vellus on fingers (back of hand + arms only, off by default); always pin GPU dispatch to a named PC (target=obelisk), never auto/any (spends RunPod); check ~5 min after dispatch.
- Bug found: film skin with Principled used flat albedo (never walked); fixed in 0fec1dd. Aov guide pass = DEVICE_LOST on Windows (guides=False).
- Wikimedia upload host 429s from here; fetch on the runner with retries.
- Resume only if the owner says so.
