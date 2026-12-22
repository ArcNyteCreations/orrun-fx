---
name: rigging-foundation
description: Read before rigging/animation work; PR 594 state, gaps and a known bug
---
Status: merged (PR 594, 2026-12-21, scene format 21)
- Built: src/orrunfx/anim, src/orrunfx/skeleton (schema, rotation, adapters, attach_to_body), scene/anim_store.py, rig/anim_commands.py; scene format 21 (Character.channels truth, keys/muscles synced view).
- BUG NOT FIXED: splatchar rig/bvh.py _axis_rotation Y matrix is transposed, so Clip.world()/motion() Y turns are mirrored; mocap import may be off. Needs a known-BVH check.
- Gaps: sim cache does not call scene_dirty_range yet; no motion-blur velocity caller; Curves editor lacks character joint channels; no skel_rename_joint/attach/mirror; no weight type in schema; joint placement from imported body = import-base phase 2; 3 mm cap only a helper.
- Gotchas: read keys via anim.keys frame/value (JSON round-trips dicts); slides apply before rotation.
