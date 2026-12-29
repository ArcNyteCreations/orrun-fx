# The field playbook: one alcove, from first curve to launch damage

Arc, 2026-12-28, asked whether we have tutorials, guides and AI skills, and how to use Unified Fields in any film scene. The
answer was "not really": the Quick Start never mentions fields and the AI skill's recipes use 12 of the 53 field nodes. Arc
approved one playbook that is both a lesson in the app and the AI's skill. One pull request.

## What is built

1. **One source**, `src/orrunfx/agent/playbook.md`: how to think in fields for any scene, the traps, and one worked example
   in six steps (thick wall cut by a drawn curve; trim in layers; the inside; a bolted cover; light and camera; damage).
   Each step has the steps by hand and a script that runs as written.
2. **The AI skill** carries it: `orrunfx-skill install` writes it beside the skill, the MCP server serves
   `orrunfx://playbook`, and both guides point to it.
3. **The lesson in the app**: Help > Lesson: Build an Alcove, and a link on the start screen. Each step can be built with
   one button, as one undo step.
4. **Seeing the work**: `scene_image` draws every shown field model in its own colour, with `detail` (cells),
   `focus` (one model), `frame`, `camera` and `paint`, because the quick 96-cell view rounds bevels off and hid all but one
   model, the marks and the paint.
5. **Marks stay quick**: a Field Damage node no longer sends the model under it to the slow path (18 s to 1 s for the trim).

## Out of scope

Final pictures (they wait for the workstation), video, other lessons, new modeling or simulation features.

## Gates

- Every script in the playbook runs in order in a test, the way an agent runs them (`run_script`), and leaves the parts it names.
- Every tool and node name in the playbook exists (tested).
- The lesson opens from the menu and the start screen, and its button builds a step that one undo takes away.
- A fresh Claude given only the playbook and the tools builds an alcove of its own that has: curves with crisp edges, layers
  with gaps, a bolted part that passes the fit check, and damage. What tripped it is fixed in the playbook.
