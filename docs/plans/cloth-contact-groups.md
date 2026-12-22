# Cloth solver per contact group

Owner 2026-12-21 (decision in project files `orrun-fx/sims/cloth-lineup/DECISION.md`): the cloth solver is picked per
**contact group**, not per scene. Today `Scene.settings.cloth_backend` picks one solver for every garment.

## Goal
Soft garments and stiff leather in one scene, or two characters in one scene, each get the solver that suits them,
and the app says which and why.

## Scope
1. `cloth/groups.py` (Qt-free, CPU): `plan(scene, requested, preview)` -> contact groups, a tier for each, a one-line
   reason, and the hand-over order between groups on different solvers.
   - A **contact group** = garments, straps and hardware that can touch: linked by an attachment, a tack/fastener to
     another garment, hardware riding on a strap, an explicit `group` name, or rough bounds that overlap (placement
     bounds, margin 0.15 m, layers share a body). Union-find, deterministic order.
   - **Pin**: `pin` on a garment, strap or hardware ("" = auto, else vbd / zozo / nedo). A pin forces its whole group;
     two different pins in one group: the group follows the first and the second is reported as unsupported with the
     nearest option. The old scene-wide setting, when not "auto", pins every group; an item pin is more specific and wins over it.
   - **Auto**, per group: needs two-way coupling (rigid hardware riding on it, a rigid/hair/field/gas source touching its
     bounds, or a coupling rule we cannot place) -> VBD ("Fast"); preview run of soft garments that NeDO accepts -> NeDO
     ("Preview"); else ZOZO ("Hero"), all ZOZO groups in ONE ZOZO scene. Props and hardware never move into ZOZO by
     default (rigid-on-cloth contact ~100x slower per frame, probe run 50706153674).
   - Tier names: Preview = NeDO, Fast = VBD, Hero = ZOZO.
   - **Hand-over**: groups on different solvers that sit near each other (bounds within 0.5 m) are ordered: the
     heavier group (more particles by garment area) is solved first and is the moving collider for the lighter one.
   - **Room for tissue**: `Group.tissue` is empty now; a later tight-garment flag adds the body's tissue region to a
     group without changing the interface.
2. `core/simulation.py`: build one cloth solver per solver kind from a scene view holding just its groups
   (`ClothGroups` wrapper registered as `"cloth"` when two kinds are in use; one kind = the plain solver, as today).
3. Format 18 (renumbered from 17 at merge: main took 17 for object settings) / `settings.cloth_groups`: files older than 18 are migrated with `cloth_groups = false`, so they keep the
   scene-wide setting exactly as saved. New scenes: true.
4. Command `cloth_plan` and `set_cloth_pin`; the cloth node card text is `Auto -> Fast` + reason (`plan_text`).
   An unsupported manual pick explains why and offers the nearest option.

## Out of scope
VBD on Slang (phase 5); the tight-garment tissue coupling; ingesting moving cloth meshes as colliders inside VBD/ZOZO
(the hand-over order and the wrapper hook are built, a solver that lacks the hook is reported, see Acceptance).

## Acceptance
- A scene with a soft tunic and a leather armour set far apart plans two groups on different tiers; touching ones plan
  one group; a pin moves the whole group; hardware in a group keeps it off ZOZO under auto.
- Scenes with one group behave as before (existing solver tests unchanged); format-16 scene loads with
  `cloth_groups` false and resolves exactly as `resolve_cloth_backend` did.
- Mixed-backend scene builds on CPU (VBD only; ZOZO/NeDO faked) and steps; `positions(name)` routes right.
- Fresh-subagent verify against this file.
