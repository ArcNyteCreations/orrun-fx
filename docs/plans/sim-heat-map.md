# Sim heat on models in the Heat Map view

Owner ask (2026-12-21): the viewport Heat Map view should show the heat a simulation (fire, ice, ...) leaves on a model.

## What exists today (checked in code)
- Heatmap colours **sim data only**: fluid particles by speed, gas voxels by flame/temperature (`view_modes.heat_values`).
  Every mesh (rigid boxes, cloth, characters, field parts) is the flat no-data grey.
- Temperature data that exists: gas `temperature` channel (kelvin above ambient, `GasAdapter.volume()`), burning solids
  (`gas/burning.py`, ember 950 K), liquid particle enthalpy to temperature (`SPHFluidSolver.temperatures()`, hot metal that
  hardens, melting and mould contact), mould `temperature` on field colliders.
- No temperature at all: MPM (snow, sand, mud). No mesh carries a temperature.

## Goal
Choose Heatmap > "Temperature": every model shows how hot (or cold) the sim has made its surface, per vertex, on the same
viridis ramp and scale bar as the other quantities; hot liquid particles show their temperature too.

## Scope (ONE PR)
1. `orrunfx/thermal.py` (numpy only): per-object surface samples and a lumped surface heat model. Each sample relaxes toward the
   surrounding gas temperature (sampled from the gas volume tiles) with a time constant from the object's material thickness
   and conductivity (default: generic solid, fabric and skin presets); liquid particles near a sample count as a hot or cold
   neighbour. State persists in the engine across frames; a frame going backwards (scrub) rebuilds from the frame start.
2. `Snapshot.thermal` (name -> sample points, temps in K) and `Snapshot.temps` (fluid particle temperatures).
3. Heatmap quantity "temperature" (`HEAT_QUANTITIES`), values for fluid particles, gas voxels and meshes; scale in degrees C.
4. Vulkan viewport: mesh draws get per-vertex values (raster `stripes=2`, uses the existing `heat_ramp` in raster.slang) for
   rigid boxes, cloth and character meshes; samples map to vertices by nearest sample.
5. Docs: UI_DESIGN heatmap row, this plan.

## Out of scope (named, not forgotten)
- MPM snow/sand thermal physics (melting snow, ice growth): no temperature in that solver; follow-up thread if wanted.
- Conduction inside solids, charring or melting changing geometry (burning.py and melt.py already own those).
- Final-render (film) temperature look; the Heat Map is a viewport data view.
- Sim domain changes of the sims cache/boxless thread: this PR only reads snapshots, touches no solver or domain code.

## Acceptance (measured, automated)
- Unit: sample step reaches within 1% of gas temperature after 5 time constants; monotone, no overshoot; cold gas cools.
- Unit: a box next to a hot gas blob is hotter on the side facing it; far boxes stay at ambient.
- Unit: snapshot carries thermal data for a gas+rigid scene; frame going backwards resets state.
- Viewport (lavapipe/hosted, offscreen): heatmap shot of box beside fire has a vertex colour gradient (per-vertex values
  differ) and the scale bar reads temperature; other modes unchanged (golden compare of Solid).
- Speed: thermal step < 50 ms for 20k samples (measured 18 ms; a viewport frame budget) (`check_speed`).
- Fresh-subagent verify against this file, reported in the PR.
