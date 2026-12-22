# Small flames that show

A candle's flame is invisible in a final render at its real size, and a torch's is a faint ghost. The coordinator
started this from the Library's picture work (PR 633), which had to draw the candle 12 times larger.

## Cause
A flame's light adds up along the sight line: radiance = emission per metre x depth. The look uses one emission per
metre for every fire (Cycles' blackbody scale times `flame x 6`), tuned on metre-deep fires. The sim itself is fine:
the flame is there, hot and the right shape.

| Preset | Hottest | Flame depth | Brightest sight line | 90th percentile |
|---|---|---|---|---|
| Campfire | 1478 K | 1.05 m | 0.425 | 0.242 |
| Torch | 1364 K | 0.096 m | 0.0138 | 0.0036 |
| Candle (full detail) | 1360 K | 0.0075 m | 0.0013 | 0.0003 |

(simkit on lavapipe, half detail unless said; radiance in the renderer's units, no smoke in front.) Real flames do not
behave so: a small luminous flame is dense with glowing soot, so a candle's is about as bright to look at as a wood
fire's.

## Goal
Candle and torch read as bright flames at their real size beside ordinary lights. Larger fires keep the look they have.

## Scope
1. `GasDomain.flame_brightness` (1 = the look as it was), a Gas Domain parameter in `ADDED_PARAMS`. It multiplies the
   flame's glow in the viewport, Rendered, final renders and the Blender export (`pyro.json`). It never changes the sim.
2. Pyro Preset version 4: the candle and torch get their own brightness, and a preset made smaller than its real size
   is brightened by as much as it got thinner. Nothing is ever dimmed below 1. Versions 1 to 3 cook as before.
3. Tests, docs, and before and after pictures. The Library's candle and torch pictures once PR 633 has merged.

## Out of scope
A glow change without simulating again: like `look`, it counts as an edit of the domain, so the sim restarts and an old
bake is not reused. Safe, but slow for tuning; both settings would be freed together.

The combustion model, flame colour, sampling a flame as a light source, and what big fires look like.

## Acceptance
- Candle and torch at real size: brightest sight line within a factor of 2 of the campfire's.
- Every other preset at scale 1 or more cooks to the same domain and sources as version 3.
- Old scenes and version 3 nodes draw the same (brightness 1).
- Viewport, Rendered, finals and the Blender export all use the setting.

## Result
Final renders on an RTX 4080 (run 51092998183), brightness 1 against version 4, same sims: the real-size candle goes from
invisible to a clear flame under moonlight and under an overcast sky, the torch from a ghost to a bright flame, and the
campfire looks the same. Still open: the candle's flame is a thin red streak about 10 cm tall, where a real one is a yellow
teardrop of 2 to 4 cm. That is the preset's burning, not its brightness.
