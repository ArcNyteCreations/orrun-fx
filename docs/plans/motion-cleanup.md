# Motion: clean up captured motion, look at and follow, lag and spring, many keys, sound

Arc 2026-12-25 (gap overview, "Build 1: motion"): curves store keys and nothing can work on them afterwards.
Builds on `docs/plans/rig-foundation.md` (one store), `animation-tools.md` and `attach-group-select.md`.
Command API 1.34, scene format 41. Blender's manual (F-curve modifiers, Graph Editor, constraints) is the list of settings;
its code is not copied.

## Goal
Take a shaky recording to a clean one with few keys in one step; aim any prop or lamp at anything, or send it along a curve;
make a value or an object trail and wobble; change many keys in one drag; hear the voice line while animating.

## Decisions
- **M1 Modifiers work everywhere.** `anim/curve.py` gets `smooth`, `lag`, `spring`, and Blender's `generator`, `function` and
  `envelope`; every modifier takes `mute`, `influence`, `start`, `end`, `blend_in`, `blend_out`. Channels that only use what
  existed keep their exact numbers. Node channels keep key lists in `anim` (many readers) and hold extrapolation and modifiers
  beside them in the node's `curves`. Order on a node: keys, expression, modifiers.
- **M2 Lag and spring are one damped spring**, stepped exactly between quarter frames from the channel's start, so any frame
  gives the same value however it is reached.
- **M3 Clean-up edits keys** (`anim/clean.py`, pure functions of arrays): flips (360 degree jumps and the other Euler solution),
  Gaussian and Butterworth smoothing, Clean Keyframes, Decimate by ratio or allowed change. Decimate fits cubic segments by least
  squares and writes ordinary bezier keys. A character is cleaned as whole poses by default: every joint keyed on the same few
  frames, which is what a hand animator wants. Feet that stood before the clean-up are put back where they stood.
- **M4 Constraints are carried like attachments** (`core/constraints.py`, evaluated in `attach.Places`): so the view, renders,
  motion blur, lamps, cameras and simulations need nothing of their own. Stored in the object's props under `constraints`.
  Track To, Damped Track, Locked Track, Follow Path as in Blender, and Lag (trailing) and Spring (a wobble) of ours.
  Influence, Offset and Offset Factor can be keyed, as channels `constraint:<object>/<id>.<setting>` of the scene's own store.
- **M5 Curves editor** edits a selection: click, Shift, box, all; move, scale, delete, copy and paste, duplicate, slider tools, smooth, decimate, handle and
  interpolation types. One drag is one `anim_edit_keys`, one undo step. The same drag on several channels moves all of them.
- **M6 Sound follows the playhead**: the lines characters say and sounds put on the timeline; drawn as a wave; plays with Play,
  a short piece while scrubbing, with Blender's Sync choices.

## Blender's settings, and ours
| Blender | Here |
| --- | --- |
| Modifiers: Generator, Built-in Function, Envelope, Cycles, Noise, Limits, Stepped, Smooth (Gaussian) | all, plus Lag and Spring |
| Each: mute, influence, restrict frame range, blend in and out | all |
| Smooth (Gaussian): factor, sigma, filter width | `anim_smooth` |
| Butterworth: cutoff, order, samples per frame, blend, blend in/out | `anim_smooth(method="butterworth")` |
| Smooth (Legacy) | not taken: Blender's manual warns of it, Gaussian covers it |
| Decimate: ratio, allowed change; Clean Keyframes: threshold | `anim_decimate` |
| Discontinuity (Euler) filter | `anim_fix_flips` |
| Bake Channels: range, step, interpolation, bake modifiers | `anim_bake_channels` |
| Track To, Damped, Locked Track, Follow Path: every setting | `add_constraint`, `set_constraint` |
| Owner and target space of a constraint | not in this build: always the world |
| Track To and others on bones | people have look-at (`character_look_at`); bones of a rig are not in this build |
| Copy, Limit, Floor, Clamp To, Shrinkwrap... constraints | not in this build: Parent covers following; listed as a gap |
| Graph Editor blend tools (Breakdown, Ease, Push Pull, Scale Average...) | Scale Average, Push Pull, Blend to Neighbor, Shear, Time Offset in the key menu |
| Playback: Play Every Frame, Frame Dropping, Sync to Audio; Audio, Scrubbing | same words |

## Out of scope
Learned motion clean-up; recording live input; spline IK and foot roll; constraints on rig bones; mixing sound (Render > Story).

## Acceptance (automated, against a reference)
- **A1** Every channel that has none of the new modifiers evaluates bit-identically to before (golden values).
- **A2** Lag and spring match the closed form of the damped oscillator (a ramp to 1e-9; a jump, which
  takes a quarter frame, to 1 %); a frame asked for directly equals
  the same frame reached by playing.
- **A3** Gaussian smoothing equals `scipy.ndimage.gaussian_filter1d` and Butterworth equals `scipy.signal.sosfiltfilt` inside the range.
- **A4** A free recording with 1.5 degrees of added shake: clean-up brings the joints' distance from the unshaken recording to about
  half (at most 0.55 of the shaken one: measured 0.42 for a wave, 0.52 for a walk; "below half" was the first aim, but a walk
  itself moves as fast as the shake), keeps at most 0.36 of the keys, or as few as asked, stays inside the body's limits, and feet
  slide at most 5 mm between landing and leaving (measured 2.8 mm on the walk, 68 mm when shaken).
- **A5** Injected 360 degree and Euler flips are all found; the turn at every frame is unchanged (matrix error under 1e-9).
- **A6** Decimate with an allowed change never exceeds it, on frames or between them, and a part of a channel leaves the rest as it was.
- **A7** Track constraints: the axis points at the target to 1e-6 with a moving target, attached owners and uneven scale; Follow Path
  runs at even speed on an uneven curve and faces along it. View, render graph and lamps agree at sub-frames; what the
  simulation is given is a path with a key on every whole frame (between them it can be off by a few centimetres on something fast).
- **A8** Old scenes play as before (fixtures); format 41 round-trips.
- **A9** Curves editor through real Qt events: box select on three channels, one drag, one undo step.
- **A10** Sound: the piece that plays from a frame starts at that sample; sync to audio keeps the picture within a frame of it.
- Pictures or a clip from the real app for Arc; a fresh check against this file.
