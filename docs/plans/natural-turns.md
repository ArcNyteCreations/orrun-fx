# People turn, start and stop like people do

Asked for by the owner (2026-12-26) after watching the two-people clip: "that model turning was really bad".

## What was wrong

Measured on the clip's own commands: hips, chest and head turned as one block (within 2 degrees; recorded people lead with the
head by 10 to 50), the hips stayed over one point, standing feet spun on the floor, half a turn took 3.6 s, and someone sent
behind themselves turned, stopped dead, then walked.

## Goal

Turning on the spot, starting, corners, going back, stopping and changing direction mid-walk come from recordings of real people
doing just that, for every way of walking on the shelf, on every body.

## How

- `going.npz`: 24 minutes of recorded walking, turning, starting and stopping. CMU subjects 69, 83 and 91 (everybody's), 09, 16, 35,
  104, 127 and 143 (running), and for each other gait its own 100STYLE capture. Made by `scripts/motion_shelf_data.py`.
- `going.py`: a motion graph. A beam search picks the stretches that lead along the way, with changes only between moments where
  the person was nearly the same. What is left to the exact place and facing is spread over the way. A table worked out once per
  body and gait says what stopping costs from each moment, so that runners begin to brake in time.
- `moves.py`: standing feet are held; hips follow so that the hips' own limits aren't passed; a leg in the air that jumps at a limit
  is smoothed over its neighbours.

## Blender's settings for this, and ours

| Blender | Here |
| --- | --- |
| Nothing makes a person turn or walk: keys by hand, or an outside capture | `character_walk_to`, `character_turn_to`, `character_sit_on` |
| Follow Path with Follow Curve turns the whole object with the path | `via` points, `facing` |
| Action strips: speed, repeat, blend in and out (NLA) | `speed`, `gait`; `character_motion` has `blend`, `mirror`, `reverse` |
| Cycle offset by hand against sliding feet | standing feet are held |
| Edit every key afterwards | the result is ordinary pose keys |

## Out of scope

Stairs and slopes (free CMU recordings exist: 83_27-35, 111_27, 113_19-20, 114_07-09 and 143_17 for stairs, 74_14-19 for slopes,
03 and 36 for uneven ground). Finding a way round several things. Animals.

## Acceptance

- Half a turn on the spot takes 1.5 to 3.5 s, with the head ahead of the hips by 10 degrees or more on the way.
- Every gait arrives within 3 cm, faces within 3 degrees, and nobody waits about on the way.
- Standing feet slip less than 10 mm, and turn less than 30 degrees while flat; on a turn the trailing foot may pivot on its ball.
- Works for a child, a man and an older woman.
- A before and after clip on a real character.
