# Ready motions, still poses, and simple directions

Judges' list 2026-12-23 (Mira 5, Rafe 2, Vael 3), picked for Arc's "push for anything that is left tonight". One PR. Builds on
`docs/plans/talking-character.md` (people, `character_motion` with one standing idle, `character_look_at`).

## Goal
Someone who can't animate gives a character something to do in one line, and it looks like a person doing it: "wave", "walk to
the well", "sit on the bench", "look at her". The feet stay where they stand, on a child or a tall adult.

## Scope
1. **A shelf** of 53 short motions (standing, hands, feelings, everyday work, sitting, fights), 21 ways of walking and running, 31
   still poses. `list_character_motions`, `character_motion`, `list_character_poses`, `character_pose`.
2. **Fitting to any human body**: the captured person's limb directions and head on the character's own bone lengths, trunk bent through the
   spine, feet held where they stand, inside the body's joint limits. Arms that would swing through a
   broader trunk or thigh turn out: elbows first, the hands stay close (`arm_room.py`). A character with another skeleton gets the older limb-by-limb import.
3. **Directions**: `character_walk_to` (a point or an object, by way of other points), `character_turn_to`,
   `character_sit_on`, `character_stand_up`, and `character_look_at` for characters without a moving face.
4. Each direction starts from how the character stands at that frame, so they chain. All of it ends up as ordinary pose keys.

## Not here
Buttons (the UI thread owns the window until its PR merges); objects held in the hand (attach thread); objects and vehicles moving (night sky
thread); animals (props thread); walking round obstacles by itself and over uneven ground; lying down, rolling, sitting on the ground and bows past 48 degrees (a
character's root can turn about the vertical only); two people solved together (a hug is two motions placed face to face).

## Data and licences
| Source | Used for | Licence | May it ship here |
| --- | --- | --- | --- |
| CMU Graphics Lab Motion Capture Database | actions | "free for all uses"; may be included in products, the data itself may not be resold, even converted | yes, with that note kept beside it |
| 100STYLE (Mason, Starke, Komura) | walking, running, standing | CC BY 4.0 | yes, with credit |
| Our own | hug | ours | yes |

Passed over: Mixamo (no redistribution), LAFAN1 and Bandai Namco (non-commercial), AMASS/SMPL (non-commercial), Bones SEED (own terms). Quaternius
(CC0) is made for games and looks it.

## Blender's settings for this area, and ours
| Blender | Here |
| --- | --- |
| Pose library: apply, blend, flipped, selected bones | `character_pose` with `amount`, `mirror`, `part` (whole, upper, lower) |
| Action strip: start, scale, repeat, reversed, blend in/out, influence, cyclic | `frame`, `speed`, `seconds` (repeats a loop), `reverse`, `blend` seconds, `mirror`. Influence and extrapolation: the character's layers, already there |
| Cycle-aware keying, stride offset | loops walk on by themselves, `in_place` holds them on the spot |
| Follow Path / walk along a curve | `character_walk_to` with `via` points |
| Track To, Damped Track | `character_look_at` |
| None: sit down on an object, plan footsteps | `character_sit_on`, `character_walk_to` |

## Acceptance (measured on a girl of 10, a man of 35 and a heavy woman of 70)
- **M1** every shelf motion fits all three with no pose past a joint limit; planted feet slide less than 10 mm. *Built:* no
  limit breaks; under 10 mm but for wide lunges and turns on straight legs (sword up to 30 mm, yawn 15 mm on the older woman).
- **M2** arm directions follow the captured person: median error under 8 degrees for upper arm and forearm (hug: 15, shoulders turn in no
  further). Legs go where the feet stand, so thigh and shin differ by up to 20 degrees where a foot had to be placed elsewhere.
- **M3** walk to: hips end within 3 cm of the target, planted feet slide less than 10 mm, no foot under the floor by more than 1 cm; with a turn of 180 degrees too.
- **M4** sit on: the hip joint is at the seat's height plus the body's own flesh, within 2 cm; feet stay put while sitting down.
- **M5** no jump where motions join: no joint moves more between two frames there than 1.5 times the most it does elsewhere in those motions.
- **M6** the shelf's data is under 3 MB. Fitting 5 s takes under 10 s on four cores.
- **M7** older scenes play as saved: only new commands and a new data file; no scene format change.
