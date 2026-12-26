# Ready motions, poses and simple directions

Tell a person what to do in one line. Works on anyone made with `new_person` and on any character with our human skeleton,
a child as well as a tall adult. Every command is one undo step and leaves ordinary pose keys you can edit.

In the window all of it is under Person > Moves in the right sidebar (docs/PEOPLE.md, "In the window").

## Quick start

```python
e.character_motion("Ann", "wave")                      # from the start of the shot
e.character_walk_to("Ann", [2, -3])                    # then to a place, as recorded people start, walk and stop
e.character_look_at("Ann", "Well", frame=60)
e.character_sit_on("Ann", "Bench", seconds=3)          # walks there, turns round, sits down
e.character_stand_up("Ann")
e.character_walk_to("Ann", "Bob", distance=0.4)        # up to another person, facing them
e.character_motion("Ann", "hug")
```

Without a `frame` each one starts where their motion so far ends, from the pose they are in, so they chain. With a `frame` it
starts there and replaces the keys after it. The answer says where and when they end (`at`, `facing`, `end`), so the next thing
can be timed.

## Commands

| Command | What it does | Settings |
| --- | --- | --- |
| `character_motion` | a motion from the shelf | `seconds` (loops repeat), `speed`, `mirror`, `reverse`, `blend` seconds from the pose before, `in_place` |
| `character_pose` | a still pose | `seconds` to get into it, `amount`, `mirror`, `part` whole, upper or lower |
| `character_walk_to` | to a point, an object or a person | `gait`, `speed`, `via` points, `facing` at the end, `distance` |
| `character_turn_to` | turn on the spot | a point, an object, a person or degrees |
| `character_sit_on` | walk there, turn round, sit down, stay | `seconds`, `facing`, `gait` |
| `character_stand_up` | up from the seat | |
| `character_look_at` | eyes and head follow a target | see [PEOPLE.md](PEOPLE.md) |

Degrees: 0 looks along -Y, 90 along +X.

**What counts as an object.** Anything in the object list, by its id or the name shown there: simulated objects and the shapes from
Add > Shape alike.

**Things that move.** Someone goes to, sits on or looks at where the thing is at the frame the direction starts, not where it was when
the shot began, and doesn't follow it after that. `in_the_way` compares both frame by frame. What a simulation carries counts from
where it carried it, as far as it has been run.

**Sitting.** The seat is the object's largest level part at a height that person can sit at, so a child gets no answer for a
bar stool, but an error that says which heights fit. They sit with their back to the backrest; without one, on the side they come from.
For a chair made of several objects, name the seat or give a point on top of it.

**Walking.** They go round the object they are sent to. Anything else they would walk through is named in `in_the_way`: add `via`
points. The ground is level, at the character's own height.

Turning, starting, corners, going back and stopping are put together from recordings of people doing just that, in the gait you ask
for: the head goes first, the weight moves from foot to foot, and someone sent behind themselves walks out of the turn instead of
stopping first. A new direction with a `frame` in the middle of a walk goes on from the step they are in. Runners take corners
wider than walkers and need a few steps to stop. The first use of a gait on a person takes some seconds longer.

**Two people.** A hug or a handshake is one motion for each, placed face to face: 0.4 m apart for `hug`, 0.8 m for `shake_hands`.

## The shelf

| Group | Motions |
| --- | --- |
| standing | `stand`, `stand_proud`, `stand_old`, `stand_sad`, `stand_angry`, `stand_drunk`, `arms_folded`, `hands_on_hips`, `wait` |
| hands | `wave`, `wave_big`, `bow`, `shrug`, `talk`, `argue`, `shake_hands`, `comfort`, `kneel_down`, `peek_a_boo`, `hug` |
| work | `pick_up`, `pick_up_box`, `throw`, `drink`, `eat`, `chop_wood`, `dig`, `sweep`, `sew`, `knead_dough`, `hammer`, `hold_baby`, `fish`, `play_violin` |
| feelings | `laugh`, `cry`, `cheer`, `scared`, `cold`, `yawn`, `dance`, `jump` |
| sitting | `sit_down`, `sit`, `stand_up` |
| fight | `guard`, `punch`, `kick`, `box`, `punch_kick`, `sword`, `sword_duel`, `bow_and_arrow` |
| going | `walk`, `jog`, `run`, `walk_rushed`, `walk_old`, `walk_sad`, `walk_happy`, `walk_angry`, `walk_proud`, `strut`, `march`, `sneak`, `tiptoe`, `limp`, `walk_with_stick`, `walk_drunk`, `walk_heavy`, `walk_hands_in_pockets`, `walk_in_the_dark`, `skip`, `zombie` |

Those under *going* are also the gaits of `character_walk_to`. Poses: `relaxed`, `proud`, `hands_on_hips`, `arms_folded`, `hands_behind_back`, `hands_in_pockets`, `praying`, `looking_up`, `head_down`, `old`, `arms_up`, `star`, `leaning_back`, `crouching`, `shielding`, `on_the_phone`, `arms_out`, `leaning_on_stick`, `waving`, `bowing`, `arms_wide`, `kneeling`, `crying`, `freezing`, `sitting`, `fighting_stance`, `punching`, `high_kick`, `sword_raised`, `drawing_a_bow`, `reaching_down`.

## How it fits a body

The clips hold where a captured person's joints were. The arms, trunk and head of your character are turned the same way on their
own bone lengths, the legs reach from the hips to the feet, a standing foot is held at one place, and no joint goes past the body's limits. Where hips can't bend as far as
the captured person's did, the feet stand elsewhere, up to 20 cm, or the squat is less deep. `feet_off_mm` says how far a standing foot
moved at most.

## Not there yet

Pictures of each motion, things held in the hand, stairs and slopes, lying down, finding a way round
several things by itself, motions for animals.

## Credits

Walks, their turns, and standing: 100STYLE by Ian Mason, Sebastian Starke and Taku Komura (CC BY 4.0). Most actions, running, and
everyday turning, starting and stopping: CMU Graphics Lab
Motion Capture Database (free for all uses; the motion data itself may not be resold). `list_character_motions` gives the credit to keep for each.
