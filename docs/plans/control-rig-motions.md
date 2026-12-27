# Ready motions against their recordings

Measured 2026-12-26 on a man made in the app, the first 150 frames of each motion, the worse arm. *Off* is the median angle between a bone
and the same bone in the recording.

- **As recorded**: the arms go exactly where the captured person's went. Every upper arm is within 1.2 degrees. Forearms are within 5 but for four
  motions with straight arms (up to 8.1): the recording's arm is a straight line there, and a real elbow's stands about 8 degrees to the side.
- **Depth**: how far the deepest point of that arm then lies inside the trunk, because the captured people were slimmer than this body.
- **In the app**: the arms are turned out of the trunk. This is what plays. Every motion that is more than 5 degrees off here has an arm at least
  12 mm inside the trunk without it: the miss is the body's size.
- **Left**: the deepest point still inside at the worst frame. In quick moments up to 7 cm remain (plain skin; simulated flesh gives way there).
  Only *sneak* stays in for most of the motion (33 mm).

| Motion | Upper arm off, as recorded | Forearm | Depth, mm | Upper arm off, in the app | Forearm | Left, mm |
| --- | --- | --- | --- | --- | --- | --- |
| argue | 0.3 | 0.5 | 71 | 0.9 | 1.3 | 61 |
| arms_folded | 0.0 | 0.1 | 23 | 7.0 | 7.7 | 0 |
| bow | 0.1 | 0.4 | 60 | 1.7 | 3.0 | 8 |
| bow_and_arrow | 0.1 | 0.3 | 75 | 2.3 | 2.6 | 10 |
| box | 0.5 | 0.5 | 27 | 2.8 | 3.3 | 1 |
| cheer | 0.2 | 0.4 | 89 | 2.7 | 12.5 | 19 |
| chop_wood | 0.2 | 0.3 | 34 | 4.5 | 4.3 | 1 |
| cold | 0.1 | 0.2 | 94 | 21.8 | 6.6 | 49 |
| comfort | 0.2 | 0.2 | 0 | 0.2 | 0.2 | 0 |
| cry | 0.0 | 0.4 | 55 | 9.6 | 14.8 | 49 |
| dance | 0.3 | 0.5 | 70 | 6.0 | 7.3 | 6 |
| dig | 0.2 | 0.4 | 77 | 10.1 | 7.1 | 13 |
| drink | 0.0 | 0.1 | 75 | 0.1 | 0.3 | 31 |
| eat | 0.1 | 0.2 | 66 | 0.2 | 0.3 | 15 |
| fish | 0.1 | 0.3 | 16 | 0.1 | 0.4 | 0 |
| guard | 0.0 | 0.0 | 15 | 4.0 | 3.9 | 2 |
| hammer | 0.1 | 0.1 | 28 | 2.3 | 9.9 | 1 |
| hands_on_hips | 0.0 | 0.1 | 82 | 1.5 | 13.8 | 5 |
| hold_baby | 0.1 | 0.3 | 64 | 9.6 | 9.0 | 8 |
| hug | 0.0 | 0.4 | 28 | 0.0 | 0.4 | 7 |
| jog | 0.1 | 0.2 | 0 | 0.1 | 0.2 | 0 |
| jump | 0.1 | 0.2 | 41 | 9.8 | 4.3 | 28 |
| kick | 0.3 | 0.5 | 42 | 0.5 | 6.0 | 1 |
| knead_dough | 0.3 | 0.3 | 23 | 0.9 | 0.6 | 1 |
| kneel_down | 0.1 | 0.2 | 0 | 0.1 | 0.2 | 0 |
| laugh | 0.2 | 0.2 | 61 | 6.9 | 8.3 | 57 |
| limp | 0.1 | 4.1 | 68 | 11.6 | 15.1 | 65 |
| march | 0.3 | 0.9 | 46 | 8.2 | 7.5 | 13 |
| peek_a_boo | 0.3 | 0.4 | 72 | 3.3 | 3.6 | 4 |
| pick_up | 0.1 | 0.2 | 69 | 3.4 | 3.9 | 71 |
| pick_up_box | 0.2 | 0.4 | 63 | 11.9 | 8.9 | 8 |
| play_violin | 0.1 | 0.4 | 74 | 0.4 | 0.6 | 7 |
| punch | 1.0 | 1.2 | 64 | 10.1 | 6.2 | 1 |
| punch_kick | 1.2 | 0.9 | 3 | 1.2 | 1.0 | 0 |
| run | 0.4 | 0.4 | 52 | 10.1 | 10.3 | 1 |
| scared | 0.0 | 0.1 | 50 | 6.7 | 11.5 | 1 |
| sew | 0.1 | 0.2 | 61 | 1.8 | 12.0 | 5 |
| shake_hands | 0.4 | 0.5 | 63 | 0.5 | 1.2 | 14 |
| shrug | 0.1 | 0.4 | 26 | 3.2 | 3.7 | 32 |
| sit | 0.0 | 0.3 | 9 | 2.5 | 2.2 | 2 |
| sit_down | 0.2 | 0.3 | 65 | 2.6 | 1.9 | 68 |
| skip | 0.2 | 1.0 | 89 | 14.7 | 8.2 | 70 |
| sneak | 0.0 | 0.2 | 69 | 4.1 | 14.4 | 71 |
| stand | 0.0 | 4.5 | 55 | 11.1 | 8.9 | 9 |
| stand_angry | 0.0 | 7.2 | 56 | 15.1 | 12.3 | 30 |
| stand_drunk | 0.0 | 4.7 | 77 | 11.9 | 7.7 | 7 |
| stand_old | 0.0 | 0.0 | 12 | 0.0 | 7.8 | 1 |
| stand_proud | 0.0 | 8.1 | 66 | 20.2 | 20.5 | 9 |
| stand_sad | 0.0 | 3.0 | 50 | 11.0 | 20.8 | 15 |
| stand_up | 0.3 | 0.5 | 33 | 1.8 | 3.2 | 32 |
| strut | 0.1 | 3.8 | 81 | 16.7 | 8.1 | 2 |
| sweep | 0.3 | 0.3 | 75 | 6.5 | 5.4 | 5 |
| sword | 0.2 | 0.2 | 0 | 0.2 | 0.2 | 0 |
| sword_duel | 0.2 | 0.3 | 37 | 6.1 | 4.6 | 1 |
| talk | 0.3 | 0.5 | 38 | 0.9 | 1.2 | 1 |
| throw | 0.2 | 0.5 | 66 | 6.4 | 10.8 | 1 |
| tiptoe | 0.1 | 3.7 | 72 | 11.2 | 11.7 | 68 |
| wait | 0.5 | 1.4 | 29 | 5.9 | 5.2 | 4 |
| walk | 0.1 | 6.7 | 73 | 15.4 | 5.5 | 17 |
| walk_angry | 0.2 | 5.1 | 72 | 16.1 | 8.4 | 13 |
| walk_drunk | 0.2 | 0.5 | 93 | 22.1 | 5.2 | 60 |
| walk_hands_in_pockets | 0.0 | 0.1 | 67 | 10.1 | 12.8 | 30 |
| walk_happy | 0.3 | 1.1 | 63 | 4.2 | 3.8 | 62 |
| walk_heavy | 0.0 | 0.1 | 8 | 0.0 | 0.6 | 8 |
| walk_in_the_dark | 0.0 | 3.9 | 0 | 0.0 | 3.9 | 0 |
| walk_old | 0.0 | 0.1 | 36 | 14.5 | 8.7 | 59 |
| walk_proud | 0.1 | 1.6 | 53 | 5.1 | 6.2 | 8 |
| walk_rushed | 0.5 | 1.8 | 29 | 2.5 | 9.5 | 24 |
| walk_sad | 0.1 | 3.1 | 78 | 13.3 | 8.2 | 58 |
| walk_with_stick | 0.1 | 3.6 | 71 | 9.2 | 6.2 | 1 |
| wave | 0.8 | 1.9 | 7 | 1.1 | 1.9 | 0 |
| wave_big | 0.5 | 1.0 | 73 | 1.9 | 2.9 | 6 |
| yawn | 0.1 | 0.2 | 56 | 0.1 | 0.2 | 16 |
| zombie | 0.0 | 1.6 | 0 | 0.0 | 1.6 | 0 |
