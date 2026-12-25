# The Person page

People could only be made, dressed and told what to do by command. This gives them one place in the window: a **Person** tab in the right
sidebar, beside Object (docs/plans/two-ls-and-basics.md). Commands: docs/PEOPLE.md, docs/MOTIONS.md. No new engine command, no scene format.

## Scope

| Step | What | Check |
|---|---|---|
| P1 | The person worked on is on top: the selected one, or picked from the list. "New person…" makes one; so do Add > Person and Ctrl+K | With nobody in the scene the page says how to begin; Add makes and selects them |
| P2 | Body: age (years or a named age), sex, build, height, face, skin tone, eyes. One button, because a new body takes 15 s to minutes | Only what was changed is sent; the page says it is working and what it waits for |
| P3 | Clothes: the ready outfits, one click each; fit; every piece with its colour, fabric and a tick to leave it out | Shows what they wear, also after undo |
| P4 | Hair: style, colour, length, fringe, parting, wave, curl, volume; beard and its length; brows | As P3; beards are off under 16, with the reason |
| P5 | Moves: motions by kind with a filter, poses, and "walk there, sit there, turn there, look there": press, then click the place or thing in the view (or pick it by name) | A click on the ground gives a point, on a thing its name; Esc and a second press cancel; the play range grows to hold the move |
| P6 | Face: ready expressions, blinking, a line to say (typed or a sound file), the lines there are | Each at the playhead |

Every control is one command and one undo step. Nothing says something the scene doesn't: values are read back after each command, and a refusal
is shown on the page in the command's own words.

## Out of scope

Pictures of each outfit and motion; dragging a path; the Create area's body sliders and skins (the page links there for bodies made there); several
people at once.

## Done when

The checks are tests in `tests/app/test_person_panel.py`, the page is in the UI monkey, and Arc has a picture of it in the app.
