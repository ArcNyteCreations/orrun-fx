# Sword and shield

**Goal.** The knight of Arc's picture holds a worn sword and a painted shield, and any weapon can be put in any character's hand. Easy to change, as
the film is fantasy.

**What is there already.** Attach (docs/ATTACH.md) carries a shape with a joint, also from a frame on. The Library has CC0 scans of a kite shield, an
estoc, a dagger, a mace, a hammer and swords. Missing: a sword or shield whose shape and paint can be changed, and a grip: an object attached to a hand
today stays where it was, with the hand open.

**Scope**
- Two geometry nodes, `sword` and `shield` (`character/weapons.py`, `core/weapon_nodes.py`): sizes, shapes, metals and finishes of the armor, leather
  grip, painted patterns, an emblem, wear. Real sizes. Origin in the grip.
- One command, `hold_object`: puts an object in a character's hand the right way round and closes the fingers on it, for the whole shot or from a
  frame on. It knows the grips of our two nodes and of the Library's weapons; for anything else the grip is said. `let_go` opens the hand.
- Built on Attach and on an animation layer, so nothing new is kept in the scene file.

**Out of scope.** Scabbards, bows, spears and axes; engraving; two hands solved onto one grip; a sword that pushes simulated things (animated boxes do).

**Blender's settings for this area.** Blender has no weapon maker. Parenting to a bone (Object > Relations: Parent Type Bone, Parent Bone, inverse)
and Child Of are covered by Attach. Its Solidify, Bevel and Simple Deform on a hand-made shield correspond to `thickness`, `rim` and `curve` here.

**Checks**
- W1 closed, outward-facing meshes with no zero-area triangles, at the ends of every setting.
- W2 real sizes and weights: an arming sword of 0.9 to 1.1 kg (volume times steel), a balance point 5 to 18 cm from the guard.
- W3 in a man's, a woman's and a child's hand, bare and in gauntlets: the grip's axis lies in the closed fingers; no finger further than 5 mm into it.
- W4 the object stays put in the hand through a fighting motion.
- W5 saves, opens, undoes; the settings are in the node's own panel and work from code.
- W6 a final picture beside Arc's, looked at critically.

## Results (2026-12-27)
- W1 swords with every guard and pommel, shields with every shape and pattern: closed, no doubled edges.
- W2 the knight's sword (lobed guard, ball pommel) weighs 0.99 kg and balances 9 cm from the guard; the plain one (straight guard, wheel) 1.24 kg and 13 cm, heavier than planned.
- W3 man, woman, child, both hands, handles 22 to 36 mm thick (a child's 18 to 29 mm): at most 5 mm of skin inside the handle, held from nearly all round. A
  handle over 40 mm sinks up to 6 mm into the root of a child's thumb. In gauntlets only looked at in pictures, not measured.
- W4 the grip keeps its place in the hand to a micrometre while the arm moves; checked on a moving arm, not on a fighting motion.
- W5 saves, opens, undoes, taken up and put down in the shot, passed from hand to hand; panel and monkey tests.
- Closing a hand doesn't ask for a new fit of sewn clothes; the closed fist stays 6 mm from the knight's quilted cuff.
- An object on a character's joint now follows the arm as it is drawn when armor or thick clothes hold it out from the body.
- Not kept up by itself: after a change of the body or the armor, hold the object again.
