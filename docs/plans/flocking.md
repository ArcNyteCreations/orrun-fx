# Flocking: particles that move as a flock

Arc, 2026-12-25: "just the mechanisms that houdini uses in things like cars and feathers etc", no models. This is the flock
part of build 8: birds, fish, crowds of small things or a magic swarm, without keying each one.

## Goal

One node, **Flock (Boids)**, in a particle simulation zone: particles keep apart, match direction, stay together, avoid things
and follow a path. Copies of any shape ride on them, nose first. Nothing here is worse than Blender's Boids, and every one of
its settings has a place (table below, read from Blender 5.3.1 itself; its code is not copied).

## Method

- Reynolds' steering rules (1987, 1999), with each one looking at its nearest few neighbours, not at all within a radius: real
  starlings do this with six or seven (Ballerini et al., PNAS 2008), and a flock then holds together when it stretches.
- A rule gives the velocity it wants and how urgent that is. They are averaged by strength (as Houdini does), or taken in order or
  at random (as Blender does). Then speed, acceleration and turning limits apply.
- Obstacles: look ahead along the flight; when something is in the way, take the nearest clear direction. A last check stops a
  boid at a surface whatever the rules want.
- A path remembers how far along it each one is, so a path that crosses itself works.
- NumPy, SciPy's tree and the app's own ray query: runs on the processor.

## Scope

1. `core/flock_nodes.py`: **Flock (Boids)** and **Boids Fight** (Blender's Battle settings, its Fight rule and its relations).
2. **Copies on Points** gets *Faces its motion*: which side of the shape points the way its point goes. Off in older files.
3. A ready effect, **Flock**, in the Add menu, with a curve to follow and a plain dart to replace with any shape.
4. docs/EFFECTS.md "Flocks", node help, tests.

Out of scope: bird and fish models, flapping or swimming cycles, walking people, a path tool of its own (any curve works).

## Blender's settings and ours

| Blender | Here |
|---|---|
| Allow Flight, Allow Land, Allow Climbing | the same |
| Max / Min Air Speed, Max Air Acceleration, Max Air Angular Velocity, Air Personal Space, Landing Smoothness | the same; personal space is in metres, not times the particle's size |
| Max Land Speed, Jump Speed, Max Land Acceleration, Max Land Angular Velocity, Land Personal Space, Land Stick Force | the same |
| Collision Collection, Deflectors | the *collider* input, and the ground |
| Banking, Pitch, Height | the same |
| Rule Goal: Object, Predict | the *goal* input, Predict goal |
| Rule Avoid: Object, Predict, Fear Factor | the *avoid* input, Predict danger, Fear Factor, and Fear distance in place of a Boid force field's falloff |
| Rule Avoid Collision: Boids, Deflectors, Look Ahead | the same |
| Rules Separate, Flock | Separate; Flock is two: Match direction and Stay together |
| Rule Follow Leader: Object, Distance, Line, Queue Size | the *leader* input, and the same |
| Rule Average Speed: Speed, Wander, Level | the same |
| Rule Fight: Fight Distance, Flee Distance | on Boids Fight |
| Health, Strength, Aggression, Accuracy, Range | on Boids Fight |
| Relations: Friend, Neutral, Enemy | the point attribute `team`: one team flocks together; teams are enemies when Boids Fight is in the chain, else neutral |
| Rule Evaluation: Fuzzy, Random, Average; Rule Fuzziness | the same |
| Order of the rules; In Air, On Land for each | Rule order, Only in the air, Only on land (names of rules) |
| Orientation Velocity, Instance Object / Collection, Size, Random Size, Phase | Copies on Points |
| Boids 2D (lock to a surface) | Allow Climbing with the surface as goal, or Allow Land |

Blender has no path rule, no number of neighbours, sight or view angle, and no strength per rule; these are here too.
Gap: Blender lists several Goal or Avoid rules for one flock. Here merge the shapes into one input; they then share a strength.

## How it is checked

`tests/core/test_flock.py`, each against a number: spacing holds; a random crowd lines up; it passes through no wall, ground or
thin sheet; it stays in the path's width, also where the path crosses itself; order, fuzziness, random; leader, line and queues;
fear; walking stays on uneven ground, jumping and falling follow gravity, climbing keeps to the surface; fights; limits on speed,
acceleration and turning; the same run twice is the same; older Copies on Points unchanged. Side by side with Blender's own Boids
on the same start: spacing and alignment. A clip from the app.

## Results, 2026-12-25

- Side by side with Blender 5.3.1 (300 boids thrown into a 6 m cube at random, 10 s, maximum speed 5 m/s, personal space 0.5 m):
  at our defaults, the 7 nearest agree in direction 0.96 (1 is exactly the same way) and the flock is 5 m across. Blender's
  Separate and Flock rules give 0.85 and 3 m with Average, 0.27 and 13 m with Fuzzy at its default limits. Some of Blender's boids end
  up in the same place (nearest two 0 m apart); here none is nearer than 0.3 m.
- Speed on 4 processor cores: 300 boids 7 ms a step, 3,000 boids about 50 ms.
- In the app: the ready Flock goes round two pillars wired into *collider* and closes up behind them.
