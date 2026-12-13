# Sparse and sleep-aware solvers: handoff (Dec 13)

Merged: 169 audit doc (docs/SPARSE_SOLVERS.md), 171 rigid sleep, 174 gas sparse tiles, 182 SPH collider BVH,
195 muscle+metal+cloth sleep, 202 hair sleep v3 + gas lookup fix, 238 activity regions (core/activity.py).
Open: 244 hair wake on contact/cloth/gas wind (auto-merge on). Branch: claude/project-thread-3t80t1.

Rules:
- Sims sleep by ACTIVITY by default. View-freezing is an opt-in preview: it only runs when
  Simulation.set_views() is called, and repeatable/film runs ignore it. The Stage UI toggle should be
  "Simulate only what's in view (preview)", off by default.
- Every change needs a speed and memory gate, and must be bit-identical when nothing sleeps.
- The gas index() lookup must be a single read (see the lesson in the doc).
- Compare pod gate runs by the pass1/pass2 ratio, not raw seconds.

Done Dec 13: PR 252 (auto-merge) = policies freeze/catch_up/proxy/always via Simulation.set_views(policies=...),
regions for SPH, VBD cloth, hair, characters. Docs: SPARSE_SOLVERS.md "Policies and more regions".
Defaults stay freeze; judge gas proxy against full runs on a real shot before making it default.

Next, in order:
2. Feed views from the Stage viewport. UI thread, Stage only.
3. ZOZO frame skip.
4. Size the SPH hash grid by particle count.
5. One gas domain per region for towns.
6. One clean 4090 pod gate run on a normal pod.
