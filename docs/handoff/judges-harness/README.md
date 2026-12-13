# UI judge harness (copy)

A copy of the AI UI judge harness, which until now lived only in the owner's Claude project files. Its scripts
and briefs assume it sits at `/mnt/project-files/orrun-fx/judges/harness/` in a Claude project. To use it in
your own project, copy this folder there first (`mkdir -p /mnt/project-files/orrun-fx/judges && cp -r
docs/handoff/judges-harness /mnt/project-files/orrun-fx/judges/harness`).

Start with `RUN.md`. Judges and their focus are in `personas.md`. The cadence rules are in
[../RULES.md](../RULES.md) under "UI judges": no routine rounds, only a deep round after a big UI change.
