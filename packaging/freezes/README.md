Freeze finder. `python fz.py OUT scenario...` runs the real app window, does the scenario's steps, and a second process
(mon.py, py-spy) samples every thread's stack while the window's event loop has not turned for 0.1 s.
OUT/steps.jsonl: one row a step (worst stop, total frozen time). OUT/stalls.jsonl: the stacks. `python rep.py OUT/stalls.jsonl 0.3`.
Needs py-spy in the environment. FZ_SMALL=1 draws the view small (software drawing). FZ_BODY = character file for `import`.
