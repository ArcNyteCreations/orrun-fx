# Changes log

**Generated, not hand-edited.** Hand-appended rows in this file conflicted with every open PR at each merge, and
a PR with a conflict silently gets no CI run. Since 2026-12-14:

- **Merged PRs** are listed from their squash-merge titles on main. Write the title as `Area: what changed`
  (for example `Gas sim: sparse pressure solve`); the area becomes the track column. Details go in the PR body.
- **Decisions** (the owner's, or a judge round's while the owner is away) are one file each in
  [`decisions/`](decisions/), named `YYYY-MM-DD-short-name.md`, whose first line is the row text. Add the file in
  the PR the decision belongs to, or in a docs-only PR (those merge in about a minute).
- Rows written by hand before the cutover are kept in [CHANGES_BEFORE_2026-12-14.md](CHANGES_BEFORE_2026-12-14.md);
  the log shows their text in place of the PR title.

Read the current log in the open GitHub issue titled **Changes log** (label `changes-log`), which the
`changes-log` workflow rewrites after every merge, or print it locally:

```
python -m orrunfx.cloud.changes_log            # from origin/main; --out FILE to write it
```

Release notes are separate (`packaging/release/notes.py`, docs/RELEASES.md).
