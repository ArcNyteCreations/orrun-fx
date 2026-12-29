# Release 0.1.0-rc.1

**Goal.** Publish rc1 once the active work is done and scenes carry over to new versions (owner, Dec 29).

**Scope.** The checklist rewritten to today's bar; a getting-started guide; the Try It guide and the known limitations
checked against the app; a scene over 64 MB opens again; a full run on one commit; the saved scenes opened in the release
build; the tag.

**Out of scope.** New features. The conversion of older scenes, the interface round, the bay's freeze and the red checks on
main, which have pull requests of their own.

**Acceptance.**
1. Every button, menu and key named in the two guides exists in the app under that name.
2. A scene file over 64 MB that was saved opens again (test in `tests/fuzz/test_fuzz_files.py`).
3. [PRE_RELEASE.md](../handoff/PRE_RELEASE.md) sections 1 to 3 are true on the tagged commit.
