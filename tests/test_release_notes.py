# SPDX-License-Identifier: GPL-3.0-or-later
"""packaging/release/notes.py: release notes from the PRs merged since the last release tag (docs/RELEASES.md)."""

import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("release_notes", ROOT / "packaging" / "release" / "notes.py")
notes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(notes)


@pytest.fixture
def repo(tmp_path):
    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True,
                       env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
                            "GIT_COMMITTER_EMAIL": "t@example.invalid", "PATH": "/usr/bin:/bin:/usr/local/bin"})

    git("init", "-q", "-b", "main")
    for i, msg in enumerate(["Gas sim: first (#1)", "docs(handoff): a note (#2)"]):
        (tmp_path / "f").write_text(str(i))
        git("add", "f")
        git("commit", "-q", "-m", msg)
    git("tag", "v0.1.0-rc.1")
    for i, msg in enumerate(["Gas sim: stop smoke losing mass (fixes #9) (#3)", "Export: USD caches (#4)",
                             "Gas sim: faster (#5)", "a direct commit"]):
        (tmp_path / "f").write_text(f"b{i}")
        git("add", "f")
        git("commit", "-q", "-m", msg)
    git("tag", "v0.1.0-rc.2")
    return tmp_path


def test_since_the_last_tag(repo):
    assert notes.previous_tag("v0.1.0-rc.2", cwd=repo) == "v0.1.0-rc.1"
    assert notes.previous_tag("v0.1.0-rc.1", cwd=repo) is None
    prs = notes.merged("v0.1.0-rc.2", "v0.1.0-rc.1", cwd=repo)
    assert prs == [(3, "Gas sim: stop smoke losing mass (fixes #9)"), (4, "Export: USD caches"), (5, "Gas sim: faster"),
                   (None, "a direct commit")]
    text = notes.render("v0.1.0-rc.2", "v0.1.0-rc.1", prs)
    assert "preview" in text and "not code-signed" in text and "SmartScreen" in text
    assert "orrastra-0.1.0-rc.2-setup.exe" in text and "gh attestation verify" in text
    gas = text.index("### Gas sim")
    assert text.index("Stop smoke losing mass (fixes #9) ([#3]") > gas and text.index("Faster ([#5]") > gas
    assert "- Export: USD caches ([#4]" in text.split("### Other", 1)[1]  # a one-off area reads whole
    assert "Plus 1 direct commit" in text and "compare/v0.1.0-rc.1...v0.1.0-rc.2" in text
    assert "#1)" not in text  # only what came after the last tag


def test_first_release_and_signed_stable(repo):
    prs = notes.merged("v0.1.0-rc.1", None, cwd=repo)
    assert [n for n, _ in prs] == [1, 2]
    text = notes.render("v1.0.0", None, prs, signed=True)
    assert "stable" in text and "SmartScreen" not in text and "### Docs" in text and "first release" in text


def test_long_notes_fit_githubs_limit():
    text = notes.render("v0.2.0", "v0.1.0", [(i, "Area: " + "x" * 200) for i in range(2000)])
    assert len(text) <= notes.LIMIT + 200 and "Cut to fit" in text


def test_known_limitations(tmp_path):
    f = tmp_path / "known-issues.md"
    f.write_text("# notes\n\n- #365 fixed-by #369: Hood over hair leaks on CUDA.\n- #7: Something else.\n- No issue.\n")
    known = notes.known_issues(f)
    assert known == [(365, 369, "Hood over hair leaks on CUDA."), (7, None, "Something else."), (None, None, "No issue.")]
    text = notes.render("v0.1.0-rc.1", None, [(368, "Gas sim: x")], known=known)
    assert "## Known limitations" in text and "Hood over hair leaks on CUDA. ([#365]" in text and "Something else." in text
    assert "\n- No issue.\n" in text
    text = notes.render("v0.1.0-rc.1", None, [(369, "Hair: hood fix (#365)")], known=known)
    assert "Hood over hair" not in text and "Something else." in text  # its fix shipped: left out
    assert "Known limitations" not in notes.render("v0.1.0-rc.1", None, [], known=[])
    f.write_text("365 hood\n")
    with pytest.raises(ValueError):
        notes.known_issues(f)
    assert notes.known_issues(tmp_path / "none.md") == []
    assert notes.known_issues()  # the shipped file parses
