# SPDX-License-Identifier: GPL-3.0-or-later
"""The command groups share one Engine, so a name in one group hides the same name in another."""

from __future__ import annotations

from collections import defaultdict

from orrunfx.core.commands import Engine

# commands one group extends on purpose
EXTENDED = {"character_motion", "list_character_motions"}


def test_no_command_group_hides_a_name_of_another():
    """A second ``_where`` took the place of the Story editor's: every story_add failed (PR 732)."""
    owners = defaultdict(list)
    for group in Engine.__mro__[1:-1]:
        for name in vars(group):
            if not name.startswith("__") and callable(getattr(group, name)):
                owners[name].append(group.__name__)
    clashes = {name: groups for name, groups in owners.items() if len(groups) > 1 and name not in EXTENDED}
    assert not clashes, "rename the newer one"
