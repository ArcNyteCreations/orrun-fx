# SPDX-License-Identifier: GPL-3.0-or-later
"""Owner rule (2026-12-19): intimate anatomy only at adult ages. A child's grown body has no sex layer (no genitals,
no nipples or areolae, no breast form, whatever its breast sliders say); an adult's has it. The age is kept with
the genome in the character's package."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("splatchar")


def test_sex_layer_is_off_below_adult_age():
    from orrunfx.character.grown_body import grown_source
    from splatchar.grown.creator import ADULT_AGE, Genome, genome_from, genome_measurements

    woman = Genome(0.0, traits={"breast_size": 3.0})
    young = replace(woman, age=ADULT_AGE - 6.0)
    assert woman.adult and not young.adult
    assert genome_from(genome_measurements(young)).age == young.age
    src_a, _gb, sh_a = grown_source(woman)
    src_c, _gb, sh_c = grown_source(young)
    assert sh_a.shapes and not sh_c.shapes and not sh_c.bumps
    plain, _gb, _sh = grown_source(replace(young, traits={}))
    assert np.array_equal(np.asarray(src_c.surface.points), np.asarray(plain.surface.points))
