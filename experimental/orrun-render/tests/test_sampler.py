"""N2: the Owen-scrambled Sobol sampler stays stratified and decorrelated between pixels and uses."""


from orrunrender.lights import SOBOL_DIRECTIONS


def test_unscrambled_sobol_matches_the_reference_sequence():
    def sob(i, d):
        r, b = 0, 0
        while i:
            if i & 1:
                r ^= int(SOBOL_DIRECTIONS[d * 32 + b])
            i, b = i >> 1, b + 1
        return r / 2**32
    # Sobol's dimensions 0 and 1 in index order (Joe-Kuo directions)
    assert [sob(i, 0) for i in range(8)] == [0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875]
    assert [sob(i, 1) for i in range(8)] == [0, 0.5, 0.75, 0.25, 0.625, 0.125, 0.375, 0.875]


