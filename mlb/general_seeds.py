"""The seeds of the simulations of the general results (Sections 1-5 of the article, S1-S3 of
the supplement) at the designs of mlb/general_designs.py: one disjoint integer interval per
work item, by the rule of mlb/app_seeds.

Replication r of a work item draws np.random.default_rng(seed0 + r), r = 0, ..., R - 1, with
seed0 = BASE + STRIDE * position and R <= STRIDE (BASE = 10**16, STRIDE = 10**9, the values
of mlb/app_seeds), so the intervals [seed0, seed0 + R) of two positions are disjoint.

The positions start at FIRST = 10,000, above every position of mlb/app_seeds.REGISTRY (the
application's seeds and those of the general results drawn before these designs, positions
0 to app_seeds.FIRST_FREE - 1; asserted), so no seed of this module equals one of that
registry. Each producer owns one block of positions (BLOCKS: first position, size) and numbers
its own work items 0, 1, ... in a fixed order of its own (its function general_items());
position = first + index. A producer that adds work items appends them to its list, which
leaves the seeds of the items before them unchanged.
"""
from mlb import app_seeds as A

BASE = A.BASE
STRIDE = A.STRIDE
FIRST = 10_000

# producer: (first position, number of positions)
BLOCKS = {
    "five_stats_mc": (10_000, 2_000),
    "five_stats_k2": (12_000, 2_000),
    "sieve_size_mc": (14_000, 200),
    "ar1_rho08_iv": (14_200, 100),
    "asy_size_maic": (14_300, 100),
}

assert A.FIRST_FREE <= FIRST, "mlb/app_seeds.REGISTRY reaches the general block"
_iv = sorted(BLOCKS.values())
assert _iv[0][0] >= FIRST and all(a + n <= b for (a, n), (b, _m) in zip(_iv[:-1], _iv[1:]))
assert BASE + STRIDE * (_iv[-1][0] + _iv[-1][1]) < 2 ** 63 - 1


def position(producer, index):
    """The position of work item `index` (0, 1, ...) of a producer."""
    first, size = BLOCKS[producer]
    assert 0 <= index < size, (producer, index, size)
    return first + index


def seed0(producer, index):
    """The first seed of work item `index` of a producer."""
    return BASE + STRIDE * position(producer, index)


def positions(producer, items):
    """{item: position} for a producer's ordered list of work items (no duplicates)."""
    items = list(items)
    assert len(set(items)) == len(items), f"{producer}: a work item is listed twice"
    return {it: position(producer, i) for i, it in enumerate(items)}
