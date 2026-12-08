"""The replay generator's trace must observe without disturbing.

``replay_truth`` grew a ``trace`` out-parameter so the Step 2 construction
report could draw the amplitudes and donor choices the generator actually drew,
rather than a re-implementation of them that would be free to be wrong in a way
nobody could see.  That is only safe while the trace changes nothing: it must
not consume a draw from the generator's RNG, and it must not reorder one.

These are slow (each call builds a world from the real donor catalogues), so
they are marked and run with ``pytest -m slow``.
"""

from __future__ import annotations

import datetime as dt

import pytest

from gn_next_gen.benchmark.generators.replay import replay_truth

#: A short window, so the test builds two worlds in a reasonable time while
#: still exercising both the verbatim span and a resequenced gap.
FIRST = dt.date(1850, 1, 1).toordinal()
LAST = dt.date(1960, 12, 31).toordinal()
SEED = 20262122


@pytest.fixture(scope="module")
def traced_pair():
    plain = replay_truth(FIRST, LAST, seed=SEED)
    trace: dict = {}
    traced = replay_truth(FIRST, LAST, seed=SEED, trace=trace)
    return plain, traced, trace


@pytest.mark.slow
def test_a_traced_world_is_the_same_world(traced_pair):
    """Group for group and day for day, not merely the same count."""
    plain, traced, _ = traced_pair
    assert plain.n_groups == traced.n_groups
    assert plain.groups.equals(traced.groups)
    assert plain.group_days.equals(traced.group_days)
    assert plain.meta == traced.meta
    assert plain.reference_threshold_msh == traced.reference_threshold_msh


@pytest.mark.slow
def test_the_trace_describes_the_world_it_watched(traced_pair):
    _plain, traced, trace = traced_pair

    assert trace["donor_survey"] == "rgo"
    assert trace["biggest"] == max(c["n_groups"] for c in trace["donor_library"])
    assert trace["window_ord"] == [FIRST, LAST]

    # Every synthetic cycle the trace lists put its surviving groups into the
    # world, and nothing else did: the ``sNNN_`` tag is the generator's own.
    tagged = traced.groups[traced.groups["group_id"].str.startswith("s")]
    assert sum(c["n_groups_kept"] for c in trace["cycles"]) == len(tagged)

    for cycle in trace["cycles"]:
        assert 0.0 < cycle["amplitude"] <= 1.0
        assert 0.0 < cycle["keep_fraction"] <= 1.0
        assert cycle["n_groups_kept"] <= cycle["donor_n_groups"]
        assert cycle["start_ord"] <= cycle["end_ord"]


@pytest.mark.slow
def test_the_verbatim_span_is_not_traced_as_synthetic(traced_pair):
    """Only the gaps are resequenced; the donor's own span is the record.

    A tile's ``start_ord``/``end_ord`` is where the cycle was *placed*, and the
    tiling always overruns its gap's far edge; the generator then clips the days
    it keeps.  So the invariant to check is the gap, not the tile.
    """
    _plain, traced, trace = traced_pair
    lo, hi = trace["real_span_ord"]
    for cycle in trace["cycles"]:
        assert cycle["gap_lo"] >= FIRST and cycle["gap_hi"] <= LAST
        assert cycle["gap_hi"] < lo or cycle["gap_lo"] > hi

    verbatim = traced.group_days[
        (traced.group_days["date_ord"] >= lo) & (traced.group_days["date_ord"] <= hi)
    ]
    assert not verbatim["group_id"].str.startswith("s").any()
