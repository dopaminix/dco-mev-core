"""
test_victim_sizes.py — the disruption-by-victim-size breakdown.

This table is what `paper_outline.md` §8 reports *instead of* profit buckets,
and it went a long time without a script: the published figures were produced
ad hoc and could not be regenerated, which is how the pre-H2 n came to differ
from the recount by one detection with no way to trace it.

The tests are written against the ways the table can be quietly wrong rather
than loudly broken: a bucket boundary that moves 225 detections, a non-WETH
victim silently counted as zero ETH, and an RPC failure that shrinks the
sample without shrinking the confidence intervals.
"""

import math

import pytest

from dco.detection.pool_state import WETH
from simulations.analyze_victim_sizes import (
    bucket_of,
    tabulate,
    victim_weth_in,
    wald_ci,
)

OTHER = "0x" + "11" * 20


def _sw(block, pool, f, direction, amount_eth):
    return {"block_number": block, "pool_address": pool, "frontrun_tx": f,
            "victim_direction": direction,
            "victim_amount_in": int(amount_eth * 1e18)}


def _verdicts(entries):
    """{block: {"r": {key: intact}}} in replay-progress shape."""
    out = {}
    for block, pool, f, intact in entries:
        out.setdefault(block, {"r": {}})["r"][f"{pool}|{f}"] = intact
    return out


# ─── bucketing ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("eth,expected", [
    (0.0, "<0.1 ETH"),
    (0.099, "<0.1 ETH"),
    (0.5, "0.1-1 ETH"),
    (5.0, "1-10 ETH"),
    (50.0, "10-100 ETH"),
    (1000.0, "100+ ETH"),
])
def test_buckets_match_the_published_boundaries(eth, expected):
    assert bucket_of(eth) == expected


def test_boundary_is_left_closed():
    """
    225 detections sit at exactly 0.1 ETH — 5% of the WETH subset — so which
    side of the boundary they land on is not a rounding detail. Upper bounds
    are exclusive: 0.1 belongs to 0.1-1, not to <0.1.
    """
    assert bucket_of(0.1) == "0.1-1 ETH"
    assert bucket_of(1.0) == "1-10 ETH"
    assert bucket_of(10.0) == "10-100 ETH"
    assert bucket_of(100.0) == "100+ ETH"


# ─── WETH denomination ───────────────────────────────────────────────────────

def test_victim_selling_weth_is_measured_in_eth():
    s = _sw(1, "0xp", "0xf", "0to1", 2.5)
    assert victim_weth_in(s, WETH, OTHER) == pytest.approx(2.5)


def test_victim_buying_weth_has_no_eth_denominator():
    """
    The victim's input is some other token, and converting it would need a
    price oracle that `TODO.md` item 4 declined to build. It must return None
    so the caller excludes and counts it — returning 0.0 would silently stack
    2,135 detections into the smallest bucket and drag its rate.
    """
    s = _sw(1, "0xp", "0xf", "0to1", 2.5)
    assert victim_weth_in(s, OTHER, WETH) is None


def test_direction_selects_the_right_input_token():
    s0 = _sw(1, "0xp", "0xf", "0to1", 1.0)      # sells token0
    s1 = _sw(1, "0xp", "0xf", "1to0", 1.0)      # sells token1
    assert victim_weth_in(s0, WETH, OTHER) == pytest.approx(1.0)
    assert victim_weth_in(s0, OTHER, WETH) is None
    assert victim_weth_in(s1, OTHER, WETH) == pytest.approx(1.0)
    assert victim_weth_in(s1, WETH, OTHER) is None


# ─── the interval ────────────────────────────────────────────────────────────

def test_wald_matches_the_published_interval():
    """Reproduces the <0.1 ETH row of the published table to the quoted
    decimal, which is what licenses comparing the recount against it."""
    lo, hi = wald_ci(int(round(0.845 * 2398)), 2398)
    assert lo == pytest.approx(0.831, abs=0.001)
    assert hi == pytest.approx(0.860, abs=0.001)


def test_wald_widens_as_the_sample_thins():
    wide = wald_ci(7, 10)
    narrow = wald_ci(700, 1000)
    assert (wide[1] - wide[0]) > (narrow[1] - narrow[0])


def test_wald_is_clamped_to_a_probability():
    lo, hi = wald_ci(2, 4)
    assert 0.0 <= lo <= hi <= 1.0
    assert not math.isnan(lo)


def test_wald_on_an_empty_bucket_is_nan_not_a_crash():
    lo, hi = wald_ci(0, 0)
    assert math.isnan(lo) and math.isnan(hi)


# ─── tabulation ──────────────────────────────────────────────────────────────

def test_tabulate_counts_disrupted_against_verdicts():
    sandwiches = [_sw(1, "0xp", "0xa", "0to1", 0.05),
                  _sw(1, "0xp", "0xb", "0to1", 0.05),
                  _sw(2, "0xp", "0xc", "0to1", 5.0)]
    verdicts = _verdicts([(1, "0xp", "0xa", False),   # disrupted
                          (1, "0xp", "0xb", True),    # survived
                          (2, "0xp", "0xc", False)])
    t = tabulate(sandwiches, verdicts, {"0xp": (WETH, OTHER)})

    assert t["buckets"]["<0.1 ETH"] == {"n": 2, "disrupted": 1}
    assert t["buckets"]["1-10 ETH"] == {"n": 1, "disrupted": 1}
    assert t["n"] == 3 and t["disrupted"] == 2


def test_non_weth_victims_are_excluded_and_counted():
    sandwiches = [_sw(1, "0xp", "0xa", "0to1", 0.05),
                  _sw(1, "0xq", "0xb", "0to1", 0.05)]
    verdicts = _verdicts([(1, "0xp", "0xa", False), (1, "0xq", "0xb", False)])
    t = tabulate(sandwiches, verdicts,
                 {"0xp": (WETH, OTHER), "0xq": (OTHER, OTHER)})
    assert t["n"] == 1
    assert t["excluded_non_weth"] == 1


def test_unresolved_pool_tokens_are_counted_not_silently_dropped():
    """
    A rate-limited run produced a table 246 detections short of the published
    one with no warning, because a transient RPC failure and a genuine
    exclusion looked identical in the subset size. The count is what makes
    them distinguishable.
    """
    sandwiches = [_sw(1, "0xp", "0xa", "0to1", 0.05),
                  _sw(1, "0xmissing", "0xb", "0to1", 0.05)]
    verdicts = _verdicts([(1, "0xp", "0xa", False),
                          (1, "0xmissing", "0xb", False)])
    t = tabulate(sandwiches, verdicts, {"0xp": (WETH, OTHER)})
    assert t["n"] == 1
    assert t["excluded_no_tokens"] == 1


def test_a_detection_without_a_replay_verdict_is_excluded_and_counted():
    sandwiches = [_sw(1, "0xp", "0xa", "0to1", 0.05)]
    t = tabulate(sandwiches, {}, {"0xp": (WETH, OTHER)})
    assert t["n"] == 0
    assert t["excluded_no_verdict"] == 1


def test_bucket_totals_reconcile_with_the_headline():
    """Every counted detection lands in exactly one bucket — the check that
    the subset line and the table cannot disagree."""
    sandwiches = [_sw(i, "0xp", f"0x{i}", "0to1", eth)
                  for i, eth in enumerate((0.01, 0.5, 5.0, 50.0, 500.0))]
    verdicts = _verdicts([(i, "0xp", f"0x{i}", False) for i in range(5)])
    t = tabulate(sandwiches, verdicts, {"0xp": (WETH, OTHER)})
    assert sum(b["n"] for b in t["buckets"].values()) == t["n"] == 5
    assert len(t["buckets"]) == 5
