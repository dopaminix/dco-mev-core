"""
test_impact_and_profitability.py — the two metrics that answer "so what?"

`measure_ordering_impact` exists because "DCO reduces block gas" and "DCO
makes transactions fail" are the same event described twice, once as a
benefit and once as a harm. The metric is only worth anything if it
attributes the failures, so the tests below pin the attribution: victims
and ordinary swaps are counted separately, and a swap that gets MORE output
can never be counted as at risk of reverting.

`analyze_profitability` turns the disruption rate into a deterrence claim.
Its whole force comes from one asymmetry — before DCO an attacker can opt
out of a losing bundle, under DCO it cannot — so the break-even bar rises
6x. The tests pin that factor and the conservative direction of the test.

No RPC: both tally functions are pure.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from dco.detection.slippage import protection_distribution  # noqa: E402
from simulations.analyze_profitability import (  # noqa: E402
    LOOSE_BOUND_THRESHOLD,
    SURVIVAL,
    _tests,
    evaluate,
)
from simulations.measure_ordering_impact import (  # noqa: E402
    reverting_backruns,
    tally,
)


class TestRevertingBackruns:
    """
    A backrun sells what the frontrun bought. Placed first, it holds
    nothing and cannot execute — deducible from the permutation, with no
    execution required.
    """

    TRIPLET = {"block_number": 1, "pool_address": "0xpool",
               "frontrun_tx": "0xf", "backrun_tx": "0xb"}

    def test_backrun_before_frontrun_is_flagged(self):
        assert len(reverting_backruns([self.TRIPLET], {"b": 0, "f": 1})) == 1

    def test_normal_order_is_not_flagged(self):
        assert reverting_backruns([self.TRIPLET], {"f": 0, "b": 1}) == []

    def test_tolerates_prefixed_hashes(self):
        t = {**self.TRIPLET, "frontrun_tx": "0xF", "backrun_tx": "0xB"}
        assert len(reverting_backruns([t], {"b": 0, "f": 1})) == 1

    def test_missing_leg_is_skipped_not_guessed(self):
        assert reverting_backruns([self.TRIPLET], {"f": 0}) == []

    def test_nonce_preservation_makes_this_rare_by_construction(self):
        """
        DCO preserves per-sender nonce order, and ~85% of sandwiches put
        both legs on one EOA. For those the frontrun ALWAYS precedes the
        backrun, so this can only fire on the split-account minority. The
        consequence matters for the gas question: a backrun that still
        executes burns full gas, it just earns nothing.
        """
        same_sender = [{"block_number": 1, "pool_address": "0xp",
                        "frontrun_tx": "0xf", "backrun_tx": "0xb"}]
        # Any permutation the constrained sort can produce keeps f before b.
        for pos in ({"f": 0, "b": 1}, {"f": 3, "b": 9}):
            assert reverting_backruns(same_sender, pos) == []


def rec(impacts, reverts=0, triplets=1, ok=1, untrusted=0):
    return {"impacts": impacts, "pools_ok": ok, "pools_untrusted": untrusted,
            "reverting_backruns": [{}] * reverts, "n_triplets": triplets}


class TestOrderingImpactTally:
    def test_roles_are_kept_apart(self):
        r = tally([rec([{"role": "other", "delta": -0.02},
                        {"role": "victim", "delta": +0.05},
                        {"role": "frontrun", "delta": -0.10}])])
        assert r["other_swaps"]["n"] == 1
        assert r["victim_swaps"]["n"] == 1
        # attacker legs are deliberately in neither bucket
        assert r["other_swaps"]["n"] + r["victim_swaps"]["n"] == 2

    def test_a_swap_that_gains_is_never_at_risk(self):
        """Getting MORE output cannot trip a minimum-output check."""
        r = tally([rec([{"role": "other", "delta": +0.20}])])
        s = r["other_swaps"]
        assert s["better_or_equal"] == 1.0
        assert all(v["n"] == 0 for v in s["exceeds"].values())

    def test_unchanged_counts_as_better_or_equal(self):
        r = tally([rec([{"role": "other", "delta": 0.0}])])
        assert r["other_swaps"]["better_or_equal"] == 1.0
        assert r["other_swaps"]["worse"] == 0.0

    def test_tolerance_bands_are_nested_and_count_only_shortfalls(self):
        deltas = [-0.002, -0.007, -0.02, -0.20, +0.30]
        r = tally([rec([{"role": "other", "delta": d} for d in deltas])])
        e = r["other_swaps"]["exceeds"]
        assert e["0.5%"]["n"] == 3      # 0.7%, 2%, 20%
        assert e["1.0%"]["n"] == 2      # 2%, 20%
        assert e["5.0%"]["n"] == 1      # 20%
        assert e["0.5%"]["n"] >= e["1.0%"]["n"] >= e["5.0%"]["n"]

    def test_worst_and_percentiles_track_the_tail(self):
        r = tally([rec([{"role": "other", "delta": d}
                        for d in (-0.5, -0.01, 0.0, 0.01, 0.02)])])
        assert r["other_swaps"]["worst"] == -0.5
        assert r["other_swaps"]["median"] == 0.0

    def test_revert_rate_is_over_attacks_not_swaps(self):
        r = tally([rec([], reverts=2, triplets=8)])
        assert r["backruns_provably_reverting"] == 2
        assert r["backrun_revert_rate"] == 0.25

    def test_untrusted_pools_are_reported_not_hidden(self):
        r = tally([rec([], ok=3, untrusted=2)])
        assert r["pools_simulated"] == 3
        assert r["pools_untrusted"] == 2

    def test_empty_input_is_safe(self):
        r = tally([])
        assert r["blocks"] == 0
        assert r["other_swaps"]["n"] == 0
        assert r["backrun_revert_rate"] is None


class TestProfitability:
    @staticmethod
    def sw(block=1, pool="0xp", f="0xf", b="0xb"):
        return {"block_number": block, "pool_address": pool,
                "frontrun_tx": f, "backrun_tx": b}

    @staticmethod
    def slip(value, block=1, pool="0xp", f="0xf", trusted=True):
        return {"block_number": block, "pool_address": pool, "frontrun_tx": f,
                "slippage_weth": value, "trusted": trusted}

    GAS = {1: {"f": 5 * 10 ** 16, "b": 5 * 10 ** 16}}   # 0.1 ETH total

    def test_break_even_rises_exactly_six_fold(self):
        """
        The core claim. Before DCO the attacker opts out of losing bundles,
        so it needs revenue > gas. Under DCO the ordering is unknown at
        submission, gas is sunk, and it wins 1 in 6 — so it needs 6x gas.
        """
        r = evaluate([self.sw()], [self.slip(1.0)], self.GAS)
        assert r["breakeven_after_eth"] == pytest.approx(
            r["breakeven_before_eth"] / SURVIVAL)
        assert r["breakeven_after_eth"] == pytest.approx(0.6)

    def test_attack_below_gas_is_unprofitable_either_way(self):
        r = evaluate([self.sw()], [self.slip(0.05)], self.GAS)
        assert r["unprofitable_before"] == 1
        assert r["unprofitable_after"] == 1
        assert r["newly_deterred"] == 0

    def test_attack_between_gas_and_six_gas_is_newly_deterred(self):
        """0.1 < 0.3 < 0.6 — profitable before DCO, not after."""
        r = evaluate([self.sw()], [self.slip(0.3)], self.GAS)
        assert r["unprofitable_before"] == 0
        assert r["unprofitable_after"] == 1
        assert r["newly_deterred"] == 1

    def test_attack_above_six_gas_survives_the_test(self):
        r = evaluate([self.sw()], [self.slip(5.0)], self.GAS)
        assert r["unprofitable_after"] == 0
        assert r["newly_deterred"] == 0

    def test_untrusted_slippage_is_excluded(self):
        r = evaluate([self.sw()], [self.slip(0.3, trusted=False)], self.GAS)
        assert r["n"] == 0

    def test_missing_gas_is_excluded_rather_than_assumed_zero(self):
        """Assuming zero gas would make every attack look profitable."""
        r = evaluate([self.sw()], [self.slip(0.3)], {})
        assert r["n"] == 0

    def test_deterrence_is_monotone_in_revenue(self):
        rows = [self.sw(f=f"0xf{i}") for i in range(3)]
        slips = [self.slip(v, f=f"0xf{i}")
                 for i, v in enumerate((0.05, 0.3, 5.0))]
        gas = {1: {f"f{i}": 5 * 10 ** 16 for i in range(3)}}
        gas[1].update({"b": 5 * 10 ** 16})
        r = evaluate(rows, slips, gas)
        assert r["n"] == 3
        assert r["unprofitable_before"] == 1     # only the 0.05
        assert r["unprofitable_after"] == 2      # 0.05 and 0.3
        assert r["newly_deterred"] == 1

    def test_no_data_does_not_divide_by_zero(self):
        # Checks the behaviour, not the exact dict: `evaluate` now also returns
        # the `all` / `single_pool` split, and pinning the whole shape here
        # made an additive change look like a regression.
        r = evaluate([], [], {})
        assert r["n"] == 0
        assert r["all"]["n"] == 0
        assert r["single_pool"]["n"] == 0


class TestSinglePoolRestriction:
    """
    The restriction that makes the deterrence fractions reportable, and the
    diagnosis behind it.

    The sanity check fired at 46% of already-executed attacks looking
    unprofitable *before* DCO. `metrics.md` §6 and `TODO.md` both recorded the
    cause as a frontrun/backrun pair straddling several victims, prefixed
    "most likely" and never tested. It is false: such a swap breaks the replay
    and the detection is dropped as untrusted first, and phase 1 has zero
    detections sharing a leg-pair. The real discriminator is how many pools
    the attacker's own legs touch — 94% against 20%, at 2x the gas with
    identical slippage.
    """

    @staticmethod
    def row(revenue, gas, leg_pools=1):
        return {"revenue_ub": revenue, "gas_eth": gas, "leg_pools": leg_pools}

    def test_restricts_to_attacks_whose_legs_touch_one_pool(self):
        sandwiches = [TestProfitability.sw(block=1, pool="0xp", f="0xa", b="0xb"),
                      TestProfitability.sw(block=2, pool="0xq", f="0xc", b="0xd")]
        slips = [TestProfitability.slip(0.5, block=1, pool="0xp", f="0xa"),
                 TestProfitability.slip(0.5, block=2, pool="0xq", f="0xc")]
        gas = {1: {"a": 10 ** 16, "b": 10 ** 16},
               2: {"c": 10 ** 16, "d": 10 ** 16}}
        # The second attack's frontrun spans three pools, so its gas covers
        # work whose revenue was never measured.
        r = evaluate(sandwiches, slips, gas, {"a": 1, "b": 1, "c": 3, "d": 1})
        assert r["all"]["n"] == 2
        assert r["single_pool"]["n"] == 1
        assert r["n_multi_pool"] == 1

    def test_without_pool_data_the_restriction_is_absent_and_declared(self):
        """The state the script was in before 2026-08-12. It must not present
        the unrestricted fractions as though they were sound."""
        r = evaluate([TestProfitability.sw()], [TestProfitability.slip(0.3)],
                     TestProfitability.GAS)
        assert r["has_pool_data"] is False
        assert r["all"]["n"] == 1
        assert r["single_pool"]["n"] == 0

    def test_a_leg_with_no_swap_logs_is_not_admitted_as_single_pool(self):
        """Zero pools means the receipt showed no Swap at all, which cannot be
        true of a detected sandwich leg."""
        r = evaluate([TestProfitability.sw()], [TestProfitability.slip(0.3)],
                     TestProfitability.GAS, {"f": 0, "b": 0})
        assert r["all"]["n"] == 1
        assert r["single_pool"]["n"] == 0

    def test_flat_fields_survive_for_existing_readers(self):
        """`profitability_*.json` and the write-ups read these at the top
        level; the two-population split must not silently move them."""
        r = evaluate([TestProfitability.sw()], [TestProfitability.slip(0.3)],
                     TestProfitability.GAS, {"f": 1, "b": 1})
        for field in ("breakeven_before_eth", "breakeven_after_eth",
                      "unprofitable_before_share", "newly_deterred_share",
                      "revenue_bound_unreliable"):
            assert field in r
        assert r["breakeven_after_eth"] == pytest.approx(
            r["all"]["breakeven_after_eth"])

    def test_sanity_threshold_is_a_share_not_a_count(self):
        rows = [self.row(1.0, 0.01) for _ in range(19)] + [self.row(0.001, 0.01)]
        assert 1 / 20 <= LOOSE_BOUND_THRESHOLD
        assert _tests(rows)["revenue_bound_unreliable"] is False

    def test_near_breakeven_separates_competition_from_error(self):
        """
        An attack at revenue/gas = 0.97 is one a bot could rationally have run
        and lost; one at 0.1 is a number we got wrong. Conflating them is the
        assumption — executed implies *comfortably* profitable — that sent the
        original diagnosis after the wrong cause. Measured residual on
        single-pool legs is 75-83% marginal at 5-6x median gas, which is a
        priority-gas auction bidding rent away.
        """
        rows = [self.row(0.0097, 0.01), self.row(0.0095, 0.01),
                self.row(0.001, 0.01)]
        r = _tests(rows)
        assert r["unprofitable_before"] == 3
        assert r["near_breakeven"] == 2
        assert r["near_breakeven_share_of_unprofitable"] == pytest.approx(2 / 3)

    def test_a_profitable_attack_is_never_counted_as_marginal(self):
        r = _tests([self.row(0.01, 0.01), self.row(0.011, 0.01)])
        assert r["unprofitable_before"] == 0
        assert r["near_breakeven"] == 0
        assert r["near_breakeven_share_of_unprofitable"] is None


class TestProtectionDistribution:
    @staticmethod
    def r(inflicted, residual, trusted=True):
        return {"slippage_raw": inflicted, "residual_raw": residual,
                "trusted": trusted}

    def test_full_protection_and_none_are_both_recognised(self):
        d = protection_distribution([self.r(100, 0), self.r(100, 100)])
        assert d["fully_protected"] == 1
        assert d["unprotected"] == 1
        assert d["n_scored"] == 2

    def test_a_victim_left_better_than_baseline_is_fully_protected(self):
        """Negative residual means no harm remained, not over 100% recovery."""
        d = protection_distribution([self.r(100, -50)])
        assert d["fully_protected"] == 1
        assert d["median_recovery"] == 1.0

    def test_victims_with_no_slippage_are_excluded_not_counted_as_saved(self):
        """Including them would inflate the figure with attacks that never bit."""
        d = protection_distribution([self.r(0, 0), self.r(100, 0)])
        assert d["n_scored"] == 1

    def test_bands_are_nested(self):
        d = protection_distribution([self.r(100, r) for r in (0, 5, 40, 100)])
        b = d["bands"]
        assert b[">=99%"]["n"] <= b[">=90%"]["n"] <= b[">=50%"]["n"] <= b[">0%"]["n"]

    def test_untrusted_excluded_by_default(self):
        d = protection_distribution([self.r(100, 0), self.r(100, 100, trusted=False)])
        assert d["n_scored"] == 1

    def test_empty_is_safe(self):
        d = protection_distribution([])
        assert d["n_scored"] == 0 and d["median_recovery"] is None
