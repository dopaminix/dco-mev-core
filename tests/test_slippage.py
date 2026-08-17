"""
test_slippage.py — the CPMM engine and the victim-slippage metric.

Victim slippage is the paper's economic result and the reason the EigenPhi
question was answered "no" (paper/bps2_reconciliation.md §6), so its
arithmetic is load-bearing in the same way the detector's is. Everything
here is in-process: the pool models take a state dict, and the metric takes
a state plus a detection record, so no RPC is needed to exercise either.

The tests that matter most are the three invariants at the end of
TestVictimSlippage, which pin the metric to its definition:
  - DCO ordering "fvb" (sandwich intact)      -> saves exactly nothing
  - victim first ("vfb"/"vbf")                -> saves exactly everything
  - anything else                             -> saves most of it
A bug that inflated the headline would have to break one of the three.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from dco.detection.pool_state import (  # noqa: E402
    WETH,
    V2_FEE_DEN,
    V2_FEE_NUM,
    apply_swap,
    cpmm_amount_out,
    simulate_sequence,
    virtual_reserves,
)
from dco.detection.slippage import (  # noqa: E402
    aggregate,
    dco_order_of,
    legs_of,
    victim_slippage,
    weth_side,
)

TOKEN = "0x1111000000000000000000000000000000000001"
OTHER_TOKEN = "0x2222000000000000000000000000000000000002"
ETH = 10 ** 18


def v2_state(r0: int, r1: int) -> dict:
    return {"r0": r0, "r1": r1, "fee_num": V2_FEE_NUM, "fee_den": V2_FEE_DEN,
            "version": "v2", "state_source": "test"}


class TestCpmmAmountOut:
    def test_zero_fee_symmetric_pool_halves(self):
        # With no fee and equal reserves, selling an amount equal to the
        # reserve buys exactly half the other side: 1000*1000/2000.
        assert cpmm_amount_out(1000, 1000, 1000, fee_num=0, fee_den=1000) == 500

    def test_uniswap_v2_canonical_value(self):
        # getAmountOut(1000, 1e6, 1e6) with the 30bp fee:
        #   in_with_fee = 997_000
        #   997_000 * 1_000_000 / (1_000_000_000 + 997_000) = 996.007...
        assert cpmm_amount_out(1000, 10 ** 6, 10 ** 6) == 996

    def test_fee_reduces_output(self):
        no_fee = cpmm_amount_out(ETH, 100 * ETH, 100 * ETH, fee_num=0, fee_den=1000)
        with_fee = cpmm_amount_out(ETH, 100 * ETH, 100 * ETH)
        assert with_fee < no_fee

    def test_output_is_bounded_by_reserve(self):
        # No input, however large, can drain the pool.
        assert cpmm_amount_out(10 ** 40, 100, 1000) < 1000

    @pytest.mark.parametrize("bad", [
        (0, 100, 100), (-5, 100, 100), (100, 0, 100), (100, 100, 0),
    ])
    def test_degenerate_inputs_give_zero(self, bad):
        assert cpmm_amount_out(*bad) == 0

    def test_larger_trade_gets_worse_price(self):
        """Price impact: the marginal rate falls as size rises."""
        small = cpmm_amount_out(ETH, 1000 * ETH, 1000 * ETH)
        large = cpmm_amount_out(100 * ETH, 1000 * ETH, 1000 * ETH)
        assert large / 100 < small


class TestApplySwap:
    def test_invariant_never_decreases(self):
        """Fees stay in the pool, so k = r0*r1 only ever grows."""
        state = v2_state(1000 * ETH, 2000 * ETH)
        k0 = state["r0"] * state["r1"]
        after, _ = apply_swap(state, "0to1", 10 * ETH)
        assert after["r0"] * after["r1"] > k0

    def test_direction_moves_the_right_reserve(self):
        state = v2_state(1000 * ETH, 2000 * ETH)
        after, out = apply_swap(state, "0to1", 10 * ETH)
        assert after["r0"] == 1000 * ETH + 10 * ETH
        assert after["r1"] == 2000 * ETH - out

        after, out = apply_swap(state, "1to0", 10 * ETH)
        assert after["r1"] == 2000 * ETH + 10 * ETH
        assert after["r0"] == 1000 * ETH - out

    def test_does_not_mutate_input(self):
        state = v2_state(1000 * ETH, 1000 * ETH)
        apply_swap(state, "0to1", 5 * ETH)
        assert state == v2_state(1000 * ETH, 1000 * ETH)

    def test_no_positive_input_can_drain_the_pool(self):
        """The curve guarantees this, so the guard below is for bad data only."""
        state = v2_state(10 ** 30, 1)
        after, out = apply_swap(state, "0to1", 10 ** 30)
        assert out == 0 and after["r1"] == 1

    def test_malformed_negative_amount_raises(self):
        """A corrupted record must fail loudly, not produce negative reserves."""
        state = v2_state(100, 100)
        with pytest.raises(ValueError, match="drains the pool"):
            apply_swap(state, "0to1", -200)

    def test_round_trip_loses_the_fee(self):
        """Buy then immediately sell back: the trader ends up down, not level."""
        state = v2_state(1000 * ETH, 1000 * ETH)
        mid, bought = apply_swap(state, "0to1", 10 * ETH)
        _, returned = apply_swap(mid, "1to0", bought)
        assert returned < 10 * ETH


class TestSimulateSequence:
    def test_order_changes_outputs(self):
        state = v2_state(1000 * ETH, 1000 * ETH)
        a = {"id": "a", "direction": "0to1", "amount_in": 50 * ETH}
        b = {"id": "b", "direction": "0to1", "amount_in": 50 * ETH}
        outs = simulate_sequence(state, [a, b])
        # Same size, same direction: the second one gets the worse price.
        assert outs["b"] < outs["a"]

    def test_single_leg_matches_apply_swap(self):
        state = v2_state(1000 * ETH, 3000 * ETH)
        leg = {"id": "v", "direction": "1to0", "amount_in": 7 * ETH}
        _, expected = apply_swap(state, "1to0", 7 * ETH)
        assert simulate_sequence(state, [leg])["v"] == expected


class TestVirtualReserves:
    def test_product_is_liquidity_squared(self):
        liquidity = 10 ** 20
        sqrt_price = 2 ** 96  # price == 1
        r0, r1 = virtual_reserves(liquidity, sqrt_price)
        assert r0 == liquidity and r1 == liquidity

    def test_price_ratio_is_recovered(self):
        """r1/r0 is the price of token0 in token1, i.e. (sqrtP/2^96)^2."""
        liquidity = 10 ** 24
        sqrt_price = 2 * (2 ** 96)  # sqrt(P) = 2, so P = 4
        r0, r1 = virtual_reserves(liquidity, sqrt_price)
        assert r1 / r0 == pytest.approx(4.0, rel=1e-9)

    @pytest.mark.parametrize("bad", [(0, 2 ** 96), (10 ** 20, 0)])
    def test_degenerate_state_raises(self, bad):
        with pytest.raises(ValueError):
            virtual_reserves(*bad)


def make_sandwich(front_in=10 * ETH, victim_in=5 * ETH, back_in=None,
                  direction="0to1", state=None):
    """
    A synthetic sandwich whose recorded amounts are exactly what the pool
    would have produced, so the simulation validates and `trusted` is True.

    The backrun sells back everything the frontrun bought, which is what a
    real attacker does and what Qin et al.'s Heuristic 5 checks for.
    """
    state = state or v2_state(1000 * ETH, 1000 * ETH)
    opposite = "1to0" if direction == "0to1" else "0to1"

    mid, front_out = apply_swap(state, direction, front_in)
    mid2, victim_out = apply_swap(mid, direction, victim_in)
    back_in = front_out if back_in is None else back_in
    _, back_out = apply_swap(mid2, opposite, back_in)

    return {
        "pool_address": "0xpool", "pool_version": "v2", "block_number": 1,
        "frontrun_tx": "0xf", "victim_tx": "0xv", "backrun_tx": "0xb",
        "frontrun_tx_index": 1, "victim_tx_index": 2, "backrun_tx_index": 3,
        "frontrun_direction": direction, "frontrun_amount_in": front_in,
        "frontrun_amount_out": front_out,
        "victim_direction": direction, "victim_amount_in": victim_in,
        "victim_amount_out": victim_out,
        "backrun_direction": opposite, "backrun_amount_in": back_in,
        "backrun_amount_out": back_out,
    }


class TestVictimSlippage:
    def test_simulation_reproduces_the_chain(self):
        state = v2_state(1000 * ETH, 1000 * ETH)
        s = make_sandwich(state=state)
        r = victim_slippage(s, state, ["f", "v", "b"], WETH, TOKEN)
        assert r["sim_error"] == 0.0
        assert r["trusted"] is True

    def test_mismatched_amounts_are_untrusted(self):
        """A third party trading the pool in between breaks the replay."""
        state = v2_state(1000 * ETH, 1000 * ETH)
        s = make_sandwich(state=state)
        s["victim_amount_out"] = int(s["victim_amount_out"] * 0.8)
        r = victim_slippage(s, state, ["f", "v", "b"], WETH, TOKEN)
        assert r["sim_error"] > 0.01
        assert r["trusted"] is False

    def test_frontrun_always_costs_the_victim(self):
        state = v2_state(1000 * ETH, 1000 * ETH)
        s = make_sandwich(state=state)
        r = victim_slippage(s, state, ["f", "v", "b"], WETH, TOKEN)
        assert r["attacked_out"] < r["clean_out"]
        assert r["slippage_raw"] > 0
        assert 0 < r["slippage_frac"] < 1

    def test_intact_sandwich_saves_nothing(self):
        """INVARIANT: if DCO leaves the ordering f<v<b, the harm is unchanged."""
        state = v2_state(1000 * ETH, 1000 * ETH)
        s = make_sandwich(state=state)
        r = victim_slippage(s, state, ["f", "v", "b"], WETH, TOKEN)
        assert r["residual_raw"] == r["slippage_raw"]
        assert r["saved_raw"] == 0
        assert r["saved_weth"] == 0

    @pytest.mark.parametrize("order", [["v", "f", "b"], ["v", "b", "f"]])
    def test_victim_first_saves_everything(self, order):
        """INVARIANT: nothing ahead of the victim means no slippage at all."""
        state = v2_state(1000 * ETH, 1000 * ETH)
        s = make_sandwich(state=state)
        r = victim_slippage(s, state, order, WETH, TOKEN)
        assert r["dco_out"] == r["clean_out"]
        assert r["residual_raw"] == 0
        assert r["saved_raw"] == r["slippage_raw"]

    def test_completed_round_trip_ahead_of_victim_saves_most_of_it(self):
        """
        INVARIANT: with the attacker's round trip *completed* ahead of the
        victim, the price is back near where it started and only the fee drag
        remains -- so most of the harm is gone.

        Only `f, b, v` qualifies. `b, f, v` used to be tested here too, on the
        assumption that it was the same situation with the legs relabelled. It
        is not: the backrun sells what the frontrun bought, so ordered first it
        holds nothing to sell and reverts. The round trip never happens, the
        frontrun's push stands undone, and the victim takes the full loss --
        see TestDisplacedBackrun.
        """
        state = v2_state(1000 * ETH, 1000 * ETH)
        s = make_sandwich(state=state)
        r = victim_slippage(s, state, ["f", "b", "v"], WETH, TOKEN)
        assert abs(r["residual_raw"]) < 0.2 * r["slippage_raw"]

    def test_an_oversized_backrun_can_leave_the_victim_better_off(self):
        """
        With `f, b, v` and a backrun selling MORE than the frontrun bought, the
        round trip overshoots and pushes the price past where it started, so
        the victim beats its own no-attack counterfactual and `residual` goes
        negative. Documented in slippage.py; asserted here so it stays
        deliberate rather than looking like a sign error later.

        Two things this pins down, both of which the earlier version got wrong:

        * **It needs an oversized backrun.** When the backrun sells exactly the
          frontrun's output the round trip merely leaves the fees in the pool,
          which moves the price slightly AGAINST the victim -- residual is
          small and positive, not negative.
        * **It cannot happen under `b, v, f`**, which is what this used to
          assert. That backrun reverts, so the victim simply trades first and
          residual is exactly zero. On the three BPS-2 phases this halves the
          windfall population from 11 of 368 to 6 -- the five `b, v, f` cases
          were artifacts of simulating a backrun that could not have run.
        """
        state = v2_state(1000 * ETH, 1000 * ETH)
        s = make_sandwich(state=state, back_in=40 * ETH)

        r = victim_slippage(s, state, ["f", "b", "v"], WETH, TOKEN)
        assert r["residual_raw"] < 0
        assert r["saved_raw"] > r["slippage_raw"]

        # The same oversized backrun ordered first buys the victim nothing,
        # because it cannot execute.
        bvf = victim_slippage(s, state, ["b", "v", "f"], WETH, TOKEN)
        assert bvf["residual_raw"] == 0

    def test_bigger_frontrun_hurts_more(self):
        state = v2_state(1000 * ETH, 1000 * ETH)
        small = victim_slippage(make_sandwich(front_in=1 * ETH, state=state),
                                state, ["f", "v", "b"], WETH, TOKEN)
        large = victim_slippage(make_sandwich(front_in=100 * ETH, state=state),
                                state, ["f", "v", "b"], WETH, TOKEN)
        assert large["slippage_frac"] > small["slippage_frac"]

    def test_deeper_pool_hurts_less(self):
        shallow = v2_state(100 * ETH, 100 * ETH)
        deep = v2_state(100_000 * ETH, 100_000 * ETH)
        rs = victim_slippage(make_sandwich(state=shallow), shallow,
                             ["f", "v", "b"], WETH, TOKEN)
        rd = victim_slippage(make_sandwich(state=deep), deep,
                             ["f", "v", "b"], WETH, TOKEN)
        assert rd["slippage_frac"] < rs["slippage_frac"]

    def test_rejects_non_permutation(self):
        state = v2_state(1000 * ETH, 1000 * ETH)
        s = make_sandwich(state=state)
        with pytest.raises(ValueError, match="permute"):
            victim_slippage(s, state, ["f", "f", "v"], WETH, TOKEN)


class TestWethDenomination:
    def test_victim_paying_weth_is_valued_at_its_own_price(self):
        """
        Victim sells WETH (token0) for a token. The shortfall is in tokens,
        so it is converted at the victim's counterfactual rate: the fraction
        of value lost, applied to the WETH it actually paid.
        """
        state = v2_state(1000 * ETH, 1000 * ETH)
        s = make_sandwich(direction="0to1", state=state)
        r = victim_slippage(s, state, ["f", "v", "b"], WETH, TOKEN)
        assert r["weth_side"] == "in"
        expected = r["slippage_frac"] * s["victim_amount_in"] / 1e18
        assert r["slippage_weth"] == pytest.approx(expected)

    def test_victim_receiving_weth_needs_no_conversion(self):
        """Victim sells a token for WETH (token1): the shortfall is WETH already."""
        state = v2_state(1000 * ETH, 1000 * ETH)
        s = make_sandwich(direction="0to1", state=state)
        r = victim_slippage(s, state, ["f", "v", "b"], TOKEN, WETH)
        assert r["weth_side"] == "out"
        assert r["slippage_weth"] == pytest.approx(r["slippage_raw"] / 1e18)

    def test_non_weth_pair_has_no_eth_figure(self):
        state = v2_state(1000 * ETH, 1000 * ETH)
        s = make_sandwich(state=state)
        r = victim_slippage(s, state, ["f", "v", "b"], TOKEN, OTHER_TOKEN)
        assert r["weth_side"] is None
        assert r["slippage_weth"] is None
        assert r["saved_weth"] is None
        # It still contributes to the fractional aggregate.
        assert r["slippage_frac"] > 0

    def test_weth_side_follows_victim_direction(self):
        s = make_sandwich(direction="1to0")
        assert weth_side(s, TOKEN, WETH) == "in"
        assert weth_side(s, WETH, TOKEN) == "out"


class TestDcoOrderOf:
    SANDWICH = {"frontrun_tx": "0xaa", "victim_tx": "0xbb", "backrun_tx": "0xcc"}

    def test_reads_the_permutation(self):
        assert dco_order_of(self.SANDWICH, ["bb", "aa", "cc"]) == ["v", "f", "b"]

    def test_tolerates_mixed_prefixes_and_case(self):
        """
        HexBytes.hex() has returned both '0x..'-prefixed and bare strings
        across web3 versions, and datasets round-trip through JSON, so both
        forms reach this function.
        """
        assert dco_order_of(self.SANDWICH, ["0xCC", "0xAA", "0xBB"]) == ["b", "f", "v"]

    def test_missing_leg_is_none(self):
        assert dco_order_of(self.SANDWICH, ["aa", "bb"]) is None


class TestAggregate:
    """
    The headline must be a ratio of sums. A mean of per-detection percentages
    would let a 0.001 ETH victim outvote a 40 ETH one, which is the wrong
    question for an economic claim -- see aggregate()'s docstring.
    """

    @staticmethod
    def rec(slip, resid, trusted=True, version="v2", order="vfb"):
        return {"slippage_weth": slip, "residual_weth": resid,
                "saved_weth": slip - resid, "trusted": trusted,
                "clean_out": int(slip * 1e18) or 1,
                "slippage_raw": int(slip * 1e18), "residual_raw": int(resid * 1e18),
                "pool_version": version, "dco_order": order}

    def test_is_a_ratio_of_sums_not_a_mean_of_ratios(self):
        # One tiny attack fully mitigated, one large attack not mitigated at
        # all. Mean of ratios would say 50%; the honest answer is ~1%.
        r = aggregate([self.rec(0.01, 0.0), self.rec(1.0, 1.0)])
        assert r["slippage_reduction"] == pytest.approx(0.01 / 1.01)

    def test_a_victim_left_better_than_baseline_is_floored_not_credited(self):
        """
        The windfall case: DCO put the backrun ahead of the victim, which
        replaying the attacker's original amounts turns into a gain. Credit
        DCO with removing the harm and no more, or the headline goes above
        100%. The unfloored figure stays visible as `*_signed`.
        """
        r = aggregate([self.rec(1.0, -1.0)])
        assert r["slippage_reduction"] == pytest.approx(1.0)
        assert r["residual_slippage_eth"] == pytest.approx(0.0)
        assert r["slippage_reduction_signed"] == pytest.approx(2.0)
        assert r["n_victim_better_than_baseline"] == 1

    def test_flooring_does_not_let_a_windfall_offset_a_survivor(self):
        """One intact sandwich plus one windfall must not net out to 100%."""
        r = aggregate([self.rec(1.0, 1.0), self.rec(1.0, -1.0)])
        assert r["slippage_reduction"] == pytest.approx(0.5)
        assert r["slippage_reduction_signed"] == pytest.approx(1.0)

    def test_untrusted_records_are_excluded(self):
        r = aggregate([self.rec(1.0, 0.0), self.rec(99.0, 99.0, trusted=False)])
        assert r["n_used"] == 1
        assert r["victim_slippage_eth"] == pytest.approx(1.0)
        assert r["slippage_reduction"] == pytest.approx(1.0)

    def test_untrusted_can_be_included_deliberately(self):
        r = aggregate([self.rec(1.0, 0.0), self.rec(1.0, 1.0, trusted=False)],
                      trusted_only=False)
        assert r["n_used"] == 2
        assert r["slippage_reduction"] == pytest.approx(0.5)

    def test_non_weth_records_skip_the_eth_total_but_not_the_fraction(self):
        none_rec = {**self.rec(1.0, 0.0), "slippage_weth": None,
                    "residual_weth": None, "saved_weth": None}
        r = aggregate([self.rec(2.0, 1.0), none_rec])
        assert r["n_used"] == 2
        assert r["n_weth_denominated"] == 1
        assert r["victim_slippage_eth"] == pytest.approx(2.0)
        assert r["mean_victim_slippage_pct"] is not None

    def test_groups_by_version_and_ordering(self):
        r = aggregate([self.rec(1.0, 0.0, version="v2", order="vfb"),
                       self.rec(3.0, 3.0, version="v3", order="fvb")])
        assert r["by_version"]["v2"]["reduction"] == pytest.approx(1.0)
        assert r["by_version"]["v3"]["reduction"] == pytest.approx(0.0)
        assert r["by_dco_order"]["fvb"]["n"] == 1

    def test_empty_input_does_not_divide_by_zero(self):
        r = aggregate([])
        assert r["n_used"] == 0
        assert r["slippage_reduction"] is None
        assert r["mean_victim_slippage_pct"] is None


class TestLegsOf:
    def test_carries_each_leg_direction_and_size(self):
        s = make_sandwich(front_in=3 * ETH, victim_in=7 * ETH, direction="0to1")
        legs = legs_of(s)
        assert legs["f"]["amount_in"] == 3 * ETH
        assert legs["v"]["amount_in"] == 7 * ETH
        assert legs["f"]["direction"] == "0to1"
        assert legs["b"]["direction"] == "1to0"

    def test_coerces_string_amounts(self):
        """Large integers survive JSON, but a re-import could stringify them."""
        s = make_sandwich()
        s["victim_amount_in"] = str(s["victim_amount_in"])
        assert legs_of(s)["v"]["amount_in"] == int(s["victim_amount_in"])


# ─── A displaced backrun cannot execute ──────────────────────────────────────

class TestDisplacedBackrun:
    """
    A backrun sells what its frontrun bought. Ordered ahead of it, the attacker
    holds none of that token, so on a real chain the swap's `transferFrom`
    reverts on insufficient balance -- gas burns, reserves are untouched.

    `paper/metrics.md` §5.1 already relies on this ("provably cannot execute")
    to bound attacker-side reverts. `victim_slippage` used to contradict it by
    simulating all three legs in whatever order DCO produced, and the two
    conventions give opposite answers for `b, f, v`: a trading backrun
    pre-moves the price and largely cancels the frontrun's push, so the victim
    looks nearly unharmed; a reverting one leaves the push standing and the
    victim takes the FULL sandwich loss -- from an attack the disruption metric
    counts as broken.
    """

    def test_bfv_leaves_the_victim_fully_harmed(self):
        state = v2_state(1000 * ETH, 1000 * ETH)
        s = make_sandwich(state=state)

        bfv = victim_slippage(s, state, ["b", "f", "v"], WETH, TOKEN)
        intact = victim_slippage(s, state, ["f", "v", "b"], WETH, TOKEN)

        # The frontrun runs immediately before the victim in both, and a
        # backrun placed after the victim cannot affect the victim, so the two
        # leave the victim in exactly the same place.
        assert bfv["dco_out"] == intact["attacked_out"]
        assert bfv["residual_raw"] == bfv["slippage_raw"]
        assert bfv["saved_raw"] == 0

    def test_bvf_is_harmless_and_gives_no_windfall(self):
        """
        The other b-before-f ordering. The backrun still cannot execute, but
        the victim now trades first, so it is untouched -- residual exactly
        zero, not negative. There is no attacker round trip left to hand it the
        windfall that `fbv` produces.
        """
        state = v2_state(1000 * ETH, 1000 * ETH)
        s = make_sandwich(state=state)

        r = victim_slippage(s, state, ["b", "v", "f"], WETH, TOKEN)
        assert r["dco_out"] == r["clean_out"]
        assert r["residual_raw"] == 0

    def test_orderings_with_the_frontrun_first_are_untouched(self):
        """
        The constraint must not disturb the 96.7% of real orderings where the
        frontrun already precedes the backrun.
        """
        state = v2_state(1000 * ETH, 1000 * ETH)
        s = make_sandwich(state=state)

        for order in (["f", "v", "b"], ["f", "b", "v"], ["v", "f", "b"],
                      ["v", "b", "f"]):
            r = victim_slippage(s, state, order, WETH, TOKEN)
            legs = legs_of(s)
            expected = simulate_sequence(state, [legs[i] for i in order])["v"]
            assert r["dco_out"] == expected, order
