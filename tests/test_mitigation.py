"""
test_mitigation.py — net mitigation, structurally new triplets, gas waste.

The distinction this file exists to protect is between *gross disruption*
(how many of the original attacks DCO broke) and *net mitigation* (how many
attacks remain in the block afterwards, including any the reordering
created). Only the second one is safe against the obvious objection, and
they differ by exactly the triplets DCO manufactures — so a bug that lost
the new triplets would silently turn the conservative number back into the
optimistic one, with no visible symptom.

No RPC: `reindex_swaps` and `tally` are pure, and `detect_sandwiches` takes
an already-decoded swap list.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dco.detection.sandwich import detect_sandwiches  # noqa: E402
from simulations.measure_mitigation import (  # noqa: E402
    reindex_swaps,
    tally,
    triplet_id,
)

POOL = "0xaaaa000000000000000000000000000000000001"
ATTACKER = "0xbbbb000000000000000000000000000000000001"
VICTIM = "0xcccc000000000000000000000000000000000001"


def swap(tx_index, owner, direction, *, pool=POOL, log_index=0, tx_hash=None):
    return {
        "tx_hash": tx_hash or f"0x{tx_index:064x}",
        "tx_index": tx_index,
        "log_index": log_index,
        "pool_address": pool,
        "version": "v2",
        "direction": direction,
        "amount_in": 100,
        "amount_out": 90,
        "to": owner,
        "tx_from": owner,
        "tx_to": None,
    }


def sandwich_swaps():
    """A textbook sandwich: attacker, victim, attacker, same pool."""
    return [
        swap(0, ATTACKER, "0to1", tx_hash="0xaa"),
        swap(1, VICTIM, "0to1", tx_hash="0xbb"),
        swap(2, ATTACKER, "1to0", tx_hash="0xcc"),
    ]


class TestTripletId:
    def test_normalizes_prefix_and_case(self):
        a = {"pool_address": POOL, "frontrun_tx": "0xAA",
             "victim_tx": "0xBB", "backrun_tx": "0xCC"}
        b = {"pool_address": POOL, "frontrun_tx": "aa",
             "victim_tx": "bb", "backrun_tx": "cc"}
        assert triplet_id(a) == triplet_id(b)

    def test_all_three_legs_are_part_of_the_identity(self):
        base = {"pool_address": POOL, "frontrun_tx": "0xaa",
                "victim_tx": "0xbb", "backrun_tx": "0xcc"}
        for leg in ("frontrun_tx", "victim_tx", "backrun_tx"):
            assert triplet_id({**base, leg: "0xff"}) != triplet_id(base)

    def test_same_legs_in_different_pools_are_different_triplets(self):
        base = {"pool_address": POOL, "frontrun_tx": "0xaa",
                "victim_tx": "0xbb", "backrun_tx": "0xcc"}
        other = {**base, "pool_address": "0xaaaa000000000000000000000000000000000002"}
        assert triplet_id(base) != triplet_id(other)


class TestReindexSwaps:
    def test_positions_follow_the_dco_order(self):
        out = reindex_swaps(sandwich_swaps(), ["0xcc", "0xaa", "0xbb"])
        by_hash = {s["tx_hash"]: s["tx_index"] for s in out}
        assert by_hash == {"0xaa": 1, "0xbb": 2, "0xcc": 0}

    def test_log_index_is_untouched(self):
        """
        Reordering transactions cannot permute a single transaction's own
        logs, so log_index must survive — the detector sorts on
        (tx_index, log_index) and would mis-order a multi-hop route otherwise.
        """
        swaps = [swap(0, ATTACKER, "0to1", tx_hash="0xaa", log_index=7)]
        assert reindex_swaps(swaps, ["0xaa"])[0]["log_index"] == 7

    def test_tolerates_unprefixed_hashes_from_the_reorderer(self):
        out = reindex_swaps(sandwich_swaps(), ["cc", "aa", "bb"])
        assert out is not None
        assert {s["tx_index"] for s in out} == {0, 1, 2}

    def test_missing_transaction_is_none(self):
        """The two views of the block disagree; better to fail than guess."""
        assert reindex_swaps(sandwich_swaps(), ["0xaa", "0xbb"]) is None

    def test_does_not_mutate_the_input(self):
        swaps = sandwich_swaps()
        reindex_swaps(swaps, ["0xcc", "0xbb", "0xaa"])
        assert [s["tx_index"] for s in swaps] == [0, 1, 2]

    def test_identity_order_reproduces_the_original_detection(self):
        """Reindexing by the order it already had must change nothing."""
        swaps = sandwich_swaps()
        same = reindex_swaps(swaps, ["0xaa", "0xbb", "0xcc"])
        assert ([triplet_id(t) for t in detect_sandwiches(1, same)] ==
                [triplet_id(t) for t in detect_sandwiches(1, swaps)])


class TestReDetectionAfterReordering:
    """End-to-end over the real detector, still with no RPC."""

    def test_victim_moved_ahead_breaks_the_sandwich(self):
        swaps = sandwich_swaps()
        assert len(detect_sandwiches(1, swaps)) == 1
        moved = reindex_swaps(swaps, ["0xbb", "0xaa", "0xcc"])
        assert detect_sandwiches(1, moved) == []

    def test_backrun_moved_ahead_breaks_the_sandwich(self):
        swaps = sandwich_swaps()
        moved = reindex_swaps(swaps, ["0xcc", "0xaa", "0xbb"])
        assert detect_sandwiches(1, moved) == []

    def test_order_preserving_permutation_keeps_it(self):
        """
        f < v < b is all the detector needs, so a permutation that preserves
        the relative order of the three legs leaves the attack standing even
        though every index changed.
        """
        swaps = sandwich_swaps()
        extra = swap(3, VICTIM, "1to0", pool="0xdead", tx_hash="0xdd")
        moved = reindex_swaps(swaps + [extra], ["0xdd", "0xaa", "0xbb", "0xcc"])
        detected = detect_sandwiches(1, moved)
        assert len(detected) == 1
        assert triplet_id(detected[0]) == triplet_id(detect_sandwiches(1, swaps)[0])

    def test_reordering_can_manufacture_a_triplet(self):
        """
        The reason net mitigation exists. These four swaps contain no
        sandwich in their original order — the attacker's opposite-direction
        swap comes first — but DCO can arrange them into one.
        """
        swaps = [
            swap(0, ATTACKER, "1to0", tx_hash="0xcc"),
            swap(1, ATTACKER, "0to1", tx_hash="0xaa"),
            swap(2, VICTIM, "0to1", tx_hash="0xbb"),
        ]
        assert detect_sandwiches(1, swaps) == []
        moved = reindex_swaps(swaps, ["0xaa", "0xbb", "0xcc"])
        assert len(detect_sandwiches(1, moved)) == 1


class TestTally:
    @staticmethod
    def rec(before, after, survived, new, spent=0, wasted=0, gas=1000, txs=10):
        return {"b": 1, "n_before": before, "n_after": after,
                "n_survived": survived, "n_new": new, "n_txs": txs,
                "block_gas": gas, "attacker_wei_spent": spent,
                "attacker_wei_wasted": wasted, "slot_delay": 4}

    def test_net_mitigation_is_charged_for_new_triplets(self):
        """
        10 attacks in, 1 survives, 2 are manufactured. Gross disruption is
        90%, but the block still holds 3 attacks, so net mitigation is 70%.
        Conflating the two would overstate the result by 20 points.
        """
        r = tally([self.rec(before=10, after=3, survived=1, new=2)])
        assert r["gross_disruption"] == 0.9
        assert r["net_mitigation"] == 0.7
        assert r["triplets_new"] == 2

    def test_the_two_agree_when_nothing_is_manufactured(self):
        r = tally([self.rec(before=10, after=1, survived=1, new=0)])
        assert r["gross_disruption"] == r["net_mitigation"] == 0.9

    def test_net_mitigation_can_go_negative(self):
        """
        If DCO creates more attacks than it breaks the metric must say so
        rather than clamping — that would be the headline result, inverted.
        """
        r = tally([self.rec(before=2, after=4, survived=1, new=3)])
        assert r["net_mitigation"] < 0

    def test_gas_waste_rate_is_a_ratio_of_sums(self):
        r = tally([self.rec(1, 0, 0, 0, spent=3 * 10 ** 18, wasted=10 ** 18),
                   self.rec(1, 1, 1, 0, spent=10 ** 18, wasted=0)])
        assert r["attacker_eth_spent"] == 4.0
        assert r["attacker_eth_wasted"] == 1.0
        assert r["gas_waste_rate"] == 0.25

    def test_blocks_with_no_attacks_are_counted_but_not_scored(self):
        r = tally([self.rec(0, 0, 0, 0), self.rec(4, 1, 1, 0)])
        assert r["blocks"] == 2
        assert r["blocks_with_attacks"] == 1
        assert r["net_mitigation"] == 0.75

    def test_a_range_with_no_attacks_at_all_does_not_divide_by_zero(self):
        r = tally([self.rec(0, 0, 0, 0)])
        assert r["net_mitigation"] is None
        assert r["gross_disruption"] is None
        assert r["gas_waste_rate"] is None

    def test_empty_range(self):
        r = tally([])
        assert r["blocks"] == 0 and r["net_mitigation"] is None
