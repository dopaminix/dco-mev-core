"""
test_h2_retrofit.py — reconstructing block-global one-to-one pairing offline.

`h2_retrofit.apply_h2` stands in for a thirteen-hour re-scan, so it is only
worth what its fidelity to the real detector is worth. The reconstruction
rests on two properties, and both are asserted here:

  * post-H2 detections are a strict SUBSET of pre-H2 ones (the rule only
    removes), which is what makes an offline filter possible at all; and
  * the survivor is chosen by the detector's own traversal — pools in sorted
    order, then ascending block position — not arbitrarily.

The equivalence to `detect_sandwiches` is checked directly at the end, by
running the real detector over swaps that produce a cross-pool collision and
comparing.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from simulations.h2_retrofit import (  # noqa: E402
    apply_h2,
    rate_from_verdicts,
    z_against_theory,
)

POOL_A = "0xaaaa000000000000000000000000000000000001"
POOL_B = "0xbbbb000000000000000000000000000000000002"


def det(block, pool, f, v, b, fi=0, bi=2):
    return {"block_number": block, "pool_address": pool, "frontrun_tx": f,
            "victim_tx": v, "backrun_tx": b, "frontrun_tx_index": fi,
            "backrun_tx_index": bi}


class TestApplyH2:
    def test_keeps_independent_detections(self):
        d = [det(1, POOL_A, "0xf1", "0xv1", "0xb1"),
             det(1, POOL_B, "0xf2", "0xv2", "0xb2")]
        assert len(apply_h2(d)) == 2

    def test_drops_a_frontrun_reused_in_another_pool(self):
        """The collision the pre-H2 per-pool scoping allowed: 37 of these in
        the 800-sandwich dataset, 241 in the 5,530."""
        d = [det(1, POOL_A, "0xf", "0xv1", "0xb1"),
             det(1, POOL_B, "0xf", "0xv2", "0xb2")]
        kept = apply_h2(d)
        assert len(kept) == 1
        assert kept[0]["pool_address"] == POOL_A  # sorted first

    def test_drops_a_reused_backrun_too(self):
        d = [det(1, POOL_A, "0xf1", "0xv1", "0xb"),
             det(1, POOL_B, "0xf2", "0xv2", "0xb")]
        assert len(apply_h2(d)) == 1

    def test_a_backrun_cannot_later_serve_as_a_frontrun(self):
        """
        The detector's test is combined -- it rejects a candidate whose hash
        is in EITHER used set -- so a transaction that has already backrun
        one attack is unavailable to front-run the next.
        """
        d = [det(1, POOL_A, "0xf1", "0xv1", "0xx"),
             det(1, POOL_B, "0xx", "0xv2", "0xb2")]
        assert len(apply_h2(d)) == 1

    def test_survivor_is_the_earlier_position_within_a_pool(self):
        d = [det(1, POOL_A, "0xf", "0xv2", "0xb2", fi=9),
             det(1, POOL_A, "0xf", "0xv1", "0xb1", fi=1)]
        kept = apply_h2(d)
        assert len(kept) == 1 and kept[0]["victim_tx"] == "0xv1"

    def test_blocks_are_independent(self):
        """A hash colliding across blocks is a different transaction entirely."""
        d = [det(1, POOL_A, "0xf", "0xv1", "0xb1"),
             det(2, POOL_A, "0xf", "0xv2", "0xb2")]
        assert len(apply_h2(d)) == 2

    def test_result_is_a_subset(self):
        """The property the whole retrofit depends on."""
        d = [det(1, POOL_A, "0xf", "0xv1", "0xb1"),
             det(1, POOL_B, "0xf", "0xv2", "0xb2"),
             det(2, POOL_A, "0xf3", "0xv3", "0xb3")]
        kept = apply_h2(d)
        assert all(k in d for k in kept)

    def test_is_idempotent(self):
        d = [det(1, POOL_A, "0xf", "0xv1", "0xb1"),
             det(1, POOL_B, "0xf", "0xv2", "0xb2"),
             det(1, POOL_B, "0xf9", "0xv9", "0xb9")]
        once = apply_h2(d)
        assert apply_h2(once) == once

    def test_does_not_reorder_within_a_block_arbitrarily(self):
        d = [det(1, POOL_B, "0xf2", "0xv2", "0xb2"),
             det(1, POOL_A, "0xf1", "0xv1", "0xb1")]
        assert [k["pool_address"] for k in apply_h2(d)] == [POOL_A, POOL_B]

    def test_empty_input(self):
        assert apply_h2([]) == []


class TestMatchesTheRealDetector:
    """
    The reconstruction is only trustworthy if it agrees with
    `detect_sandwiches` on the case it exists to model: one attacker
    transaction that fronts two pools in the same block.
    """

    def test_agrees_on_a_cross_pool_collision(self):
        from dco.detection.sandwich import detect_sandwiches

        attacker, victim = "0xatt", "0xvic"

        def swap(tx_index, owner, direction, pool, tx_hash):
            return {"tx_hash": tx_hash, "tx_index": tx_index, "log_index": 0,
                    "pool_address": pool, "version": "v2", "direction": direction,
                    "amount_in": 100, "amount_out": 90, "to": owner,
                    "tx_from": owner, "tx_to": None}

        # One frontrun transaction touching both pools, two victims, two
        # backruns -- pre-H2 this yielded two detections sharing a frontrun.
        swaps = [
            swap(0, attacker, "0to1", POOL_A, "0xf"),
            swap(0, attacker, "0to1", POOL_B, "0xf"),
            swap(1, victim, "0to1", POOL_A, "0xv1"),
            swap(2, victim, "0to1", POOL_B, "0xv2"),
            swap(3, attacker, "1to0", POOL_A, "0xb1"),
            swap(4, attacker, "1to0", POOL_B, "0xb2"),
        ]
        detected = detect_sandwiches(1, swaps)
        assert len(detected) == 1, "current detector must already enforce H2"

        # Feeding the retrofit what the OLD detector would have produced
        # must reproduce that same single survivor.
        pre_h2 = [det(1, POOL_A, "0xf", "0xv1", "0xb1", fi=0, bi=3),
                  det(1, POOL_B, "0xf", "0xv2", "0xb2", fi=0, bi=4)]
        kept = apply_h2(pre_h2)
        assert len(kept) == 1
        assert kept[0]["pool_address"] == detected[0]["pool_address"]


class TestRateFromVerdicts:
    CACHE = {1: {"sd": 4, "r": {f"{POOL_A}|0xf1": False, f"{POOL_A}|0xf2": True}}}

    def test_counts_disrupted_and_survived(self):
        d = [det(1, POOL_A, "0xf1", "0xv1", "0xb1"),
             det(1, POOL_A, "0xf2", "0xv2", "0xb2")]
        r = rate_from_verdicts(d, self.CACHE)
        assert (r["disrupted"], r["survived"], r["rate"]) == (1, 1, 0.5)

    def test_missing_block_is_an_error_not_a_verdict(self):
        r = rate_from_verdicts([det(99, POOL_A, "0xf1", "0xv1", "0xb1")], self.CACHE)
        assert r["errors"] == 1 and r["n"] == 0 and r["rate"] is None

    def test_missing_key_within_a_measured_block_is_an_error(self):
        r = rate_from_verdicts([det(1, POOL_A, "0xzz", "0xv", "0xb")], self.CACHE)
        assert r["errors"] == 1 and r["n"] == 0


class TestZAgainstTheory:
    def test_exactly_at_theory_is_zero(self):
        z, p = z_against_theory(500, 600)  # 5/6 exactly
        assert abs(z) < 1e-9
        assert p == 1.0

    def test_sign_follows_the_direction_of_the_deviation(self):
        assert z_against_theory(550, 600)[0] > 0
        assert z_against_theory(450, 600)[0] < 0

    def test_reproduces_the_headline_figure(self):
        """paper_outline.md §8 reports z=+0.90 for 4,633/5,530."""
        z, _ = z_against_theory(4633, 5530)
        assert round(z, 1) == 0.9

    def test_same_rate_at_larger_n_is_more_significant(self):
        assert abs(z_against_theory(880, 1000)[0]) > abs(z_against_theory(88, 100)[0])

    def test_empty_sample_does_not_divide_by_zero(self):
        z, p = z_against_theory(0, 0)
        assert z != z and p != p  # NaN
