"""
Property tests for A2, the candidate-flooding adversary.

Two kinds of test here, and the second kind is the reason this file exists.

The first kind checks mechanism: exclusivity, guards, and dependency semantics
do what they claim. The second checks that the simulator reproduces the
**closed forms derived independently in `sim/theory.py`** -- which is the
discipline `simulation_design.md` §6 asks for. A simulator that agrees with an
analysis derived without reference to it is evidence about both.
"""

import pytest

from sim import theory
from sim.agents.adversary.flooder import CandidateFlooder
from sim.agents.adversary.sandwich import NaiveSandwicher
from sim.execution import Pool, Tx, execute_block
from sim.metrics import (
    evaluate_attacks,
    flooding_summary,
    protection_distribution,
    slippage_summary,
)
from sim.rng import Rngs, random_hash
from sim.world import World, WorldConfig

SEEDS = (1, 2, 3)
BLOCKS = 150


def _pool(pid="p", r=10**23) -> Pool:
    return Pool(pid, r, r)


def _tx(rng, **kw) -> Tx:
    base = dict(tx_hash=random_hash(rng), sender="s", nonce=0, pool_id="p",
                direction="0to1", amount_in=10**18)
    base.update(kw)
    return Tx(**base)


def _pooled(seeds=SEEDS, blocks=BLOCKS, **adversary_kw):
    """Outcomes pooled across seeds, so a rate has usable precision."""
    outcomes = []
    for seed in seeds:
        cfg = WorldConfig(seed=seed, n_blocks=blocks, policy="dco")
        world = World(config=cfg)
        adversary = CandidateFlooder(rng=Rngs(cfg.seed).for_("adversary"),
                                     **adversary_kw)
        world.run(adversary)
        outcomes.extend(evaluate_attacks(world, adversary))
    return outcomes


# ─── Execution primitives ────────────────────────────────────────────────────

class TestExclusivityAndGuards:

    def test_only_one_member_of_an_exclusive_group_executes(self):
        rng = Rngs(0).for_("t")
        pools = {"p": _pool()}
        txs = [_tx(rng, sender=f"s{i}", exclusive_group="g") for i in range(5)]
        execute_block(txs, pools)
        assert sum(1 for t in txs if not t.reverted) == 1
        assert txs[0].position == 0 and not txs[0].reverted

    def test_a_reverted_candidate_does_not_claim_the_group(self):
        """It spent nothing, so it must not block its siblings."""
        rng = Rngs(0).for_("t")
        pools = {"p": _pool()}
        blocked = _tx(rng, sender="a", exclusive_group="g",
                      min_amount_out=10**30)          # cannot fill
        winner = _tx(rng, sender="b", exclusive_group="g")
        execute_block([blocked, winner], pools)
        assert blocked.reverted and not winner.reverted

    def test_gas_is_charged_to_losing_candidates(self):
        """The whole economic argument rests on this asymmetry."""
        rng = Rngs(0).for_("t")
        pools = {"p": _pool()}
        txs = [_tx(rng, sender=f"s{i}", exclusive_group="g", gas_eth=0.01)
               for i in range(4)]
        result = execute_block(txs, pools)
        assert result.gas_spent_eth == pytest.approx(0.04)
        assert result.n_reverted == 3

    def test_requires_group_is_met_by_any_successful_member(self):
        rng = Rngs(0).for_("t")
        pools = {"p": _pool()}
        dead = _tx(rng, sender="a", exclusive_group="f", min_amount_out=10**30)
        live = _tx(rng, sender="b", exclusive_group="f")
        dependent = _tx(rng, sender="c", direction="1to0", requires_group="f")
        execute_block([dead, live, dependent], pools)
        assert dead.reverted and not live.reverted and not dependent.reverted

    def test_requires_group_reverts_when_no_member_has_run_yet(self):
        rng = Rngs(0).for_("t")
        pools = {"p": _pool()}
        dependent = _tx(rng, sender="c", direction="1to0", requires_group="f")
        frontrun = _tx(rng, sender="b", exclusive_group="f")
        execute_block([dependent, frontrun], pools)
        assert dependent.reverted and not frontrun.reverted


# ─── Sizing ──────────────────────────────────────────────────────────────────

class TestVictimTolerance:

    def test_the_frontrun_is_capped_so_the_victim_still_executes(self):
        """
        A sandwich that reverts its victim extracts nothing.

        Without the cap the calibrated ratio distribution (p90 = 29.4x) against
        a 0.5% tolerance reverted 77% of baseline victims -- two calibrated
        inputs contradicting each other, not a property of sandwiching.
        """
        pool = _pool()
        # A tolerance tight enough that the sampled size always overshoots, so
        # the cap is guaranteed to bind and maximality is testable.
        victim = _tx(Rngs(0).for_("t"), amount_in=10**20,
                     min_amount_out=int(pool.quote("0to1", 10**20) * 0.99999))

        def victim_fills(size: int) -> bool:
            probe = pool.clone()
            if size:
                probe.apply("0to1", size)
            return probe.quote("0to1", victim.amount_in) >= victim.min_amount_out

        # Same seed, same stream: `want` is the draw `_sized_frontrun` caps.
        capped = NaiveSandwicher(rng=Rngs(5).for_("t"),
                                 respect_victim_tolerance=True)
        want = NaiveSandwicher(rng=Rngs(5).for_("t"))._frontrun_size(victim)
        size = capped._sized_frontrun(pool, victim)

        assert 0 < size < want, "the cap should bind at this tolerance"
        assert victim_fills(size)
        assert not victim_fills(size + 1), "the cap should be maximal"

    def test_sizing_is_off_by_default_so_a1_is_untouched(self):
        """The §6 validation gate is stated against A1 and must not move."""
        rng = Rngs(0).for_("t")
        pool = _pool()
        victim = _tx(rng, amount_in=10**20, min_amount_out=10**30)
        bot = NaiveSandwicher(rng=Rngs(0).for_("t"))
        assert bot._sized_frontrun(pool, victim) == \
            NaiveSandwicher(rng=Rngs(0).for_("t"))._frontrun_size(victim)


# ─── Agreement with the closed forms ─────────────────────────────────────────

class TestAgainstTheory:
    """
    `sim/theory.py` derives these without reference to the simulator; the
    simulator computes them without reference to the derivation.
    """

    def test_theory_reduces_to_one_sixth_at_w_equals_one(self):
        assert theory.p_flood_success(1, 1) == pytest.approx(1 / 6)

    def test_backrun_only_flooding_saturates_at_one_half(self):
        assert theory.p_flood_success(1, 10**6) == pytest.approx(0.5, abs=1e-5)
        assert theory.p_flood_success(1, 8) < 0.5

    def test_two_sided_flooding_does_approach_certainty(self):
        assert theory.p_flood_success(64, 64) > 0.96

    @pytest.mark.parametrize("w_f,w_b", [(1, 1), (1, 4), (1, 16), (4, 4)])
    def test_simulated_success_matches_the_closed_form(self, w_f, w_b):
        outcomes = _pooled(w_frontrun=w_f, w_backrun=w_b)
        measured = sum(1 for o in outcomes if o.survived_any) / len(outcomes)
        predicted = theory.p_flood_success(w_f, w_b)
        se = (predicted * (1 - predicted) / len(outcomes)) ** 0.5
        assert abs(measured - predicted) < 3 * se, \
            f"w=({w_f},{w_b}): {measured:.4f} vs {predicted:.4f} (se {se:.4f})"

    def test_the_immediate_successor_event_tracks_w_over_n(self):
        """
        §3.1's `w/n`, checked against the *constrained* sort it was not
        derived for. Confirming it is the point: the bound is right about its
        own event, which is what makes the rest of A2 a statement about which
        event the paper should be optimising, not about a broken derivation.
        """
        outcomes = _pooled(w_backrun=32)
        measured = sum(1 for o in outcomes if o.victim_successor) / len(outcomes)
        predicted = sum(min(1.0, o.n_backruns / o.n_block_txs)
                        for o in outcomes) / len(outcomes)
        se = (predicted * (1 - predicted) / len(outcomes)) ** 0.5
        assert abs(measured - predicted) < 3 * se

    def test_flooding_backruns_never_lowers_the_breakeven(self):
        """
        The economic corollary, inverted.

        §3.1 concludes the attacker should flood to `w ~ n-1` and that DCO then
        "provides close to zero protection". Charging every submitted leg, the
        break-even is minimised at w = 1 or 2 and rises monotonically after --
        flooding backruns buys the attacker nothing it does not pay more for.
        """
        costs = {w: theory.breakeven_legs(1, w) for w in (1, 2, 4, 8, 16, 64)}
        assert costs[1] == pytest.approx(12.0)
        assert costs[2] == pytest.approx(12.0)
        assert costs[4] > costs[2] < costs[8] < costs[16] < costs[64]

    def test_optimal_flooding_removes_only_single_digit_percent(self):
        best = theory.optimal_flood(max_w=32)
        assert best["gain_vs_naive"] < 0.15
        assert best["breakeven_legs_naive"] == pytest.approx(12.0)


# ─── The findings ────────────────────────────────────────────────────────────

class TestFloodingFindings:

    def test_at_w_one_without_guards_the_flooder_is_a1(self):
        """
        A strict generalisation: same victims, same legs, same draws.

        Guarantees any difference measured later is the mechanism under test
        rather than two unrelated worlds -- `sim/rng.py`'s substream argument,
        applied across adversaries.
        """
        flood = _pooled(guard=False, respect_victim_tolerance=False)
        naive = []
        for seed in SEEDS:
            cfg = WorldConfig(seed=seed, n_blocks=BLOCKS, policy="dco")
            world = World(config=cfg)
            adversary = NaiveSandwicher(rng=Rngs(cfg.seed).for_("adversary"))
            world.run(adversary)
            naive.extend(evaluate_attacks(world, adversary))

        assert len(flood) == len(naive)
        assert [o.victim_amount_in for o in flood] == \
               [o.victim_amount_in for o in naive]
        assert slippage_summary(flood, faithful=True)["slippage_reduction"] == \
            pytest.approx(
                slippage_summary(naive, faithful=True)["slippage_reduction"])

    def test_guarded_legs_roughly_halve_victim_protection(self):
        """
        The section's result. A guarded backrun ordered between the frontrun
        and the victim reverts rather than selling the position back, so the
        price push stands and the victim takes full harm from an attack the
        disruption metric scores as broken.
        """
        unguarded = slippage_summary(_pooled(guard=False),
                                     faithful=True)["slippage_reduction"]
        guarded = slippage_summary(_pooled(guard=True),
                                   faithful=True)["slippage_reduction"]
        assert unguarded > 0.75
        assert 0.40 < guarded < 0.60
        assert unguarded - guarded > 0.20

    def test_harm_against_a_guarded_attacker_is_just_frontrun_first(self):
        """
        Once a frontrun lands ahead of the victim, nothing the backrun does
        afterwards changes what the victim received -- so harm is P[f before v]
        = 1/2, whatever w is and whatever the disruption rate says.
        """
        for w_b in (1, 16):
            summary = flooding_summary(_pooled(w_backrun=w_b))
            # The gap between the two is the handful of attacks whose frontrun
            # landed first but moved the price by under 1% -- systematically a
            # few points, so the tolerance is wider than sampling error alone.
            assert summary["harm_rate"] == \
                pytest.approx(summary["frontrun_first_rate"], abs=0.09)
            assert summary["harm_rate"] == pytest.approx(0.5, abs=0.08)

    def test_guarded_harm_is_all_or_nothing(self):
        """
        A reverted backrun leaves the frontrun's push entirely unwound, so a
        harmed victim keeps essentially ALL of its loss. The materially-harmed
        rate and the fully-unprotected share therefore coincide -- which they
        do NOT for an attacker whose backrun unwinds.
        """
        guarded = _pooled(guard=True)
        naked = _pooled(guard=False)
        assert flooding_summary(guarded)["harm_rate"] == pytest.approx(
            protection_distribution(guarded, faithful=True)["unprotected_share"],
            abs=0.02)
        assert flooding_summary(naked)["harm_rate"] > \
            protection_distribution(naked, faithful=True)["unprotected_share"] + 0.01

    def test_dco_still_stops_the_attacker_being_paid(self):
        """
        The other half of the finding, and the reason it is a limitation
        rather than a refutation: harm rises to 1/2, earnings stay near 1/6.
        """
        summary = flooding_summary(_pooled())
        assert summary["earned_rate"] < 0.25
        assert summary["harm_rate"] > 2 * summary["earned_rate"]

    def test_unguarded_candidates_cannibalise_the_attack(self):
        """
        Why flooding presupposes A3: whichever unconditional candidate lands
        first between frontrun and victim unwinds the position.
        """
        guarded = flooding_summary(_pooled(w_backrun=16, guard=True))
        naked = flooding_summary(_pooled(w_backrun=16, guard=False))
        assert naked["earned_rate"] < guarded["earned_rate"] / 3

    def test_a_shared_nonce_chain_costs_the_flooder_nothing_that_pays(self):
        """
        §3.1's nonce note is right about `w/n` and wrong about profit.

        Under the constrained sort a chain's last member is placed where the
        running maximum of the chain's keys falls -- the same distribution as
        the maximum of w unconstrained keys. "Some candidate after the victim"
        is decided by that maximum alone, so chaining is free. Adjacency is a
        different event and chaining wrecks it.
        """
        distinct = flooding_summary(_pooled(w_backrun=16, distinct_eoas=True))
        shared = flooding_summary(_pooled(w_backrun=16, distinct_eoas=False))

        assert shared["survive_any_rate"] == \
            pytest.approx(distinct["survive_any_rate"], abs=0.01)
        assert shared["adjacent_rate"] < distinct["adjacent_rate"] / 2

    def test_candidates_never_break_nonce_order(self):
        """Whatever the adversary does, the policy's core guarantee holds."""
        cfg = WorldConfig(seed=7, n_blocks=60, policy="dco")
        world = World(config=cfg)
        adversary = CandidateFlooder(rng=Rngs(cfg.seed).for_("adversary"),
                                     w_frontrun=4, w_backrun=16,
                                     distinct_eoas=False)
        for record in world.run(adversary):
            assert record.policy_result.nonce_order_preserved

    def test_the_attacker_never_sells_more_than_it_bought(self):
        """
        Exclusivity, end to end. Without it a flooder would extract w times
        what it could and every economic figure above would be fiction.
        """
        cfg = WorldConfig(seed=11, n_blocks=60, policy="dco")
        world = World(config=cfg)
        adversary = CandidateFlooder(rng=Rngs(cfg.seed).for_("adversary"),
                                     w_frontrun=4, w_backrun=8)
        world.run(adversary)
        by_height = {r.height: r for r in world.records}

        for attack in adversary.attacks:
            ran = {tx.key() for tx in by_height[attack.height].policy_result.txs
                   if not tx.reverted}
            assert sum(1 for t in attack.frontruns() if t.key() in ran) <= 1
            assert sum(1 for t in attack.backruns() if t.key() in ran) <= 1
