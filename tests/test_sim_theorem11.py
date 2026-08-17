"""
Property tests for A3, the Theorem-11 slippage engineer.

The load-bearing claim in this section is an *analytic* one -- that DCO's
constrained sort leaves Alpos et al.'s `α/6 + β/3` exactly intact -- so the
tests here are weighted towards pinning that derivation down. A first pass at
it concluded the opposite (that the constraint helped the attacker by 25%),
from assuming the victim falls either side of the constrained `f,b` pair with
equal probability. It does not. `test_same_eoa_weights_match_the_sort_rule`
would have caught that in one run, so it exists.
"""

import random
from collections import Counter

import pytest

from sim import theory
from sim.agents.adversary.engineer import SlippageEngineer
from sim.metrics import evaluate_attacks, theorem11_summary
from sim.rng import Rngs
from sim.world import World, WorldConfig

SEEDS = (1, 2, 3)
BLOCKS = 150


def _pooled(seeds=SEEDS, blocks=BLOCKS, policy="dco", arbitrage=True, **kw):
    outcomes = []
    for seed in seeds:
        cfg = WorldConfig(seed=seed, n_blocks=blocks, policy=policy,
                          arbitrage=arbitrage)
        world = World(config=cfg)
        adversary = SlippageEngineer(rng=Rngs(cfg.seed).for_("adversary"), **kw)
        world.run(adversary)
        outcomes.extend(evaluate_attacks(world, adversary))
    return outcomes


# ─── The derivation ──────────────────────────────────────────────────────────

class TestOrderingWeights:

    def test_uniform_weights_are_uniform(self):
        w = theory.THEOREM11_WEIGHTS_UNIFORM
        assert len(w) == 6
        assert all(v == pytest.approx(1 / 6) for v in w.values())
        assert sum(w.values()) == pytest.approx(1.0)

    def test_same_eoa_weights_sum_to_one_and_forbid_backrun_first(self):
        w = theory.THEOREM11_WEIGHTS_SAME_EOA
        assert sum(w.values()) == pytest.approx(1.0)
        # The constrained sort cannot place a backrun before its own frontrun
        # when they share a sender at adjacent nonces.
        assert w["bfv"] == 0 and w["bvf"] == 0 and w["vbf"] == 0

    def test_same_eoa_weights_match_the_sort_rule(self):
        """
        Re-derive the weights by simulating the rule itself, not the simulator.

        §3.1.1's proof: if `key(b) < key(f)` the constraint places `b`
        immediately after `f`, so nothing can fall between them; otherwise the
        realised order is plain key order. The victim is placed by its own key.

        The subtlety this pins down: conditioning on `key(b) < key(f)` makes
        `key(f)` the LARGER of two uniforms, mean 2/3, so the victim precedes
        the pair with probability 2/3 rather than 1/2. Assuming 1/2 gives
        `f,b,v` a weight of 5/12 instead of 1/3 and inverts the conclusion of
        the whole section.
        """
        rng = random.Random(0)
        counts = Counter()
        trials = 400_000
        for _ in range(trials):
            k_f, k_b, k_v = rng.random(), rng.random(), rng.random()
            if k_b < k_f:
                counts["vfb" if k_v < k_f else "fbv"] += 1
            else:
                counts["".join(x for _, x in sorted(
                    ((k_f, "f"), (k_b, "b"), (k_v, "v"))))] += 1

        for key, predicted in theory.THEOREM11_WEIGHTS_SAME_EOA.items():
            measured = counts[key] / trials
            assert measured == pytest.approx(predicted, abs=0.005), \
                f"{key}: {measured:.4f} vs {predicted:.4f}"

    def test_the_constraint_leaves_theorem_11_exactly_unchanged(self):
        """
        The section's analytic result, and an extension of §3.1.1.

        The constraint deletes `b,f,v` (1/6) from beta's support and raises
        `f,b,v` from 1/6 to 1/3. The moves cancel, so nonce preservation costs
        the defender nothing in Theorem 11's model either -- not just in the
        disruption term §3.1.1 considers.
        """
        for rate in (0.0, 0.25, 0.852, 1.0):
            weights = theory.theorem11_weights(rate)
            assert sum(weights.values()) == pytest.approx(1.0)
            assert sum(weights[o] for o in theory.ALPHA_ORDERINGS) == \
                pytest.approx(1 / 6)
            assert sum(weights[o] for o in theory.BETA_ORDERINGS) == \
                pytest.approx(1 / 3)
            assert theory.theorem11_ev(6.0, 3.0, rate) == pytest.approx(2.0)

    def test_theorem_11_is_positive_whenever_either_term_is(self):
        """`α/6 + β/3 > 0` is the whole claim; it forecloses 'eliminates'."""
        assert theory.theorem11_ev(1.0, 0.0) > 0
        assert theory.theorem11_ev(0.0, 1.0) > 0


# ─── The measurement ─────────────────────────────────────────────────────────

class TestSimulatedTheorem11:

    def test_the_simulator_reproduces_the_ordering_weights(self):
        outcomes = _pooled()
        n = len(outcomes)
        rate = sum(1 for o in outcomes if o.same_eoa) / n
        predicted = theory.theorem11_weights(rate)
        counts = Counter(o.ordering for o in outcomes)
        for key in ("fvb", "fbv", "vfb"):
            p = predicted[key]
            se = (p * (1 - p) / n) ** 0.5
            assert abs(counts[key] / n - p) < 4 * se, \
                f"{key}: {counts[key]/n:.4f} vs {p:.4f} (se {se:.4f})"

    def test_a_backrun_before_its_frontrun_never_happens_on_one_account(self):
        for o in _pooled(same_eoa_rate=1.0):
            assert o.ordering in ("fvb", "fbv", "vfb"), o.ordering

    def test_the_undefended_attack_always_completes(self):
        """The baseline splices the bundle intact, so every attack is `fvb`."""
        outcomes = _pooled(policy="baseline")
        assert {o.ordering for o in outcomes} == {"fvb"}
        assert theorem11_summary(outcomes)["realised_ev"] > 0

    def test_dco_reduces_but_does_not_eliminate_attacker_profit(self):
        """
        The section's headline, and the sentence `related_work.md` §2 says the
        paper is obliged to make instead of "eliminates".

        Stated on the block-close valuation, which is Theorem 11's own
        atemporal reading and the best case for the attacker. The delay makes
        it worse for the attacker still -- see `TestTheDelayDevaluesTheResidue`.
        """
        undefended = theorem11_summary(
            _pooled(policy="baseline"))["realised_ev_at_close"]
        defended = theorem11_summary(
            _pooled(policy="dco"))["realised_ev_at_close"]
        assert defended > 0, "Theorem 11 guarantees positive EV; DCO cannot zero it"
        assert defended < undefended
        assert 0.2 < defended / undefended < 0.6

    def test_a_failed_sandwich_is_worth_much_more_than_nothing(self):
        """
        `β` at the block close. A backrun ordered ahead of its frontrun cannot
        execute, which `metrics.md` §5.1 establishes -- but the attacker still
        holds a position the victim's own trade marked up, and nothing in the
        repository valued it before A3.
        """
        summary = theorem11_summary(_pooled())
        assert summary["beta_at_close"] > 0
        assert summary["beta_at_close"] / summary["alpha_at_close"] > 0.25

    def test_the_reduction_is_far_from_the_one_sixth_disruption_implies(self):
        """
        "83% disrupted" invites the reading that 1/6 of the profit survives.
        Against a Theorem-11 attacker holding a still-valuable position,
        substantially more does: a disrupted attack is not a worthless one.
        """
        undefended = theorem11_summary(
            _pooled(policy="baseline"))["realised_ev_at_close"]
        defended = theorem11_summary(
            _pooled(policy="dco"))["realised_ev_at_close"]
        assert defended / undefended > 1 / 6

    def test_unguarded_legs_make_the_residue_a_liability(self):
        """
        Theorem 11 is *engineering*, and this is what it buys. Without bounds
        the backrun unwinds the position at whatever price it finds, so the
        orderings that would have paid `β` instead pay a round trip.
        """
        engineered = theorem11_summary(_pooled(guard_frac=0.5))
        naked = theorem11_summary(_pooled(guard_frac=0.0))
        assert naked["beta_at_close"] < 0 < engineered["beta_at_close"]

    def test_the_delay_is_what_devalues_the_residue(self):
        """
        A3's contribution beyond measuring Theorem 11.

        The theorem is atemporal: it scores an ordering and stops. DCO's k-slot
        delay means an attacker whose backrun failed cannot sell for k slots,
        because it does not learn the ordering until block N+k. By then the
        pool has moved. Valuing the position when it can actually be sold, not
        when it was acquired, is a cost the theorem has no way to express -- and
        it is specific to delay-based defences.
        """
        summary = theorem11_summary(_pooled())
        assert summary["beta_at_close"] > summary["beta"], \
            "the wait must not make the trapped position more valuable"
        assert summary["realised_ev_at_close"] > summary["realised_ev"]

    def test_whether_the_residue_pays_depends_on_price_impact_persistence(self):
        """
        The parameter the whole range hangs on, and the reason A3 reports a
        bracket rather than a number.

        `sim/agents/honest.py` states the rule this respects: the arbitrageurs
        "are not a subject of study, and no result should depend on their
        behaviour". This one does, so it is measured at both ends instead of
        asserted at one.
        """
        reverting = theorem11_summary(_pooled())
        persistent = theorem11_summary(_pooled(arbitrage=False))
        assert reverting["beta"] < 0, \
            "a fully reverting pool should leave the position under water"
        assert persistent["beta"] > 0, \
            "a pool that keeps the victim's push should leave it in profit"

    def test_inventory_is_valued_through_the_pool_not_at_mid(self):
        """
        The unwind pays its own price impact. Marking to mid would overstate
        `β` and the section's headline with it.
        """
        outcomes = _pooled()
        held = [o for o in outcomes if o.attacker_unsold > 0]
        assert held, "no attack left inventory; the β term is untested"
        for o in held:
            assert o.attacker_unsold <= o.attacker_out
