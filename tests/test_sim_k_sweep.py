"""
Property tests for A12, and for the k mechanics the Phase 4 sweep rests on.

A12 exists for one reason: the simulator carried the *cost* of raising k
(`Chain.candidate_mixes` caps J at k) and not its *benefit* (`World.run` fixes
block contents before resolving R, whatever k is). A sweep run against that
harness measures a one-sided trade and returns k=1.

So the tests below are mostly about the boundary. The adversary must grind
exactly when it owns the whole window and never otherwise, because that
boundary *is* the parameter under study -- an off-by-one in `_can_predict`
would not crash anything, it would move the recommended k.
"""

import pytest

from sim.agents.adversary.predictive import PredictiveGrinder
from sim.metrics import evaluate_attacks
from sim.rng import Rngs
from sim.theory import p_ground
from sim.world import World, WorldConfig
from simulations.sim_k_sweep import expected_candidates, theory_success

SEEDS = (1, 2)
BLOCKS = 80


def _run(k, alpha, seeds=SEEDS, blocks=BLOCKS, w_policy=((1, 1),), **kw):
    worlds = []
    for seed in seeds:
        cfg = WorldConfig(seed=seed, n_blocks=blocks, policy="dco",
                          alpha=alpha, k=k)
        world = World(config=cfg)
        adversary = PredictiveGrinder(rng=Rngs(cfg.seed).for_("adversary"),
                                      w_policy=list(w_policy), **kw)
        world.run(adversary)
        worlds.append((world, adversary))
    return worlds


def _outcomes(worlds):
    return [o for world, adv in worlds for o in evaluate_attacks(world, adv)]


# ─── The boundary ────────────────────────────────────────────────────────────

class TestWhenTheGrindFires:

    def test_no_stake_and_positive_k_never_predicts(self):
        """
        alpha=0 means the adversary owns no slot, so it can never complete the
        run N+1..N+k and can never compute R ahead of time. This is the row
        every other cell is measured against.
        """
        for world, adv in _run(k=4, alpha=0.0):
            assert adv.predictions == []

    def test_k_zero_always_predicts_even_without_stake(self):
        """
        At k=0 the window is empty, so R is the already-public mix and *every*
        attacker can grind against it. Stake is irrelevant.

        This is the degenerate case that anchors the low end of the sweep, and
        it is the sharpest statement of what k buys: without it, DCO is not a
        defence at all.
        """
        worlds = _run(k=0, alpha=0.0)
        for world, adv in worlds:
            assert len(adv.predictions) == len(adv.attacks)
        survival = sum(o.survived_any for o in _outcomes(worlds))
        assert survival / len(_outcomes(worlds)) > 0.9

    @pytest.mark.parametrize("k", [1, 2, 3, 4])
    def test_prediction_requires_the_whole_window(self, k):
        """
        The grind must fire on exactly the blocks where J >= k, read straight
        off the chain rather than off the adversary's own bookkeeping.
        """
        for world, adv in _run(k=k, alpha=0.5):
            fired = {p["height"] for p in adv.predictions}
            for attack in adv.attacks:
                run = world.chain.adversarial_run_ending_at(attack.height + k)
                assert (attack.height in fired) == (run >= k)

    def test_the_control_arm_never_predicts(self):
        """`predictive=False` must recover A6 exactly, or Table 3 proves nothing."""
        for world, adv in _run(k=1, alpha=0.5, predictive=False):
            assert adv.predictions == []


# ─── What the grind buys ─────────────────────────────────────────────────────

class TestWhatPredictionBuys:

    def test_a_predicted_block_is_won_almost_always(self):
        """
        Knowing R makes the ordering key computable, and a computable key is
        searchable: the attacker re-signs until `f < v < b`. Not 1.0, because
        the attempt budget binds when a mix leaves the victim's key at an
        extreme -- and that shortfall is reported rather than assumed away.
        """
        worlds = _run(k=0, alpha=0.0)
        rows = [p for _, adv in worlds for p in adv.predictions]
        assert sum(r["succeeded"] for r in rows) / len(rows) > 0.9

    def test_prediction_beats_randao_grinding_at_the_same_stake(self):
        """
        The two attacks are not the same lever. At k=1 an adversary owning the
        single window slot can either re-roll twice (A5) or compute R and grind
        hashes (A12); the second is strictly stronger, which is why leaving it
        out inverts the sweep.
        """
        on = _outcomes(_run(k=1, alpha=0.5, predictive=True))
        off = _outcomes(_run(k=1, alpha=0.5, predictive=False))
        assert (sum(o.survived_any for o in on) / len(on)
                > sum(o.survived_any for o in off) / len(off))

    def test_grinding_leaves_the_block_otherwise_untouched(self):
        """
        Re-signing changes hashes and nothing else. If it also moved the
        victim, the sizes or the leg count, the k-effect would be confounded
        with a different attack.
        """
        worlds = _run(k=0, alpha=0.0)
        for world, adv in worlds:
            for attack in adv.attacks:
                assert attack.frontrun.sender != attack.victim.sender
                assert attack.n_legs == 2
                assert attack.frontrun.pool_id == attack.victim.pool_id


# ─── The curve the sweep reads its answer off ────────────────────────────────

class TestTheCurve:

    @pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2, 0.33])
    def test_predicted_survival_is_monotone_decreasing_in_k(self, alpha):
        """
        The finding, as a property rather than a table.

        §3.3's Remark says the two effects "push opposite ways, so there is an
        optimal finite k". Composed, they do not: widening the window moves
        mass out of "R predictable, attack certain" into "J=k, attack gets 2^k
        re-rolls", and the second is strictly worse for the attacker. If this
        test ever fails the Remark was right and the write-up is wrong.
        """
        values = [theory_success(0.38, alpha, k) for k in range(0, 9)]
        assert all(b <= a + 1e-12 for a, b in zip(values, values[1:]))

    def test_the_grinding_multiplier_rises_in_k(self):
        """
        The half of the Remark that *is* right, kept as a test so the write-up
        cannot quietly overstate its correction: E[2^J] really does grow with
        the window. It is the composition that fails, not this term.
        """
        for alpha in (0.1, 0.2, 0.33):
            values = [expected_candidates(alpha, k) for k in range(0, 9)]
            assert all(b >= a - 1e-12 for a, b in zip(values, values[1:]))
            assert values[-1] > values[0]

    def test_no_stake_makes_k_irrelevant_above_zero(self):
        """With alpha=0 the curve must be exactly flat for k >= 1."""
        values = [theory_success(0.38, 0.0, k) for k in range(1, 9)]
        assert all(v == pytest.approx(0.38) for v in values)

    def test_the_curve_agrees_with_A5_at_the_cap(self):
        """
        At J < k the model is A5's independence form, so the two must agree
        term by term. A5 is measured; this keeps the k-sweep from drifting off
        a result that already exists.
        """
        alpha, p = 0.33, 0.38
        k = 6
        expected = sum((alpha ** j - alpha ** (j + 1)) * p_ground(p, j)
                       for j in range(k)) + alpha ** k
        assert theory_success(p, alpha, k) == pytest.approx(expected)
