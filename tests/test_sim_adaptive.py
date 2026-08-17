"""
Property tests for A6, the adaptive-w composition.

A6's finding is a *direction*: `threat_model.md` §3.3's Remark predicts that a
profit-maximising adversary submits more candidates on blocks where it knows
its grinding power is high, and the measurement says it submits fewer. A claim
like that is only as good as the two things underneath it -- that the
adversary really does see J before it fixes the block, and that the closed
form the direction is derived from is the one A5 validated. Both are pinned
here, along with the boundary the Remark *is* right about.
"""

import pytest

from sim.agents.adversary.adaptive import AdaptiveGrinder
from sim.agents.adversary.randao import RandaoGrinder
from sim.metrics import evaluate_attacks
from sim.rng import Rngs
from sim.theory import (
    adaptive_value,
    breakeven_legs,
    breakeven_legs_ground,
    flood_profit,
    j_distribution,
    optimal_flood_given_j,
    optimal_policy,
    p_flood_success,
    p_ground,
)
from sim.world import World, WorldConfig

SEEDS = (1, 2, 3)
BLOCKS = 150
K = 4


def _run(alpha, w_policy, seeds=SEEDS, blocks=BLOCKS, **kw):
    adversaries, worlds = [], []
    for seed in seeds:
        cfg = WorldConfig(seed=seed, n_blocks=blocks, policy="dco", alpha=alpha)
        world = World(config=cfg)
        adversary = AdaptiveGrinder(rng=Rngs(cfg.seed).for_("adversary"),
                                    w_policy=w_policy, **kw)
        world.run(adversary)
        adversaries.append(adversary)
        worlds.append(world)
    return worlds, adversaries


# ─── The closed forms ────────────────────────────────────────────────────────

class TestGroundedSuccess:

    def test_no_grinding_is_the_ungrounded_probability(self):
        for p in (0.05, 1 / 6, 0.5, 0.9):
            assert p_ground(p, 0) == pytest.approx(p)

    def test_grinding_is_monotone_and_bounded(self):
        for p in (0.05, 1 / 6, 0.4):
            values = [p_ground(p, j) for j in range(6)]
            assert values == sorted(values)
            assert values[-1] <= 1.0

    def test_it_sits_under_the_union_bound(self):
        """`1-(1-p)^(2^j) <= 2^j p` -- the reason A5 could replace the bound.

        The paper's composed bound is a union bound, so any exact form that
        replaced it would have to be no larger, or the substitution would be
        unsound rather than merely tighter.
        """
        for p in (0.02, 1 / 6, 0.3):
            for j in range(5):
                assert p_ground(p, j) <= (2 ** j) * p + 1e-12

    def test_j_distribution_matches_the_tail_rule(self):
        """`P[J >= j] = alpha^j`, with the mass above k folded into k."""
        for alpha in (0.05, 0.1, 0.33, 0.5):
            weights = j_distribution(alpha, K)
            assert sum(weights) == pytest.approx(1.0)
            for j in range(K + 1):
                assert sum(weights[j:]) == pytest.approx(alpha ** j)


# ─── The direction §3.3 predicts ─────────────────────────────────────────────

class TestSubstitution:

    def test_the_marginal_candidate_peaks_and_then_collapses(self):
        """
        The whole of A6's disagreement with §3.3's Remark, in one assertion.

        The Remark reads the `2^j` in the derivative and concludes the marginal
        candidate is worth more when grinding power is higher. The
        `(1-p)^(2^j - 1)` beside it decays faster. If this test ever fails --
        if the gain really were monotone in j -- the Remark would be right and
        A6's conclusion would have to be withdrawn.
        """
        gains = [p_ground(p_flood_success(2, 2), j)
                 - p_ground(p_flood_success(1, 1), j) for j in range(K + 1)]
        assert gains[1] > gains[0]          # complements while coverage is scarce
        assert gains[2] > gains[1]
        assert gains[3] < gains[2]          # ...and substitutes once it is not
        assert gains[4] < gains[3]
        assert gains[4] < gains[0]          # by j=4, worth less than ungrindable

    def test_the_optimal_flood_shrinks_as_grinding_power_grows(self):
        """At every revenue level above break-even, w*(j) is weakly decreasing."""
        for rho in (12.0, 15.34, 20.0, 30.0, 50.0):
            legs = [row["w_frontrun"] + row["w_backrun"]
                    for row in optimal_policy(rho, K, max_w=8,
                                              allow_abstain=False)]
            assert legs == sorted(legs, reverse=True), (rho, legs)

    def test_below_break_even_the_lever_is_whether_to_attack(self):
        """
        The one regime where the Remark's direction holds, and it holds because
        the choice is participation rather than sizing: abstain at j=0, attack
        at j>=1.
        """
        policy = optimal_policy(10.0, K, max_w=8, allow_abstain=True)
        assert policy[0]["abstain"]
        assert not policy[1]["abstain"]

    def test_the_break_even_bar_falls_with_grinding_power(self):
        bars = [breakeven_legs_ground(j)["breakeven_legs"] for j in range(K + 1)]
        assert bars == sorted(bars, reverse=True)
        assert bars[0] == pytest.approx(breakeven_legs(2, 2), rel=1e-9)


class TestAdaptiveValue:

    def test_adaptation_never_hurts(self):
        """`E[max] >= max[E]`, so the gain is non-negative by construction."""
        for alpha in (0.0, 0.05, 0.1, 0.33):
            for rho in (10.0, 15.34, 30.0):
                assert adaptive_value(alpha, rho, K)["gain"] >= -1e-12

    def test_without_stake_the_lookahead_is_worth_nothing(self):
        """J is identically 0, so there is nothing to adapt to."""
        result = adaptive_value(0.0, 20.0, K)
        assert result["gain"] == pytest.approx(0.0, abs=1e-12)

    def test_above_break_even_the_gain_is_small(self):
        """
        A6's headline bound. Not a tautology: `gain` could in principle be
        large, and §3.3's Remark implies it is. Restricted to revenue levels
        where the non-adaptive attacker is comfortably viable, because below
        that the fraction divides by a profit near zero.
        """
        for alpha in (0.05, 0.1, 0.2, 0.33):
            for rho in (16.0, 20.0, 30.0, 50.0):
                assert adaptive_value(alpha, rho, K)["gain_frac"] < 0.05

    def test_the_policy_is_not_monotone_increasing(self):
        """The Remark's own prediction, stated as the thing that fails."""
        assert not adaptive_value(0.33, 20.0, K)["monotone_increasing"]

    def test_the_composed_bound_survives_adaptation(self):
        """
        §3.3's composed bound holds under any policy, at `w = max_j w(j)`.

        The Remark says adaptation "would push the true expected attacker
        advantage above the fixed-w composed bound", which invites the reading
        that the *security* bound is at risk and not only the profit claim. It
        is not: the bound is linear in w, so weighting it by any policy is
        dominated by that policy's own maximum. Checked against a decreasing
        policy (the shape A6 measures), an increasing one (the shape the
        Remark predicts) and a flat one.
        """
        n = 300

        def e_2j(alpha, k=K):
            return 1.0 + sum(2 ** (i - 1) * alpha ** i for i in range(1, k + 1))

        for alpha in (0.1, 0.2, 0.33):
            weights = j_distribution(alpha, K)
            for policy in ([6, 4, 2, 2, 2], [2, 2, 4, 6, 6], [3, 3, 3, 3, 3]):
                adaptive = sum(weights[j] * (2 ** j) * policy[j] / n
                               for j in range(K + 1))
                assert adaptive <= max(policy) / n * e_2j(alpha) + 1e-12


# ─── The adversary ───────────────────────────────────────────────────────────

class TestLookahead:

    def test_it_sees_j_before_the_block_is_built(self):
        """
        The information assumption A6 rests on. `known_j` must agree with the
        J that `Chain.candidate_mixes` later offers -- if the adversary sized
        its flood against a different J from the one it gets to grind, every
        number in A6 would be about a different attacker.
        """
        worlds, advs = _run(0.5, [(1, 1)], seeds=(1,), blocks=60)
        world, adversary = worlds[0], advs[0]
        k = world.config.k
        for row in adversary.lookahead:
            offered = world.chain.candidate_mixes(row["height"] + k, k)
            assert 2 ** row["j"] == len(offered)

    def test_j_is_capped_at_k(self):
        worlds, advs = _run(1.0, [(1, 1)], seeds=(1,), blocks=40)
        assert all(row["j"] <= worlds[0].config.k for row in advs[0].lookahead)

    def test_no_stake_means_j_is_always_zero(self):
        _, advs = _run(0.0, [(1, 1)], seeds=(1,), blocks=60)
        assert all(row["j"] == 0 for row in advs[0].lookahead)


class TestPolicyMechanics:

    def test_a_single_entry_policy_reproduces_a5_exactly(self):
        """
        The regression that keeps the ladder comparable. A6 must add machinery
        without moving A5's numbers, or the two rungs stop being about the same
        attacker and the composition claim is empty.
        """
        for seed in SEEDS:
            cfg = WorldConfig(seed=seed, n_blocks=BLOCKS, policy="dco",
                              alpha=0.33)
            a_world = World(config=cfg)
            a5 = RandaoGrinder(rng=Rngs(cfg.seed).for_("adversary"))
            a_world.run(a5)

            b_world = World(config=WorldConfig(seed=seed, n_blocks=BLOCKS,
                                               policy="dco", alpha=0.33))
            a6 = AdaptiveGrinder(rng=Rngs(cfg.seed).for_("adversary"),
                                 w_policy=[(1, 1)])
            b_world.run(a6)

            assert [o.__dict__ for o in evaluate_attacks(a_world, a5)] == \
                   [o.__dict__ for o in evaluate_attacks(b_world, a6)]

    def test_the_policy_is_held_beyond_its_last_entry(self):
        adversary = AdaptiveGrinder(rng=Rngs(0).for_("adversary"),
                                    w_policy=[(3, 3), (2, 2)])
        assert adversary.w_for(0) == (3, 3)
        assert adversary.w_for(1) == (2, 2)
        assert adversary.w_for(4) == (2, 2)

    def test_abstention_submits_nothing_and_costs_nothing(self):
        """
        `w_policy[0] = None` at alpha=0 means the adversary never attacks, and
        `legs_submitted` must agree -- a block declined is gas not spent, which
        is the entire mechanism behind A6's threshold finding.
        """
        _, advs = _run(0.0, [None, (2, 2)], seeds=(1,), blocks=60)
        assert advs[0].attacks == []
        assert advs[0].legs_submitted() == 0
        assert all(not row["attacked"] for row in advs[0].lookahead)

    def test_legs_are_charged_only_where_an_attack_happened(self):
        """
        A block the policy would have attacked still yields nothing if it held
        no sandwichable victim, and an attack that never happened must not be
        billed.
        """
        _, advs = _run(0.33, [(2, 2)], seeds=(1,), blocks=BLOCKS)
        adversary = advs[0]
        assert adversary.legs_submitted() == 4 * len(adversary.attacks)
        assert len(adversary.attacks) <= sum(row["attacked"]
                                             for row in adversary.lookahead)

    def test_the_flood_actually_tracks_the_policy(self):
        """Blocks with j=0 carry 2 legs, blocks with j>=1 carry 8."""
        _, advs = _run(0.5, [(1, 1), (4, 4)], seeds=(1, 2), blocks=BLOCKS)
        for adversary in advs:
            j_by_height = {r["height"]: r["j"] for r in adversary.lookahead}
            for attack in adversary.attacks:
                expected = 2 if j_by_height[attack.height] == 0 else 8
                assert attack.n_legs == expected

    def test_bad_policies_are_rejected(self):
        with pytest.raises(ValueError):
            AdaptiveGrinder(rng=Rngs(0).for_("adversary"), w_policy=[])
        with pytest.raises(ValueError):
            AdaptiveGrinder(rng=Rngs(0).for_("adversary"), w_policy=[(0, 1)])


class TestProfit:

    def test_profit_is_revenue_times_success_less_every_leg(self):
        """
        The cost term is the whole disagreement with §3.1's corollary (A2):
        every submitted leg is paid for whether or not the ordering lets it
        earn. Pinned so it cannot quietly become "legs that executed".
        """
        for (w_f, w_b) in ((1, 1), (2, 2), (4, 3)):
            for j in (0, 2, 4):
                expected = 20.0 * p_ground(p_flood_success(w_f, w_b), j) \
                    - (w_f + w_b)
                assert flood_profit(w_f, w_b, j, 20.0) == pytest.approx(expected)

    def test_abstention_beats_a_losing_attack(self):
        cheap = optimal_flood_given_j(0, 2.0, max_w=8, allow_abstain=True)
        assert cheap["abstain"]
        assert cheap["profit"] == 0.0
