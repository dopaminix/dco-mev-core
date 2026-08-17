"""
Property tests for A5, the RANDAO-grinding validator.

The mechanism has to be exactly right before any of its numbers mean anything,
because the whole of `threat_model.md` §3.3 rests on one structural claim: a
run of `J` adversary-controlled slots ending at the randomness slot yields
`2^J` reachable values of R, forming a coset rather than fresh draws. Most of
the tests below pin that construction; the rest measure what it buys.
"""

import pytest

from sim.agents.adversary.randao import RandaoGrinder
from sim.chain import Chain
from sim.metrics import evaluate_attacks, flooding_summary
from sim.rng import Rngs
from sim.world import World, WorldConfig

SEEDS = (1, 2, 3)
BLOCKS = 150


def _chain(alpha, seed=0, missed=0.0) -> Chain:
    return Chain(rng=Rngs(seed).for_("chain"), alpha=alpha,
                 missed_slot_rate=missed)


def _grind(alpha, seeds=SEEDS, blocks=BLOCKS, policy="dco", **kw):
    grinds = []
    for seed in seeds:
        cfg = WorldConfig(seed=seed, n_blocks=blocks, policy=policy, alpha=alpha)
        world = World(config=cfg)
        adversary = RandaoGrinder(rng=Rngs(cfg.seed).for_("adversary"),
                                  policy=policy, **kw)
        world.run(adversary)
        grinds.extend(g for g in adversary.grinds if g["attacked"])
    return grinds


# ─── The candidate set ───────────────────────────────────────────────────────

class TestCandidateMixes:

    def test_no_stake_means_no_choice(self):
        chain = _chain(alpha=0.0)
        for slot in (5, 20, 60):
            assert chain.candidate_mixes(slot) == [chain.at(slot).mix]

    def test_a_run_of_j_slots_yields_two_to_the_j_candidates(self):
        chain = _chain(alpha=1.0)          # adversary owns every slot
        for slot in (4, 9, 30):
            # Capped at k: only slots whose choice is still open after the
            # block was proposed can be ground.
            assert len(chain.candidate_mixes(slot, max_run=4)) == 16
            assert len(chain.candidate_mixes(slot, max_run=2)) == 4

    def test_the_realised_mix_is_always_reachable(self):
        """
        The adversary must be able to *decline* to grind. If the mix that
        actually happened were missing from the candidate set, every measured
        uplift would include a free re-roll of the honest outcome.
        """
        for alpha in (0.0, 0.3, 1.0):
            chain = _chain(alpha=alpha, seed=alpha)
            for slot in range(1, 40):
                assert chain.at(slot).mix in chain.candidate_mixes(slot)

    def test_candidates_are_a_coset_not_fresh_draws(self):
        """
        §3.3 is careful that the `2^J` candidates are `{R_base XOR c}` over the
        span of the adversary's own contributions, because the union bound it
        proves has to survive that dependence. XOR-ing any two candidates
        together lands on a value in the span, which is what makes it a coset.
        """
        chain = _chain(alpha=1.0, seed=7)
        candidates = chain.candidate_mixes(6, max_run=3)
        assert len(candidates) == 8
        assert len(set(candidates)) == 8

        base = candidates[0]
        offsets = {bytes(a ^ b for a, b in zip(c, base)) for c in candidates}
        # A linear span is closed under XOR.
        for x in offsets:
            for y in offsets:
                assert bytes(a ^ b for a, b in zip(x, y)) in offsets

    def test_run_length_matches_the_slots_it_is_built_from(self):
        chain = _chain(alpha=0.5, seed=3)
        for slot in range(1, 60):
            j = min(chain.adversarial_run_ending_at(slot), 4)
            assert len(chain.candidate_mixes(slot, max_run=4)) == 2 ** j


# ─── The adversary ───────────────────────────────────────────────────────────

class TestGrinding:

    def test_zero_stake_changes_nothing(self):
        """The control. Without slots there is nothing to withhold."""
        grinds = _grind(alpha=0.0)
        assert all(g["n_candidates"] == 1 for g in grinds)
        assert all(g["honest_success"] == g["ground_success"] for g in grinds)

    def test_grinding_never_hurts_the_attacker(self):
        """
        It may decline every candidate and keep the realised mix, so its
        success rate is monotone in the candidate set.
        """
        for alpha in (0.1, 0.33):
            grinds = _grind(alpha=alpha)
            assert all(g["ground_success"] >= g["honest_success"]
                       for g in grinds)

    def test_grinding_helps_and_only_where_it_has_slots(self):
        grinds = _grind(alpha=0.33)
        gained = [g for g in grinds if g["ground_success"] > g["honest_success"]]
        assert gained, "alpha=0.33 should convert some failures"
        assert all(g["n_candidates"] > 1 for g in gained)

    def test_j_is_distributed_as_alpha_to_the_j(self):
        """`P[J >= j] = alpha^j` -- the distributional claim of §3.3."""
        alpha = 0.33
        grinds = _grind(alpha=alpha, blocks=250)
        n = len(grinds)
        for j in (1, 2):
            got = sum(1 for g in grinds if g["n_candidates"] >= 2 ** j) / n
            se = (alpha ** j * (1 - alpha ** j) / n) ** 0.5
            assert abs(got - alpha ** j) < 4 * se, f"J>={j}: {got:.4f}"

    def test_the_chosen_mix_is_the_one_the_block_executes_under(self):
        """
        The hook must actually take effect. If `World.run` ignored the returned
        mix, every uplift in A5 would be recorded but not real.
        """
        cfg = WorldConfig(seed=5, n_blocks=200, policy="dco", alpha=0.33)
        world = World(config=cfg)
        adversary = RandaoGrinder(rng=Rngs(cfg.seed).for_("adversary"))
        world.run(adversary)

        recorded = {g["height"]: g["ground_success"]
                    for g in adversary.grinds if g["attacked"]}
        measured = {o.height: o.survived_any
                    for o in evaluate_attacks(world, adversary)}
        shared = set(recorded) & set(measured)
        assert shared
        assert all(recorded[h] == measured[h] for h in shared)


# ─── The findings ────────────────────────────────────────────────────────────

class TestGrindingFindings:

    @pytest.mark.parametrize("alpha", [0.1, 0.33])
    def test_candidates_behave_as_independent_draws(self, alpha):
        """
        A5's finding, and the reason §3.3's recorded 30-84% slack needs
        re-stating.

        Under `LSB_128(H(tx_hash ‖ R))` two candidate values of R are two
        different preimages, so in the random-oracle model the orderings they
        induce are independent and `Pr[success | J=j] = 1 - (1-p)^(2^j)`
        exactly. Under the replaced XOR key the coset structure passed through
        to the keys and they were not.
        """
        grinds = _grind(alpha=alpha, blocks=250)
        base = [g for g in grinds if g["n_candidates"] == 1]
        ground = [g for g in grinds if g["n_candidates"] == 2]
        assert len(base) > 100 and len(ground) > 30

        p = sum(g["honest_success"] for g in base) / len(base)
        measured = sum(g["ground_success"] for g in ground) / len(ground)
        predicted = 1.0 - (1.0 - p) ** 2
        se = (predicted * (1 - predicted) / len(ground)) ** 0.5
        assert abs(measured - predicted) < 3 * se, \
            f"J=1: {measured:.4f} vs {predicted:.4f} (se {se:.4f})"

    def test_the_exact_form_is_always_below_the_union_bound(self):
        """
        So replacing one with the other can only tighten the paper's claim,
        never weaken it. Pure arithmetic, but it is the argument for making
        the swap.
        """
        for p in (0.01, 0.1, 1 / 6, 0.4):
            for j in range(0, 5):
                exact = 1.0 - (1.0 - p) ** (2 ** j)
                assert exact <= min(1.0, (2 ** j) * p) + 1e-12

    def test_a_third_of_all_stake_still_leaves_dco_working(self):
        grinds = _grind(alpha=0.33, blocks=250)
        rate = sum(g["ground_success"] for g in grinds) / len(grinds)
        assert rate < 0.35, "alpha=0.33 should not come close to defeating DCO"

    def test_grinding_buys_the_attacker_profit_not_extra_victim_harm(self):
        """
        Grinding re-rolls the whole ordering, which moves the frontrun behind
        the victim as readily as ahead of it. Victim harm tracks P[frontrun
        first] (A2) and is close to indifferent to stake.
        """
        harm = {}
        for alpha in (0.0, 0.33):
            outcomes = []
            for seed in SEEDS:
                cfg = WorldConfig(seed=seed, n_blocks=BLOCKS, policy="dco",
                                  alpha=alpha)
                world = World(config=cfg)
                adversary = RandaoGrinder(rng=Rngs(cfg.seed).for_("adversary"))
                world.run(adversary)
                outcomes.extend(evaluate_attacks(world, adversary))
            harm[alpha] = flooding_summary(outcomes)["harm_rate"]

        assert harm[0.33] - harm[0.0] < 0.10, \
            f"stake should not buy much extra harm: {harm}"
