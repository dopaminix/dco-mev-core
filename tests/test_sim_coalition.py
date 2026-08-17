"""
Property tests for A11, the coalition.

A11 has no adversary of its own -- that is its central design claim. The ladder
was built as a subclass chain so that the strongest attacker the model admits
is a *configuration* of the rungs rather than a fourth implementation, and the
worth of every A11 number depends on that being literally true. If
`AdaptiveGrinder` at A3's settings were not A3, the coalition would be an
untested attacker wearing the ladder's labels and no comparison in
`sim_coalition.py` would mean anything.

So the tests here are equivalences. Each pins one row of the script's Table 1
to the rung it is supposed to be.
"""

import pytest

from sim.agents.adversary.adaptive import AdaptiveGrinder
from sim.agents.adversary.engineer import SlippageEngineer
from sim.agents.adversary.flooder import CandidateFlooder
from sim.agents.adversary.randao import RandaoGrinder
from sim.metrics import evaluate_attacks
from sim.rng import Rngs
from sim.world import World, WorldConfig
from simulations.sim_coalition import ADAPTIVE_POLICY, FLOOD_W, ratios

SEEDS = (1, 2)
BLOCKS = 120


def _outcomes(adversary_factory, alpha=0.0, policy="dco", seeds=SEEDS,
              blocks=BLOCKS):
    rows = []
    for seed in seeds:
        cfg = WorldConfig(seed=seed, n_blocks=blocks, policy=policy,
                          alpha=alpha)
        world = World(config=cfg)
        adversary = adversary_factory(Rngs(cfg.seed).for_("adversary"), policy)
        world.run(adversary)
        rows.extend(o.__dict__ for o in evaluate_attacks(world, adversary))
    return rows


class TestTheCoalitionIsAConfiguration:
    """Every Table 1 row must be the rung it claims to be, exactly."""

    def test_the_naive_row_is_the_unguarded_flooder(self):
        """`w=(1,1)`, no guards, no stake -- A2's own regression corner."""
        coalition = _outcomes(
            lambda rng, pol: AdaptiveGrinder(rng=rng, w_policy=[(1, 1)],
                                             guard_frac=0.0, policy=pol))
        flooder = _outcomes(
            lambda rng, pol: CandidateFlooder(rng=rng, w_frontrun=1,
                                              w_backrun=1, guard=False))
        assert coalition == flooder

    def test_the_conditional_legs_row_is_a3(self):
        coalition = _outcomes(
            lambda rng, pol: AdaptiveGrinder(rng=rng, w_policy=[(1, 1)],
                                             guard_frac=0.5, policy=pol))
        engineer = _outcomes(
            lambda rng, pol: SlippageEngineer(rng=rng, guard_frac=0.5))
        assert coalition == engineer

    def test_the_grinding_row_is_a5(self):
        """With stake on, and at the flood width the coalition actually uses."""
        def coalition(rng, pol):
            return AdaptiveGrinder(rng=rng, w_policy=[FLOOD_W],
                                   guard_frac=0.5, policy=pol)

        def a5(rng, pol):
            grinder = RandaoGrinder(rng=rng, guard_frac=0.5, policy=pol)
            grinder.w_frontrun, grinder.w_backrun = FLOOD_W
            return grinder

        assert _outcomes(coalition, alpha=0.2) == _outcomes(a5, alpha=0.2)

    def test_the_adaptive_row_differs_from_the_fixed_one_only_at_deep_j(self):
        """
        A6's policy is `(2,2)` up to j=3 and `(1,1)` at j=4, so at a stake
        where j=4 never occurs the coalition's last two rows must coincide --
        and the script prints them as separate rows, so this is what stops
        that being read as a measurement.
        """
        fixed = _outcomes(
            lambda rng, pol: AdaptiveGrinder(rng=rng, w_policy=[FLOOD_W],
                                             guard_frac=0.5, policy=pol),
            alpha=0.1)
        adaptive = _outcomes(
            lambda rng, pol: AdaptiveGrinder(rng=rng, w_policy=ADAPTIVE_POLICY,
                                             guard_frac=0.5, policy=pol),
            alpha=0.1)
        assert fixed == adaptive

    def test_at_high_stake_the_adaptive_row_does_diverge(self):
        """...and the equivalence above is about j, not about the policy
        being inert. At alpha=0.5, j=4 occurs and the rows must separate."""
        fixed = _outcomes(
            lambda rng, pol: AdaptiveGrinder(rng=rng, w_policy=[FLOOD_W],
                                             guard_frac=0.5, policy=pol),
            alpha=0.5)
        adaptive = _outcomes(
            lambda rng, pol: AdaptiveGrinder(rng=rng, w_policy=ADAPTIVE_POLICY,
                                             guard_frac=0.5, policy=pol),
            alpha=0.5)
        assert fixed != adaptive


class TestValueRatio:

    def test_it_reports_both_inventory_conventions(self):
        defended = {"realised_ev": 4.0, "realised_ev_at_close": 10.0}
        undefended = {"realised_ev": 8.0, "realised_ev_at_close": 20.0}
        assert ratios(defended, undefended) == {"at_close": 0.5,
                                                "at_unwind": 0.5}

    def test_a_loss_making_attacker_gives_a_negative_share(self):
        """
        Not a guard against bad input -- A3 measures exactly this. An attacker
        whose backrun was displaced holds inventory that is worth less k blocks
        later than what it paid, so `realised_ev` goes negative and the share
        of undefended value goes with it. The script's headline depends on this
        being carried through rather than clamped.
        """
        result = ratios({"realised_ev": -3.0, "realised_ev_at_close": 5.0},
                        {"realised_ev": 10.0, "realised_ev_at_close": 10.0})
        assert result["at_unwind"] == pytest.approx(-0.3)
        assert result["at_close"] == pytest.approx(0.5)

    def test_a_zero_denominator_does_not_raise(self):
        result = ratios({"realised_ev": 1.0, "realised_ev_at_close": 1.0},
                        {"realised_ev": 0.0, "realised_ev_at_close": 0.0})
        assert result["at_close"] != result["at_close"]      # NaN
        assert result["at_unwind"] != result["at_unwind"]


class TestBaselineDenominator:

    def test_grinding_buys_nothing_against_the_baseline_ordering(self):
        """
        The script caches one undefended run per lever-set and reuses it across
        the alpha sweep, which is only sound if alpha cannot move the baseline.
        It cannot: baseline ordering is submission order and ignores R
        entirely. Worth pinning, because the caching would silently corrupt
        every ratio in Table 3 if it ever stopped holding.
        """
        def factory(rng, pol):
            return AdaptiveGrinder(rng=rng, w_policy=[FLOOD_W],
                                   guard_frac=0.5, policy=pol)

        quiet = _outcomes(factory, alpha=0.0, policy="baseline")
        loud = _outcomes(factory, alpha=0.5, policy="baseline")
        assert quiet == loud
