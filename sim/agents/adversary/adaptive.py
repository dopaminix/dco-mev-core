"""
adaptive.py — A6, the attacker that sizes its flood to its known grinding power.

`threat_model.md` §3.3 closes with a Remark it explicitly declines to quantify:

> block N+k's proposer schedule is public ~2 epochs ahead (§0), so the
> adversary knows their realized J *before* block N's transaction set is even
> formed. A fully rational adversary would therefore choose w as a function of
> the known j -- submitting more candidates specifically for blocks where they
> know their grinding power is high -- rather than the fixed w assumed above.
> This would push the true expected attacker advantage above the fixed-w
> composed bound in a profit-maximizing sense.

The lookahead is real, and the Remark is right that this is a profit question
rather than a security one: per-j success is still capped by the composition
whatever w does. What A6 measures is the *size* and the *direction* of the
effect, and the direction is the surprise -- see `sim/theory.py` §A6 for the
derivation and `paper/adversary_ladder.md` §A6 for the measurement.

The information order, and why it is exactly right
--------------------------------------------------
`World.run` builds the block first and only then resolves R, which is the
information order the attack has on chain: contents are fixed before the
randomness slot arrives. A5's `choose_randomness` therefore runs *after*
`act`. A6 needs the opposite direction for one specific fact -- J itself --
and it is entitled to it, because the proposer schedule for epoch e+2 is
determined at the start of epoch e. So this adversary reads J during `act`
and still cannot see any of R.

Reading J early extends `Chain` earlier than it otherwise would be, which is
harmless: the chain is drawn from its own named RNG substream (`sim/rng.py`),
so the same slots come out in the same order regardless of when they are
asked for.

Why abstention is part of the strategy
--------------------------------------
DCO's economic claim is that some victims stop being worth attacking at all.
An adversary forced to attack every block cannot express that, and the Remark
is about exactly the margin where it matters: `w_policy[j] = None` means
"this block is not worth the gas at this grinding power." Without it the
measurement would miss the only regime in which the Remark's predicted
direction actually holds.
"""

import random
from collections.abc import Sequence

from sim.agents.adversary.randao import RandaoGrinder
from sim.calibration import SAME_EOA_BOTH_LEGS
from sim.execution import Tx


class AdaptiveGrinder(RandaoGrinder):
    """
    A RANDAO grinder that picks `(w_frontrun, w_backrun)` from its known J.

    Args:
        w_policy: indexed by j, giving `(w_frontrun, w_backrun)` or `None` to
            skip the block. Shorter than k+1 is fine -- the last entry is held
            for every larger j, so `[(1, 1)]` is a fixed-w grinder and
            reproduces A5 exactly.

    Everything else is inherited: the legs are still `CandidateFlooder`'s, the
    guards still `SlippageEngineer`'s, and `choose_randomness` still A5's. A6
    changes only *how many* legs, and only as a function of j.
    """

    def __init__(self, rng: random.Random, attacker_id: str = "0xvalidator",
                 gas_eth: float = 0.0083, attack_rate: float = 1.0,
                 same_eoa_rate: float = SAME_EOA_BOTH_LEGS,
                 min_victim_frac: float = 0.0,
                 respect_victim_tolerance: bool = True,
                 guard_frac: float = 0.5, criterion: str = "survive",
                 policy: str = "dco",
                 w_policy: Sequence[tuple[int, int] | None] = ((1, 1),)):
        super().__init__(rng=rng, attacker_id=attacker_id, gas_eth=gas_eth,
                         attack_rate=attack_rate, same_eoa_rate=same_eoa_rate,
                         min_victim_frac=min_victim_frac,
                         respect_victim_tolerance=respect_victim_tolerance,
                         guard_frac=guard_frac, criterion=criterion,
                         policy=policy)
        if not w_policy:
            raise ValueError("w_policy needs at least one entry")
        for entry in w_policy:
            if entry is not None and (entry[0] < 1 or entry[1] < 1):
                raise ValueError("each leg count must be >= 1, or None to skip")
        self.w_policy = list(w_policy)
        #: Per-block record of what the lookahead saw and what it chose. Kept
        #: here rather than in `sim/metrics.py` for the same reason `grinds`
        #: is: it is a fact about the attacker's information, not the block's.
        self.lookahead: list[dict] = []

    def w_for(self, j: int) -> tuple[int, int] | None:
        """The policy's choice at grinding level `j`, clamped to its length."""
        return self.w_policy[min(j, len(self.w_policy) - 1)]

    def known_j(self, world, height: int) -> int:
        """
        J for the block at `height`, as the adversary knows it two epochs out.

        Capped at k by the same argument `Chain.candidate_mixes` uses: only the
        slots between N and N+k are still open once block N's contents are
        fixed, so a longer run of owned slots buys no extra candidates.
        """
        k = world.config.k
        return min(world.chain.adversarial_run_ending_at(height + k), k)

    def act(self, world, mempool: list[Tx], height: int) -> list[Tx]:
        j = self.known_j(world, height)
        w = self.w_for(j)
        self.lookahead.append({"height": height, "j": j,
                               "w_frontrun": w[0] if w else 0,
                               "w_backrun": w[1] if w else 0,
                               "attacked": w is not None})
        if w is None:
            return []
        self.w_frontrun, self.w_backrun = w
        return super().act(world, mempool, height)

    def legs_submitted(self) -> int:
        """Total legs paid for across the run -- the cost side of the ledger.

        Counted from `attacks` rather than from `lookahead`, because a block
        the policy would have attacked still yields nothing if there was no
        sandwichable victim in it, and an attack that never happened is not
        charged gas.
        """
        return sum(1 + len(a.frontrun_candidates)
                   + 1 + len(a.backrun_candidates) for a in self.attacks)
