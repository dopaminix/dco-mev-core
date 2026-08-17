"""
engineer.py — A3, the Theorem-11 slippage engineer.

The adversary that forecloses the word "eliminates", and the weakest one in the
ladder: it has **no** power over the permutation. No grinding, no leader
control, no candidate spam, no stake. It chooses two numbers -- the slippage
bounds on its own two legs -- and Alpos et al. prove (OPODIS 2023, Theorem 11,
Appendix B) that this alone earns positive expected utility `α/6 + β/3` under a
uniformly random permutation.

`related_work.md` §2 records why that matters here specifically: DCO's
`LSB_128(H(tx_hash ‖ R))` produces exactly the uniformly random permutation
Theorem 11 assumes, so the attack transfers directly. The paper therefore
cannot claim elimination, only a quantified reduction -- and the reduction has
never been quantified. This is the code that quantifies it.

Why this is barely any code
---------------------------
A2 already built every mechanism Theorem 11 needs: `min_amount_out` as a
first-class field, `exclusive_group`, `requires_group`, and the guard
construction that makes a leg conditional on the victim having traded. The
`CandidateFlooder` at `w_frontrun = w_backrun = 1` with `guard=True` *is* the
Theorem-11 attacker. That is not a shortcut -- it is the finding from A2 stated
in code: **flooding presupposes slippage engineering**, so the two adversaries
compose rather than competing, and A3 is the `w = 1` corner of A2.

What this class adds is the name, the default, and the sweep over how
aggressively the bounds are set. What A3 really contributes is on the
measurement side: `sim/metrics._attacker_pnl` values the inventory an attacker
keeps when its backrun reverts, which is the `β` term, and which nothing in the
repository previously accounted for.

Theorem 11 survives DCO's constrained sort exactly
--------------------------------------------------
Theorem 11's weights assume a uniform permutation of the three transactions,
and DCO does not deliver one when both legs share a sender -- 85.2% of real
sandwiches. It turns out not to matter, for a reason worth stating as a result.
The constraint deletes `b,f,v` (weight 1/6) from β's support and compensates by
placing the backrun immediately after the frontrun, raising `f,b,v` from 1/6 to
1/3. The moves cancel:

    α weight   1/6   →   1/6
    β weight   1/3   →   1/3

`threat_model.md` §3.1.1 proves nonce preservation costs no *disruption*, which
is the α term alone, and presents that as the headline contribution being free.
It is free in a stronger sense: the constraint leaves the attacker's whole
Theorem-11 expected utility unchanged, by the same exact-compensation
mechanism, on a term §3.1.1 never considered. See `sim/theory.theorem11_ev`.
"""

import random

from sim.agents.adversary.flooder import CandidateFlooder
from sim.calibration import SAME_EOA_BOTH_LEGS


class SlippageEngineer(CandidateFlooder):
    """
    Theorem 11's attacker: two legs, two slippage bounds, no other power.

    Args:
        guard_frac: where between the unfavourable and favourable price the
                    bound sits. 0 disables the bound entirely (the attacker
                    executes unconditionally, which is A1); 1.0 sets it at the
                    favourable price itself, which is maximally selective and
                    reverts whenever anything else has moved the pool. Swept in
                    `simulations/sim_theorem11.py`, because Theorem 11 asserts
                    a bound exists without saying where to put it.
    """

    def __init__(self, rng: random.Random, attacker_id: str = "0xengineer",
                 gas_eth: float = 0.0083, attack_rate: float = 1.0,
                 same_eoa_rate: float = SAME_EOA_BOTH_LEGS,
                 min_victim_frac: float = 0.0,
                 respect_victim_tolerance: bool = True,
                 guard_frac: float = 0.5):
        super().__init__(
            rng=rng, attacker_id=attacker_id, gas_eth=gas_eth,
            attack_rate=attack_rate, same_eoa_rate=same_eoa_rate,
            min_victim_frac=min_victim_frac,
            respect_victim_tolerance=respect_victim_tolerance,
            w_frontrun=1, w_backrun=1,
            guard=guard_frac > 0, distinct_eoas=True, guard_frac=guard_frac,
        )
