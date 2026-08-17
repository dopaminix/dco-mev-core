"""
randao.py — A5, the RANDAO-grinding validator.

The adversary of `threat_model.md` §3.3: it controls a fraction α of stake, so
with probability α^j it owns a contiguous run of j slots ending at the very
slot whose RANDAO mix DCO uses as R. For each slot it owns it may reveal or
withhold, and withholding leaves the mix unadvanced -- so it can precompute
**2^J candidate values of R**, work out the ordering each one produces, and
then choose the reveal pattern that pays best.

§3.3 bounds this with `Pr[success | J=j] <= 2^j · w/n` by a union bound, then
records a Monte-Carlo check finding the truth runs at only **30-84% of the
bound**, and attributes the gap to correlation between coset-adjacent
candidates. A5 exists to run that against the real construction, because two
things about it are now suspect.

Why the recorded slack is suspect
---------------------------------
Under the **corrected** key `LSB_128(H(tx_hash ‖ R))`, two different values of
R are two different hash preimages, so the orderings they induce are
independent. The coset structure of R does not survive the hash. Under the
**old XOR key** `LSB_128(tx_hash XOR R)` it did -- R's coset structure passed
straight through to the keys, which is precisely the trie-relabelling flaw of
§3.1.2.

So the correlation §3.3 measured looks like a property of the key that was
replaced, not of RANDAO. If that is right, the fix that closed §3.1.2 also
removed the thing that was suppressing grinding, and the honest expectation is

    Pr[success | J=j] = 1 - (1 - p)^(2^j)

which is *larger* than what the recorded table implies and still below the
union bound. A5 measures it rather than arguing about it.

What this adversary optimises, and what it does not
---------------------------------------------------
It picks the candidate R that lets **its own attack in this block** survive. A
real validator would also weigh the effect on every other block whose
randomness slot falls inside its run, and on its future proposer schedule
(that recursive problem is Alpturer & Weinberg's, and §3.3 explains why it is
a different question from DCO's). Single-block myopic optimisation is a
*lower* bound on the adversary's power, which is the safe direction.
"""

import random

from sim.agents.adversary.engineer import SlippageEngineer
from sim.calibration import SAME_EOA_BOTH_LEGS
from sim.policies import REGISTRY


class RandaoGrinder(SlippageEngineer):
    """
    A Theorem-11 attacker that also proposes `alpha` of blocks.

    Grinding composes with everything below it in the ladder rather than
    replacing it: the legs are still built by `CandidateFlooder`, so
    `w_frontrun`/`w_backrun`/`guard_frac` all still apply and A11 needs no new
    class. What A5 adds is `choose_randomness`.

    Args:
        criterion: what the adversary grinds *for*.
            "survive"  -- some frontrun before the victim, some backrun after.
                          The event that decides payment (A2).
            "adjacent" -- a backrun is the victim's immediate successor. The
                          event `threat_model.md` §3.1 bounds with `w/n`, and
                          therefore the one §3.3's composed bound is stated
                          over. Kept so the bound can be checked against the
                          event it is actually about.
    """

    def __init__(self, rng: random.Random, attacker_id: str = "0xvalidator",
                 gas_eth: float = 0.0083, attack_rate: float = 1.0,
                 same_eoa_rate: float = SAME_EOA_BOTH_LEGS,
                 min_victim_frac: float = 0.0,
                 respect_victim_tolerance: bool = True,
                 guard_frac: float = 0.5, criterion: str = "survive",
                 policy: str = "dco"):
        super().__init__(rng=rng, attacker_id=attacker_id, gas_eth=gas_eth,
                         attack_rate=attack_rate, same_eoa_rate=same_eoa_rate,
                         min_victim_frac=min_victim_frac,
                         respect_victim_tolerance=respect_victim_tolerance,
                         guard_frac=guard_frac)
        if criterion not in ("survive", "adjacent"):
            raise ValueError(f"unknown criterion {criterion!r}")
        self.criterion = criterion
        self.policy = policy
        #: Per-block record of what grinding was available and what it bought.
        #: `simulations/sim_randao_grinding.py` reads it; it is kept on the
        #: adversary rather than in `sim/metrics.py` because it is a fact about
        #: what the attacker could see, not about what the block did.
        self.grinds: list[dict] = []

    def _succeeds(self, attack, order) -> bool:
        positions = {tx.key(): i for i, tx in enumerate(order)}
        if self.criterion == "adjacent":
            return attack.victim_successor_is_ours(positions)
        return attack.survives_any(positions)

    def choose_randomness(self, world, height, txs, realised, candidates) -> bytes:
        """
        Pick the reveal pattern that pays, out of the `2^J` reachable mixes.

        `realised` -- the mix that would have happened -- is passed in rather
        than re-derived, and it is also somewhere in `candidates`. Returning it
        is the "decline to grind" option, and the adversary must keep it: an
        attacker with no winning candidate gains nothing, and crediting it with
        a free re-roll of the honest outcome would inflate every uplift here.
        """
        # The block's own attack, if it launched one, is the most recent record.
        attack = (self.attacks[-1]
                  if self.attacks and self.attacks[-1].height == height
                  else None)
        record = {"height": height, "n_candidates": len(candidates),
                  "attacked": attack is not None, "honest_success": False,
                  "ground_success": False}

        if attack is None:
            self.grinds.append(record)
            return realised

        order_fn = REGISTRY[self.policy]
        record["honest_success"] = self._succeeds(
            attack, order_fn(list(txs), realised))

        chosen = realised
        record["ground_success"] = record["honest_success"]
        if not record["honest_success"] and len(candidates) > 1:
            for candidate in candidates:
                if self._succeeds(attack, order_fn(list(txs), candidate)):
                    chosen = candidate
                    record["ground_success"] = True
                    break

        self.grinds.append(record)
        return chosen
