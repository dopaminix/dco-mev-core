"""
predictive.py — the adversary that breaks §3.1's load-bearing property.

Every rung from A2 to A11 fixes its transaction content *before* R exists. That
is not a courtesy the adversary extends; it is what `k` buys. `threat_model.md`
§3.1 says so directly — the derivation rests on the ordering key being
unpredictable at submission time — and §3.3's Remark names it as the reason to
raise k:

> Raising k gives R more time to be unpredictable before the adversary must fix
> their transaction content (§3.1's load-bearing property), **but it also
> widens the grinding window**... The two effects push opposite ways, so there
> is an optimal finite k rather than "larger is better." **Not derived here.**

The second effect is already in the simulator: `Chain.candidate_mixes` caps J
at k, so a larger k really does hand the validator more reachable mixes. **The
first is not**, and that asymmetry is fatal to a k-sweep. `World.run` builds
the block and only then resolves R, so no rung below this one can see R at
`act` time whatever k is. Sweeping k against the existing ladder measures a
cost with no benefit beside it and returns k=1, which would be an artefact of
the harness rather than a result.

What this adversary adds
------------------------
One thing, and only when it is entitled to it. R is the mix at slot N+k, and
the mix at slot N is public when block N is built. So the adversary can compute
R at content-fixing time **iff it controls every slot from N+1 to N+k** — a run
of exactly k, which is `P[J >= k] = alpha^k`. When it does, it knows all `2^k`
reachable values of R *before* choosing its hashes, and re-signing a leg is
free (§3.1.2, and `grinder.py` for the same move against the XOR key). So it
grinds `(hashes, R)` jointly until the ordering pays.

Note what that makes k=0: `known_j` and `candidate_mixes` both floor at 0, so
`j >= k` holds unconditionally and *every* adversary grinds against a fully
public R, stake or no stake. That is the correct degenerate case — at k=0 DCO
is not a defence — and it anchors the low end of the sweep.

Why this is not the A4 hash grinder
-----------------------------------
`grinder.py` exploits the *trie* structure of the replaced XOR key and needs no
knowledge of R at all, which is exactly why it is null against `H(tx‖R)` and
why no value of k constrains it. This one is the opposite: it is null against
the XOR key's specific flaw and works only because it **knows R**. Under
`H(tx‖R)` a known R makes the keys computable, and computable keys can be
searched. The two attacks bracket the construction from either side.

What it deliberately does not do
--------------------------------
It grinds for its own block only, and it spends a bounded budget rather than
searching to exhaustion. Both understate the adversary, which is the safe
direction: if the measured optimum for k moves, it moves toward *larger* k.
"""

import random
from collections.abc import Sequence

from sim.agents.adversary.adaptive import AdaptiveGrinder
from sim.calibration import SAME_EOA_BOTH_LEGS
from sim.execution import Tx
from sim.policies import REGISTRY
from sim.rng import random_hash


class PredictiveGrinder(AdaptiveGrinder):
    """
    An adaptive grinder that also re-signs its legs when it can predict R.

    Args:
        max_attempts: total ordering evaluations the grind may spend, across
            all candidate mixes. A budget rather than a search: 64 is generous
            against a per-attempt success rate near 1/6, so the cap binds
            rarely and only ever costs the attacker.
        predictive: set False to disable the grind and recover the plain A6
            adversary. The k-sweep runs both, because the difference between
            them *is* the force §3.3's Remark names, and a control that shows
            the sweep collapsing without it is worth more than an assertion.

    Everything else is inherited. The legs are still the flooder's, the guards
    still the engineer's, `choose_randomness` still A5's whenever the grind did
    not fire.
    """

    def __init__(self, rng: random.Random, attacker_id: str = "0xvalidator",
                 gas_eth: float = 0.0083, attack_rate: float = 1.0,
                 same_eoa_rate: float = SAME_EOA_BOTH_LEGS,
                 min_victim_frac: float = 0.0,
                 respect_victim_tolerance: bool = True,
                 guard_frac: float = 0.5, criterion: str = "survive",
                 policy: str = "dco",
                 w_policy: Sequence[tuple[int, int] | None] = ((1, 1),),
                 max_attempts: int = 64, predictive: bool = True):
        super().__init__(rng=rng, attacker_id=attacker_id, gas_eth=gas_eth,
                         attack_rate=attack_rate, same_eoa_rate=same_eoa_rate,
                         min_victim_frac=min_victim_frac,
                         respect_victim_tolerance=respect_victim_tolerance,
                         guard_frac=guard_frac, criterion=criterion,
                         policy=policy, w_policy=w_policy)
        self.max_attempts = max_attempts
        self.predictive = predictive
        #: Per-block record of when the load-bearing property failed and what
        #: the adversary got for it. Kept on the adversary for the same reason
        #: `grinds` and `lookahead` are: it is a fact about what the attacker
        #: could see, not about what the block did.
        self.predictions: list[dict] = []
        self._forced: tuple[int, bytes] | None = None

    # ─── The grind ───────────────────────────────────────────────────────────

    def _can_predict(self, world, height: int) -> bool:
        """
        Is R computable before this block's contents are fixed?

        True exactly when the adversary owns the whole window N+1..N+k, which
        `known_j` reports as j == k because it caps there. At k=0 the window is
        empty and the condition is vacuously true — R is already public.
        """
        return self.known_j(world, height) >= world.config.k

    def act(self, world, mempool: list[Tx], height: int) -> list[Tx]:
        self._forced = None
        emitted = super().act(world, mempool, height)

        attack = (self.attacks[-1]
                  if self.attacks and self.attacks[-1].height == height
                  else None)
        if not self.predictive or attack is None:
            return emitted
        if not self._can_predict(world, height):
            return emitted

        k = world.config.k
        candidates = world.chain.candidate_mixes(height + k, k)
        # The prospective block. `World.build_block` splices the designated
        # legs around the victim and appends the rest, so the final *set* is
        # this one -- and DCO's output depends on the set, not the input order,
        # which is what makes predicting it here exact rather than approximate.
        block = list(mempool) + emitted
        legs = attack.frontruns() + attack.backruns()

        mix, attempts = self._search(block, legs, attack, candidates)
        self.predictions.append({
            "height": height, "n_candidates": len(candidates),
            "attempts": attempts, "succeeded": mix is not None,
        })
        if mix is not None:
            self._forced = (height, mix)
        return emitted

    def _search(self, block, legs, attack, candidates):
        """
        Round-robin over the reachable mixes, re-signing after each miss.

        Round-robin rather than exhausting one mix first because the two knobs
        are not interchangeable: a mix that leaves the victim's key at an
        extreme makes *every* hash pair unlikely to straddle it, and rotating
        the mix escapes that where re-signing alone cannot.
        """
        order_fn = REGISTRY[self.policy]
        for attempt in range(self.max_attempts):
            mix = candidates[attempt % len(candidates)]
            order = order_fn(list(block), mix)
            positions = {tx.key(): i for i, tx in enumerate(order)}
            if attack.survives_any(positions):
                return mix, attempt + 1
            for leg in legs:
                leg.tx_hash = random_hash(self.rng)
        return None, self.max_attempts

    # ─── Reveal time ─────────────────────────────────────────────────────────

    def choose_randomness(self, world, height, txs, realised, candidates) -> bytes:
        """
        Reveal the pattern the grind picked, else fall back to A5.

        The fallback matters. A grind that exhausted its budget has *not* given
        the adversary a free re-roll, and an attacker that then also declined
        to use its ordinary 2^J choice would be understated twice over.
        """
        if self._forced is not None and self._forced[0] == height:
            mix = self._forced[1]
            # Keep A5's ledger honest: this block was decided by the grind, and
            # `sim_randao_grinding.py` reads `grinds` expecting one row per
            # block whatever chose the mix.
            self.grinds.append({
                "height": height, "n_candidates": len(candidates),
                "attacked": True, "honest_success": False,
                "ground_success": True, "via": "prediction",
            })
            return mix
        return super().choose_randomness(world, height, txs, realised,
                                         candidates)
