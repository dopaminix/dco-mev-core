"""
randomness.py — Where a defence's randomness comes from, and what an adversary
can do to it.

`defense_comparison_design.md` §1 puts the randomness source on its own axis of
the design space, separate from the ordering rule. That separation is not
cosmetic. DCO, Pi^3 and MEVade all produce uniform permutations; what differs
between them is what it costs to obtain the seed and how much an adversary can
bend it. Modelling the source as a property of the *grinder* rather than of the
order function is what lets one adversary ladder run against every policy.

It is also **Gate 3** (`defense_comparison_design.md` §5) made mechanical. The
RANDAO grinder must not be run against MEVade -- their randomness is not RANDAO
and reporting a grinding result against it would misrepresent their design.
With the source as a parameter, that pairing yields a singleton candidate set
by construction: the adversary is offered nothing to grind, rather than being
trusted not to try. `bind_source` turns the remaining possibility -- a config
that pairs a policy with the wrong source -- into an error.

The sources
-----------
Each returns the set of values of R the adversary could force. A singleton
means "the adversary takes what it is given."

**randao** -- DCO. The last-revealer attack: a contiguous run of J controlled
slots ending at the randomness slot, each revealed or withheld, so `2^J`
reachable mixes forming a coset. `P[J >= j] = alpha^j`. Built in
`sim/chain.py:candidate_mixes`; this module only dispatches to it.

**commit_reveal** -- Pi^3. The seed is `sigma_i = XOR` of partial seeds
committed by the previous `n_l` leaders (`related_work.md` §2b). An adversary
holding a share of stake controls `Binomial(n_l, alpha)` of those leaders and
may withhold each opening, giving the same coset structure over its own
contributions. The difference from RANDAO is the *shape* of the exposure, not
its absence: the run need not be contiguous, but unopened commitments burn the
leader's reward, so withholding is priced where RANDAO withholding is nearly
free. Modelled as the coset; the burn is reported by the caller, not netted
off here.

**blinded_bls** -- MEVade. `R <- R XOR R_i` over per-transaction BLS signatures
revealed only at decryption, so R is unpredictable given **two non-conspiring
senders** in the block (their §IV-A-b, verbatim). Singleton, unless the
adversary sent all but one of the block's transactions -- a condition the
caller can test but which no rung of our ladder reaches.

**committee_dkg** -- BlindPerm. Threshold BLS on the view number, or the XOR of
user transaction keys; unbiasable and unpredictable under `f < n/3` (their
Lemmas 1-2). Singleton. One caveat worth carrying into the write-up rather than
into the model: their §5 notes that a committed block containing **no**
encrypted transaction has no seed at all, which hands the block producer a free
choice. Our blocks always contain swaps, so the case does not arise here.

**none** -- the baseline, and any policy with no randomness. Singleton.
"""

from sim.calibration import K_DELAY_SLOTS

#: Leaders contributing a partial seed to one Pi^3 block. Their n_l; the paper
#: reports commitment cost as ~724 * n_l bits per block (`related_work.md` §2b).
PI3_LEADERS = 8

#: Which randomness source each policy is defined over. A policy run against a
#: source it was not designed for is a modelling error, not a configuration
#: choice -- see `bind_source`.
POLICY_SOURCE = {
    "baseline": "none",
    "dco": "randao",
    "dco_xor": "randao",
    "mevade": "blinded_bls",
    "pi3": "commit_reveal",
}


def bind_source(policy: str, source: str | None = None) -> str:
    """
    The randomness source to run `policy` under. **Gate 3.**

    Passing `source` explicitly is allowed -- the design space in
    §1 of the comparison design deliberately contains cells like
    "DCO's ordering rule over MEVade's randomness", and refusing them would
    defeat the ablation. What is refused is doing it *silently*: an explicit
    argument is a deliberate cell, a default is the system as its authors
    designed it.
    """
    default = POLICY_SOURCE.get(policy)
    if source is None:
        if default is None:
            raise ValueError(
                f"policy {policy!r} has no declared randomness source; add it "
                f"to POLICY_SOURCE or pass one explicitly"
            )
        return default
    if source not in _SOURCES:
        raise ValueError(f"unknown randomness source {source!r}")
    return source


def candidate_set(source: str, chain, target_slot: int, realised: bytes,
                  k: int = K_DELAY_SLOTS, rng=None) -> list[bytes]:
    """
    Every value of R the adversary could force at `target_slot`.

    `realised` -- what would have happened -- is always in the returned list.
    Declining to grind must stay available; an adversary credited with a free
    re-roll of the honest outcome would inflate every uplift measured against
    it (`sim/agents/adversary/randao.py`).
    """
    try:
        fn = _SOURCES[source]
    except KeyError:
        raise ValueError(f"unknown randomness source {source!r}") from None
    return fn(chain, target_slot, realised, k, rng)


# ─── The sources ─────────────────────────────────────────────────────────────

def _randao(chain, target_slot, realised, k, rng):
    return chain.candidate_mixes(target_slot, k)


def _commit_reveal(chain, target_slot, realised, k, rng):
    """
    Pi^3: a coset over the openings the adversary controls among `n_l` leaders.

    Reuses the chain's own contributions as the partial seeds rather than
    drawing fresh ones, so that a run of this source is comparable with a run
    of `randao` on the same seed -- the two differ in *which* slots the
    adversary may withhold, which is the point, and not in the randomness
    feeding the simulation.
    """
    controlled = [chain.at(s).contribution
                  for s in range(max(0, target_slot - PI3_LEADERS + 1),
                                 target_slot + 1)
                  if chain.at(s).adversarial]
    if not controlled:
        return [realised]

    candidates = [realised]
    for contribution in controlled:
        candidates += [bytes(a ^ b for a, b in zip(c, contribution))
                       for c in candidates]
    return candidates


def _singleton(chain, target_slot, realised, k, rng):
    return [realised]


_SOURCES = {
    "randao": _randao,
    "commit_reveal": _commit_reveal,
    "blinded_bls": _singleton,
    "committee_dkg": _singleton,
    "none": _singleton,
}

__all__ = ["bind_source", "candidate_set", "POLICY_SOURCE", "PI3_LEADERS"]
