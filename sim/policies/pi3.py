"""
pi3.py — Pi^3's bare permutation. Included because it is IDENTICAL, and that is
the result.

Alpos, Amores-Sesar, Cachin, Yeo, "Eating Sandwiches: Modular and Lightweight
Elimination of Transaction Reordering Attacks," OPODIS 2023, LIPIcs 286:12.

Their §4.1: the miner of block B_i is a leader for each of n_l following
blocks; on mining B_i it commits to n_l random partial seeds, one per future
block it helps permute. The seed for a target block is the XOR of those
contributions,

    sigma_i = sigma_{i-1,1} XOR sigma_{i-2,2} XOR ... XOR sigma_{i-n_l,n_l}

and the final permutation is `Sigma = PermFromRandBits(G(sigma_i))` for a PRG
`G`. Commitments open between tau_1 and tau_1+tau_2 blocks after B_i -- an
explicit future-block delay window directly analogous to DCO's k -- and
unopened commitments burn the leader's reward.

**Where each half of that lives here.** The seed construction is not in this
module: `sigma_i` is a *randomness source*, and it is modelled as
`commit_reveal` in `sim/randomness.py` so that the grinder's candidate set has
the right shape (a coset over the openings the adversary controls among n_l
leaders, rather than RANDAO's contiguous suffix run). What is left for the
policy is the second half only -- seed to permutation.

Why this is a global shuffle and not a keyed sort
-------------------------------------------------
`related_work.md` §2b records the difference precisely: **Pi^3 derives one seed,
runs it through a PRG, and applies a single global Fisher-Yates-style
permutation; DCO computes a per-transaction sort key and sorts.** Implementing
it the other way -- reusing DCO's key and just dropping the nonce constraint --
would be convenient and would make `pi3` and `mevade` literally the same
function, but it would also be a reimplementation of *our* construction wearing
their name, which is exactly the strawman Gate 1 exists to prevent.

So the shuffle here is written out rather than delegated to `random.shuffle`,
and this module **does not import from `mevade.py`**. They are separate systems
that happen to coincide distributionally, and a future change to one must not
silently change the other (`defense_comparison_design.md` §4.2).

The coincidence is the finding
------------------------------
DCO's keyed sort, Pi^3's PRG shuffle and MEVade's `rho(R)(B)` all produce a
**uniformly random permutation**, so all three disrupt a sandwich at the same
rate. The permutation layer is not where these designs differ. What differs is
where the randomness comes from and what it costs
(`sim/randomness.py`), whether the result is a valid block on an account-based
chain (`C11`, and it is not -- see below), and whether a second mechanism sits
on top (their chunking, `sim/transforms.py`).

`tests/test_sim_pi3.py` asserts the distributional agreement rather than
leaving it as an assertion in prose. A section that reports three identical
columns and then explains why is stronger than one that reports a single column
and asserts the rest.

Nonce ordering
--------------
Not addressed anywhere in the Pi^3 paper -- it is presented in a UTXO/Bitcoin-
oriented model, and mitigates fine-grained bias by chunking rather than by any
dependency-preserving constraint. A uniform permutation of an Ethereum block
therefore breaks same-sender nonce ordering, and
`sim/execution.check_nonce_order` reports that instead of raising so it can be
measured (`simulations/measure_nonce_violations.py`). That measurement is the
evidence behind the paper's central positioning claim, and it costs nothing now
that the harness exists.
"""

import random

from sim.execution import Tx


def _perm_from_rand_bits(n: int, seed: bytes) -> list[int]:
    """
    `PermFromRandBits(G(sigma))` -- a uniform permutation of `range(n)`.

    Written out rather than delegated to `random.shuffle` for two reasons. It
    is what their construction specifies, and it pins the algorithm against a
    future change in CPython's shuffle, which would otherwise silently alter a
    published number. The generator is seeded from the full 256 bits of the
    randomness so that no part of the seed is discarded.
    """
    prng = random.Random(int.from_bytes(seed, "big"))
    indices = list(range(n))
    for i in range(n - 1, 0, -1):
        j = prng.randrange(i + 1)
        indices[i], indices[j] = indices[j], indices[i]
    return indices


def order_pi3(txs: list[Tx], R: bytes) -> list[Tx]:
    """
    Single global permutation from one seed. **No dependency preservation.**

    Expected to produce invalid blocks on account-based chain data, at a rate
    `measure_nonce_violations.py` reports. That is the measurement, not a bug:
    on a real chain a block placing a sender's nonce 5 before its nonce 4 is
    rejected outright.
    """
    return [txs[i] for i in _perm_from_rand_bits(len(txs), R)]
