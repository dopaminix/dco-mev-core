"""
mevade.py — MEVade's plain permutation, included because it BREAKS.

Piet, Nair, Subramanian, "MEVade: An MEV-Resistant Blockchain Design" (IEEE
ICBC 2023). Their Algorithm 3 ends `B <- rho(R)(B); Execute B;` -- a plain
uniform permutation of the block with no dependency preservation. They are
aware of nonces as a *field* (their randomness is seeded from
`SignBLS(Tclear.nonce, ...)`) but never treat the ordering dependency.

`paper/related_work.md` §4b records this as a genuine gap in their design
rather than an omission in presentation, and it is the same gap as Pi^3's --
which is what makes nonce-safety DCO's headline contribution rather than one of
several. Two independent account-model-targeting proposals with the same hole.

**So this policy is expected to produce invalid blocks, and that is the
result.** `sim/execution.check_nonce_order` reports violations instead of
raising precisely so this can be measured: an ordering that puts a sender's
nonce 5 before its nonce 4 would be rejected outright by a real chain.

Quantifying it is worth a line in §9.1. "Their permutation breaks nonce
ordering" is an assertion; "on calibrated mainnet block shapes it produces an
invalid block **X%** of the time, affecting **Y** transactions per block" is a
measurement, and it costs nothing to make once the harness exists.
"""

from web3 import Web3

from sim.execution import Tx


def order_mevade(txs: list[Tx], R: bytes) -> list[Tx]:
    """
    Uniform permutation with no nonce constraint.

    Keyed the same way DCO keys its sort -- H(tx_hash || R) -- so that the ONLY
    difference from `order_dco` is the absence of the constrained topological
    sort. That isolation is the point: any difference in outcome is
    attributable to nonce-safety alone, not to a different permutation source.
    """
    return sorted(
        txs,
        key=lambda tx: int.from_bytes(Web3.keccak(tx.tx_hash + R)[16:], "big"),
    )
