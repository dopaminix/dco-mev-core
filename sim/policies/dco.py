"""
dco.py — DCO ordering, delegating to the real implementation.

**This module deliberately contains no ordering logic.** It adapts the
simulator's `Tx` to the shape `dco.policy.dco_reorder` already consumes and
calls straight into `compute_ordering_key` and
`constrained_topological_sort` -- the same functions the empirical pipeline
runs, covered by `tests/test_ordering_key.py` and `tests/test_slots.py`.

The reason is validation test V7 (`simulation_design.md` §6). The simulator
must reproduce the **74.88%** disruption the broken XOR key produced against a
hash-grinding attacker, not merely the 83.33% an idealised shuffle would give.
A reimplementation here -- however careful -- would be a *second* construction,
and passing V7 would then prove only that the two agreed, not that either
matched the deployed code.

`order_dco_xor` exists for the same reason `compute_ordering_key_xor` exists in
the policy module: so the flaw can be measured rather than asserted. It is not
the construction.
"""

from dco.policy.dco_reorder import (
    compute_ordering_key,
    compute_ordering_key_xor,
    constrained_topological_sort,
)
from sim.execution import Tx


def _sorted_by(txs: list[Tx], R: bytes, key_fn) -> list[Tx]:
    """
    Shared body: derive a key per transaction, then run the constrained sort.

    The dicts built here match what `constrained_topological_sort` expects --
    'tx', 'tx_hash_bytes', 'ordering_key', 'sender', 'nonce'. It uses the full
    transaction hash as a deterministic tie-breaker, so two transactions with
    equal 128-bit keys still order deterministically.
    """
    items = [
        {
            "tx": tx,
            "tx_hash_bytes": tx.tx_hash,
            "ordering_key": key_fn(tx.tx_hash, R),
            "sender": tx.sender,
            "nonce": tx.nonce,
        }
        for tx in txs
    ]
    return constrained_topological_sort(items)


def order_dco(txs: list[Tx], R: bytes) -> list[Tx]:
    """
    DCO ordering: key = LSB_128(H(tx_hash || R)), constrained by nonce.

    Two properties this inherits from the real implementation, both of which
    the simulator's property tests re-assert (`tests/test_sim_invariants.py`):

      * the induced order is a uniformly random permutation -- **per instance**,
        not merely on average, which is the exact distinction the XOR key
        failed (`threat_model.md` §3.1.2); and
      * same-sender nonce order is preserved, at no cost to the 1/6 survival
        probability (`threat_model.md` §3.1.1).
    """
    return _sorted_by(txs, R, compute_ordering_key)


def order_dco_xor(txs: list[Tx], R: bytes) -> list[Tx]:
    """
    The unsound XOR key: LSB_128(tx_hash XOR R). **Not the construction.**

    Retained so validation test V7 can measure the flaw rather than assert it.
    XOR by a shared constant relabels the branches of a binary trie instead of
    shuffling, so for any three fixed transactions only four of the six
    orderings are reachable, and *which two are impossible is fixed by the
    hashes before R exists*. An attacker who reads the victim's hash from the
    mempool can therefore grind its own two legs into the favourable case
    **without knowing R** -- so no value of k constrains the attack.
    """
    return _sorted_by(txs, R, compute_ordering_key_xor)
