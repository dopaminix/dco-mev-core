"""
baseline.py — The status quo: the ordering a builder produces today.

Transactions arrive already carrying the position their sender paid for. A
real builder orders by bundle value, and a sandwich bundle arrives privately
via MEV-Boost with its three legs already adjacent and in the right order. So
the faithful model of "no defence" is simply **the order as submitted**, with
the attacker's legs placed where the attacker wanted them.

Why this is not a cop-out. The interesting property of the baseline is not how
it sorts, it is **bundle atomicity**: today a sandwich is a risk-free bet,
because a bundle that would lose does not land at all. That property is what
`simulations/analyze_profitability.py` builds the 6x break-even shift on:

    EV_before = max(revenue - gas, 0)      (can opt out)
    EV_after  = (1/6) * revenue - gas      (cannot)

Atomicity is enforced by the *adversary* at submission time -- it decides
whether to submit at all, having seen the ordering it would get -- rather than
by the ordering function. That keeps the property where it belongs and makes
the comparison against DCO honest: DCO's cost to the attacker is precisely
that this opt-out disappears.

`simulation_design.md` §4 row X5: bundles are modelled as an atomicity
property, not as a relay protocol. The only thing the analysis uses is "a
losing bundle can opt out," which is exactly what atomicity gives.
"""

from sim.execution import Tx


def order_baseline(txs: list[Tx], R: bytes = b"") -> list[Tx]:
    """
    Identity ordering: the block as submitted.

    Nonce order is preserved by construction, since agents emit their own
    transactions in nonce order and nothing here reorders them.
    """
    return list(txs)


def order_by_gas(txs: list[Tx], R: bytes = b"") -> list[Tx]:
    """
    Descending gas price, with same-sender nonce order preserved.

    A pre-MEV-Boost model, kept for contrast rather than as the default.
    Torres et al.'s Heuristic 6 (`gas(f) > gas(v) >= gas(b)`) assumed this and
    the detector deliberately does not apply it, because post-Merge builders
    order by bundle value and sandwich bundles arrive privately -- see
    `dco/detection/sandwich.py`'s docstring. Available for the same reason that
    heuristic is documented: so a reviewer comparing against older work can see
    it was considered.
    """
    seq = {}
    for i, tx in enumerate(txs):
        seq.setdefault(tx.sender, []).append((tx.nonce, i, tx))
    for v in seq.values():
        v.sort()

    # Stable-sort senders by their first transaction's gas, then emit each
    # sender's chain in nonce order.
    heads = sorted(seq.values(), key=lambda v: (-v[0][2].gas_eth, v[0][1]))
    return [tx for chain in heads for _, _, tx in chain]
