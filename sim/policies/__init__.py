"""
policies — pluggable block-ordering rules.

Every policy has the same signature:

    order(txs: list[Tx], R: bytes) -> list[Tx]

taking the block's transaction *set* and the randomness, and returning a
permutation. `R` is ignored by deterministic policies; it is in the signature
so the runner can treat them uniformly.

The point of the layer is `simulation_design.md` Q5: DCO, Pi^3 and MEVade can
be run against the *same* adversary in the *same* environment, which turns
§9.1's prose comparison into a table. Today the paper has to concede that
"84% is against attacks as executed, <1% is against a modelled adversary" --
two numbers that answer different questions. Under one harness they answer the
same one.
"""

from sim.policies.baseline import order_baseline
from sim.policies.dco import order_dco, order_dco_xor
from sim.policies.mevade import order_mevade
from sim.policies.pi3 import order_pi3

REGISTRY = {
    "baseline": order_baseline,
    "dco": order_dco,
    "dco_xor": order_dco_xor,
    "mevade": order_mevade,
    "pi3": order_pi3,
}

__all__ = ["order_baseline", "order_dco", "order_dco_xor", "order_mevade",
           "order_pi3", "REGISTRY"]
