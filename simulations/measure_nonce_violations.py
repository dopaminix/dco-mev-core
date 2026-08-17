"""
measure_nonce_violations.py — D3. What an unconstrained permutation does to an
account-based block.

The paper's central positioning claim is that DCO's nonce-safety is a genuine
contribution rather than a detail, because **no competing proposal addresses
it**. As of 2026-08-12 that gap is confirmed firsthand in five papers
(`paper/defense_comparison.md` §2):

    Pi^3 (OPODIS 2023)     UTXO model; chunking, no dependency constraint
    MEVade (ICBC 2023)     Algorithm 3 ends `B <- rho(R)(B)`
    BlindPerm (OPODIS 2025) unconstrained Fisher-Yates, Alg. 1 -- and applied
                            to a full year of real Ethereum blocks in their §6
    OTT (ICBC 2024)        sorts by XOR distance to lambda, on Ethereum
    FairFlow (preprint)    never mentions nonces

Until now that claim has been an argument from their pseudocode. This script
turns it into a rate.

What is measured, and why these three numbers
---------------------------------------------
A real chain rejects a block that places a sender's nonce 5 before its nonce 4,
so the honest unit is not "how scrambled is the order" but **how often the
block is invalid**:

  * **invalid_block_rate** -- fraction of blocks containing at least one
    violation. This is the number that matters: one violation is enough for the
    block to be thrown out. Expect it to be close to 1, and if it is, say so
    plainly rather than dressing it up.
  * **violations_per_block** -- mean count. Describes severity once invalid.
  * **senders_affected** -- fraction of multi-transaction senders in the block
    whose ordering was broken. The user-facing view: whose transactions would
    have failed.

`senders_affected` is reported against the count of senders that *could* be
affected -- those with more than one transaction in the block. A sender with a
single transaction cannot have its nonce order broken, and including it in the
denominator would understate the effect by roughly the share of single-shot
senders, which is most of them.

Controls
--------
`dco` and `baseline` are run alongside and must report **exactly zero** at every
figure. DCO's constrained topological sort preserves nonce order at no cost to
the 1/6 survival probability (`threat_model.md` §3.1.1), and the baseline does
not reorder at all. A nonzero value in either is a harness bug, not a finding.

`dco` under the chunking transform is included as well, because
`defense_comparison_design.md` §4.4 hypothesises that chunking is *compatible*
with nonce-safety -- the constrained sort should keep a sender's chunks in
relative order while still spreading them. This is where that gets checked.

Usage:
    python -m simulations.measure_nonce_violations
    python -m simulations.measure_nonce_violations --quick
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from sim.agents.adversary import NaiveSandwicher
from sim.execution import check_nonce_order
from sim.rng import Rngs
from sim.world import World, WorldConfig

OUT = Path(__file__).parent.parent / "data" / "nonce_violations.json"

#: Policy, transform, chunk count. The first two are controls.
CONFIGS = [
    ("baseline", "identity", 1),
    ("dco", "identity", 1),
    ("dco", "chunk", 4),
    ("mevade", "identity", 1),
    ("pi3", "identity", 1),
]


def measure(policy: str, transform: str, chunk_m: int,
            n_blocks: int, seed: int) -> dict:
    cfg = WorldConfig(seed=seed, n_blocks=n_blocks, policy=policy,
                      transform=transform, chunk_m=chunk_m)
    world = World(cfg)
    world.run(NaiveSandwicher(rng=Rngs(seed).for_("adversary")))

    invalid = 0
    counts: list[int] = []
    affected_shares: list[float] = []

    for record in world.records:
        order = record.policy_result.txs
        violations = check_nonce_order(order)
        counts.append(len(violations))
        if violations:
            invalid += 1

        # Only senders with more than one transaction in the block are at risk;
        # a single-shot sender cannot have its nonce order broken.
        per_sender = Counter(tx.sender for tx in order)
        at_risk = {s for s, n in per_sender.items() if n > 1}
        if at_risk:
            broken = {sender for sender, _, _ in violations}
            affected_shares.append(len(broken & at_risk) / len(at_risk))

    n = len(world.records)
    return {
        "policy": policy,
        "transform": transform,
        "chunk_m": chunk_m,
        "n_blocks": n,
        "invalid_block_rate": round(invalid / n, 4),
        "violations_per_block": round(statistics.fmean(counts), 2),
        "max_violations_in_a_block": max(counts),
        "senders_affected": round(statistics.fmean(affected_shares), 4)
        if affected_shares else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_blocks = 30 if args.quick else 300

    results = [measure(p, t, m, n_blocks, seed=17) for p, t, m in CONFIGS]

    header = (f"{'policy':<10} {'transform':<10} {'invalid blocks':>15} "
              f"{'viol/block':>11} {'max':>5} {'senders hit':>12}")
    print(header)
    print("-" * len(header))
    for r in results:
        label = f"{r['transform']}" + (f" m={r['chunk_m']}"
                                       if r["chunk_m"] > 1 else "")
        print(f"{r['policy']:<10} {label:<10} {r['invalid_block_rate']:>14.1%} "
              f"{r['violations_per_block']:>11.2f} "
              f"{r['max_violations_in_a_block']:>5} "
              f"{r['senders_affected']:>11.1%}")

    for r in results:
        if r["policy"] in ("baseline", "dco"):
            assert r["invalid_block_rate"] == 0, (
                f"{r['policy']}/{r['transform']} produced an invalid block; "
                f"nonce-safety is a proven property, so this is a harness bug"
            )

    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
