"""
sim_phase1_baseline.py — Phase 1 deliverable: does the empty world behave?

`Forward_Plan.md` Phase 1 asks for "a seeded run of 10,000 synthetic blocks
with honest traffic only, producing sane pool dynamics and zero reported
extraction." This is that run, plus the fidelity check that makes it mean
something.

The point is NOT that the numbers are impressive -- there is no adversary, so
nothing should happen. The point is that **an environment with no attacker in
it reports no attack**, and that its gross statistics match the chain it was
fitted to. Both have to hold before any adaptive result is worth reading, and
the second is the one that catches modelling errors early.

It already has. The first version of this environment put every transaction
into one of eight pools, giving ~35 swaps per pool against a real 1.27, and
reverted 40% of them. Nothing about the mechanism was wrong; the *density* was,
and only a comparison against measured chain statistics exposed it.

What is checked, and against what:

  | statistic              | source                                        |
  |------------------------|-----------------------------------------------|
  | transactions per block | block_structure_sample.json (500 blocks)      |
  | swap share             | measure_swap_density.py (40 blocks)           |
  | pools touched          | same                                          |
  | swaps per touched pool | same                                          |
  | multi-tx nonce chains  | block_structure_sample.json                   |

Plus three invariants that need no external source: pools stay near reference,
DCO violates no nonce ordering, and no transaction is reported as an attack.

Usage:
    python -m simulations.sim_phase1_baseline [N_BLOCKS] [SEED]
"""

import json
import statistics as st
import sys
import time
from collections import Counter
from pathlib import Path

from sim.calibration import (
    POOLS_TOUCHED_PER_BLOCK,
    SHARE_TXS_IN_MULTI_TX_CHAIN,
    SWAP_TX_SHARE,
    SWAPS_PER_TOUCHED_POOL,
    TXS_PER_BLOCK_MEAN,
)
from sim.world import World, WorldConfig

OUT = Path(__file__).parent.parent / "data" / "sim_phase1_baseline.json"

# Fidelity tolerances. Loose on purpose: the simulator is fitted to a 40- and a
# 500-block sample, so agreement much tighter than the sampling error of the
# targets themselves would be luck, not accuracy.
TOLERANCES = {
    "txs_per_block": 0.15,
    "swap_share": 0.25,
    "pools_touched": 0.25,
    "swaps_per_pool": 0.25,
    "multi_chain_share": 0.30,
}


def run(n_blocks: int = 10_000, seed: int = 0) -> dict:
    t0 = time.time()
    world = World(config=WorldConfig(seed=seed, n_blocks=n_blocks))
    records = world.run(adversary=None)
    elapsed = time.time() - t0

    total_txs = sum(r.n_txs for r in records)
    roles = Counter(t.role for r in records for t in r.policy_result.txs)
    n_swaps = sum(1 for r in records for t in r.policy_result.txs if t.is_swap)

    per_pool, touched = [], []
    for r in records:
        counts = Counter(t.pool_id for t in r.policy_result.txs if t.is_swap)
        if counts:
            per_pool.append(sum(counts.values()) / len(counts))
            touched.append(len(counts))

    # Share of transactions sitting in a multi-transaction sender chain --
    # the parameter deciding how much the constrained sort actually binds.
    in_chains = 0
    for r in records:
        by_sender = Counter(t.sender for t in r.policy_result.txs)
        in_chains += sum(c for c in by_sender.values() if c > 1)

    drift = [
        abs(world.pools[p].price() - world.reference_prices[p])
        / world.reference_prices[p]
        for p in world.pools
    ]
    reverts = sum(r.policy_result.n_reverted for r in records)
    violations = sum(len(r.policy_result.nonce_violations) for r in records)
    non_honest = sum(
        1 for r in records for t in r.policy_result.txs
        if t.role not in ("honest", "arb", "filler")
    )

    return {
        "config": {"n_blocks": n_blocks, "seed": seed},
        "elapsed_s": elapsed,
        "blocks_per_s": n_blocks / elapsed,
        "total_txs": total_txs,
        "roles": dict(roles),
        "fidelity": {
            "txs_per_block": (total_txs / len(records), TXS_PER_BLOCK_MEAN),
            "swap_share": (n_swaps / total_txs, SWAP_TX_SHARE),
            "pools_touched": (st.mean(touched), POOLS_TOUCHED_PER_BLOCK),
            "swaps_per_pool": (st.mean(per_pool), SWAPS_PER_TOUCHED_POOL),
            "multi_chain_share": (in_chains / total_txs,
                                  SHARE_TXS_IN_MULTI_TX_CHAIN),
        },
        "invariants": {
            "median_pool_drift": st.median(drift),
            "max_pool_drift": max(drift),
            "revert_share_of_swaps": reverts / n_swaps if n_swaps else 0.0,
            "nonce_violations": violations,
            "non_honest_txs": non_honest,
        },
    }


def report(r: dict) -> bool:
    """Print the fidelity table and invariants. Returns True if all pass."""
    print(f"\n{'=' * 72}")
    print(f"PHASE 1 BASELINE — {r['config']['n_blocks']:,} blocks, "
          f"seed {r['config']['seed']}, honest traffic only")
    print(f"{'=' * 72}")
    print(f"\n  {r['total_txs']:,} transactions in {r['elapsed_s']:.1f}s "
          f"({r['blocks_per_s']:.0f} blocks/s)")
    print(f"  roles: {r['roles']}")

    print(f"\n  {'statistic':<22}{'simulated':>12}{'chain':>12}{'error':>10}  ")
    print(f"  {'-' * 58}")
    ok = True
    for name, (sim_v, chain_v) in r["fidelity"].items():
        err = abs(sim_v - chain_v) / chain_v if chain_v else 0.0
        passed = err <= TOLERANCES[name]
        ok &= passed
        print(f"  {name:<22}{sim_v:>12.3f}{chain_v:>12.3f}{err:>9.1%}  "
              f"{'ok' if passed else 'FAIL'}")

    inv = r["invariants"]
    print(f"\n  invariants:")
    print(f"    pool drift ....... median {inv['median_pool_drift']:.4%}  "
          f"max {inv['max_pool_drift']:.4%}")
    print(f"    swap reverts ..... {inv['revert_share_of_swaps']:.2%}")
    print(f"    nonce violations . {inv['nonce_violations']}"
          f"{'  ok' if inv['nonce_violations'] == 0 else '  FAIL'}")
    print(f"    non-honest txs ... {inv['non_honest_txs']}"
          f"{'  ok' if inv['non_honest_txs'] == 0 else '  FAIL'}")

    # The two that are pass/fail rather than informational. Drift is capped
    # generously: arbitrage cannot close a gap below the fee, so some standing
    # deviation is correct behaviour rather than error.
    ok &= inv["nonce_violations"] == 0
    ok &= inv["non_honest_txs"] == 0
    ok &= inv["max_pool_drift"] < 0.10

    print(f"\n  {'ALL CHECKS PASSED' if ok else 'CHECKS FAILED'}")
    return ok


def main():
    n_blocks = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    result = run(n_blocks, seed)
    ok = report(result)

    OUT.write_text(json.dumps(result, indent=1))
    print(f"  Saved to data/{OUT.name}\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
