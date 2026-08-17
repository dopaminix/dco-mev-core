"""
measure_swap_density.py — What fraction of a block is actually DEX swaps, and
how thinly are they spread across pools?

Written for simulator calibration (`paper/simulation_design.md` §5), after a
first attempt put every simulated transaction into one of eight pools and
produced a 40% revert rate -- roughly 35 swaps per pool per block, against a
reality that turns out to be close to one.

Three numbers, and the third is the one that reshapes the model:

  * **share of transactions that are DEX swaps** -- sets how much of `n` is
    swap traffic. `n` itself is the denominator of the multi-candidate bound
    `w/n`, so it must count the whole block, not just the swaps
    (`threat_model.md` §3.1 makes exactly this correction).
  * **distinct pools touched per block** -- sets how far the traffic spreads.
  * **swap events per touched pool** -- decides whether ordering matters at
    all for a typical pool. If most pools see one swap, reordering cannot
    change their outcome, which is why `measure_ordering_impact.py` simulates
    only pools with at least two swaps.

Usage:
    python -m simulations.measure_swap_density [SAMPLE] [SEED]
"""

import json
import random
import statistics
import sys
from pathlib import Path

from data.rpc_client import w3
from dco.detection.sandwich import V2_SWAP_TOPIC, V3_SWAP_TOPIC

DATA = Path(__file__).parent.parent / "data"
OUT = DATA / "swap_density.json"
EVAL_RANGE = (25638011, 25693510)


def measure(sample: int = 40, seed: int = 1) -> dict:
    rng = random.Random(seed)
    blocks = sorted(rng.sample(range(*EVAL_RANGE), sample))

    shares, pools_per_block, swaps_per_pool = [], [], []
    failed = []

    for b in blocks:
        try:
            n_tx = w3.eth.get_block_transaction_count(b)
            logs = list(w3.eth.get_logs({
                "fromBlock": b, "toBlock": b, "topics": [V2_SWAP_TOPIC]})) + \
                list(w3.eth.get_logs({
                    "fromBlock": b, "toBlock": b, "topics": [V3_SWAP_TOPIC]}))
        except Exception as e:  # noqa: BLE001 — reported, never swallowed
            print(f"block {b}: FAILED ({e})", file=sys.stderr)
            failed.append(b)
            continue

        swap_txs = {log["transactionHash"].hex() for log in logs}
        pools = {log["address"].lower() for log in logs}
        if n_tx:
            shares.append(len(swap_txs) / n_tx)
        pools_per_block.append(len(pools))
        if pools:
            swaps_per_pool.append(len(logs) / len(pools))

    if not shares:
        raise RuntimeError("no blocks measured")

    return {
        "n_blocks": len(shares),
        "failed_blocks": failed,
        "swap_tx_share": {
            "mean": statistics.mean(shares),
            "median": statistics.median(shares),
        },
        "pools_per_block": {
            "mean": statistics.mean(pools_per_block),
            "median": statistics.median(pools_per_block),
        },
        "swaps_per_touched_pool": {
            "mean": statistics.mean(swaps_per_pool),
            "median": statistics.median(swaps_per_pool),
        },
    }


def main():
    sample = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1

    r = measure(sample, seed)
    print(f"\n{'=' * 64}\nSWAP DENSITY — {r['n_blocks']} blocks\n{'=' * 64}")
    print(f"  DEX-swap share of txs:      mean {r['swap_tx_share']['mean']:.3f}  "
          f"median {r['swap_tx_share']['median']:.3f}")
    print(f"  distinct pools per block:   mean {r['pools_per_block']['mean']:.1f}  "
          f"median {r['pools_per_block']['median']:.0f}")
    print(f"  swaps per touched pool:     mean "
          f"{r['swaps_per_touched_pool']['mean']:.2f}  "
          f"median {r['swaps_per_touched_pool']['median']:.2f}")
    if r["failed_blocks"]:
        print(f"\n  *** {len(r['failed_blocks'])} block(s) failed ***",
              file=sys.stderr)

    OUT.write_text(json.dumps(r, indent=1))
    print(f"\nSaved to data/{OUT.name}")


if __name__ == "__main__":
    main()
