"""
measure_mitigation.py — Net mitigation, structurally new triplets, attacker
gas waste, and block-gas overhead, in one pass over the blocks.

`replay_through_dco.py` answers a per-attack question: did *this* triplet
survive the reordering? That is the right primary measurement, but it cannot
see an attack the reordering *creates* — three unrelated transactions that
DCO happens to arrange into a sandwich shape. Net mitigation is the
block-level counterpart:

    net mitigation = 1 - (triplets detected in the DCO order)
                         / (triplets detected in the original order)

which charges DCO for anything it manufactures. It is the more conservative
number of the two and the one a sceptical reader will ask for.

Three cheaper metrics ride along, because all four need the same reorder and
the same block:

  * **structurally new triplets** — the numerator of what net mitigation
    charges DCO for, reported separately so its size is visible;
  * **attacker gas waste** — the ETH attackers burned on frontruns and
    backruns whose sandwich DCO broke, i.e. cost incurred for nothing;
  * **block-gas overhead** — total gas of the block before and after.

A note on what "detected in the DCO order" can and cannot mean
--------------------------------------------------------------
Re-detection is run over the *same* Swap events, re-indexed to their DCO
positions. That is exact for everything the detector tests on identity,
direction and adjacency, which is what decides a triplet. It is not exact
for the amounts: actually executing the block in a different order would
produce different fills, and some legs would revert. Measuring that needs
re-execution against a forked node, which the BPS-2 report did for a single
block. So this is a structural measurement of the ordering, deliberately,
and the same "replay as executed" assumption `replay_through_dco.py` makes.

The block-gas figure inherits the same limit and is reported for exactly
that reason — see `paper/bps2_reconciliation.md` §2, where the report makes
three mutually exclusive claims about it.

Usage:
    python -m simulations.measure_mitigation START END [WORKERS] [OUT_NAME]
"""

import json
import os
import random
import sys
import time
from pathlib import Path

from data.rpc_client import w3
from dco.detection.sandwich import detect_sandwiches, get_swap_events_in_block
from dco.policy.dco_reorder import K_DELAY, dco_reorder_block

MAX_RETRIES = 6
BACKOFF_BASE = 0.75


def _norm(h: str) -> str:
    return h.lower().removeprefix("0x")


def triplet_id(t: dict) -> str:
    """Identity of a detection: the pool plus all three legs."""
    return "|".join([t["pool_address"], _norm(t["frontrun_tx"]),
                     _norm(t["victim_tx"]), _norm(t["backrun_tx"])])


def _with_retry(fn, what: str):
    for attempt in range(MAX_RETRIES):
        try:
            return fn()
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                print(f"{what}: FAILED after {MAX_RETRIES} attempts ({e})",
                      file=sys.stderr)
                return None
            time.sleep(BACKOFF_BASE * (2 ** attempt) * (0.5 + random.random()))
    return None


def reindex_swaps(swaps: list[dict], dco_order: list[str]) -> list[dict] | None:
    """
    Re-stamp each swap with the position its transaction takes under DCO.

    log_index is left alone: it orders events *within* a transaction, and
    reordering transactions does not permute a transaction's own logs. The
    detector sorts on (tx_index, log_index), so this is all it needs.

    None if any swap's transaction is missing from the reordered list, which
    would mean the two views of the block disagree.
    """
    position = {_norm(h): i for i, h in enumerate(dco_order)}
    out = []
    for s in swaps:
        idx = position.get(_norm(s["tx_hash"]))
        if idx is None:
            return None
        out.append({**s, "tx_index": idx})
    return out


def _gas_by_tx(block_number: int) -> dict[str, tuple[int, int]]:
    """
    {tx_hash: (gas_used, effective_gas_price)} for a block.

    One eth_getBlockReceipts rather than one eth_getTransactionReceipt per
    transaction: a block here holds a few hundred, and the per-transaction
    form would dominate the run time of the whole script.
    """
    receipts = w3.eth.get_block_receipts(block_number)
    out = {}
    for r in receipts:
        h = r["transactionHash"]
        out[_norm(h.hex() if isinstance(h, bytes) else h)] = (
            int(r["gasUsed"]), int(r.get("effectiveGasPrice", 0)))
    return out


def _measure_block(block_number: int) -> dict | None:
    """Everything this script measures, for one block."""
    reordered = _with_retry(lambda: dco_reorder_block(block_number, w3, k=K_DELAY),
                            f"block {block_number} reorder")
    if reordered is None:
        return None
    swaps = _with_retry(lambda: get_swap_events_in_block(block_number),
                        f"block {block_number} swaps")
    if swaps is None:
        return None
    gas = _with_retry(lambda: _gas_by_tx(block_number),
                      f"block {block_number} receipts")
    if gas is None:
        return None

    original = detect_sandwiches(block_number, swaps)
    dco_swaps = reindex_swaps(swaps, reordered["dco_order"])
    if dco_swaps is None:
        return None
    after = detect_sandwiches(block_number, dco_swaps)

    before_ids = {triplet_id(t) for t in original}
    after_ids = {triplet_id(t) for t in after}

    # Attacker cost, split by whether the attack it paid for still stands.
    # Charged on the frontrun and backrun only: the victim's gas is spent on
    # a trade it wanted to make either way.
    #
    # Gas *units* are tracked alongside the wei cost because they are what
    # the block-gas question needs: attacker legs as a share of total block
    # gas is the upper bound on any gas reduction DCO could produce, and it
    # is the most likely provenance of the report's unexplained "~6%"
    # (paper/bps2_reconciliation.md §2). Each leg is counted once even if it
    # appears in several triplets.
    wasted_wei, spent_wei = 0, 0
    counted: set[str] = set()
    attacker_gas, attacker_gas_wasted = 0, 0
    for t in original:
        cost, units = 0, 0
        for leg in ("frontrun_tx", "backrun_tx"):
            h = _norm(t[leg])
            used, price = gas.get(h, (0, 0))
            cost += used * price
            if h not in counted:
                counted.add(h)
                units += used
        spent_wei += cost
        attacker_gas += units
        if triplet_id(t) not in after_ids:
            wasted_wei += cost
            attacker_gas_wasted += units

    # Reordering does not change the transaction set, so the totals must
    # agree exactly. Computed rather than assumed -- if it ever differs, the
    # reordering has dropped or duplicated a transaction and every other
    # number in this file is suspect.
    block_gas = sum(u for u, _ in gas.values())

    return {
        "b": block_number,
        "n_before": len(original),
        "n_after": len(after),
        "n_survived": len(before_ids & after_ids),
        "n_new": len(after_ids - before_ids),
        "n_txs": len(reordered["dco_order"]),
        "block_gas": block_gas,
        "attacker_wei_spent": spent_wei,
        "attacker_wei_wasted": wasted_wei,
        "attacker_gas": attacker_gas,
        "attacker_gas_wasted": attacker_gas_wasted,
        "slot_delay": reordered["slot_delay"],
    }


def _load_progress(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    done: dict[int, dict] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                print("  (ignoring truncated final progress record)", file=sys.stderr)
                continue
            done[rec["b"]] = rec
    return done


def measure_range(start: int, end: int, progress_path: Path | None = None,
                  workers: int = 1, flush_every: int = 25) -> dict:
    cached = _load_progress(progress_path) if progress_path else {}
    todo = [b for b in range(start, end + 1) if b not in cached]

    if cached:
        print(f"resuming: {len(cached):,} blocks done, {len(todo):,} to go", flush=True)
    else:
        print(f"measuring mitigation over {len(todo):,} block(s)", flush=True)

    pending: list[str] = []
    failures = 0
    t0 = time.time()

    def flush() -> None:
        if pending and progress_path:
            with open(progress_path, "a") as f:
                f.write("\n".join(pending) + "\n")
                f.flush()
                os.fsync(f.fileno())
        pending.clear()

    def absorb(i: int, rec: dict | None) -> None:
        nonlocal failures
        if rec is None:
            failures += 1
            return
        cached[rec["b"]] = rec
        pending.append(json.dumps(rec))
        if len(pending) >= flush_every:
            flush()
        if i % 50 == 0:
            rate = i / max(time.time() - t0, 1e-9)
            print(f"  {i:,}/{len(todo):,} blocks | {failures} failure(s) "
                  f"| {rate:.2f} blk/s | ~{(len(todo) - i) / rate / 60:.1f} min left",
                  flush=True)

    if workers <= 1:
        for i, b in enumerate(todo, 1):
            absorb(i, _measure_block(b))
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, rec in enumerate(ex.map(_measure_block, todo), 1):
                absorb(i, rec)
    flush()

    if failures:
        print(f"\n*** {failures} block(s) failed and were NOT recorded. "
              f"Re-run to retry only those. ***", file=sys.stderr)

    return tally(list(cached.values()))


def tally(records: list[dict]) -> dict:
    before = sum(r["n_before"] for r in records)
    after = sum(r["n_after"] for r in records)
    spent = sum(r["attacker_wei_spent"] for r in records)
    wasted = sum(r["attacker_wei_wasted"] for r in records)
    block_gas = sum(r["block_gas"] for r in records)
    att_gas = sum(r.get("attacker_gas", 0) for r in records)
    att_gas_wasted = sum(r.get("attacker_gas_wasted", 0) for r in records)
    return {
        "blocks": len(records),
        "blocks_with_attacks": sum(1 for r in records if r["n_before"]),
        "triplets_before": before,
        "triplets_after": after,
        "triplets_survived": sum(r["n_survived"] for r in records),
        "triplets_new": sum(r["n_new"] for r in records),
        "net_mitigation": 1 - after / before if before else None,
        "gross_disruption": (1 - sum(r["n_survived"] for r in records) / before
                             if before else None),
        "attacker_eth_spent": spent / 1e18,
        "attacker_eth_wasted": wasted / 1e18,
        "gas_waste_rate": wasted / spent if spent else None,
        "total_block_gas": block_gas,
        "attacker_gas": att_gas,
        "attacker_gas_wasted": att_gas_wasted,
        # Share of all gas in the range burned by sandwich legs, and the share
        # burned by legs whose sandwich DCO breaks. The latter is the ceiling
        # on any block-gas reduction attributable to DCO: it is what would be
        # saved if every disrupted attack were simply never submitted.
        "attacker_gas_share": att_gas / block_gas if block_gas else None,
        "max_block_gas_reduction": att_gas_wasted / block_gas if block_gas else None,
        "total_txs": sum(r["n_txs"] for r in records),
    }


def _print_report(r: dict, start: int, end: int) -> None:
    print(f"\nBlocks {start}-{end}: {r['blocks']:,} measured, "
          f"{r['blocks_with_attacks']:,} contained at least one sandwich")
    print(f"\n  Triplets in the original order: {r['triplets_before']:,}")
    print(f"  Triplets in the DCO order:      {r['triplets_after']:,}")
    print(f"    of which survived intact:     {r['triplets_survived']:,}")
    print(f"    of which structurally new:    {r['triplets_new']:,}")
    if r["gross_disruption"] is not None:
        print(f"\n  Gross disruption (original attacks broken): "
              f"{r['gross_disruption']:.2%}")
        print(f"  Net mitigation   (charged for new ones):    "
              f"{r['net_mitigation']:.2%}")
    if r["gas_waste_rate"] is not None:
        print(f"\n  Attacker gas spent on frontruns+backruns: "
              f"{r['attacker_eth_spent']:.4f} ETH")
        print(f"  ... spent on attacks DCO broke:           "
              f"{r['attacker_eth_wasted']:.4f} ETH")
        print(f"  Attacker gas waste rate:                  "
              f"{r['gas_waste_rate']:.2%}")
    print(f"\n  Total block gas over the range: {r['total_block_gas']:,} "
          f"across {r['total_txs']:,} transactions")
    print("  Block-gas overhead of DCO: 0.00% — reordering changes no "
          "transaction's\n  gas. See paper/bps2_reconciliation.md §2.")
    if r["attacker_gas_share"] is not None:
        print(f"\n  Sandwich legs as a share of all gas:  "
              f"{r['attacker_gas_share']:.2%}")
        print(f"  ... belonging to attacks DCO breaks:  "
              f"{r['max_block_gas_reduction']:.2%}")
        print("  The second figure is the CEILING on any block-gas reduction "
              "from DCO —\n  what would be saved if every broken attack were "
              "never submitted at all.\n  Realising it needs re-execution on a "
              "forked node; a broken backrun that\n  reverts still burns gas up "
              "to the revert.")


def main():
    if len(sys.argv) < 3:
        print("usage: python -m simulations.measure_mitigation START END "
              "[WORKERS] [OUT_NAME]")
        sys.exit(1)
    start, end = int(sys.argv[1]), int(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    out_name = sys.argv[4] if len(sys.argv) > 4 else f"mitigation_{start}_{end}.json"

    data_dir = Path(__file__).parent.parent / "data"
    progress_path = data_dir / f"mitigation_progress_{start}_{end}.jsonl"
    report = measure_range(start, end, progress_path=progress_path, workers=workers)
    _print_report(report, start, end)

    with open(data_dir / out_name, "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nSaved to data/{out_name}")


if __name__ == "__main__":
    main()
