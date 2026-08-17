"""
measure_slippage.py — Measure how much victim slippage DCO gives back.

For every detected sandwich: reconstruct the pool state just before the
frontrun, replay the original ordering to validate the model against the
chain, then compare the victim's output under three orderings — victim
alone (no attack), the ordering that actually happened, and the ordering
DCO produces. The gap between the last two, summed over the dataset, is
what DCO saves users.

This is the economic half of the evaluation, and unlike attacker profit it
needs no flow attribution, so it is untouched by the profit-formula defect
in `paper/detector_validation.md` Finding 8. See `dco/detection/slippage.py`
for the definitions and `dco/detection/pool_state.py` for the pool models.

Resumable in the same way as the other long jobs here: one JSONL line per
block, re-running skips whatever is already recorded.

Usage:
    python -m simulations.measure_slippage [dataset.json] [workers]
"""

import json
import os
import random
import sys
import time
from pathlib import Path

from data.rpc_client import w3
from dco.detection.pool_state import pool_state_before, pool_tokens
from dco.detection.slippage import aggregate, dco_order_of, victim_slippage
from dco.policy.dco_reorder import K_DELAY, dco_reorder_block

MAX_RETRIES = 6
BACKOFF_BASE = 0.75


def _key(s: dict) -> str:
    """Same identity as replay_through_dco._key -- frontrun_tx is not unique."""
    return f"{s['pool_address']}|{s['frontrun_tx']}"


def _with_retry(fn, what: str):
    """Run `fn` with exponential backoff. None if it never succeeds."""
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


def _measure_block(item: tuple[int, list[dict]]) -> tuple[int, dict | None]:
    """
    Measure every sandwich in one block. Returns (block, {key: record}).

    A None return means the block's DCO reordering could not be fetched and
    the block should be retried, so it is not checkpointed. A None *record*
    inside the dict is permanent -- the pool state was unavailable or the
    simulated swap was not realizable -- and is recorded so it is not retried
    forever.
    """
    block_number, group = item
    result = _with_retry(
        lambda: dco_reorder_block(block_number, w3, k=K_DELAY),
        f"block {block_number} reorder",
    )
    if result is None:
        return block_number, None

    records: dict[str, dict | None] = {}
    for s in group:
        order = dco_order_of(s, result["dco_order"])
        if order is None:
            records[_key(s)] = None       # leg missing from the reordered block
            continue

        state = _with_retry(
            lambda s=s: pool_state_before(
                s["pool_address"], s["pool_version"], s["block_number"],
                s["frontrun_tx_index"],
            ),
            f"block {block_number} pool {s['pool_address']} state",
        )
        if state is None:
            records[_key(s)] = None
            continue

        tokens = _with_retry(lambda s=s: pool_tokens(s["pool_address"]),
                             f"pool {s['pool_address']} tokens")
        if tokens is None:
            records[_key(s)] = None
            continue

        try:
            rec = victim_slippage(s, state, order, tokens[0], tokens[1])
        except ValueError as e:
            # A simulated leg that drains the pool, or a degenerate V3 state.
            # Real and permanent for this detection; record the reason.
            records[_key(s)] = {"error": str(e), "trusted": False,
                                "dco_order": "".join(order)}
            continue
        rec["slot_delay"] = result["slot_delay"]
        records[_key(s)] = rec

    return block_number, records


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
            done[rec["b"]] = rec["r"]
    return done


def measure(sandwiches: list[dict], progress_path: Path | None = None,
            workers: int = 1, flush_every: int = 25) -> tuple[list[dict], dict]:
    by_block: dict[int, list[dict]] = {}
    for s in sandwiches:
        by_block.setdefault(s["block_number"], []).append(s)

    cached = _load_progress(progress_path) if progress_path else {}
    todo = [(b, g) for b, g in sorted(by_block.items()) if b not in cached]

    if cached:
        print(f"resuming: {len(cached):,}/{len(by_block):,} blocks already "
              f"measured, {len(todo):,} to go", flush=True)
    else:
        print(f"measuring slippage for {len(sandwiches):,} sandwich(es) across "
              f"{len(by_block):,} block(s)", flush=True)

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

    def absorb(i: int, block: int, rec: dict | None) -> None:
        nonlocal failures
        if rec is None:
            failures += 1
            return
        cached[block] = rec
        pending.append(json.dumps({"b": block, "r": rec}))
        if len(pending) >= flush_every:
            flush()
        if i % 100 == 0:
            rate = i / max(time.time() - t0, 1e-9)
            print(f"  {i:,}/{len(todo):,} blocks | {failures} failure(s) "
                  f"| {rate:.2f} blk/s | ~{(len(todo) - i) / rate / 60:.1f} min left",
                  flush=True)

    if workers <= 1:
        for i, item in enumerate(todo, 1):
            b, rec = _measure_block(item)
            absorb(i, b, rec)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, (b, rec) in enumerate(ex.map(_measure_block, todo), 1):
                absorb(i, b, rec)
    flush()

    if failures:
        print(f"\n*** {failures} block(s) failed and were NOT recorded. "
              f"Re-run to retry only those. ***", file=sys.stderr)

    # Re-attach each record to its sandwich so downstream analysis has both.
    records = []
    unmeasured = 0
    for s in sandwiches:
        rec = (cached.get(s["block_number"]) or {}).get(_key(s))
        if rec is None:
            unmeasured += 1
            continue
        records.append({**rec, "block_number": s["block_number"],
                        "pool_address": s["pool_address"],
                        "frontrun_tx": s["frontrun_tx"],
                        "victim_tx": s["victim_tx"]})

    report = aggregate(records)
    report["unmeasured"] = unmeasured
    return records, report


def _print_report(r: dict) -> None:
    print(f"\nSlippage measured for {r['n_records']:,} sandwich(es) "
          f"({r['unmeasured']:,} unmeasured)")
    untrusted = r["n_records"] - r["n_trusted"]
    print(f"  Simulation reproduced the chain: {r['n_trusted']:,} "
          f"({r['n_trusted'] / r['n_records']:.1%})" if r["n_records"] else "")
    print(f"  Excluded as untrusted:           {untrusted:,}")
    print(f"  ETH-denominated (WETH pair):     {r['n_weth_denominated']:,}")

    if r["slippage_reduction"] is not None:
        print(f"\n  Victim slippage inflicted:  {r['victim_slippage_eth']:.4f} ETH")
        print(f"  Remaining under DCO:        {r['residual_slippage_eth']:.4f} ETH")
        print(f"  Saved by DCO:               {r['slippage_saved_eth']:.4f} ETH")
        print(f"  Slippage reduction:         {r['slippage_reduction']:.1%}")
        # Victims that DCO leaves better off than trading unattacked, because
        # the attacker's backrun lands ahead of them. Credited as zero harm,
        # not as a gain -- see aggregate()'s docstring.
        print(f"\n  Victims left better than baseline: "
              f"{r['n_victim_better_than_baseline']:,} "
              f"(counted as zero harm, not as savings)")
        print(f"  Uncapped reduction if credited:    "
              f"{r['slippage_reduction_signed']:.1%}")

    if r["mean_victim_slippage_pct"] is not None:
        # Dropped as a result by `metrics.md` §0: it is the reduction above
        # in different units, and quoting both reads as two findings where
        # there is one. Kept in the output as a sanity check that the two
        # agree, and labelled so it is not lifted into a results table.
        print(f"\n  [not a result — same fact as the reduction above, in "
              f"other units]")
        print(f"  Weighted mean victim slippage: "
              f"{r['mean_victim_slippage_pct']:.3%} of clean output")
        print(f"  ... remaining under DCO:       "
              f"{r['mean_residual_slippage_pct']:.3%}")

    print("\nBy pool version:")
    for v, g in sorted(r["by_version"].items()):
        red = f"{g['reduction']:.1%}" if g["reduction"] is not None else "n/a"
        print(f"  {v:>4}: {g['n']:>5} attacks, {g['slippage_eth']:>10.4f} ETH "
              f"inflicted, {red} reduced")

    print("\nBy DCO ordering of (f)rontrun, (v)ictim, (b)ackrun:")
    for o, g in sorted(r["by_dco_order"].items(), key=lambda kv: -kv[1]["n"]):
        note = "  <-- sandwich intact" if o == "fvb" else ""
        red = f"{g['reduction']:>7.1%}" if g["reduction"] is not None else "    n/a"
        print(f"  {o}: {g['n']:>5} attacks, {g['slippage_eth']:>10.4f} ETH "
              f"inflicted, {red} reduced{note}")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "mev_blocks_corrected.json"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    data_path = Path(__file__).parent.parent / "data" / name
    if not data_path.exists():
        print(f"{data_path} not found — run collect_sandwiches.py first")
        sys.exit(1)

    with open(data_path) as f:
        sandwiches = json.load(f)
    if not sandwiches:
        print("no sandwiches in dataset")
        sys.exit(0)

    stem = Path(name).stem
    progress_path = Path(__file__).parent.parent / "data" / f"slippage_progress_{stem}.jsonl"
    records, report = measure(sandwiches, progress_path=progress_path, workers=workers)
    _print_report(report)

    out_path = Path(__file__).parent.parent / "data" / f"slippage_{stem}.json"
    with open(out_path, "w") as f:
        json.dump({"summary": report, "records": records}, f, indent=1)
    print(f"\nSaved to {out_path.relative_to(Path(__file__).parent.parent)}")


if __name__ == "__main__":
    main()
