"""
collect_block_structure.py — Sample the sender/nonce structure of real blocks,
for calibrating the simulation environment.

Why this exists
---------------
`paper/simulation_design.md` §5.2 flags this as the one calibration input with
no adequate source on disk. The nearest thing,
`data/block_tx_metadata.json`, holds **40 blocks** and was collected by
`benchmark_overhead.py` as a timing cache — a sample size chosen for measuring
milliseconds, not for fitting a distribution.

The distribution in question is the one that decides how much DCO's
constrained topological sort actually binds. Over those 40 blocks, 93.1% of
senders send exactly one transaction and only 17.7% of transactions sit in a
multi-transaction nonce chain — so the nonce constraint is nearly inert for
most of a block. That number is load-bearing for the simulator (it sets how
often the sort's ordering differs from plain key order) and 40 blocks is too
thin to state it with confidence.

What it records, and what it deliberately does not
--------------------------------------------------
Per block: every transaction's sender and nonce, plus the block's own slot
inputs (number, timestamp). That is exactly what
`dco.policy.dco_reorder.constrained_topological_sort` consumes — sender for
grouping, nonce for ordering within a group — so a simulated block drawn from
this distribution exercises the real sort the same way a real block does.

Transaction *hashes* are deliberately NOT recorded. The simulator generates
its own, because the whole point of A4 (the hash-grinding adversary) is that
hashes are attacker-chosen; reusing historical ones would silently fix the one
input that adversary manipulates.

Sampling
--------
Blocks are drawn uniformly at random from the full combined evaluation range,
i.e. both the 800-sandwich range and the 50,000-block scan, so the fitted
distribution matches the corpus the validation gate in
`paper/simulation_design.md` §6 compares against. The seed is fixed, so the
sample is reproducible.

A useful cross-check falls out for free: restricting the sample to
25638011-25643510 should reproduce the mean of 236.1 transactions per block
that `paper/threat_model.md` §3.1 measured over all 5,500 of those blocks by a
different method (`eth_getBlockTransactionCount`). The summary prints it.

Failure handling
----------------
Per `paper/detector_validation.md` Finding 7: a block that fails to fetch must
never be indistinguishable from a block with nothing in it. Failures are
retried with exponential backoff and jitter, then counted and reported loudly
by block number. Silently dropping blocks is how a 12-worker run once reported
2 sandwiches where a sequential run found 10.

Usage:
    python -m simulations.collect_block_structure [SAMPLE] [WORKERS]
"""

import json
import os
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from data.rpc_client import w3

DATA = Path(__file__).parent.parent / "data"
OUT = DATA / "block_structure_sample.json"      # full sample, gitignored
SHAPES = DATA / "block_shapes.json"             # compact derived artifact
PROGRESS = DATA / "block_structure_progress.jsonl"

# Both evaluation ranges: the 800-sandwich set (25638011-25643510) and the
# 50,000-block scan (25643511-25693510). 55,500 blocks total.
EVAL_RANGE = (25638011, 25693510)
BACKTEST_RANGE = (25638011, 25643510)  # for the n=236.1 cross-check

DEFAULT_SAMPLE = 500
SEED = 0

MAX_RETRIES = 6
BACKOFF_BASE = 0.75


def _with_retry(fn, what: str):
    """Retry with exponential backoff and jitter. Returns None if unrecoverable."""
    for attempt in range(MAX_RETRIES):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 — reported, never swallowed
            if attempt == MAX_RETRIES - 1:
                print(f"{what}: FAILED ({e})", file=sys.stderr)
                return None
            time.sleep(BACKOFF_BASE * (2 ** attempt) * (0.5 + random.random()))
    return None


def _fetch(block_number: int) -> dict | None:
    """Sender/nonce structure of one block. None if unfetchable."""
    block = _with_retry(
        lambda: w3.eth.get_block(block_number, full_transactions=True),
        f"block {block_number}",
    )
    if block is None:
        return None
    return {
        "block_number": block["number"],
        "timestamp": block["timestamp"],
        "txs": [
            {"sender": tx["from"].lower(), "nonce": int(tx["nonce"])}
            for tx in block["transactions"]
        ],
    }


def _load_progress() -> dict[int, dict]:
    if not PROGRESS.exists():
        return {}
    done = {}
    with open(PROGRESS) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[rec["block_number"]] = rec
    return done


def collect(sample: int = DEFAULT_SAMPLE, workers: int = 1,
            flush_every: int = 20) -> tuple[list[dict], list[int]]:
    """
    Fetch `sample` random blocks' sender/nonce structure, resumably.

    Returns (records, failed_block_numbers). Failures are returned rather than
    raised so a partial sample is still usable — but the caller must report
    them, not ignore them.
    """
    rng = random.Random(SEED)
    numbers = sorted(rng.sample(range(*EVAL_RANGE), sample))

    cached = _load_progress()
    todo = [n for n in numbers if n not in cached]
    if todo:
        print(f"fetching {len(todo):,} block(s) "
              f"({len(numbers) - len(todo):,} already cached)", flush=True)
    else:
        print(f"all {len(numbers):,} blocks already cached", flush=True)

    pending: list[str] = []
    failed: list[int] = []

    def flush():
        if pending:
            with open(PROGRESS, "a") as f:
                f.write("\n".join(pending) + "\n")
                f.flush()
                os.fsync(f.fileno())
        pending.clear()

    def absorb(n: int, rec: dict | None):
        if rec is None:
            failed.append(n)
            return
        cached[n] = rec
        pending.append(json.dumps(rec))
        if len(pending) >= flush_every:
            flush()

    if workers <= 1:
        for i, n in enumerate(todo, 1):
            absorb(n, _fetch(n))
            if i % 25 == 0:
                print(f"  {i:,}/{len(todo):,}", flush=True)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for n, rec in zip(todo, ex.map(_fetch, todo)):
                absorb(n, rec)
    flush()

    return [cached[n] for n in numbers if n in cached], failed


def summarize(records: list[dict]) -> dict:
    """
    The distributions the simulator needs, plus the cross-check.

    Every figure here is a calibration constant that will be quoted in
    `sim/calibration.py`, so each is computed from the sample rather than
    carried over from prose.
    """
    tx_counts, sender_counts, chain_lengths, multi_shares = [], [], [], []
    backtest_tx_counts = []

    for rec in records:
        txs = rec["txs"]
        tx_counts.append(len(txs))
        if BACKTEST_RANGE[0] <= rec["block_number"] <= BACKTEST_RANGE[1]:
            backtest_tx_counts.append(len(txs))
        if not txs:
            continue
        per_sender = Counter(t["sender"] for t in txs)
        sender_counts.append(len(per_sender))
        chain_lengths.extend(per_sender.values())
        multi_shares.append(
            sum(1 for c in per_sender.values() if c > 1) / len(per_sender)
        )

    def pct(xs, p):
        if not xs:
            return None
        s = sorted(xs)
        return s[min(int(p * len(s)), len(s) - 1)]

    dist = Counter(chain_lengths)
    total_senders = sum(dist.values())
    total_txs = sum(chain_lengths)

    return {
        "n_blocks": len(records),
        "txs_per_block": {
            "mean": statistics.mean(tx_counts) if tx_counts else None,
            "median": statistics.median(tx_counts) if tx_counts else None,
            "p05": pct(tx_counts, 0.05), "p95": pct(tx_counts, 0.95),
            "min": min(tx_counts) if tx_counts else None,
            "max": max(tx_counts) if tx_counts else None,
        },
        "distinct_senders_per_block": {
            "mean": statistics.mean(sender_counts) if sender_counts else None,
            "median": statistics.median(sender_counts) if sender_counts else None,
        },
        # The headline calibration input: how often the nonce constraint binds.
        "nonce_chain_length_share": {
            str(k): dist[k] / total_senders for k in sorted(dist)
        },
        "max_chain_length": max(chain_lengths) if chain_lengths else None,
        "share_of_txs_in_multi_tx_chain": (
            sum(c for c in chain_lengths if c > 1) / total_txs if total_txs else None
        ),
        "mean_share_of_senders_with_multiple_txs": (
            statistics.mean(multi_shares) if multi_shares else None
        ),
        # Cross-check against threat_model.md §3.1's 236.1, measured over the
        # same range by a different RPC method.
        "backtest_range_cross_check": {
            "n_blocks": len(backtest_tx_counts),
            "mean_txs": (statistics.mean(backtest_tx_counts)
                         if backtest_tx_counts else None),
            "expected_mean": 236.1,
        },
    }


def _print(s: dict, failed: list[int]) -> None:
    print(f"\n{'=' * 72}\nBLOCK STRUCTURE — {s['n_blocks']:,} sampled blocks\n{'=' * 72}")
    t = s["txs_per_block"]
    print(f"\n  transactions/block: mean {t['mean']:.1f}  median {t['median']}  "
          f"p05 {t['p05']}  p95 {t['p95']}  max {t['max']}")
    d = s["distinct_senders_per_block"]
    print(f"  distinct senders/block: mean {d['mean']:.1f}  median {d['median']}")

    print("\n  nonce-chain lengths (share of senders):")
    for k, share in list(s["nonce_chain_length_share"].items())[:6]:
        print(f"    {k:>2} tx: {share:6.2%}")
    print(f"    max chain length: {s['max_chain_length']}")

    print(f"\n  *** share of txs inside a multi-tx nonce chain: "
          f"{s['share_of_txs_in_multi_tx_chain']:.2%} ***")
    print("      (this is what decides how often the constrained sort's output")
    print("       differs from plain ordering-key order)")

    x = s["backtest_range_cross_check"]
    if x["mean_txs"] is not None:
        delta = x["mean_txs"] - x["expected_mean"]
        print(f"\n  cross-check vs threat_model.md §3.1 over the backtest range:")
        print(f"    {x['n_blocks']:,} blocks, mean {x['mean_txs']:.1f} txs "
              f"vs {x['expected_mean']} expected  (Δ {delta:+.1f})")

    if failed:
        print(f"\n  *** {len(failed)} BLOCK(S) FAILED TO FETCH ***", file=sys.stderr)
        print(f"  {failed[:20]}{' …' if len(failed) > 20 else ''}", file=sys.stderr)
        print("  The sample is incomplete. Re-run to retry (progress is cached).",
              file=sys.stderr)


def write_shapes(records: list[dict], summary: dict) -> None:
    """
    Write the compact artifact the simulator actually consumes.

    `sim.calibration.BlockShapeSampler` uses only each block's multiset of
    nonce-chain lengths -- how many senders sent one transaction, how many sent
    two, and so on. The raw sender addresses are never read.

    Keeping them anyway costs 11 MB for 500 blocks, against roughly 400 KB for
    the shapes, and git keeps it forever. So the full sample is treated the way
    this repo already treats `block_tx_metadata.json` and the scan checkpoints
    -- regenerable, gitignored -- and this derived file is what is committed.
    Re-run the collector to rebuild the full sample if anything else is ever
    needed from it.
    """
    shapes = []
    for rec in records:
        if not rec["txs"]:
            continue
        per_sender = Counter(t["sender"] for t in rec["txs"])
        shapes.append(sorted(per_sender.values(), reverse=True))

    SHAPES.write_text(json.dumps({
        "provenance": {
            "source": "simulations/collect_block_structure.py",
            "range": list(EVAL_RANGE),
            "seed": SEED,
            "n_blocks": len(shapes),
        },
        "summary": summary,
        "shapes": shapes,
    }))


def main():
    sample = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SAMPLE
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 1

    records, failed = collect(sample, workers)
    if not records:
        print("no blocks collected", file=sys.stderr)
        sys.exit(1)

    summary = summarize(records)
    _print(summary, failed)

    with open(OUT, "w") as f:
        json.dump({"summary": summary, "blocks": records}, f)
    write_shapes(records, summary)
    print(f"\nSaved {len(records):,} blocks to data/{OUT.name}")
    print(f"Saved shapes (the committed artifact) to data/{SHAPES.name}")


if __name__ == "__main__":
    main()
