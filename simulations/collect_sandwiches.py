"""
collect_sandwiches.py — Scan a range of blocks for sandwich attacks, compute
per-attack profit, and save the results to data/mev_blocks.json.

This is the data-collection half of DCO's empirical evaluation (see
paper/related_work.md §2c): pull a real sandwich-profit distribution
directly from chain, modeled on Alpos et al.'s (OPODIS 2023) Eigenphi-
based methodology but sourced directly via RPC instead of a third-party
dashboard. Results are later replayed through dco_reorder_block by
replay_through_dco.py.

Usage:
    python -m simulations.collect_sandwiches START_BLOCK END_BLOCK
"""

import json
import os
import random
import time
import sys
from pathlib import Path

from data.rpc_client import w3
from dco.detection.sandwich import detect_sandwiches, get_swap_events_in_block

WETH = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"

# Minimal ABI: both Uniswap V2 pairs and V3 pools expose token0()/token1().
_POOL_TOKENS_ABI = [
    {"name": "token0", "outputs": [{"type": "address"}], "inputs": [],
     "stateMutability": "view", "type": "function"},
    {"name": "token1", "outputs": [{"type": "address"}], "inputs": [],
     "stateMutability": "view", "type": "function"},
]

_pool_token_cache: dict[str, tuple[str, str]] = {}


def _pool_tokens(pool_address: str) -> tuple[str, str] | None:
    """token0, token1 addresses for a pool, cached. None on failure
    (e.g. a non-standard pool contract)."""
    if pool_address in _pool_token_cache:
        return _pool_token_cache[pool_address]
    try:
        c = w3.eth.contract(address=w3.to_checksum_address(pool_address), abi=_POOL_TOKENS_ABI)
        t0 = c.functions.token0().call().lower()
        t1 = c.functions.token1().call().lower()
    except Exception:
        return None
    _pool_token_cache[pool_address] = (t0, t1)
    return (t0, t1)


def _profit(triplet: dict) -> dict:
    """
    Attacker profit, in the smallest unit of the frontrun's input token.

    frontrun sells amount_in of token A for token B; backrun (opposite
    direction) sells token B back for token A. Profit = backrun_amount_out
    - frontrun_amount_in, both denominated in token A. Ignores gas cost
    (a real USD-normalized figure would need gas price at time of tx too
    — noted as a limitation, see paper/related_work.md §2c).

    This formula silently breaks when the frontrun or backrun tx is part
    of a multi-hop route touching more than one pool: the amount read off
    THIS pool's Swap event is then an intermediate hop value, not what the
    attacker actually started/ended with (see paper/detector_validation.md
    "Finding 3"). We don't have full call-trace/Transfer-log tracing
    (mev-inspect-py's tokenflow.py approach) wired up yet, so instead we
    apply Qin, Zhou, Gervais's cheaper sandwich-detection Heuristic 5
    (IEEE S&P 2022, "Quantifying Blockchain Extractable Value"): a clean,
    uncontaminated sandwich should have backrun_amount_in approximately
    equal to frontrun_amount_out (the attacker sells back ~what they
    bought). We report where each triplet falls on their same two-tier
    scale (~80.4% "perfect" / ~19.6% "within 10%" in their much larger
    dataset) as a data-quality flag, not a silent filter -- callers decide
    whether to include "imperfect" triplets in profit statistics.
    """
    profit_raw = triplet["backrun_amount_out"] - triplet["frontrun_amount_in"]

    tokens = _pool_tokens(triplet["pool_address"])
    profit_is_weth = False
    if tokens is not None:
        t0, t1 = tokens
        # frontrun_direction "0to1" -> input token is token0; "1to0" -> token1
        profit_token = t0 if triplet["frontrun_direction"] == "0to1" else t1
        profit_is_weth = profit_token == WETH

    frontrun_out = triplet["frontrun_amount_out"]
    amount_match_ratio = triplet["backrun_amount_in"] / frontrun_out if frontrun_out else None
    is_perfect = amount_match_ratio is not None and abs(amount_match_ratio - 1) < 0.001
    is_within_10pct = amount_match_ratio is not None and 0.9 <= amount_match_ratio <= 1.1

    return {
        "profit_raw": profit_raw,
        "profit_is_weth": profit_is_weth,
        "amount_match_ratio": amount_match_ratio,
        "is_perfect": is_perfect,
        "is_within_10pct": is_within_10pct,
    }


MAX_RETRIES = 6
BACKOFF_BASE = 0.75  # seconds; doubles per attempt, with jitter


def _scan_block(block_number: int) -> tuple[list[dict], bool]:
    """
    Detect and price sandwiches in one block.

    Returns (triplets, ok). ok is False if the block could not be fetched
    after MAX_RETRIES -- the caller MUST surface that, because a skipped
    block is silently missing data, not an empty block.

    An earlier version caught the exception, printed to stderr and returned
    []. That made rate limiting indistinguishable from "no sandwiches here":
    a 12-worker run against a rate-limited endpoint dropped 35 of 50 blocks
    and reported 2 sandwiches where a sequential run found 10, with no
    non-zero exit status and nothing in the saved output to indicate it.
    Any scan is now retried with exponential backoff, and unrecoverable
    failures are counted and reported.
    """
    for attempt in range(MAX_RETRIES):
        try:
            swaps = get_swap_events_in_block(block_number)
            break
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                print(f"block {block_number}: FAILED after {MAX_RETRIES} attempts "
                      f"({e})", file=sys.stderr)
                return [], False
            time.sleep(BACKOFF_BASE * (2 ** attempt) * (0.5 + random.random()))

    if len(swaps) < 3:
        return [], True
    triplets = detect_sandwiches(block_number, swaps)
    for t in triplets:
        t.update(_profit(t))
    return triplets, True


def _load_progress(path: Path) -> tuple[set[int], list[dict]]:
    """
    Blocks already scanned, and the triplets found in them.

    Keyed by block so a block recorded more than once contributes its
    triplets ONCE. An earlier version extended a flat list, which
    double-counted whenever the file held duplicates -- and it does hold
    them whenever two scans of the same range overlap, since both append
    to the same progress file. Observed in practice: a second scan started
    while the first was still running left 3,719 duplicated blocks worth
    433 double-counted sandwiches, which would have inflated the dataset
    silently. Deduplicating on load makes the file safe to append to from
    any number of runs; last record for a block wins, and since scanning a
    block is deterministic, they agree anyway.
    """
    if not path.exists():
        return set(), []
    by_block: dict[int, list[dict]] = {}
    truncated = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # A crash mid-write can leave a truncated line. Everything
                # else in the file is still good; drop just that record.
                truncated += 1
                continue
            by_block[rec["b"]] = rec["t"]
    if truncated:
        print(f"  (ignored {truncated} truncated progress record(s))", file=sys.stderr)
    found = [t for b in sorted(by_block) for t in by_block[b]]
    return set(by_block), found


def scan_range_resumable(start_block: int, end_block: int, workers: int = 1,
                         progress_path: Path | None = None,
                         flush_every: int = 25) -> list[dict]:
    """
    scan_range with crash-resume, for long runs.

    A full-range scan is measured at ~1.8 s/block and the endpoint
    rate-limits, so a 50,000-block scan is roughly a day of wall-clock. A
    process that dies at hour 20 and loses everything is not an acceptable
    failure mode, so every completed block is appended to a JSONL progress
    file as it finishes. Re-running the identical command skips whatever
    is already recorded and continues.

    One line per SCANNED BLOCK, not per sandwich -- a block with no
    sandwiches must still be recorded, otherwise resume cannot distinguish
    "already done, found nothing" from "not reached yet" and would rescan
    the ~87% of blocks that contain nothing.

    Blocks that exhaust their retries are deliberately NOT recorded, so a
    resume run retries them. Check the final warning for any that persist.
    """
    if progress_path is None:
        progress_path = (Path(__file__).parent.parent / "data" /
                         f"scan_progress_{start_block}_{end_block}.jsonl")

    done, results = _load_progress(progress_path)
    todo = [b for b in range(start_block, end_block + 1) if b not in done]
    total = end_block - start_block + 1

    if done:
        print(f"resuming: {len(done):,}/{total:,} blocks already scanned, "
              f"{len(results):,} sandwich(es) recovered, {len(todo):,} to go",
              flush=True)
    else:
        print(f"starting fresh: {total:,} blocks, progress -> {progress_path.name}",
              flush=True)

    failed: list[int] = []
    pending: list[str] = []
    t0 = time.time()

    def record(b: int, triplets: list[dict], ok: bool) -> None:
        if not ok:
            failed.append(b)
            return
        results.extend(triplets)
        pending.append(json.dumps({"b": b, "t": triplets}))
        if len(pending) >= flush_every:
            with open(progress_path, "a") as f:
                f.write("\n".join(pending) + "\n")
                f.flush()
                os.fsync(f.fileno())
            pending.clear()

    def report(i: int) -> None:
        if i % 500:
            return
        rate = i / max(time.time() - t0, 1e-9)
        left = (len(todo) - i) / rate if rate else 0
        print(f"  {i:,}/{len(todo):,} blocks | {len(results):,} sandwich(es) | "
              f"{len(failed)} failed | {rate:.2f} blk/s | "
              f"~{left / 3600:.1f}h remaining", flush=True)

    if workers <= 1:
        for i, b in enumerate(todo, 1):
            t, ok = _scan_block(b)
            record(b, t, ok)
            report(i)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, (b, (t, ok)) in enumerate(zip(todo, ex.map(_scan_block, todo)), 1):
                record(b, t, ok)
                report(i)

    if pending:
        with open(progress_path, "a") as f:
            f.write("\n".join(pending) + "\n")
            f.flush()
            os.fsync(f.fileno())

    results.sort(key=lambda t: (t["block_number"], t["frontrun_tx_index"]))

    if failed:
        print(f"\n*** {len(failed)} block(s) failed after retries and were NOT "
              f"recorded. Re-run the same command to retry only those. ***",
              file=sys.stderr)
        print(f"    {failed[:20]}{' ...' if len(failed) > 20 else ''}",
              file=sys.stderr)
    else:
        print(f"\nall {total:,} blocks scanned, {len(results):,} sandwich(es)")

    return results


def scan_range(start_block: int, end_block: int, workers: int = 1) -> list[dict]:
    """
    Scan [start_block, end_block] inclusive.

    workers > 1 fans out across blocks. Detection itself is untouched --
    each block is still scanned exactly as before, and blocks are
    independent -- so this only changes wall-clock, not results. Output is
    sorted by (block, frontrun index) so a run is byte-identical regardless
    of worker count or completion order.

    Sequential throughput measured at ~1.8 s/block, dominated by the
    per-transaction RPC round-trips inside get_swap_events_in_block, so
    this is the difference between a 3-hour scan and a 15-minute one.
    """
    blocks = range(start_block, end_block + 1)
    total = end_block - start_block + 1
    results: list[dict] = []
    failed: list[int] = []

    if workers <= 1:
        for b in blocks:
            found, ok = _scan_block(b)
            if not ok:
                failed.append(b)
            if found:
                print(f"block {b}: {len(found)} sandwich(es) found")
            results.extend(found)
    else:
        from concurrent.futures import ThreadPoolExecutor
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for b, (found, ok) in zip(blocks, ex.map(_scan_block, blocks)):
                done += 1
                if not ok:
                    failed.append(b)
                results.extend(found)
                if done % 500 == 0:
                    print(f"  scanned {done}/{total} blocks, "
                          f"{len(results)} sandwich(es), {len(failed)} failed",
                          flush=True)

    results.sort(key=lambda t: (t["block_number"], t["frontrun_tx_index"]))

    if failed:
        # Loud, and on stderr, because a partially-scanned range silently
        # under-reports the sandwich count -- exactly the kind of thing that
        # would land in the paper as a real number.
        print(f"\n*** WARNING: {len(failed)}/{total} blocks could not be scanned "
              f"({len(failed) / total * 100:.1f}%). The result is INCOMPLETE. "
              f"Re-run these blocks or lower --workers. ***", file=sys.stderr)
        print(f"    failed blocks: {failed[:20]}"
              f"{' ...' if len(failed) > 20 else ''}", file=sys.stderr)

    return results


def main():
    if len(sys.argv) not in (3, 4, 5):
        print("usage: python -m simulations.collect_sandwiches START_BLOCK END_BLOCK "
              "[WORKERS] [OUT_FILENAME]")
        print()
        print("Long runs are resumable: progress is checkpointed per block to")
        print("data/scan_progress_START_END.jsonl, and re-running the identical")
        print("command continues where it stopped. Safe to kill and restart.")
        sys.exit(1)
    start_block, end_block = int(sys.argv[1]), int(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    out_name = sys.argv[4] if len(sys.argv) > 4 else "mev_blocks.json"

    results = scan_range_resumable(start_block, end_block, workers=workers)

    out_path = Path(__file__).parent.parent / "data" / out_name
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{len(results)} sandwich(es) found across blocks {start_block}-{end_block}")
    print(f"saved to {out_path}")


if __name__ == "__main__":
    main()
