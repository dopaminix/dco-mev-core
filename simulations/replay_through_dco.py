"""
replay_through_dco.py — Replay real historical sandwich attacks (from
data/mev_blocks.json, produced by collect_sandwiches.py) through DCO
reordering and measure the empirical disruption rate.

This is the DCO-side half of the evaluation described in
paper/related_work.md §2c, modeled on Alpos et al.'s (OPODIS 2023)
methodology: pull a real profit distribution, then measure how often the
defense breaks the attack ordering. Uses REAL on-chain randomness (block
N+K_DELAY already exists for historical data) rather than simulated R.

Important caveat (see paper/threat_model.md §3-3.2): this measures DCO's
effect on attacks as they were *actually executed*, not against an
attacker who has adapted to DCO (e.g. via multi-candidate grinding). It's
the right first measurement — Alpos et al.'s Figure 4 answers the
analogous question for Π³ — but it is not a bound against an adaptive
attacker; that's a separate, harder experiment.

Usage:
    python -m simulations.replay_through_dco
"""

import json
import os
import random
import time
import sys
from pathlib import Path

from data.rpc_client import w3
from dco.policy.dco_reorder import K_DELAY, dco_reorder_block

PROFIT_BUCKET_BOUNDS_ETH = [0, 1, 10, 100]  # upper bounds; last bucket is "100+"


def _norm(h: str) -> str:
    return h.lower().removeprefix("0x")


def bucket(profit_eth: float) -> str:
    if profit_eth < 0:
        return "<0"
    for bound in PROFIT_BUCKET_BOUNDS_ETH:
        if profit_eth < bound:
            prev = PROFIT_BUCKET_BOUNDS_ETH[PROFIT_BUCKET_BOUNDS_ETH.index(bound) - 1] \
                if PROFIT_BUCKET_BOUNDS_ETH.index(bound) > 0 else 0
            return f"{prev}-{bound} ETH"
    return f"{PROFIT_BUCKET_BOUNDS_ETH[-1]}+ ETH"


def _quality_tier(s: dict) -> str:
    """Qin et al.'s two-tier data-quality classification (Heuristic 5)."""
    if s.get("is_perfect"):
        return "perfect"
    if s.get("is_within_10pct"):
        return "within_10pct"
    return "imperfect"


MAX_RETRIES = 6
BACKOFF_BASE = 0.75


def _key(s: dict) -> str:
    """
    Identity of a sandwich within its block.

    NOT frontrun_tx alone: detect_sandwiches scopes its used_as_frontrun
    set per pool, so a single transaction can be the frontrun of sandwiches
    in two different pools (37 such collisions in the 800-sandwich dataset,
    160 in a 3.9k in-progress scan). Keying verdicts by frontrun_tx let
    colliding sandwiches overwrite each other, so both were assigned one
    verdict -- which is how a checkpointed replay reported 687 disrupted
    against the 686 recorded from the pre-checkpoint code. (pool, frontrun)
    is unique, because within a single pool used_as_frontrun does hold.
    """
    return f"{s['pool_address']}|{s['frontrun_tx']}"


def _reorder_with_retry(block_number: int) -> dict | None:
    """dco_reorder_block with backoff. None if unrecoverable."""
    for attempt in range(MAX_RETRIES):
        try:
            return dco_reorder_block(block_number, w3, k=K_DELAY)
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                print(f"block {block_number}: reorder FAILED after {MAX_RETRIES} "
                      f"attempts ({e})", file=sys.stderr)
                return None
            time.sleep(BACKOFF_BASE * (2 ** attempt) * (0.5 + random.random()))
    return None


def _replay_block(item: tuple[int, list[dict]]) -> tuple[int, dict | None]:
    """
    Reorder one block once and settle every sandwich in it.

    Grouping matters twice over: it is the natural checkpoint unit, and it
    removes redundant work -- the previous version called dco_reorder_block
    once per sandwich, so a block holding three of them was fetched and
    re-sorted three times.

    Returns (block, record) where record is
        {"sd": slot_delay, "r": {pool|frontrun_tx: intact|None}}
    with None meaning the triplet's transactions were not all found in the
    reordered block (a permanent condition, so it is recorded rather than
    retried). A None record means the RPC failed and the block should be
    retried on a later run, so it is NOT checkpointed.
    """
    block_number, group = item
    result = _reorder_with_retry(block_number)
    if result is None:
        return block_number, None

    dco_order = [_norm(h) for h in result["dco_order"]]
    verdicts: dict[str, bool | None] = {}
    for s in group:
        try:
            f = dco_order.index(_norm(s["frontrun_tx"]))
            v = dco_order.index(_norm(s["victim_tx"]))
            b = dco_order.index(_norm(s["backrun_tx"]))
        except ValueError:
            verdicts[_key(s)] = None
            continue
        verdicts[_key(s)] = f < v < b

    return block_number, {"sd": result["slot_delay"], "r": verdicts}


def _load_replay_progress(path: Path) -> dict[int, dict]:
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
            done[rec["b"]] = {"sd": rec["sd"], "r": rec["r"]}
    return done


def evaluate(sandwiches: list[dict], progress_path: Path | None = None,
             workers: int = 1, flush_every: int = 25) -> dict:
    """
    Replay every sandwich through DCO and tally disruption.

    Resumable in the same way as collect_sandwiches.scan_range_resumable:
    each block's verdicts are checkpointed as they are settled, and
    re-running skips whatever is recorded. A full replay of a large dataset
    is hours of RPC, and it is the LAST step of the pipeline -- losing it
    to a crash costs the entire collection run's turnaround, not just its
    own.
    """
    by_block: dict[int, list[dict]] = {}
    for s in sandwiches:
        by_block.setdefault(s["block_number"], []).append(s)

    cached = _load_replay_progress(progress_path) if progress_path else {}
    todo = [(b, g) for b, g in sorted(by_block.items()) if b not in cached]

    if cached:
        print(f"resuming: {len(cached):,}/{len(by_block):,} blocks already "
              f"replayed, {len(todo):,} to go", flush=True)
    elif progress_path:
        print(f"replaying {len(sandwiches):,} sandwich(es) across "
              f"{len(by_block):,} block(s) -> {progress_path.name}", flush=True)

    pending: list[str] = []
    rpc_failures = 0
    t0 = time.time()

    def flush() -> None:
        if pending and progress_path:
            with open(progress_path, "a") as f:
                f.write("\n".join(pending) + "\n")
                f.flush()
                os.fsync(f.fileno())
        pending.clear()

    def absorb(i: int, block: int, rec: dict | None) -> int:
        nonlocal rpc_failures
        if rec is None:
            rpc_failures += 1
            return rpc_failures
        cached[block] = rec
        pending.append(json.dumps({"b": block, "sd": rec["sd"], "r": rec["r"]}))
        if len(pending) >= flush_every:
            flush()
        if i % 250 == 0:
            rate = i / max(time.time() - t0, 1e-9)
            print(f"  {i:,}/{len(todo):,} blocks | {rpc_failures} rpc failure(s) "
                  f"| {rate:.2f} blk/s | ~{(len(todo) - i) / rate / 3600:.1f}h left",
                  flush=True)
        return rpc_failures

    if workers <= 1:
        for i, item in enumerate(todo, 1):
            b, rec = _replay_block(item)
            absorb(i, b, rec)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, (b, rec) in enumerate(ex.map(_replay_block, todo), 1):
                absorb(i, b, rec)
    flush()

    if rpc_failures:
        print(f"\n*** {rpc_failures} block(s) failed RPC and were NOT recorded. "
              f"Re-run to retry only those. ***", file=sys.stderr)

    return _tally(sandwiches, cached)


def _tally(sandwiches: list[dict], cached: dict[int, dict]) -> dict:
    disrupted, survived, errors = 0, 0, 0
    by_bucket: dict[str, dict[str, int]] = {}
    by_quality: dict[str, dict[str, int]] = {}
    # Realized delay in SLOTS between block N and the block supplying R.
    # Equals K_DELAY unless a slot in the window was missed — tracked so the
    # paper can report how often the delay actually deviated from k rather
    # than assuming it never does. See paper/threat_model.md §0.
    by_slot_delay: dict[int, int] = {}

    for s in sandwiches:
        rec = cached.get(s["block_number"])
        if rec is None:
            errors += 1          # block never settled (RPC failure); retry by re-running
            continue

        intact = rec["r"].get(_key(s))
        if intact is None:
            errors += 1          # triplet not found in the reordered block
            continue

        by_slot_delay[rec["sd"]] = by_slot_delay.get(rec["sd"], 0) + 1
        disrupted += not intact
        survived += intact

        if s.get("profit_is_weth"):
            b = bucket(s["profit_raw"] / 1e18)
        else:
            b = "non-WETH"
        by_bucket.setdefault(b, {"disrupted": 0, "survived": 0})
        by_bucket[b]["survived" if intact else "disrupted"] += 1

        q = _quality_tier(s)
        by_quality.setdefault(q, {"disrupted": 0, "survived": 0})
        by_quality[q]["survived" if intact else "disrupted"] += 1

    total = disrupted + survived
    return {
        "total_evaluated": total,
        "disrupted": disrupted,
        "survived": survived,
        "disruption_rate": disrupted / total if total else None,
        "errors": errors,
        "by_profit_bucket": by_bucket,
        "by_quality_tier": by_quality,
        "by_slot_delay": by_slot_delay,
    }


def main():
    # Optional filename so an alternate dataset (e.g. a larger scan saved
    # under a different name) can be replayed without clobbering the
    # validated data/mev_blocks.json. Second argument is worker count.
    name = sys.argv[1] if len(sys.argv) > 1 else "mev_blocks.json"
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

    progress_path = (Path(__file__).parent.parent / "data" /
                     f"replay_progress_{Path(name).stem}.jsonl")
    report = evaluate(sandwiches, progress_path=progress_path, workers=workers)

    print(f"Evaluated {report['total_evaluated']} sandwich(es) "
          f"({report['errors']} error(s) skipped)")
    print(f"  Disrupted by DCO: {report['disrupted']}")
    print(f"  Survived DCO:     {report['survived']}")
    if report["disruption_rate"] is not None:
        print(f"  Disruption rate:  {report['disruption_rate']:.1%}")
    # The profit-bucket breakdown is deliberately NOT printed. Finding 8
    # invalidated the profit figures it buckets on -- the per-pool formula
    # manufactures values on multi-hop routes, with `amount_match_ratio` up to
    # 709 -- and `metrics.md` §0 dropped it as a result on those grounds.
    # Printing it anyway is how an invalidated number ends up quoted.
    #
    # `by_profit_bucket` is still computed and still lands in the JSON, because
    # it is the input to the Finding 8 write-up and to any future re-derivation.
    # The replacement, which needs no attribution and is the breakdown the paper
    # reports, is `simulations/analyze_victim_sizes.py`.
    print("\nBy profit bucket: suppressed — Finding 8 invalidated the profit "
          "figures.\n  Use `python -m simulations.analyze_victim_sizes "
          "--post-h2` instead;\n  victim size needs one Swap event and no "
          "attribution. Raw counts are in the JSON.")

    print(f"\nRealized randomness delay in slots (k={K_DELAY}):")
    for d, count in sorted(report["by_slot_delay"].items()):
        note = "" if d == K_DELAY else "   <-- missed slot(s) in window"
        print(f"  {d:>2} slot(s): {count:>4} block(s){note}")

    print("\nBy data-quality tier (Qin et al. Heuristic 5 -- backrun_in vs frontrun_out match):")
    for q in ("perfect", "within_10pct", "imperfect"):
        counts = report["by_quality_tier"].get(q, {"disrupted": 0, "survived": 0})
        t = counts["disrupted"] + counts["survived"]
        rate = counts["disrupted"] / t if t else 0
        print(f"  {q:>14}: {t:>4} attacks, {rate:.1%} disrupted")


if __name__ == "__main__":
    main()
