"""
measure_ordering_impact.py — who does the reordering actually hurt?

This answers the question behind the block-gas metric, and answers it in a
form that survives the obvious follow-up.

The tempting version of that metric is "DCO reduces block gas, because
broken attacks consume less." The trouble is that **"the block used less
gas" and "transactions failed" are the same event**, described once as a
benefit and once as a harm. A reviewer will immediately ask *whose*
transactions failed. If the answer is attacker backruns with nothing left
to sell, the result is excellent. If it is ordinary users whose swaps now
miss their slippage limits, the same number is a cost being reported as a
saving. So the failures have to be attributed before the gas figure means
anything. See `paper/bps2_reconciliation.md` §2 and
`paper/bps2_rerun_results.md` §3.

What this measures, without re-executing anything:

  1. **Attacker legs that provably revert.** A backrun sells what the
     frontrun bought. If DCO places the backrun *before* its frontrun, the
     attacker holds nothing to sell and the transaction cannot succeed.
     That is deducible from the permutation alone — no execution needed.

  2. **Price impact on every other swap.** Each pool's swaps are replayed
     in both orders through the CPMM model in `dco/detection/pool_state.py`,
     giving each ordinary swap its output under the original ordering and
     under DCO. A swap that receives *more* cannot revert on slippage. One
     that receives less can, and only if the shortfall exceeds the
     tolerance its sender chose — which is in the transaction's calldata,
     not in any log, so it cannot be read. What can be said, and is enough,
     is the share of swaps whose degradation exceeds the usual tolerance
     bands (0.5%, 1%, 5%). That is an **upper bound** on the ordinary-user
     revert rate.

Only pools with at least two swaps in the block are simulated. That is not
a sample: a pool touched once has the same pre-block state either way, so
its output is identical by construction and its impact is exactly zero.

Cost: two `eth_getLogs` per block plus one state read per multi-swap pool.
Party lookups are skipped (`with_parties=False`), which is what makes this
affordable — they are one round-trip per transaction and are not needed for
pool arithmetic.

Usage:
    python -m simulations.measure_ordering_impact [dataset.json] [workers]
"""

import json
import os
import random
import sys
import time
from pathlib import Path

from data.rpc_client import w3
from dco.detection.pool_state import pool_state_before, simulate_sequence
from dco.detection.sandwich import get_swap_events_in_block
from dco.policy.dco_reorder import K_DELAY, dco_reorder_block

MAX_RETRIES = 6
BACKOFF_BASE = 0.75

# Fractional output shortfall above which a swap *might* have reverted on its
# slippage check. Real tolerances are set per transaction and are not
# observable; these are the conventional defaults (Uniswap's UI ships 0.5%).
TOLERANCE_BANDS = (0.005, 0.01, 0.05)

# Agreement required between the simulated original ordering and the amounts
# the Swap events actually recorded, before a pool's numbers are trusted.
SIM_TOLERANCE = 0.01


def _norm(h: str) -> str:
    return h.lower().removeprefix("0x")


def _with_retry(fn, what: str):
    for attempt in range(MAX_RETRIES):
        try:
            return fn()
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                print(f"{what}: FAILED ({e})", file=sys.stderr)
                return None
            time.sleep(BACKOFF_BASE * (2 ** attempt) * (0.5 + random.random()))
    return None


def _leg_roles(triplets: list[dict]) -> dict[str, str]:
    """{tx hash: 'frontrun' | 'backrun' | 'victim'} for one block."""
    roles: dict[str, str] = {}
    for t in triplets:
        roles[_norm(t["frontrun_tx"])] = "frontrun"
        roles[_norm(t["backrun_tx"])] = "backrun"
        roles.setdefault(_norm(t["victim_tx"]), "victim")
    return roles


def reverting_backruns(triplets: list[dict], position: dict[str, int]) -> list[dict]:
    """
    Attacker backruns that DCO places ahead of their own frontrun.

    These cannot execute: the backrun sells the tokens the frontrun bought,
    and it has not bought them yet. No simulation is needed or possible —
    this is a property of the permutation.

    `position` must be keyed by NORMALISED hashes (lowercase, no '0x'), the
    form every caller here builds it in.

    Note how rarely this can fire: DCO preserves per-sender nonce order and
    ~85% of sandwiches put both legs on one EOA, so for those the frontrun
    always precedes the backrun. The backrun then still executes -- it just
    earns nothing -- which is exactly why DCO does not make blocks cheaper.
    """
    out = []
    for t in triplets:
        f, b = _norm(t["frontrun_tx"]), _norm(t["backrun_tx"])
        if f in position and b in position and position[b] < position[f]:
            out.append({"block": t["block_number"], "backrun_tx": b,
                        "pool": t["pool_address"]})
    return out


def _pool_outputs(state: dict, swaps: list[dict]) -> dict[tuple[str, int], int]:
    """Simulate a pool's swaps in the given order; {(tx_hash, log_index): out}."""
    legs = [{"id": (s["tx_hash"], s["log_index"]), "direction": s["direction"],
             "amount_in": int(s["amount_in"])} for s in swaps]
    return simulate_sequence(state, legs)


def _measure_block(item: tuple[int, list[dict]]) -> tuple[int, dict | None]:
    block_number, triplets = item

    reordered = _with_retry(lambda: dco_reorder_block(block_number, w3, k=K_DELAY),
                            f"block {block_number} reorder")
    if reordered is None:
        return block_number, None
    swaps = _with_retry(
        lambda: get_swap_events_in_block(block_number, with_parties=False),
        f"block {block_number} swaps")
    if swaps is None:
        return block_number, None

    position = {_norm(h): i for i, h in enumerate(reordered["dco_order"])}
    roles = _leg_roles(triplets)

    by_pool: dict[str, list[dict]] = {}
    for s in swaps:
        by_pool.setdefault(s["pool_address"], []).append(s)

    impacts, pools_ok, pools_untrusted = [], 0, 0
    for pool, group in by_pool.items():
        # A pool touched once cannot be reordered against anything: same
        # pre-block state, same output, zero impact. Skipping it is exact.
        if len(group) < 2:
            continue
        if any(_norm(s["tx_hash"]) not in position for s in group):
            continue

        original = sorted(group, key=lambda s: (s["tx_index"], s["log_index"]))
        state = _with_retry(
            lambda p=pool, g=original: pool_state_before(
                p, g[0]["version"], block_number, g[0]["tx_index"]),
            f"block {block_number} pool {pool} state")
        if state is None:
            continue

        try:
            before = _pool_outputs(state, original)
            dco_sorted = sorted(
                group, key=lambda s: (position[_norm(s["tx_hash"])], s["log_index"]))
            after = _pool_outputs(state, dco_sorted)
        except ValueError:
            continue

        # Validate the model against the chain on the ORIGINAL ordering only;
        # the DCO ordering has no ground truth to check against, which is
        # exactly why the original one has to be checked.
        worst = 0.0
        for s in original:
            actual = int(s["amount_out"])
            pred = before[(s["tx_hash"], s["log_index"])]
            worst = max(worst, abs(pred - actual) / actual if actual else 0.0)
        if worst > SIM_TOLERANCE:
            pools_untrusted += 1
            continue
        pools_ok += 1

        for s in original:
            k = (s["tx_hash"], s["log_index"])
            b, a = before[k], after[k]
            if b <= 0:
                continue
            impacts.append({
                "role": roles.get(_norm(s["tx_hash"]), "other"),
                "delta": (a - b) / b,       # >0 means DCO gave this swap MORE
            })

    return block_number, {
        "impacts": impacts,
        "pools_ok": pools_ok,
        "pools_untrusted": pools_untrusted,
        "reverting_backruns": reverting_backruns(triplets, position),
        "n_triplets": len(triplets),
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
            done[rec["b"]] = rec["r"]
    return done


def measure(sandwiches: list[dict], progress_path: Path | None = None,
            workers: int = 1, flush_every: int = 25) -> dict:
    by_block: dict[int, list[dict]] = {}
    for s in sandwiches:
        by_block.setdefault(s["block_number"], []).append(s)

    cached = _load_progress(progress_path) if progress_path else {}
    todo = [(b, g) for b, g in sorted(by_block.items()) if b not in cached]
    print(f"ordering impact over {len(by_block):,} block(s), {len(todo):,} to do",
          flush=True)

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

    def absorb(i: int, b: int, rec: dict | None) -> None:
        nonlocal failures
        if rec is None:
            failures += 1
            return
        cached[b] = rec
        pending.append(json.dumps({"b": b, "r": rec}))
        if len(pending) >= flush_every:
            flush()
        if i % 50 == 0:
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
        print(f"\n*** {failures} block(s) failed and were NOT recorded. ***",
              file=sys.stderr)

    return tally(list(cached.values()))


def tally(records: list[dict]) -> dict:
    impacts = [i for r in records for i in r["impacts"]]
    others = [i["delta"] for i in impacts if i["role"] == "other"]
    victims = [i["delta"] for i in impacts if i["role"] == "victim"]
    n_rev = sum(len(r["reverting_backruns"]) for r in records)
    n_trip = sum(r["n_triplets"] for r in records)

    def band(deltas: list[float], t: float) -> dict:
        n = len(deltas)
        worse = sum(1 for d in deltas if d < -t)
        return {"n": worse, "share": worse / n if n else None}

    def summarise(deltas: list[float]) -> dict:
        n = len(deltas)
        if not n:
            return {"n": 0}
        s = sorted(deltas)
        return {
            "n": n,
            "better_or_equal": sum(1 for d in s if d >= 0) / n,
            "worse": sum(1 for d in s if d < 0) / n,
            "median": s[n // 2],
            "p05": s[int(0.05 * (n - 1))],
            "worst": s[0],
            "exceeds": {f"{t:.1%}": band(s, t) for t in TOLERANCE_BANDS},
        }

    return {
        "blocks": len(records),
        "pools_simulated": sum(r["pools_ok"] for r in records),
        "pools_untrusted": sum(r["pools_untrusted"] for r in records),
        "triplets": n_trip,
        "backruns_provably_reverting": n_rev,
        "backrun_revert_rate": n_rev / n_trip if n_trip else None,
        "other_swaps": summarise(others),
        "victim_swaps": summarise(victims),
    }


def _print(r: dict) -> None:
    print(f"\n{'=' * 72}\nORDERING IMPACT — {r['blocks']:,} blocks, "
          f"{r['pools_simulated']:,} pools simulated "
          f"({r['pools_untrusted']:,} excluded as untrusted)\n{'=' * 72}")

    print(f"\nAttacker legs that CANNOT execute under DCO")
    print(f"  backruns placed ahead of their own frontrun: "
          f"{r['backruns_provably_reverting']:,} of {r['triplets']:,} attacks "
          f"({r['backrun_revert_rate']:.1%})")
    print("  These sell tokens the frontrun has not bought yet. No execution")
    print("  needed to know they revert — it follows from the permutation.")

    for label, key in (("ORDINARY swaps (not part of any detected attack)", "other_swaps"),
                       ("VICTIM swaps", "victim_swaps")):
        s = r[key]
        print(f"\n{label}: n={s['n']:,}")
        if not s["n"]:
            continue
        print(f"  better or equal under DCO: {s['better_or_equal']:.1%}"
              f"   (cannot revert on slippage)")
        print(f"  worse under DCO:           {s['worse']:.1%}")
        print(f"  median change: {s['median']:+.4%}   5th pct: {s['p05']:+.4%}"
              f"   worst: {s['worst']:+.2%}")
        print("  upper bound on reverts, by assumed slippage tolerance:")
        for t, v in s["exceeds"].items():
            print(f"    shortfall > {t:>5}: {v['n']:>5} ({v['share']:.2%})")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "bps2_phase1.json"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    data_dir = Path(__file__).parent.parent / "data"
    with open(data_dir / name) as f:
        sandwiches = json.load(f)

    stem = Path(name).stem
    report = measure(sandwiches,
                     progress_path=data_dir / f"impact_progress_{stem}.jsonl",
                     workers=workers)
    _print(report)
    with open(data_dir / f"impact_{stem}.json", "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nSaved to data/impact_{stem}.json")


if __name__ == "__main__":
    main()
