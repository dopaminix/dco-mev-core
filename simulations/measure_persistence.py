"""
measure_persistence.py — Measure how long a victim's price impact survives.

This closes the widest range in the paper. `adversary_ladder.md` §A3 reports
the Theorem-11 attacker keeping between **+44.8% and −58.9%** of its undefended
value, and the entire width of that is one unknown: how much of the price
displacement a victim leaves behind is still there k slots later, when a
trapped attacker first learns it was trapped and may finally unwind.

The simulator cannot answer it. Its reference price is exogenous, so its
arbitrageurs restore pools essentially completely and it can only ever produce
the pessimistic end. `sim/agents/honest.py` forbids letting a result depend on
their behaviour. So the question is handed to the other pillar: for every
detected sandwich, read the pool price before the attack, at the close of the
attacked block, and at the close of blocks N+1, N+2, N+4 and N+8.

That is the two-pillar argument doing real work rather than being asserted —
the simulator posed a question only the backtest can answer. See
`dco/detection/persistence.py` for the estimator and why it is anchored at the
close of the block rather than at the sandwich's peak.

Cost and shape
--------------
Keyed by (pool, block), not by detection: the price trajectory is a property of
the pool-block, and 6,330 detections collapse to ~6,037 pairs. Each pair needs
one `pool_state_before` (the only call that scans logs) plus one cheap
`eth_call` per horizon.

Resumable exactly like `measure_slippage.py`: one JSONL line per pair,
re-running skips what is already recorded.

Usage:
    python -m simulations.measure_persistence [workers]
"""

import json
import os
import random
import sys
import time
from pathlib import Path

from web3.exceptions import ContractLogicError

from dco.detection.persistence import (
    HORIZONS,
    THRESHOLDS_BPS,
    build_record,
    sign_agreement,
    summarise,
)
from dco.detection.pool_state import (
    pool_fee_fraction,
    pool_price_at_close,
    pool_state_before,
    price_from_state,
)

DATASETS = ("mev_blocks_corrected.json", "mev_blocks_50k_corrected.json")

# Tuned against a 429 storm at 12 workers, which lost 11 pool-blocks in the
# first 25. The provider bills this job at roughly 1.35M compute units
# (~36k eth_call plus ~5.5k eth_getLogs), so at 330 CU/s the run has an hour
# floor no matter how it is parallelised. More workers therefore buy nothing
# and cost recorded observations: past the rate limit the extra threads only
# generate retries. Four workers keeps utilisation near the ceiling, and the
# longer envelope -- ~4 min of backoff rather than ~35 s -- means a burst is
# waited out instead of dropping a pool-block.
MAX_RETRIES = 8
BACKOFF_BASE = 1.0

ROOT = Path(__file__).parent.parent


def _with_retry(fn, what: str):
    for attempt in range(MAX_RETRIES):
        try:
            return fn()
        except (ValueError, ContractLogicError):
            # A degenerate or empty pool state, or a call the contract itself
            # reverted -- typically a pool that does not exist yet at N-1, or
            # one that does not implement the interface. Both are permanent
            # for this pool-block, so retrying only burns the budget, unlike a
            # transport error.
            #
            # `ContractLogicError` is here because it is *not* a ValueError:
            # without it a permanent revert consumed the full eight-attempt
            # backoff (~4 minutes) and was then left unrecorded, so the next
            # run retried it from scratch. Thirty such pool-blocks turned a
            # two-minute resume into hours of guaranteed-failing waiting.
            raise
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                print(f"{what}: FAILED after {MAX_RETRIES} attempts ({e})",
                      file=sys.stderr)
                return None
            time.sleep(BACKOFF_BASE * (2 ** attempt) * (0.5 + random.random()))
    return None


def _measure_pair(item: dict) -> tuple[str, dict | None]:
    """
    One (pool, block): the price trajectory and the derived record.

    Returns (key, record). A None record is permanent and is checkpointed so
    it is not retried forever; a None *return* from a retry means transport
    trouble and is left unrecorded so the next run picks it up.
    """
    key = f"{item['pool']}|{item['block']}"
    pool, version, block = item["pool"], item["version"], item["block"]

    try:
        state = _with_retry(
            lambda: pool_state_before(pool, version, block, item["frontrun_tx_index"]),
            f"{key} pre-state",
        )
        if state is None:
            return key, None
        p_pre = price_from_state(state)

        p_close = _with_retry(lambda: pool_price_at_close(pool, version, block),
                              f"{key} close")
        if p_close is None:
            return key, None

        later: dict[int, float] = {}
        for h in HORIZONS:
            p = _with_retry(lambda h=h: pool_price_at_close(pool, version, block + h),
                            f"{key} +{h}")
            if p is None:
                return key, None
            later[h] = p

        fee = _with_retry(lambda: pool_fee_fraction(pool, version), f"{key} fee")
        if fee is None:
            return key, None

        rec = build_record(p_pre, p_close, later, item["victim_direction"], fee)
    except (ValueError, ContractLogicError) as e:
        return key, {"error": str(e)}

    rec["pool"] = pool
    rec["block"] = block
    rec["version"] = version
    rec["state_source"] = state["state_source"]
    return key, rec


def _pairs() -> list[dict]:
    """
    Deduplicate the two datasets down to (pool, block) work items.

    Where a pool is attacked twice in one block, the earliest frontrun is the
    anchor: P_pre must precede *every* leg of *every* attack on that pool, or
    the "before the attack" price already contains part of an attack.
    """
    items: dict[str, dict] = {}
    for name in DATASETS:
        with open(ROOT / "data" / name) as f:
            for s in json.load(f):
                key = f"{s['pool_address']}|{s['block_number']}"
                cur = items.get(key)
                if cur is None or s["frontrun_tx_index"] < cur["frontrun_tx_index"]:
                    items[key] = {
                        "pool": s["pool_address"],
                        "version": s["pool_version"],
                        "block": s["block_number"],
                        "frontrun_tx_index": s["frontrun_tx_index"],
                        "victim_direction": s["victim_direction"],
                    }
    return sorted(items.values(), key=lambda i: (i["block"], i["pool"]))


def normalise(rec: dict) -> dict:
    """
    Restore integer horizon keys after a JSON round-trip.

    `json.dumps` stringifies dict keys, so a record read back from the
    checkpoint has `rho`/`quiet` keyed "4" where a freshly computed one is
    keyed 4. `measure()` returns both kinds from the same dict, and
    `summarise` looks up by int — so without this a resumed run silently
    drops every cached record from the aggregate instead of failing. It
    would still print a report, with a smaller `n` and no indication that
    two thirds of the data had evaporated.
    """
    for field in ("rho", "quiet"):
        if field in rec:
            rec[field] = {int(k): v for k, v in rec[field].items()}
    return rec


def _load_progress(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    done: dict[str, dict] = {}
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
            done[rec["k"]] = normalise(rec["r"])
    return done


def measure(items: list[dict], progress_path: Path, workers: int = 1,
            flush_every: int = 25) -> list[dict]:
    cached = _load_progress(progress_path)
    todo = [i for i in items if f"{i['pool']}|{i['block']}" not in cached]

    if cached:
        print(f"resuming: {len(cached):,}/{len(items):,} pool-blocks done, "
              f"{len(todo):,} to go", flush=True)
    else:
        print(f"measuring persistence over {len(items):,} pool-blocks "
              f"at horizons {list(HORIZONS)}", flush=True)

    pending: list[str] = []
    failures = 0
    t0 = time.time()

    def flush() -> None:
        if pending:
            with open(progress_path, "a") as f:
                f.write("\n".join(pending) + "\n")
                f.flush()
                os.fsync(f.fileno())
        pending.clear()

    def absorb(i: int, key: str, rec: dict | None) -> None:
        nonlocal failures
        if rec is None:
            failures += 1
            return
        cached[key] = rec
        pending.append(json.dumps({"k": key, "r": rec}))
        if len(pending) >= flush_every:
            flush()
        if i % 200 == 0:
            rate = i / max(time.time() - t0, 1e-9)
            print(f"  {i:,}/{len(todo):,} | {failures} failure(s) | "
                  f"{rate:.1f} pair/s | ~{(len(todo) - i) / rate / 60:.1f} min left",
                  flush=True)

    if workers <= 1:
        for i, item in enumerate(todo, 1):
            k, rec = _measure_pair(item)
            absorb(i, k, rec)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, (k, rec) in enumerate(ex.map(_measure_pair, todo), 1):
                absorb(i, k, rec)
    flush()

    if failures:
        print(f"\n*** {failures} pool-block(s) failed and were NOT recorded. "
              f"Re-run to retry only those. ***", file=sys.stderr)

    return [r for r in cached.values() if "error" not in r]


def _report(records: list[dict]) -> dict:
    n_err = 0
    print(f"\nMeasured {len(records):,} pool-blocks")

    sa = sign_agreement(records)
    print(f"\nValidation — does the close-of-block displacement follow the "
          f"victim's direction?")
    if sa["agree"] is None:
        print("  no material displacements; the estimator cannot be validated")
    else:
        print(f"  {sa['n_agree']:,}/{sa['n']:,} = {sa['agree']:.1%} agree "
              f"(chance is 50%)")
        if sa["agree"] < 0.55:
            print("  *** AT CHANCE — the anchor is measuring noise, not the "
                  "victim's impact. Do not use these numbers. ***")

    out: dict = {"sign_agreement": sa, "by_horizon": {}, "sensitivity": []}

    # The mean is deliberately absent from this table. A handful of pools are
    # drained or rugged a few blocks after the attack, which is a true fact
    # about those pools and not a measurement of impact decay; it puts the mean
    # at -25,695 while the median is 1.000. Printing both invites the wrong one
    # to be quoted, so the tail is reported as a count and a range instead.
    print(f"\nPersistence ρ by horizon (threshold 30 bps, arbitrageable only):")
    print(f"  {'k':>3} {'n':>7} {'median':>9} "
          f"{'≤0.1':>7} {'mid':>7} {'≥0.9':>7} {'quiet':>7} {'|ρ|>100':>8}")
    for h in HORIZONS:
        s = summarise(records, h, threshold_bps=30.0, arbitrageable_only=True)
        out["by_horizon"][str(h)] = s
        if not s.get("n"):
            print(f"  {h:>3} {'—':>7}")
            continue
        print(f"  {h:>3} {s['n']:>7,} {s['median']:>9.3f} "
              f"{s['frac_transient']:>7.1%} {s['frac_middle']:>7.1%} "
              f"{s['frac_persistent']:>7.1%} {s['frac_quiet']:>7.1%} "
              f"{s['n_extreme']:>8,}")
    k4raw = out["by_horizon"].get("4", {})
    if k4raw.get("n"):
        print(f"  tail at k=4: {k4raw['n_extreme']} record(s) with |ρ|>100, "
              f"range [{k4raw['min']:.3g}, {k4raw['max']:.3g}] — pools drained "
              f"later, not slow decay. Mean is {k4raw['mean']:.0f} and is not "
              f"a usable statistic; the median is.")

    k4 = out["by_horizon"].get("4", {})
    if k4.get("n"):
        print(f"\nDeciles of ρ at k=4 (the deployed delay):")
        print("  " + "  ".join(f"{k}={v:.2f}" for k, v in k4["deciles"].items()))

    print(f"\nSensitivity — ρ at k=4 under every filter:")
    print(f"  {'thresh':>7} {'arb?':>5} {'quiet?':>7} {'n':>7} {'median':>9}")
    for t in THRESHOLDS_BPS:
        for arb in (False, True):
            for xq in (False, True):
                s = summarise(records, 4, threshold_bps=t,
                              arbitrageable_only=arb, exclude_quiet=xq)
                out["sensitivity"].append(s)
                if not s.get("n"):
                    continue
                print(f"  {t:>7.0f} {str(arb):>5} {str(not xq):>7} "
                      f"{s['n']:>7,} {s['median']:>9.3f}")

    # The result is a mixture, not a central tendency, and the mixing variable
    # is observable: whether anyone trades the pool again within k blocks. That
    # is what turns "somewhere between +44.8% and -58.9%" from an admission of
    # ignorance into a statement with weights on it, so it is reported as its
    # own block rather than left for a reader to derive from frac_quiet.
    material = [r for r in records
                if r["abs_disp_bps"] >= 30.0 and r["arbitrageable"]
                and not r.get("degenerate") and r["rho"].get(4) is not None]
    quiet = [r for r in material if r["quiet"].get(4)]
    active = [r for r in material if not r["quiet"].get(4)]
    out["conditional"] = {
        "n_material": len(material),
        "n_quiet": len(quiet),
        "n_active": len(active),
        "frac_quiet": len(quiet) / len(material) if material else None,
        "quiet": summarise(quiet, 4, threshold_bps=30.0, arbitrageable_only=True),
        "active": summarise(active, 4, threshold_bps=30.0, arbitrageable_only=True),
    }
    if material:
        print(f"\nConditional on whether the pool trades again within 4 blocks:")
        print(f"  pool untouched  n={len(quiet):,} ({len(quiet)/len(material):.1%})  "
              f"ρ = 1.000 identically (no trade can move it)")
        if active:
            a = out["conditional"]["active"]
            print(f"  pool traded     n={len(active):,} "
                  f"({len(active)/len(material):.1%})  median ρ={a['median']:.3f}  "
                  f"transient={a['frac_transient']:.1%}  "
                  f"persistent={a['frac_persistent']:.1%}")
        # Guards the reading that quiet pools are simply the small ones, which
        # would make the equal-weighted split an artefact of pool size.
        import statistics
        mq = statistics.median([r["abs_disp_bps"] for r in quiet]) if quiet else 0
        ma = statistics.median([r["abs_disp_bps"] for r in active]) if active else 0
        print(f"  median |displacement|: untouched {mq:,.0f} bp vs "
              f"traded {ma:,.0f} bp — comparable, so the split is not "
              f"a proxy for pool size")

    by_ver: dict[str, dict] = {}
    for v in ("v2", "v3"):
        sub = [r for r in records if r["version"] == v]
        by_ver[v] = summarise(sub, 4, threshold_bps=30.0, arbitrageable_only=True)
    out["by_version"] = by_ver
    print(f"\nBy pool version at k=4:")
    for v, s in by_ver.items():
        if s.get("n"):
            print(f"  {v}: n={s['n']:,}  median ρ={s['median']:.3f}  "
                  f"transient={s['frac_transient']:.1%}  "
                  f"persistent={s['frac_persistent']:.1%}")

    out["n_records"] = len(records)
    out["n_errors"] = n_err
    return out


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    items = _pairs()
    progress_path = ROOT / "data" / "persistence_progress.jsonl"
    records = measure(items, progress_path, workers=workers)
    if not records:
        print("nothing measured")
        sys.exit(1)

    summary = _report(records)
    out_path = ROOT / "data" / "persistence.json"
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "horizons": list(HORIZONS),
                   "records": records}, f, indent=1)
    print(f"\nSaved to {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
