"""
recompute_profits.py — Replace the per-pool profit figures with
boundary-level token flow.

`collect_sandwiches._profit` computes `backrun_amount_out −
frontrun_amount_in` from a single pool's Swap events, which manufactures
values on multi-hop routes: 34 of 63 detections claiming >1 ETH turned out
to have true profit ≤ 0 (paper/detector_validation.md Finding 8). This
recomputes each sandwich with `dco/detection/tokenflow.sandwich_profit`
and annotates rather than overwrites, so the two figures can be compared
and the correction reported.

Fields added to each sandwich:
    profit_weth_corrected  net WETH across both legs, in wei (None if
                           unmeasurable)
    tokenflow_account      address the flow was measured at
    residual_token_count   non-WETH tokens left with a non-zero balance
    tokenflow_trusted      residual_token_count <= MAX_RESIDUAL_TOKENS

On `tokenflow_trusted`: a clean sandwich buys a token in the frontrun and
sells it back in the backrun, so it should end holding ~nothing besides
WETH. Several measured accounts instead show 3-12 residual tokens, which
is the profile of a router doing unrelated work in the same transaction --
meaning the flow measured is the router's, not the attacker's (the
Finding 5 `_owner()` pattern). Those corrected profits should not be
trusted either, so they are flagged rather than silently included.

Checkpointed per sandwich; safe to interrupt and re-run.

Usage:
    python -m simulations.recompute_profits DATASET.json [WORKERS]
"""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dco.detection.tokenflow import sandwich_profit  # noqa: E402

MAX_RESIDUAL_TOKENS = 1


def _key(s: dict) -> str:
    """Unique within a block; see replay_through_dco._key for why not frontrun alone."""
    return f"{s['block_number']}|{s['pool_address']}|{s['frontrun_tx']}"


def _load(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[rec["k"]] = rec["v"]
    return out


def _one(s: dict) -> tuple[str, dict | None]:
    try:
        r = sandwich_profit(s["frontrun_tx"], s["backrun_tx"])
    except Exception:
        return _key(s), None
    resid = len(r["residual_tokens"])
    return _key(s), {
        "profit_weth_corrected": r["profit_weth_raw"],
        "tokenflow_account": r["account"],
        "residual_token_count": resid,
        "tokenflow_trusted": resid <= MAX_RESIDUAL_TOKENS,
    }


def recompute(sandwiches: list[dict], progress_path: Path,
              workers: int = 1, flush_every: int = 50) -> list[dict]:
    cached = _load(progress_path)
    todo = [s for s in sandwiches if _key(s) not in cached]
    print(f"{len(sandwiches):,} sandwiches, {len(cached):,} already done, "
          f"{len(todo):,} to go", flush=True)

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

    def absorb(i: int, k: str, v: dict | None) -> None:
        nonlocal failures
        if v is None:
            failures += 1
            return
        cached[k] = v
        pending.append(json.dumps({"k": k, "v": v}))
        if len(pending) >= flush_every:
            flush()
        if i % 500 == 0:
            rate = i / max(time.time() - t0, 1e-9)
            print(f"  {i:,}/{len(todo):,} | {failures} failed | {rate:.1f}/s | "
                  f"~{(len(todo) - i) / rate / 60:.0f} min left", flush=True)

    if workers <= 1:
        for i, s in enumerate(todo, 1):
            k, v = _one(s)
            absorb(i, k, v)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, (k, v) in enumerate(ex.map(_one, todo), 1):
                absorb(i, k, v)
    flush()

    if failures:
        print(f"\n*** {failures} sandwich(es) could not be recomputed and were "
              f"NOT recorded. Re-run to retry only those. ***", file=sys.stderr)

    for s in sandwiches:
        s.update(cached.get(_key(s), {}))
    return sandwiches


def summarise(sandwiches: list[dict]) -> None:
    def eth(v):
        return None if v is None else v / 1e18

    done = [s for s in sandwiches if s.get("profit_weth_corrected") is not None]
    trusted = [s for s in done if s.get("tokenflow_trusted")]
    print(f"\nrecomputed {len(done):,}/{len(sandwiches):,}; "
          f"{len(trusted):,} pass the residual-token filter "
          f"(<={MAX_RESIDUAL_TOKENS} residual token(s))")

    def buckets(rows, field):
        b = {"<=0": 0, "0-1": 0, "1-10": 0, "10-100": 0, "100+": 0}
        for s in rows:
            v = eth(s[field]) if field == "profit_weth_corrected" else s["profit_raw"] / 1e18
            if v is None:
                continue
            k = "<=0" if v <= 0 else "0-1" if v < 1 else "1-10" if v < 10 else \
                "10-100" if v < 100 else "100+"
            b[k] += 1
        return b

    weth = [s for s in trusted if s.get("profit_is_weth")]
    old, new = buckets(weth, "profit_raw"), buckets(weth, "profit_weth_corrected")
    print(f"\nWETH-denominated, trusted (n={len(weth):,}) — old formula vs corrected:")
    print(f"  {'bucket':>8} {'old':>7} {'corrected':>10}")
    for k in ("<=0", "0-1", "1-10", "10-100", "100+"):
        print(f"  {k:>8} {old[k]:>7} {new[k]:>10}")


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python -m simulations.recompute_profits DATASET.json [WORKERS]")
        sys.exit(1)
    name = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 1

    root = Path(__file__).parent.parent
    data_path = root / "data" / name
    if not data_path.exists():
        print(f"{data_path} not found")
        sys.exit(1)

    sandwiches = json.loads(data_path.read_text())
    progress = root / "data" / f"profit_progress_{Path(name).stem}.jsonl"

    sandwiches = recompute(sandwiches, progress, workers=workers)
    summarise(sandwiches)

    out = root / "data" / f"{Path(name).stem}_corrected.json"
    out.write_text(json.dumps(sandwiches, indent=2))
    print(f"\nwritten to {out.name} (original left untouched)")


if __name__ == "__main__":
    main()
