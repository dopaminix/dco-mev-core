"""
analyze_victim_sizes.py — Disruption by victim trade size, pre- and post-H2.

This is the breakdown `paper_outline.md` §8 reports instead of profit buckets,
and until now it had no script: the table was produced ad hoc and the numbers
could not be regenerated. That mattered when the headline moved to a post-H2
count (`detector_validation.md` Findings 10-11), because the subset line —
*"n=4,194 of 6,330"* — needs a real recount rather than arithmetic, and there
was nothing to re-run.

Why victim size and not attacker profit
---------------------------------------
Victim size is read from a **single** Swap event and needs no attribution, so
it survives the profit-formula defect of `detector_validation.md` Finding 8.
Attacker profit needs both a correct frontrun/backrun pairing and a correct
attribution of value to an account, and neither holds reliably on this corpus.

What "victim WETH in" means, and why some detections have none
---------------------------------------------------------------
The victim's *input* leg, denominated in WETH. If the victim sold WETH the
amount is exact; if it bought WETH the input is some other token and there is
no on-chain ETH denominator without a price oracle, which `TODO.md` item 4
declined to build. Those detections are excluded from the table and counted, so
the subset size is stated rather than implied.

The H2 question
---------------
Both headline datasets predate block-global one-to-one pairing, so they contain
detections the current detector would not emit. `--post-h2` applies
`h2_retrofit.apply_h2` first, which is exact for that rule (H2 only ever
removes). Run both ways: the point of the table is that the rate is flat across
three orders of magnitude, and that claim should not depend on which population
it is computed over.

Usage:
    python -m simulations.analyze_victim_sizes [--post-h2] [workers]
"""

import json
import math
import os
import sys
from pathlib import Path

from dco.detection.pool_state import WETH, pool_tokens
from simulations.h2_retrofit import HEADLINE_DATASETS, apply_h2
from simulations.replay_through_dco import _key, _load_replay_progress

ROOT = Path(__file__).parent.parent

#: Upper bounds in ETH; the last bucket is open-ended. Matches the table in
#: `paper_outline.md` §8 so the two are comparable line for line.
BOUNDS_ETH = (0.1, 1.0, 10.0, 100.0)


def bucket_of(weth_in: float) -> str:
    lo = 0.0
    for hi in BOUNDS_ETH:
        if weth_in < hi:
            return f"<{hi:g} ETH" if lo == 0 else f"{lo:g}-{hi:g} ETH"
        lo = hi
    return f"{BOUNDS_ETH[-1]:g}+ ETH"


def _order() -> list[str]:
    out, lo = [], 0.0
    for hi in BOUNDS_ETH:
        out.append(f"<{hi:g} ETH" if lo == 0 else f"{lo:g}-{hi:g} ETH")
        lo = hi
    return out + [f"{BOUNDS_ETH[-1]:g}+ ETH"]


def wald_ci(disrupted: int, n: int) -> tuple[float, float]:
    """
    Normal-approximation 95% interval, matching the published table.

    Wilson would be better at the thin end and is deliberately not used here:
    the point of re-running is to check whether the *population* changed the
    answer, and swapping the interval at the same time would confound the two.
    The thin buckets are flagged in the output instead.
    """
    if n == 0:
        return float("nan"), float("nan")
    p = disrupted / n
    half = 1.96 * math.sqrt(max(p * (1 - p), 0.0) / n)
    return max(0.0, p - half), min(1.0, p + half)


def victim_weth_in(s: dict, token0: str, token1: str) -> float | None:
    """The victim's input amount in ETH, or None if its input is not WETH."""
    token_in = token0 if s["victim_direction"] == "0to1" else token1
    if token_in != WETH:
        return None
    return int(s["victim_amount_in"]) / 1e18


def collect_tokens(pools: list[str], progress_path: Path,
                   workers: int = 4) -> dict[str, tuple[str, str]]:
    """{pool: (token0, token1)}, checkpointed. Immutable per pool, so cheap."""
    cached: dict[str, tuple[str, str]] = {}
    if progress_path.exists():
        with open(progress_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cached[rec["p"]] = (rec["t0"], rec["t1"])

    todo = [p for p in pools if p not in cached]
    if todo:
        print(f"fetching tokens for {len(todo):,} pool(s)", flush=True)

    pending: list[str] = []

    def flush():
        if pending:
            with open(progress_path, "a") as f:
                f.write("\n".join(pending) + "\n")
                f.flush()
                os.fsync(f.fileno())
        pending.clear()

    def one(p: str):
        try:
            return p, pool_tokens(p)
        except Exception as e:                      # noqa: BLE001
            print(f"  {p[:12]}: {e}", file=sys.stderr)
            return p, None

    def absorb(p, t):
        if t is None:
            return
        cached[p] = t
        pending.append(json.dumps({"p": p, "t0": t[0], "t1": t[1]}))
        if len(pending) >= 50:
            flush()

    if workers <= 1:
        for p in todo:
            absorb(*one(p))
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for p, t in ex.map(one, todo):
                absorb(p, t)
    flush()
    return cached


def tabulate(sandwiches: list[dict], verdicts: dict[str, dict],
             tokens: dict[str, tuple[str, str]]) -> dict:
    rows: dict[str, dict[str, int]] = {}
    no_weth = no_verdict = no_tokens = 0

    for s in sandwiches:
        tok = tokens.get(s["pool_address"])
        if tok is None:
            no_tokens += 1
            continue
        weth_in = victim_weth_in(s, *tok)
        if weth_in is None:
            no_weth += 1
            continue
        cached = verdicts.get(s["block_number"])
        intact = None if cached is None else cached["r"].get(_key(s))
        if intact is None:
            no_verdict += 1
            continue
        r = rows.setdefault(bucket_of(weth_in), {"disrupted": 0, "n": 0})
        r["n"] += 1
        r["disrupted"] += not intact

    total_n = sum(r["n"] for r in rows.values())
    total_d = sum(r["disrupted"] for r in rows.values())
    return {"buckets": rows, "n": total_n, "disrupted": total_d,
            "excluded_non_weth": no_weth, "excluded_no_verdict": no_verdict,
            "excluded_no_tokens": no_tokens}


def _print(label: str, t: dict, population: int) -> None:
    print(f"\n{label}")
    print(f"  {'victim WETH in':>14} {'n':>7} {'disrupted':>10} {'95% CI':>18}")
    for b in _order():
        r = t["buckets"].get(b)
        if not r or not r["n"]:
            continue
        lo, hi = wald_ci(r["disrupted"], r["n"])
        thin = "   <-- thin" if r["n"] < 30 else ""
        print(f"  {b:>14} {r['n']:>7,} {r['disrupted'] / r['n']:>9.1%} "
              f"   [{lo:.1%}, {hi:.1%}]{thin}")
    if t["n"]:
        print(f"  {'all buckets':>14} {t['n']:>7,} "
              f"{t['disrupted'] / t['n']:>9.1%}")
    print(f"  WETH-denominated subset: n={t['n']:,} of {population:,}"
          f"  (excluded: {t['excluded_non_weth']:,} non-WETH input, "
          f"{t['excluded_no_verdict']:,} without a replay verdict, "
          f"{t['excluded_no_tokens']:,} whose pool tokens could not be fetched)")
    if t["excluded_no_tokens"]:
        # A transient RPC failure and a real exclusion look identical in the
        # subset size, which is how a rate-limited run once produced a table
        # 246 detections short and no warning. Re-running resumes.
        print(f"  *** {t['excluded_no_tokens']:,} pool(s) unresolved — this "
              f"table is INCOMPLETE. Re-run to retry only those. ***")


def main():
    args = sys.argv[1:]
    post_h2 = "--post-h2" in args
    workers = int(next((a for a in args if a.isdigit()), 4))

    sandwiches: list[dict] = []
    verdicts: dict[str, dict] = {}
    for name in HEADLINE_DATASETS:
        with open(ROOT / "data" / name) as f:
            data = json.load(f)
        stem = Path(name).stem.removesuffix("_corrected")
        verdicts.update(_load_replay_progress(
            ROOT / "data" / f"replay_progress_{stem}.jsonl"))
        sandwiches.extend(apply_h2(data) if post_h2 else data)

    if not verdicts:
        print("no replay progress — run replay_through_dco first")
        sys.exit(1)

    pools = sorted({s["pool_address"] for s in sandwiches})
    tokens = collect_tokens(pools, ROOT / "data" / "pool_tokens.jsonl", workers)

    t = tabulate(sandwiches, verdicts, tokens)
    _print(f"DISRUPTION BY VICTIM TRADE SIZE — {'post-H2' if post_h2 else 'pre-H2'}",
           t, len(sandwiches))

    print("\n  Flat across three orders of magnitude is the claim, and it is what")
    print("  the uniformity Lemma predicts: the permutation cannot see how large")
    print("  a trade is. Buckets marked thin are reported, not quoted.")

    out = ROOT / "data" / f"victim_sizes_{'post_h2' if post_h2 else 'pre_h2'}.json"
    with open(out, "w") as f:
        json.dump({"post_h2": post_h2, "population": len(sandwiches), **t}, f, indent=1)
    print(f"\nSaved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
