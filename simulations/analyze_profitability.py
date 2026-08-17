"""
analyze_profitability.py — does DCO make sandwiching stop being worth doing?

Every other metric here asks whether an attack *breaks*. This one asks
whether it is still worth attempting, which is the question that actually
governs attacker behaviour and the one Alpos et al. frame Pi^3's result
around. "83.55% disrupted" invites the reply "so one in six still works";
"attacks below N ETH are no longer profitable in expectation" does not.

The argument has three steps.

**1. DCO destroys bundle atomicity, and that is the whole point.** Today a
sandwich is a risk-free bet: the attacker submits frontrun+backrun as an
atomic bundle through MEV-Boost, and a bundle that would not be profitable
simply does not land. Losing costs nothing. Under DCO the execution order
is not known until k slots after inclusion, so the bundle cannot be
conditioned on it — the transactions are in the block and they execute
whatever order they land in. **The attacker pays gas unconditionally and
wins one time in six.**

This is not incidental. It converts

    EV_before = max(revenue - gas, 0)        (opt out when losing)
    EV_after  = (1/6) * revenue - gas        (cannot opt out)

so the attack is worth attempting only when **revenue > 6 x gas**, against
**revenue > gas** before. The bar rises six-fold.

**2. Victim slippage upper-bounds attacker revenue.** The attacker's gain
is value taken from the victim's execution, less the pool fees it pays on
both legs. So `revenue <= victim_slippage`, always. That matters because
victim slippage is the one economic quantity here that needs no flow
attribution and so does not inherit the profit-formula defect of
`detector_validation.md` Finding 8.

**3. Therefore the test is conservative.** If `victim_slippage < 6 x gas`,
then `revenue < 6 x gas`, and the attack is *provably* unprofitable in
expectation under DCO. Attacks that fail this test are not claimed to be
profitable — only that this method cannot rule them out. Every number
below is a lower bound on the deterrent effect.

**4. Step 3 only holds when the two sides are measured over the same
thing, and for half these attacks they are not.** The sanity check below
fired at **44.9%** of phase-1 attacks looking unprofitable *before* DCO,
which cannot be true of attacks profit-seeking bots executed. Both
`paper/metrics.md` §6 and `TODO.md` attributed that to a frontrun/backrun
pair straddling several victims while Qin H2 records one. **That
explanation is wrong, and it was never tested.** Two facts kill it: a
third-party swap landing between the legs in this pool breaks the replay
and the detection is dropped as untrusted before it ever reaches here
(`slippage.SIM_TOLERANCE`), and phase 1 contains **zero** detections
sharing a frontrun/backrun pair.

The real discriminator is **how many pools the attacker's own legs
touch**:

    unprofitable-looking   94% touch >1 pool per leg, median 3
    profitable-looking     20% touch >1 pool per leg, median 1
    gasUsed                412,477 against 206,890 -- exactly 2x

Slippage is nearly identical across the two groups (0.0157 vs 0.0167
ETH); the whole gap is cost. Whichever way the multi-pool structure
arises the comparison is incoherent, and in the same direction: if the
attacker is sandwiching several pools at once, revenue is understated
because we count one; if it is routing a multi-hop trade, cost is
overstated because we charge this sandwich for the whole route. Neither
is repaired by attributing extra same-pool victims.

So the fractions are reported over **single-pool legs only**, where the
gas paid and the revenue measured describe the same event. That takes
the sanity check from 46.0% to **6.8%** on phase 1 and 37.5% to **11.9%**
on phase 3, and the newly-deterred figure from an unreportable 53.2% to
**91.5%** / **87.4%**.

**5. The residual is competition, not error.** Of what still looks
unprofitable on single-pool legs, 75% (phase 1) and 83% (phase 3) sits at
`revenue/gas >= 0.90`, at five to six times the median gas. That is a
priority-gas auction bidding the rent away: at equilibrium revenue
approaches cost, so marginal attacks straddle break-even in both
directions. `LOOSE_BOUND_THRESHOLD` encoded the assumption that executed
implies *comfortably* profitable, which is false under competition — the
same unexamined assumption that sent the original diagnosis after the
wrong cause.

**What is still not measured.** Nothing here recovers revenue for the
roughly half of detections with multi-pool legs. They are excluded, not
attributed, and they are plausibly the larger attacks. Any deterrence
fraction quoted from this script must carry `n` and the restriction.

Cost: one `eth_getBlockReceipts` per block plus one receipt per attacker
leg, both checkpointed.

Usage:
    python -m simulations.analyze_profitability [dataset.json] [workers]
"""

import json
import os
import random
import sys
import time
from pathlib import Path

from data.rpc_client import w3
from dco.detection.sandwich import V2_SWAP_TOPIC, V3_SWAP_TOPIC
from dco.detection.slippage import aggregate  # noqa: F401  (kept for parity)
from simulations.measure_slippage import _key, measure

SURVIVAL = 1 / 6          # uniformity Lemma; measured rate agrees to <0.3pp
MAX_RETRIES = 6
BACKOFF_BASE = 0.75

#: Share of already-executed attacks that may look unprofitable *before* DCO
#: before the revenue bound is declared too loose to carry absolute claims.
LOOSE_BOUND_THRESHOLD = 0.05

_SWAP_TOPICS = {V2_SWAP_TOPIC.lower().removeprefix("0x"),
                V3_SWAP_TOPIC.lower().removeprefix("0x")}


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


def _gas_costs(block_number: int) -> dict[str, int]:
    """{tx hash: wei spent on gas} for every transaction in a block."""
    receipts = w3.eth.get_block_receipts(block_number)
    out = {}
    for r in receipts:
        h = r["transactionHash"]
        h = h.hex() if isinstance(h, bytes) else h
        out[_norm(h)] = int(r["gasUsed"]) * int(r.get("effectiveGasPrice", 0))
    return out


def leg_pools(tx_hash: str) -> int:
    """
    How many distinct pools this transaction swaps in.

    One for an ordinary sandwich leg. More when the attacker's leg is a
    multi-hop route or is sandwiching several pools in one transaction --
    either way its gas stops being attributable to the single pool whose
    victim slippage we measured. See step 4 of the module docstring.
    """
    receipt = w3.eth.get_transaction_receipt(tx_hash)
    pools = set()
    for log in receipt["logs"]:
        topic = log["topics"][0]
        topic = topic.hex() if isinstance(topic, (bytes, bytearray)) else str(topic)
        if _norm(topic) in _SWAP_TOPICS:
            pools.add(log["address"].lower())
    return len(pools)


def collect_leg_pools(sandwiches: list[dict], progress_path: Path | None,
                      workers: int = 1, flush_every: int = 50) -> dict[str, int]:
    """{tx hash: distinct pools swapped in} for every attacker leg."""
    cached: dict[str, int] = {}
    if progress_path and progress_path.exists():
        with open(progress_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cached[rec["t"]] = rec["p"]

    wanted = {_norm(s[leg]) for s in sandwiches
              for leg in ("frontrun_tx", "backrun_tx")}
    todo = sorted(wanted - set(cached))
    if todo:
        print(f"fetching {len(todo):,} attacker-leg receipt(s)", flush=True)

    pending: list[str] = []

    def flush():
        if pending and progress_path:
            with open(progress_path, "a") as f:
                f.write("\n".join(pending) + "\n")
                f.flush()
                os.fsync(f.fileno())
        pending.clear()

    def one(h: str):
        return h, _with_retry(lambda: leg_pools("0x" + h), f"leg {h[:10]} pools")

    def absorb(h, p):
        if p is None:
            return
        cached[h] = p
        pending.append(json.dumps({"t": h, "p": p}))
        if len(pending) >= flush_every:
            flush()

    if workers <= 1:
        for h in todo:
            absorb(*one(h))
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for h, p in ex.map(one, todo):
                absorb(h, p)
    flush()
    return cached


def _load_progress(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    done = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[rec["b"]] = rec["g"]
    return done


def collect_gas(blocks: list[int], progress_path: Path | None,
                workers: int = 1, flush_every: int = 25) -> dict[int, dict]:
    cached = _load_progress(progress_path) if progress_path else {}
    todo = [b for b in blocks if b not in cached]
    if todo:
        print(f"fetching receipts for {len(todo):,} block(s)", flush=True)

    pending: list[str] = []

    def flush():
        if pending and progress_path:
            with open(progress_path, "a") as f:
                f.write("\n".join(pending) + "\n")
                f.flush()
                os.fsync(f.fileno())
        pending.clear()

    def one(b: int):
        return b, _with_retry(lambda: _gas_costs(b), f"block {b} receipts")

    def absorb(b, g):
        if g is None:
            return
        cached[b] = g
        pending.append(json.dumps({"b": b, "g": g}))
        if len(pending) >= flush_every:
            flush()

    if workers <= 1:
        for b in todo:
            absorb(*one(b))
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for b, g in ex.map(one, todo):
                absorb(b, g)
    flush()
    return cached


def _tests(rows: list[dict]) -> dict:
    """The two profitability tests over one population of rows."""
    n = len(rows)
    if not n:
        return {"n": 0}
    unprof_before = sum(1 for r in rows if r["revenue_ub"] < r["gas_eth"])
    unprof_after = sum(1 for r in rows if r["revenue_ub"] < r["gas_eth"] / SURVIVAL)
    gases = sorted(r["gas_eth"] for r in rows)
    revs = sorted(r["revenue_ub"] for r in rows)

    # Of the attacks that look unprofitable before DCO, how many are merely
    # *marginal* rather than absurd. This is what distinguishes a measurement
    # defect from ordinary competition: an attack at revenue/gas = 0.97 is one
    # a bot could rationally have run and lost, while one at 0.1 is a number
    # we got wrong. Measured on single-pool legs, the residual clusters hard
    # against 1.0 -- phase 3 has 14 of 17 at >= 0.91, at 5-6x the gas of the
    # rest -- which is the signature of a priority-gas auction bidding rent
    # away, not of a broken bound.
    marginal = [r for r in rows
                if r["gas_eth"] > 0
                and 0.9 <= r["revenue_ub"] / r["gas_eth"] < 1.0]
    return {
        "near_breakeven": len(marginal),
        "near_breakeven_share_of_unprofitable":
            len(marginal) / unprof_before if unprof_before else None,
        "n": n,
        "median_gas_eth": gases[n // 2],
        "mean_gas_eth": sum(gases) / n,
        "median_revenue_ub_eth": revs[n // 2],
        # Break-even revenue an attacker now needs, from the median cost of
        # actually running the attack.
        "breakeven_before_eth": gases[n // 2],
        "breakeven_after_eth": gases[n // 2] / SURVIVAL,
        "unprofitable_before": unprof_before,
        "unprofitable_before_share": unprof_before / n,
        "unprofitable_after": unprof_after,
        "unprofitable_after_share": unprof_after / n,
        "newly_deterred": unprof_after - unprof_before,
        "newly_deterred_share": (unprof_after - unprof_before) / n,
        # SANITY CHECK, and it is load-bearing. Every attack here was actually
        # executed by a profit-seeking bot, so almost none should look
        # unprofitable BEFORE DCO. When many do, the revenue bound and the gas
        # cost are not describing the same event and the fractions cannot
        # carry absolute claims. The threshold shift is unaffected either way:
        # it is a ratio of costs and uses no revenue estimate.
        "revenue_bound_unreliable": unprof_before / n > LOOSE_BOUND_THRESHOLD,
    }


def evaluate(sandwiches: list[dict], slippage_records: list[dict],
             gas_by_block: dict[int, dict],
             pools_by_tx: dict[str, int] | None = None) -> dict:
    """
    Join slippage with gas and apply the two profitability tests.

    Reported over two populations. `all` is every detection with trusted
    slippage and gas; `single_pool` restricts to attacks whose frontrun *and*
    backrun each swap in exactly one pool, which is the population where the
    gas paid and the revenue measured describe the same event. Step 4 of the
    module docstring is why that restriction exists and what it fixes.

    With `pools_by_tx` absent the restriction cannot be applied and only
    `all` is populated -- the caller is then in exactly the position this
    script was in before 2026-08-12, and the report says so rather than
    silently presenting the unrestricted fractions as sound.
    """
    slip = {}
    for r in slippage_records:
        if r.get("trusted") and r.get("slippage_weth") is not None:
            slip[(r["block_number"], r["pool_address"], _norm(r["frontrun_tx"]))] = \
                r["slippage_weth"]

    rows = []
    for s in sandwiches:
        k = (s["block_number"], s["pool_address"], _norm(s["frontrun_tx"]))
        if k not in slip:
            continue
        gas = gas_by_block.get(s["block_number"])
        if gas is None:
            continue
        cost = sum(gas.get(_norm(s[leg]), 0) for leg in ("frontrun_tx", "backrun_tx"))
        if cost <= 0:
            continue
        legs = [_norm(s[leg]) for leg in ("frontrun_tx", "backrun_tx")]
        npools = (max((pools_by_tx or {}).get(h, 0) for h in legs)
                  if pools_by_tx else None)
        rows.append({"revenue_ub": slip[k], "gas_eth": cost / 1e18,
                     "leg_pools": npools})

    if not rows:
        return {"n": 0, "all": {"n": 0}, "single_pool": {"n": 0}}

    # `leg_pools == 0` means the receipt showed no Swap at all in that leg,
    # which should not happen for a detected sandwich; excluded from the
    # restricted population rather than being read as "single pool".
    single = [r for r in rows if r["leg_pools"] == 1] if pools_by_tx else []
    report = {"n": len(rows), "all": _tests(rows), "single_pool": _tests(single),
              "has_pool_data": bool(pools_by_tx),
              "n_multi_pool": sum(1 for r in rows if (r["leg_pools"] or 0) > 1)}
    # Kept flat for the fields other code and the write-ups already read.
    report.update({k: v for k, v in report["all"].items() if k != "n"})
    return report


def _print_population(label: str, r: dict) -> None:
    if not r.get("n"):
        print(f"\n  {label}: no rows")
        return
    print(f"\n  {label} (n={r['n']:,})")
    print(f"    median attacker gas cost (frontrun+backrun): "
          f"{r['median_gas_eth']:.5f} ETH")
    print(f"    median revenue upper bound (victim slippage): "
          f"{r['median_revenue_ub_eth']:.5f} ETH")
    print(f"    break-even BEFORE DCO {r['breakeven_before_eth']:.5f} ETH   "
          f"UNDER DCO {r['breakeven_after_eth']:.5f} ETH   <- 6x")
    # The flag distinguishes "this number is wrong" from "these attacks were
    # marginal". A residual that is mostly near break-even is competition, not
    # mismeasurement, and labelling it CANNOT BE TRUE would be the same
    # unexamined assumption -- executed implies comfortably profitable -- that
    # sent the original diagnosis after the wrong cause.
    marginal_share = r.get("near_breakeven_share_of_unprofitable")
    if not r["revenue_bound_unreliable"]:
        flag = ""
    elif marginal_share is not None and marginal_share >= 0.5:
        flag = f"   <-- {marginal_share:.0%} of them marginal, see below"
    else:
        flag = "   <-- CANNOT BE TRUE"
    print(f"    provably unprofitable BEFORE DCO: {r['unprofitable_before']:,} "
          f"({r['unprofitable_before_share']:.1%}){flag}")
    print(f"    provably unprofitable UNDER DCO:  {r['unprofitable_after']:,} "
          f"({r['unprofitable_after_share']:.1%})")
    print(f"    NEWLY deterred by DCO:            {r['newly_deterred']:,} "
          f"({r['newly_deterred_share']:.1%})")


def _print(r: dict) -> None:
    if not r.get("n"):
        print("no sandwiches with both trusted slippage and gas data")
        return
    print(f"\n{'=' * 72}\nPROFITABILITY UNDER DCO — {r['n']:,} attacks with both "
          f"trusted slippage and gas\n{'=' * 72}")

    _print_population("ALL detections", r["all"])

    if not r.get("has_pool_data"):
        print("\n  *** No attacker-leg pool data, so the fractions above are the "
              "unrestricted\n      ones and are NOT reportable. Re-run to collect "
              "leg receipts. ***")
        return

    print(f"\n  Of these, {r['n_multi_pool']:,} have an attacker leg swapping in "
          f">1 pool.")
    _print_population("SINGLE-POOL LEGS ONLY  <-- the reportable population",
                      r["single_pool"])

    sp = r["single_pool"]
    print("\n  Why the restriction. For a multi-pool leg the gas paid and the")
    print("  revenue measured describe different events: either the attacker is")
    print("  sandwiching several pools and we count one, or it is routing a")
    print("  multi-hop trade and we charge this sandwich for the whole route.")
    print("  Both break the comparison the same way. This is NOT the")
    print("  several-victims-per-pool story previously recorded — such a swap")
    print("  breaks the replay and the detection is dropped as untrusted first.")

    if sp.get("revenue_bound_unreliable"):
        share = sp.get("near_breakeven_share_of_unprofitable")
        print(f"\n  Residual above the {LOOSE_BOUND_THRESHOLD:.0%} sanity "
              f"threshold: {sp['unprofitable_before_share']:.1%}.")
        if share is not None:
            print(f"  Of those, {sp['near_breakeven']:,} "
                  f"({share:.0%}) sit at revenue/gas >= 0.90 — i.e. they are")
            print("  MARGINAL, not mismeasured, and they run at several times the")
            print("  median gas. That is what a priority-gas auction looks like when")
            print("  it bids the rent away: at equilibrium revenue approaches cost,")
            print("  so attacks straddle break-even in both directions.")
        print("\n  The threshold assumed executed => comfortably profitable, which")
        print("  is false under competition. Quote the fractions with n and the")
        print("  single-pool restriction attached — not bare, and not withheld.")
    elif sp.get("n"):
        print("\n  Sanity check passes. Conservative: revenue is upper-bounded by")
        print("  victim slippage, so an attack failing the test is provably")
        print("  unprofitable while one passing it is merely not ruled out —")
        print("  these are lower bounds on deterrence.")

    print("\n  The BREAK-EVEN SHIFT is unaffected by any of this: it is a ratio")
    print("  of costs and uses no revenue estimate.")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "bps2_phase1.json"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    data_dir = Path(__file__).parent.parent / "data"
    stem = Path(name).stem

    with open(data_dir / name) as f:
        sandwiches = json.load(f)

    slip_progress = data_dir / f"slippage_progress_{stem}.jsonl"
    if not slip_progress.exists():
        print(f"{slip_progress.name} not found — run measure_slippage first")
        sys.exit(1)
    records, _ = measure(sandwiches, progress_path=slip_progress, workers=1)

    blocks = sorted({s["block_number"] for s in sandwiches})
    gas = collect_gas(blocks, data_dir / f"gas_progress_{stem}.jsonl", workers)
    pools = collect_leg_pools(sandwiches,
                              data_dir / f"legpools_progress_{stem}.jsonl", workers)

    report = evaluate(sandwiches, records, gas, pools)
    _print(report)
    with open(data_dir / f"profitability_{stem}.json", "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nSaved to data/profitability_{stem}.json")


if __name__ == "__main__":
    main()
