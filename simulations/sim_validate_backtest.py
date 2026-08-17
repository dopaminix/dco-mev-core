"""
sim_validate_backtest.py — Phase 2's gate: does the simulator reproduce the
backtest before it is trusted to predict anything?

`paper/simulation_design.md` §6 defines eight checks (V1-V8). Every one is a
quantity the historical pipeline already measured over real attacks, and the
simulator must reproduce it while driven by a **non-adaptive** attacker --
because everything the backtest measured was produced by exactly that
behaviour. Until this passes, no adaptive result from Phase 3 means anything.

Multi-seed, and that is not a detail
------------------------------------
Each check runs over several independent seeds and is compared as
`mean +/- sd`, not as a single number against a fixed tolerance.

That was forced by a measurement. The victim-slippage reduction is a *ratio of
sums* over a heavy-tailed slippage distribution -- a handful of large attacks
dominate the total -- and its seed-to-seed standard deviation is **3.3
percentage points**, which is larger than the +/-3pp tolerance §6 originally
gave it. A single run could therefore have failed, or passed, on noise alone.

The same caution applies to the historical target: 85.65% was measured over
428 attacks pooled across three BPS-2 phases, so it carries sampling error of
its own, of a similar order. Comparing one noisy number against another noisy
number with a tight tolerance tests luck, not agreement.

A check passes when the historical value lies within `z_pass` standard
deviations of the simulated mean, so tolerance is set by the metric's own
variability rather than by a guess.

Usage:
    python -m simulations.sim_validate_backtest [N_BLOCKS] [N_SEEDS]
"""

import json
import statistics as st
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from sim.agents.adversary import HashGrindingSandwicher, NaiveSandwicher
from sim.metrics import (
    backrun_revert_rate,
    disruption_by_victim_size,
    disruption_rate,
    evaluate_attacks,
    ordinary_swap_degradation,
    protection_distribution,
    slippage_summary,
)
from sim.rng import Rngs
from sim.world import World, WorldConfig

OUT = Path(__file__).parent.parent / "data" / "sim_validation.json"

DEFAULT_BLOCKS = 800
DEFAULT_SEEDS = 6
Z_PASS = 2.5          # historical value must sit within this many sd of the mean


@dataclass
class Check:
    key: str
    label: str
    target: float
    note: str = ""
    # One-sided checks: V5 is an upper bound, not a point estimate.
    upper_bound_only: bool = False


CHECKS = [
    Check("disruption", "V1  disruption rate", 0.8333,
          "theory 5/6; historical 83.55% of 6,330"),
    Check("slippage_reduction", "V2  victim slippage reduction", 0.8565,
          "historical, 428 attacks over 3 phases"),
    Check("unprotected", "V3  victims recovering <=1%", 0.1600,
          "IS the 1/6 the Lemma predicts -- the load-bearing half of V3"),
    Check("degraded_1pct", "V5  ordinary swaps degraded >1%", 0.167,
          "historical figure is an UPPER BOUND", upper_bound_only=True),
]

# Reported, but NOT pass/fail. Each has a stated reason why an exact match
# would be the wrong thing to demand.
INFORMATIONAL = [
    Check("fully_protected", "V3b victims recovering >=99%", 0.7360,
          "sim is MORE binary: its attacks are perfectly matched by "
          "construction, while 37% of real detections fail Qin H5"),
]


def run_one(seed: int, n_blocks: int, policy: str = "dco",
            grinding: bool = False) -> dict:
    """One seeded run, returning every validation quantity."""
    world = World(config=WorldConfig(seed=seed, n_blocks=n_blocks,
                                     policy=policy))
    cls = HashGrindingSandwicher if grinding else NaiveSandwicher
    adversary = cls(rng=Rngs(seed).for_("adversary"))
    world.run(adversary=adversary)

    outcomes = evaluate_attacks(world, adversary)
    d = disruption_rate(outcomes)
    s = slippage_summary(outcomes)
    sf = slippage_summary(outcomes, faithful=True)
    p = protection_distribution(outcomes)
    pf = protection_distribution(outcomes, faithful=True)
    b = backrun_revert_rate(outcomes)
    g = ordinary_swap_degradation(world)

    same_eoa = [o for o in outcomes if o.same_eoa]
    survived_same_eoa = sum(1 for o in same_eoa if o.survived)

    return {
        "n_attacks": d["n"],
        "disruption": d["disruption_rate"],
        "z": d["z"],
        "slippage_reduction": s.get("slippage_reduction"),
        "slippage_reduction_faithful": sf.get("slippage_reduction"),
        "fully_protected": p.get("fully_protected_share"),
        "unprotected": p.get("unprotected_share"),
        "unprotected_faithful": pf.get("unprotected_share"),
        "backrun_first": b["rate"],
        "same_eoa_share": b["same_eoa_share"],
        "degraded_1pct": g.get("degraded_beyond_1pct_share"),
        # V8: survival among same-EOA adjacent-nonce attacks must still be 1/6.
        "same_eoa_survival": (survived_same_eoa / len(same_eoa)
                              if same_eoa else None),
        "by_size": disruption_by_victim_size(outcomes),
    }


def summarize(runs: list[dict], key: str) -> tuple[float, float]:
    vals = [r[key] for r in runs if r.get(key) is not None]
    if not vals:
        return float("nan"), float("nan")
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)


def main():
    n_blocks = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_BLOCKS
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_SEEDS

    t0 = time.time()
    print(f"running {n_seeds} seeds x {n_blocks} blocks ...", flush=True)
    runs = [run_one(s, n_blocks) for s in range(n_seeds)]

    print(f"\n{'=' * 78}")
    print("PHASE 2 VALIDATION GATE — simulator vs backtest, non-adaptive attacker")
    print(f"{'=' * 78}")
    total_attacks = sum(r["n_attacks"] for r in runs)
    print(f"\n  {n_seeds} seeds x {n_blocks} blocks, {total_attacks:,} attacks total\n")
    print(f"  {'check':<38}{'simulated':>18}{'historical':>12}{'':>6}")
    print(f"  {'-' * 74}")

    passed = {}
    for check in CHECKS:
        mean, sd = summarize(runs, check.key)
        if check.upper_bound_only:
            ok = mean <= check.target
        else:
            ok = abs(mean - check.target) <= max(Z_PASS * sd, 0.005)
        passed[check.key] = ok
        print(f"  {check.label:<38}{mean:>10.4f} ±{sd:<6.4f}{check.target:>12.4f}"
              f"{'  ok' if ok else '  FAIL':>6}")
        if check.note:
            print(f"  {'':<38}{check.note}")

    for check in INFORMATIONAL:
        mean, sd = summarize(runs, check.key)
        print(f"  {check.label:<38}{mean:>10.4f} ±{sd:<6.4f}{check.target:>12.4f}"
              f"{'  info':>6}")
        print(f"  {'':<38}{check.note}")

    # V4 -- tested as a MECHANISM, not against a fixed rate, because the two
    # historical figures it would be compared against are mutually
    # inconsistent. `threat_model.md` §3.1.1 measures 85.2% of sandwiches
    # putting both legs on one EOA (2026, 800-sandwich set), while
    # `metrics.md` §5.1 measures 3.1% backrun inversion (2023, BPS-2 phases,
    # one of which reports 0.0%).
    #
    # They cannot both describe the same population. A backrun can only be
    # placed ahead of its frontrun when the legs are on DIFFERENT senders --
    # the constrained sort forbids it otherwise -- and among those it happens
    # half the time. So inversion = (1 - same_eoa) / 2, and 3.1% inversion
    # implies a same-EOA rate of 93.8%, not 85.2%.
    #
    # The mechanism is dataset-independent and is what the simulator should be
    # held to; the rate is whatever the calibrated same-EOA share implies.
    m4, sd4 = summarize(runs, "backrun_first")
    me, _ = summarize(runs, "same_eoa_share")
    predicted = (1 - me) / 2
    v4_ok = abs(m4 - predicted) <= max(2.5 * sd4, 0.01)
    print(f"\n  V4  backrun inversion follows (1 - same_eoa)/2")
    print(f"      {'observed':<32}{m4:>10.4f} ±{sd4:<6.4f}"
          f"{predicted:>12.4f}{'  ok' if v4_ok else '  FAIL':>6}")
    print(f"      same-EOA share {me:.3f}; historical 3.1% inversion would "
          f"require {1 - 2 * 0.031:.3f}")

    # V6 -- flatness across victim size, not a level.
    spreads = []
    for r in runs:
        rates = [b["disruption_rate"] for b in r["by_size"]]
        if rates:
            spreads.append(max(rates) - min(rates))
    v6_ok = bool(spreads) and st.mean(spreads) < 0.10
    print(f"\n  {'V6  disruption flat across victim size':<38}"
          f"{'spread ' + format(st.mean(spreads), '.4f'):>18}"
          f"{'<0.10':>12}{'  ok' if v6_ok else '  FAIL':>6}")

    # V8 -- nonce-constrained survival is still exactly 1/6.
    m8, sd8 = summarize(runs, "same_eoa_survival")
    v8_ok = abs(m8 - 1 / 6) <= max(Z_PASS * sd8, 0.005)
    print(f"  {'V8  same-EOA adjacent-nonce survival':<38}{m8:>10.4f} ±{sd8:<6.4f}"
          f"{1 / 6:>12.4f}{'  ok' if v8_ok else '  FAIL':>6}")

    # V7 -- the simulator must reproduce the XOR key's collapse under grinding.
    print(f"\n  V7  ordering-key soundness (the test an idealised shuffle fails)")
    v7 = {}
    for policy, grinding, label, target in (
        ("dco_xor", True, "XOR key + hash grinder", 0.7488),
        ("dco_xor", False, "XOR key + naive", 0.8333),
        ("dco", True, "H(tx||R) + hash grinder", 0.8333),
    ):
        rs = [run_one(s, n_blocks, policy=policy, grinding=grinding)
              for s in range(max(3, n_seeds // 2))]
        m, sd = summarize(rs, "disruption")
        ok = abs(m - target) <= max(Z_PASS * sd, 0.01)
        v7[label] = {"mean": m, "sd": sd, "target": target, "ok": ok}
        print(f"      {label:<32}{m:>10.4f} ±{sd:<6.4f}{target:>12.4f}"
              f"{'  ok' if ok else '  FAIL':>6}")

    all_ok = (all(passed.values()) and v4_ok and v6_ok and v8_ok
              and all(v["ok"] for v in v7.values()))

    # Reported alongside the gate, not as part of it: what the same runs say
    # once a displaced backrun is required to hold what it sells.
    mf, sdf = summarize(runs, "slippage_reduction_faithful")
    muf, _ = summarize(runs, "unprotected_faithful")
    print(f"\n  balance-faithful variant (see sim/metrics.AttackOutcome):")
    print(f"      slippage reduction {mf:.4f} ±{sdf:.4f}   unprotected {muf:.4f}")

    print(f"\n  {'GATE PASSED' if all_ok else 'GATE FAILED'} "
          f"({time.time() - t0:.0f}s)")

    OUT.write_text(json.dumps(
        {"runs": runs, "v7": v7, "passed": passed,
         "config": {"n_blocks": n_blocks, "n_seeds": n_seeds}}, indent=1))
    print(f"  Saved to data/{OUT.name}\n")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
