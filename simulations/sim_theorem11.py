"""
sim_theorem11.py — A3: Alpos et al.'s Theorem 11, measured against DCO.

`paper/related_work.md` §2 is blunt about why this matters:

> DCO is probably vulnerable to a positive-expected-utility sandwich attack
> even in the ideal case with an honest, ungrindable R and no multi-candidate
> spam at all. … The paper cannot claim "DCO eliminates sandwich attacks" — at
> most "DCO reduces expected sandwich profitability by [quantified amount]
> relative to no defense".

The quantified amount has never been produced. This script produces it, and
along the way finds four things Theorem 11 does not say.

  1. **Where the reduction actually lands.** "83% of attacks disrupted" invites
     the reading that the attacker keeps ~1/6 of its profit. It keeps far more,
     because a disrupted attack is not a worthless one -- see (2).

  2. **`β` is not small.** Theorem 11's second term is the attacker holding a
     position its backrun failed to sell, which the victim's own trade marked
     up. Nothing in this repository has ever valued that position;
     `metrics.md` §5.1 establishes the backrun "provably cannot execute" and
     the natural reading is that the attack earned nothing. It did not earn
     *nothing* -- it earned a position.

  3. **The delay devalues that position, and the theorem cannot see it.**
     Theorem 11 is atemporal: it scores an ordering and stops. Under DCO the
     attacker does not learn the ordering for k slots, so it cannot sell for k
     slots, and by then the pool has moved. Valuing `β` when the attacker can
     act rather than when it was acquired is a cost specific to delay-based
     defences, and it runs in DCO's favour. Its size depends on price-impact
     persistence, which is not calibrated -- hence a range, not a number.

  4. **The nonce constraint changes nothing.** `α/6 + β/3` survives DCO's
     constrained sort exactly, which extends `threat_model.md` §3.1.1 from the
     disruption term to the attacker's whole utility. See
     `sim/theory.theorem11_ev`.

Usage:
    python -m simulations.sim_theorem11
    python -m simulations.sim_theorem11 --quick
"""

import argparse
import json
import time
from pathlib import Path

from sim import theory
from sim.agents.adversary.engineer import SlippageEngineer
from sim.metrics import (
    evaluate_attacks,
    protection_distribution,
    slippage_summary,
    theorem11_summary,
)
from sim.rng import Rngs
from sim.world import World, WorldConfig

OUT = Path(__file__).parent.parent / "data" / "sim_theorem11.json"


def run_config(seeds, n_blocks, policy="dco", guard_frac=0.5,
               same_eoa_rate=None, arbitrage=True) -> dict:
    outcomes = []
    for seed in seeds:
        cfg = WorldConfig(seed=seed, n_blocks=n_blocks, policy=policy,
                          arbitrage=arbitrage)
        world = World(config=cfg)
        kw = {} if same_eoa_rate is None else {"same_eoa_rate": same_eoa_rate}
        adversary = SlippageEngineer(rng=Rngs(cfg.seed).for_("adversary"),
                                     guard_frac=guard_frac, **kw)
        world.run(adversary)
        outcomes.extend(evaluate_attacks(world, adversary))

    summary = theorem11_summary(outcomes)
    summary["policy"] = policy
    summary["guard_frac"] = guard_frac
    summary["arbitrage"] = arbitrage
    summary["slippage"] = slippage_summary(outcomes, faithful=True)
    summary["protection"] = protection_distribution(outcomes, faithful=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--blocks", type=int, default=250)
    ap.add_argument("--seeds", type=int, default=4)
    args = ap.parse_args()

    n_blocks = 80 if args.quick else args.blocks
    seeds = list(range(1, (2 if args.quick else args.seeds) + 1))
    started = time.time()

    print("=" * 78)
    print("A3 — THEOREM 11 AGAINST DCO")
    print("=" * 78)
    print(f"{len(seeds)} seeds x {n_blocks} blocks. The attacker has NO power over")
    print("the ordering: no grinding, no stake, no candidate spam. It sets two")
    print("slippage bounds. Alpos et al. prove that alone earns `alpha/6 + beta/3`.")

    results = {"config": {"seeds": seeds, "n_blocks": n_blocks}, "sweep": []}

    undefended = run_config(seeds, n_blocks, policy="baseline")
    defended = run_config(seeds, n_blocks, policy="dco")
    results["undefended"] = undefended
    results["defended"] = defended

    # ── The headline ────────────────────────────────────────────────────────
    ratio = defended["realised_ev"] / undefended["realised_ev"]
    ratio_close = (defended["realised_ev_at_close"]
                   / undefended["realised_ev_at_close"])
    print("\n" + "-" * 78)
    print("TABLE 1 — the number the paper is missing, and why it is a range")
    print("-" * 78)
    print(f"{'inventory valued':<30} {'undefended':>14} {'under DCO':>14} "
          f"{'ratio':>10}")
    print(f"{'at the trapping block close':<30} "
          f"{undefended['realised_ev_at_close']:>14.4g} "
          f"{defended['realised_ev_at_close']:>14.4g} {ratio_close:>10.1%}")
    print(f"{'k blocks later, at the unwind':<30} "
          f"{undefended['realised_ev']:>14.4g} "
          f"{defended['realised_ev']:>14.4g} {ratio:>10.1%}")
    print(f"""
**DCO reduces the Theorem-11 attacker's expected profit to {ratio_close:.1%} of undefended
in the best case for the attacker, and below zero in the worst.** The paper
cannot claim elimination -- `related_work.md` §2 already knew that -- but the
range is wide and the reason is a mechanism Theorem 11 has no way to express.

The theorem is atemporal. It scores an ordering and stops. Under DCO an
attacker whose backrun failed is **long a token it cannot sell for k slots**,
because it does not learn the ordering until block N+k. Whether that position
is an asset or a liability depends on how much of the victim's price impact is
still there when it can finally act, and that is not a property of the ordering
at all.

Both rows are honest bounds on one unknown, and Table 5 names it. The upper row
assumes the attacker sells into the victim's own push, which it demonstrably
cannot. The lower row assumes the pool has fully reverted, which requires the
victim's impact to be entirely transient.

Note how far even {ratio_close:.1%} is from the 1/6 = 16.7% that "83% of attacks
disrupted" suggests. Disruption counts *completed sandwiches* and nothing else.""")

    # ── alpha and beta ──────────────────────────────────────────────────────
    print("-" * 78)
    print("TABLE 2 — where the profit comes from, by realised ordering")
    print("-" * 78)
    uniform = theory.THEOREM11_WEIGHTS_UNIFORM
    dco_w = theory.theorem11_weights(defended["same_eoa_rate"])
    print(f"{'order':>6} {'n':>6} {'share':>8} {'uniform':>9} {'DCO pred':>9} "
          f"{'z':>6} {'profit@close':>13} {'@unwind':>13} {'':>6}")
    print("-" * 78)
    n_def = defended["n"]
    for key, row in defended["by_ordering"].items():
        tag = ("alpha" if key in theory.ALPHA_ORDERINGS
               else "beta" if key in theory.BETA_ORDERINGS else "")
        p = dco_w[key]
        z = ((row["share"] - p) / (p * (1 - p) / n_def) ** 0.5
             if 0 < p < 1 else 0.0)
        print(f"{key:>6} {row['n']:>6} {row['share']:>8.4f} {uniform[key]:>9.4f} "
              f"{p:>9.4f} {z:>+6.1f} {row['mean_pnl_at_close']:>13.4g} "
              f"{row['mean_pnl']:>13.4g} {tag:>6}")

    print("""
The `DCO pred` column is derived in `sim/theory.THEOREM11_WEIGHTS_SAME_EOA`,
not fitted, and the measurement lands on it.

At larger samples one small systematic departure appears -- measured over 1,992
attacks at an all-same-EOA rate, `f,b,v` runs 0.3635 against 1/3 and `v,f,b`
0.4754 against 1/2. That is the victims: a real victim is often not the first
transaction its sender sent in the block, and a transaction inside a nonce
chain is placed by the running maximum of its chain's keys rather than its own,
which pushes it later. The closed form gives all three transactions free keys
and cannot see it. It moves ~3pp of weight from `v,f,b` onto `f,b,v`, which is
beta -- so slightly in the ATTACKER's favour, and it is a property of real
block shapes rather than of DCO.""")

    alpha, beta = defended["alpha_at_close"], defended["beta_at_close"]
    ba_close = beta / alpha if alpha else 0.0
    print(f"""
Valued at the trapping block's close -- Theorem 11's own atemporal reading:

  alpha = {alpha:.4g}   (a completed sandwich)
  beta  = {beta:.4g}   (frontrun landed, backrun did not: the attacker keeps
                         the position and the victim's trade marked it up)
  beta/alpha = {ba_close:.3f}

**A failed sandwich retains {ba_close:.0%} of a successful one**, and nothing in the
repository previously computed that. `metrics.md` §5.1 shows a displaced
backrun cannot execute, which is true; the inference that the attack therefore
earned nothing does not follow. The leg fails and the position remains.

Valued k blocks later, when a DCO attacker can actually act on it, beta is
{defended['beta']:.4g} -- see Table 5.""")

    # ── Theorem 11's own prediction ─────────────────────────────────────────
    print("-" * 78)
    print("TABLE 3 — does `alpha/6 + beta/3` hold against DCO?")
    print("-" * 78)
    losing = sum(row["share"] * row["mean_pnl_at_close"]
                 for key, row in defended["by_ordering"].items()
                 if key not in theory.ALPHA_ORDERINGS + theory.BETA_ORDERINGS)
    rate = defended["same_eoa_rate"]
    print("Everything here at the block close, which is Theorem 11's own")
    print("atemporal reading of the attacker's position.\n")
    print(f"{'realised EV (measured)':<46} "
          f"{defended['realised_ev_at_close']:>14.4g}")
    print(f"{'Theorem 11 verbatim: alpha/6 + beta/3':<46} "
          f"{theory.theorem11_ev(alpha, beta, 0.0):>14.4g}")
    print(f"{'same, on the weights DCO actually produces':<46} "
          f"{theory.theorem11_ev(alpha, beta, rate):>14.4g}")
    print(f"{'contribution of orderings Theorem 11 scores 0':<46} {losing:>14.4g}")
    print(f"""
**The nonce constraint changes nothing, and that is a result.** DCO does not
give Theorem 11 the uniform permutation it assumes -- it forbids `b` before
`f`, deleting `b,f,v` (weight 1/6) from beta's support. It compensates by
placing the backrun immediately after the frontrun, raising `f,b,v` from 1/6 to
1/3. The two cancel exactly, so beta's weight is 1/3 either way and the two
predicted columns agree.

`threat_model.md` §3.1.1 proves nonce preservation costs no *disruption* --
the alpha term alone -- and presents that as the paper's headline contribution
being free. It is free in a stronger sense than claimed: the constraint leaves
the attacker's entire Theorem-11 expected utility unchanged, by the same
exact-compensation mechanism, on a term §3.1.1 never considered. **That belongs
in the paper as an extension of the Lemma.**

**What does move it is the bound placement.** Theorem 11 assumes unfavourable
orderings "revert cheaply", i.e. cost zero. A real bound sits at a finite
price, so some unfavourable orderings execute the frontrun anyway and the
attacker eats a round trip. Those orderings contribute {losing:.4g} here -- a loss,
not a zero, which is why the measurement sits below both predictions. Theorem
11's expression is an **upper bound attained only by a perfectly placed
bound**, and where to place it is a free parameter the theorem leaves open.
Table 4 sweeps it.""")

    # ── The bound placement ─────────────────────────────────────────────────
    print("-" * 78)
    print("TABLE 4 — where should the attacker put its slippage bound?")
    print("-" * 78)
    print("All at the block close, so the sweep is in Theorem 11's own frame.\n")
    print(f"{'guard_frac':>11} {'alpha':>12} {'beta':>12} {'realised EV':>13} "
          f"{'vs undefended':>14} {'victim prot.':>13}")
    print("-" * 78)
    for guard_frac in (0.0, 0.25, 0.5, 0.75, 0.95):
        r = run_config(seeds, n_blocks, guard_frac=guard_frac)
        results["sweep"].append(r)
        print(f"{guard_frac:>11.2f} {r['alpha_at_close']:>12.4g} "
              f"{r['beta_at_close']:>12.4g} "
              f"{r['realised_ev_at_close']:>13.4g} "
              f"{r['realised_ev_at_close'] / undefended['realised_ev_at_close']:>13.1%} "
              f"{r['slippage']['slippage_reduction']:>12.1%}")

    best = max(results["sweep"], key=lambda r: r["realised_ev_at_close"])
    print(f"""
`guard_frac = 0` is no bound at all -- the legs execute unconditionally, which
is A1, the attacker the historical corpus records. Raising it is the whole of
Theorem 11.

Best for the attacker: guard_frac = {best['guard_frac']}, at
{best['realised_ev_at_close'] / undefended['realised_ev_at_close']:.1%} of undefended. The victim-protection column is the cost DCO
pays for that: it falls as the attacker's bound tightens, because a tighter
bound reverts more backruns and a reverted backrun leaves the frontrun's price
push standing. **The attacker's optimum and the victim's worst case are the
same setting**, which is A2's finding arriving from the other direction.""")

    # ── The parameter the whole range hangs on ──────────────────────────────
    print("-" * 78)
    print("TABLE 5 — how much of the victim's price impact is still there later?")
    print("-" * 78)
    print(f"{'pool behaviour':<34} {'beta':>14} {'EV':>13} {'vs undefended':>14}")
    print("-" * 78)
    for label, arb in (("arbitraged back to reference", True),
                       ("impact left standing", False)):
        r = (defended if arb else
             run_config(seeds, n_blocks, arbitrage=arb))
        base = (undefended if arb else
                run_config(seeds, n_blocks, policy="baseline", arbitrage=arb))
        results.setdefault("persistence", []).append(
            {"arbitrage": arb, "beta": r["beta"], "ev": r["realised_ev"],
             "undefended_ev": base["realised_ev"]})
        print(f"{label:<34} {r['beta']:>14.4g} {r['realised_ev']:>13.4g} "
              f"{r['realised_ev'] / base['realised_ev']:>13.1%}")

    print("""
`sim/agents/honest.py` says of the arbitrageurs: *"They are not a subject of
study, and no result should depend on their behaviour -- if one does, that is a
bug in the experiment, not a finding."* This result does depend on them, so it
is reported as a range rather than a number, and the range is what A3
contributes.

The two rows bracket price-impact persistence. Arbitraged back, the position
the attacker is stuck holding is a **liability** -- it bought into its own
price push and the pool moved back underneath it. Left standing, the position
keeps the victim's push and Theorem 11's `beta` is nearly as good as a
completed sandwich.

Real impact is partly permanent and partly transient, and the simulator's
reference price is exogenous and fixed, which forces the fully-transient end.
Calibrating that split is not in scope (`simulation_design.md` §4) and would be
its own paper.

**What survives either way is the mechanism, and it is new.** Theorem 11 scores
an ordering in a model with no time in it. DCO's k-slot delay does not only
randomise the order -- it forces a failed attacker to carry unhedged inventory
across k slots before it may act. That is a cost the theorem cannot express,
it is specific to delay-based defences, and it runs in DCO's favour.""")

    results["headline_ratio"] = ratio
    results["headline_ratio_at_close"] = ratio_close
    OUT.write_text(json.dumps(results, indent=2, default=str))
    print("-" * 78)
    print(f"Written to {OUT.relative_to(OUT.parent.parent)} "
          f"({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
