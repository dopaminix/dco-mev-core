"""
sim_adaptive_w.py — A2: what candidate flooding actually buys the attacker.

Closes the gap `Forward_Plan.md` names first in the ladder: *"`w/n`, derived in
§3.1 and never measured."* `threat_model.md` §0.4 records the decision not to
mitigate multi-candidate grinding at the protocol level but to "quantify as a
bounded, explicit limitation, and report it plainly." This is the measurement
that lets the paper do that.

It reports three things the paper does not currently have:

  1. **§3.1's `w/n` bound, checked against the real constrained sort.** The
     derivation assumes a uniformly random permutation of n items. DCO's sort
     is constrained by nonce order over heavy-tailed sender chains, so whether
     the bound survives is an empirical question.

  2. **The same attack under the criterion that decides profit.** §3.1 bounds
     the immediate-successor event; every disruption figure in the paper
     measures relative order. They are different events with different
     behaviour in w, and the paper uses them interchangeably.

  3. **The economic corollary, with the cost term kept.** §3.1 concludes that
     flooding to `w ~ n-1` leaves "close to zero protection." Every candidate
     is paid for whether or not it earns, and once that is charged the
     conclusion does not survive.

A fourth thing came out of building it, and it is the one that costs DCO
something: flooding is impossible without conditional legs, and conditional
legs roughly halve victim protection. See Table 4.

Usage:
    python -m simulations.sim_adaptive_w --coupling  # everything
    python -m simulations.sim_adaptive_w             # Tables 1-5 only
    python -m simulations.sim_adaptive_w --quick
    python -m simulations.sim_adaptive_w --seeds 12 --seed-start 101  # replicate
"""

import argparse
import json
import time
from pathlib import Path

from sim import theory
from sim.agents.adversary.flooder import CandidateFlooder
from sim.metrics import (
    evaluate_attacks,
    flooding_summary,
    protection_distribution,
    slippage_summary,
)
from sim.rng import Rngs
from sim.world import World, WorldConfig

OUT = Path(__file__).parent.parent / "data" / "sim_adaptive_w.json"

# Per-leg attacker gas, from `calibration.ATTACKER_GAS_PER_LEG_ETH`. Only used
# to restate leg-units in ETH; every conclusion below is unit-free.
GAS_PER_LEG_ETH = 0.0083


def run_config(seeds, n_blocks, w_frontrun=1, w_backrun=1, policy="dco",
               guard=True, distinct_eoas=True, same_eoa_rate=None,
               slippage_tolerance=0.005) -> dict:
    """One (w_f, w_b, policy) cell, pooled over seeds."""
    outcomes = []
    for seed in seeds:
        cfg = WorldConfig(seed=seed, n_blocks=n_blocks, policy=policy,
                          slippage_tolerance=slippage_tolerance)
        world = World(config=cfg)
        kw = {} if same_eoa_rate is None else {"same_eoa_rate": same_eoa_rate}
        adversary = CandidateFlooder(
            rng=Rngs(cfg.seed).for_("adversary"),
            w_frontrun=w_frontrun, w_backrun=w_backrun,
            guard=guard, distinct_eoas=distinct_eoas, **kw,
        )
        world.run(adversary)
        outcomes.extend(evaluate_attacks(world, adversary))

    summary = flooding_summary(outcomes)
    if not summary["n"]:
        return summary

    summary["policy"] = policy
    summary["guard"] = guard
    summary["distinct_eoas"] = distinct_eoas
    summary["theory_survive_any"] = theory.p_flood_success(w_frontrun, w_backrun)

    # Break-even revenue in units of one leg's gas: every leg is paid for, and
    # only `earned` attacks return anything. Undefended is 2.0 -- two legs, and
    # the bundle guarantees they land where they were paid to land.
    earned = summary["earned_rate"]
    summary["breakeven_legs"] = (
        (w_frontrun + w_backrun) / earned if earned > 0 else float("inf")
    )
    summary["breakeven_eth"] = summary["breakeven_legs"] * GAS_PER_LEG_ETH

    summary["slippage"] = slippage_summary(outcomes, faithful=True)
    summary["protection"] = protection_distribution(outcomes, faithful=True)
    return summary


def _z(measured: float, predicted: float, n: int) -> float:
    if n <= 0 or not 0 < predicted < 1:
        return 0.0
    return (measured - predicted) / (predicted * (1 - predicted) / n) ** 0.5


def coupling_study(seeds, n_blocks) -> dict:
    """
    Does the nonce constraint cost the flooder anything? Sweep it directly.

    Separate from the main sweep and run at more seeds, because the effect is
    a few points and the claim it bears on is `threat_model.md` §3.1.1's --
    that nonce preservation, *the paper's headline contribution*, costs no
    disruption strength. That is proved and measured at w=1. Whether it
    survives an attacker with several legs per side is a different question and
    nobody has asked it.

    Also the cleanest validation available: with split accounts the constrained
    sort has nothing to constrain, so the simulator should reproduce
    `sim/theory` exactly. If it does not, the closed forms and the simulator
    disagree and everything above is suspect.
    """
    print("\n" + "-" * 78)
    print("TABLE 6 — does nonce preservation cost the flooder anything?")
    print("-" * 78)
    print(f"{'w_f':>4} {'w_b':>4} {'accounts':<26} {'measured':>9} "
          f"{'theory':>8} {'z':>6}")
    print("-" * 78)

    out = {}
    for w_f, w_b in ((1, 1), (2, 2), (3, 3)):
        predicted = theory.p_flood_success(w_f, w_b)
        for label, rate in (("split (theory's premise)", 0.0),
                            ("85.2% same-EOA (real)", 0.852),
                            ("all same-EOA", 1.0)):
            r = run_config(seeds, n_blocks, w_frontrun=w_f, w_backrun=w_b,
                           same_eoa_rate=rate)
            measured = r["survive_any_rate"]
            out[f"{w_f},{w_b},{rate}"] = measured
            print(f"{w_f:>4} {w_b:>4} {label:<26} {measured:>9.4f} "
                  f"{predicted:>8.4f} {_z(measured, predicted, r['n']):>+6.1f}")

    print("""
At w=1 the three rows are IDENTICAL -- §3.1.1's neutrality Lemma, measured
rather than proved. The constraint forbids `b` before `f` and compensates
exactly by creating `b` immediately after `f`, which cannot be a sandwich.

At w=(2,2) and above they separate, and the constraint favours the ATTACKER.
Forbidding `b` before `f` still removes orderings, but a flooder had no use for
them, and its candidates now cover what the constraint used to cost. §3.1.1's
conclusion that nonce preservation is "free" is true at w=1 and needs that
scope condition stated -- this is the paper's headline contribution, so the
sentence wants care rather than a footnote.

The split-account rows are the validation: that is the premise `sim/theory.py`
derives under, and the simulator matches it to three decimals.""")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--blocks", type=int, default=250)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--coupling", action="store_true",
                    help="also run the nonce-coupling study (slow: 10 seeds)")
    # For re-running a cell on seeds disjoint from the headline run. A z-score
    # near 2 in one cell of a seven-cell sweep is expected roughly once per
    # sweep, and the only way to tell that from a real departure is to draw
    # again: `--seeds 12 --seed-start 101`.
    ap.add_argument("--seed-start", type=int, default=1)
    args = ap.parse_args()

    n_blocks = 80 if args.quick else args.blocks
    n_seeds = 2 if args.quick else args.seeds
    seeds = list(range(args.seed_start, args.seed_start + n_seeds))
    backrun_sweep = [1, 2, 4, 8, 16, 32, 64]
    two_sided = [(1, 1), (2, 2), (3, 3), (4, 4), (8, 8)]

    started = time.time()
    print("=" * 78)
    print("A2 — CANDIDATE FLOODING AGAINST DCO")
    print("=" * 78)
    print(f"{len(seeds)} seeds x {n_blocks} blocks, policy=dco, k=4, "
          f"slippage tolerance 0.5%")
    print("The attacker sizes each frontrun so the victim still clears its own")
    print("bound, guards every candidate so a mistimed leg reverts rather than")
    print("unwinding the attack, and spreads candidates over distinct accounts.")

    results = {"config": {"seeds": seeds, "n_blocks": n_blocks},
               "backrun_sweep": [], "two_sided": [], "controls": {}}

    # ── Control: no defence ─────────────────────────────────────────────────
    base = run_config(seeds, n_blocks, policy="baseline")
    results["controls"]["baseline"] = base
    print(f"\nControl — no defence: the bundle lands intact, "
          f"{base['earned_rate']:.1%} of attacks earn, "
          f"break-even {base['breakeven_legs']:.2f} legs "
          f"({base['breakeven_eth']:.4f} ETH).")

    # ── Table 1 + 2 ─────────────────────────────────────────────────────────
    print("\n" + "-" * 78)
    print("TABLE 1 — backrun-only flooding, the model §3.1 analyses")
    print("-" * 78)
    print(f"{'w_b':>4} {'n':>5} | {'adjacent':>9} {'w/n':>8} {'z':>6} "
          f"| {'rel.order':>9} {'theory':>8} {'z':>6} | {'earned':>7}")
    print(f"{'':>4} {'':>5} | {'§3.1 event':>25} "
          f"| {'the event that pays':>25} | {'':>7}")
    print("-" * 78)

    for w_b in backrun_sweep:
        r = run_config(seeds, n_blocks, w_backrun=w_b)
        results["backrun_sweep"].append(r)
        print(f"{w_b:>4} {r['n']:>5} | "
              f"{r['adjacent_rate']:>9.4f} {r['adjacent_predicted_w_over_n']:>8.4f} "
              f"{_z(r['adjacent_rate'], r['adjacent_predicted_w_over_n'], r['n']):>+6.1f} | "
              f"{r['survive_any_rate']:>9.4f} {r['theory_survive_any']:>8.4f} "
              f"{_z(r['survive_any_rate'], r['theory_survive_any'], r['n']):>+6.1f} | "
              f"{r['earned_rate']:>7.4f}")

    print("\nThe two columns diverge, and that is the finding. `w/n` is linear")
    print("and unsaturating, exactly as §3.1 says. The relative-order event")
    print("converges to 1/2 and stops: flooding buys backruns, and the")
    print("attacker still has one shot at landing a frontrun before the victim.")

    # ── Two-sided ───────────────────────────────────────────────────────────
    print("\n" + "-" * 78)
    print("TABLE 2 — flooding BOTH sides, the obvious next move (beyond §3.1)")
    print("-" * 78)
    print(f"{'w_f':>4} {'w_b':>4} {'n':>5} | {'rel.order':>9} {'theory':>8} "
          f"{'z':>6} | {'earned':>7} | {'legs':>5} {'breakeven':>10} {'vs 1,1':>8}")
    print("-" * 78)

    naive_be = None
    for w_f, w_b in two_sided:
        r = run_config(seeds, n_blocks, w_frontrun=w_f, w_backrun=w_b)
        results["two_sided"].append(r)
        if naive_be is None:
            naive_be = r["breakeven_legs"]
        print(f"{w_f:>4} {w_b:>4} {r['n']:>5} | "
              f"{r['survive_any_rate']:>9.4f} {r['theory_survive_any']:>8.4f} "
              f"{_z(r['survive_any_rate'], r['theory_survive_any'], r['n']):>+6.1f} | "
              f"{r['earned_rate']:>7.4f} | {w_f + w_b:>5} "
              f"{r['breakeven_legs']:>10.2f} "
              f"{r['breakeven_legs'] / naive_be:>8.2f}x")

    # ── Economics ───────────────────────────────────────────────────────────
    print("\n" + "-" * 78)
    print("TABLE 3 — economics: break-even revenue, in units of one leg's gas")
    print("-" * 78)
    print(f"{'w_b':>4} | {'earned':>7} {'legs':>5} {'breakeven':>10} "
          f"{'ETH':>8} {'vs naive':>9}")
    print("-" * 78)
    for r in results["backrun_sweep"]:
        w_b = r["w_backrun"]
        print(f"{w_b:>4} | {r['earned_rate']:>7.4f} {1 + w_b:>5} "
              f"{r['breakeven_legs']:>10.2f} {r['breakeven_eth']:>8.4f} "
              f"{r['breakeven_legs'] / naive_be:>8.2f}x")

    cells = results["backrun_sweep"] + results["two_sided"]
    best = min(cells, key=lambda r: r["breakeven_legs"])
    print(f"\nBest cell measured: w_f={best['w_frontrun']} w_b={best['w_backrun']}, "
          f"break-even {best['breakeven_legs']:.2f} legs "
          f"({best['breakeven_eth']:.4f} ETH)")
    print(f"against {naive_be:.2f} legs for the un-flooding attacker "
          f"({naive_be / base['breakeven_legs']:.1f}x the undefended cost).")
    print(f"Flooding removes {(naive_be - best['breakeven_legs']) / naive_be:>.1%} "
          f"of DCO's economic penalty.")
    results["best"] = {"w_frontrun": best["w_frontrun"],
                       "w_backrun": best["w_backrun"],
                       "breakeven_legs": best["breakeven_legs"],
                       "naive_breakeven_legs": naive_be,
                       "penalty_removed": (naive_be - best["breakeven_legs"]) / naive_be}
    results["theory_optimum"] = theory.optimal_flood()

    # ── Victim protection ───────────────────────────────────────────────────
    w_ctl = 16
    unguarded_1 = run_config(seeds, n_blocks, w_backrun=1, guard=False)
    unguarded_w = run_config(seeds, n_blocks, w_backrun=w_ctl, guard=False)
    results["controls"]["unguarded_w1"] = unguarded_1
    results["controls"]["unguarded_wctl"] = unguarded_w
    guarded_1 = results["backrun_sweep"][0]
    guarded_w = next(r for r in results["backrun_sweep"] if r["w_backrun"] == w_ctl)

    print("\n" + "-" * 78)
    print("TABLE 4 — what conditional legs cost the victims DCO was protecting")
    print("-" * 78)
    print(f"{'attacker':<34} {'earned':>7} {'reduction':>10} "
          f"{'protected':>10} {'unprotected':>12}")
    print("-" * 78)
    for label, r in (("w=1, unconditional legs (= A1)", unguarded_1),
                     ("w=1, guarded legs", guarded_1),
                     (f"w={w_ctl}, unconditional legs", unguarded_w),
                     (f"w={w_ctl}, guarded legs", guarded_w)):
        s, p = r["slippage"], r["protection"]
        print(f"{label:<34} {r['earned_rate']:>7.4f} "
              f"{s['slippage_reduction']:>10.2%} "
              f"{p['fully_protected_share']:>10.1%} "
              f"{p['unprotected_share']:>11.1%}")

    print(f"""
This is the result of the section, and it is not good news for DCO.

A backrun that executes between the frontrun and the victim SELLS THE POSITION
BACK, returning the price to roughly where it started and leaving the victim
near its clean output -- DCO is credited with protecting it. A *guarded*
backrun in the same position reverts, the frontrun's push stands undone, and
the victim takes full sandwich harm from an attack that the disruption metric
still scores as broken.

So against conditional legs the residual harm is exactly

    P[victim harmed] = P[frontrun precedes victim] = 1/2

independent of w, of the nonce constraint, and of whether the legs share an
account -- because once the frontrun lands first, nothing the backrun does
afterwards changes what the victim received. "Harmed" means keeping more than
1% of the inflicted loss. Measured at w=1: {guarded_1['harm_rate']:.4f} harmed against
{guarded_1['frontrun_first_rate']:.4f} frontrun-first; at w={w_ctl}: {guarded_w['harm_rate']:.4f} against {guarded_w['frontrun_first_rate']:.4f}.

Note that against guarded legs the harmed rate and the *unprotected* share
({guarded_1['protection']['unprotected_share']:.1%}) coincide. That is a finding, not a definition: a reverted
backrun leaves the frontrun's push entirely unwound, so a harmed victim keeps
essentially ALL of its loss. There is no partial protection to be had.

Unconditional legs draw from the SAME permutations and harm {unguarded_1['harm_rate']:.4f} -- a factor
of {guarded_1['harm_rate'] / max(unguarded_1['harm_rate'], 1e-9):.1f} fewer victims from identical orderings. Nothing about DCO changed
between those two rows; only the attacker's choice of slippage bound did.

The attacker does not do this to hurt victims; it does it because unconditional
candidates cannibalise each other (Table 5) and flooding is impossible without
guards. Victim harm is a side effect of an adaptation made for other reasons.

What does NOT change: the disruption rate stays 5/6, and the attacker's own
earnings stay near 1/6 ({guarded_1['earned_rate']:.4f} measured). DCO still stops the attacker being
PAID. It stops much less of the harm, and the gap between the two is deadweight
loss: {guarded_1['harm_rate'] - guarded_1['earned_rate']:.1%} of attacks now injure the victim while paying the attacker
nothing at all.

The honest form of the paper's headline is therefore a bracket, not a number:
{unguarded_1['slippage']['slippage_reduction']:.1%} victim-slippage reduction against attackers behaving as the corpus
records, {guarded_1['slippage']['slippage_reduction']:.1%} against attackers who guard. The 85.09% in `metrics.md` is the
first of those, and cannot be quoted without the second.

Caveat, stated because the model does not price it: a guarded backrun leaves
the attacker holding inventory it must unwind in a later block. That carries
price risk this simulator does not charge (`simulation_design.md` §4 keeps
cross-block state out of scope), so at w=1 guarding may not be rational at all
-- note it earns slightly LESS there. At w>1 it is forced.""")

    # ── Controls ────────────────────────────────────────────────────────────
    print("-" * 78)
    print("TABLE 5 — two controls, each isolating one mechanism")
    print("-" * 78)

    shared = run_config(seeds, n_blocks, w_backrun=w_ctl, distinct_eoas=False)
    results["controls"]["shared_eoa"] = shared
    print(f"(a) The nonce side-effect §3.1 predicts, at w_b={w_ctl}:\n")
    print(f"{'candidate accounts':<24} {'adjacent (w/n)':>15} {'rel.order':>11} "
          f"{'earned':>8}")
    for label, r in ((f"{w_ctl} distinct", guarded_w), ("1 shared chain", shared)):
        print(f"{label:<24} {r['adjacent_rate']:>15.4f} "
              f"{r['survive_any_rate']:>11.4f} {r['earned_rate']:>8.4f}")
    print("""
§3.1's note says candidates sharing a sender "queue behind each other and
can't independently compete", so the bound needs w distinct accounts. On the
immediate-successor event that is right and the cost is large. On the event
that pays it is **exactly zero** -- the two rel.order figures agree to four
decimals, and not by luck. Under the constrained sort a chain's last member is
placed where the running maximum of the chain's keys falls, which is the same
distribution as the maximum of w unconstrained keys; "some candidate after the
victim" is decided by that maximum and by nothing else.

The same shape as the main finding: the nonce constraint is a real obstacle to
the event §3.1 analyses and no obstacle at all to the event that determines
profit.""")

    print(f"(b) Flooding without guards, at w_b={w_ctl}:\n")
    print(f"{'legs':<24} {'earned':>8}")
    print(f"{'guarded':<24} {guarded_w['earned_rate']:>8.4f}")
    print(f"{'unconditional':<24} {unguarded_w['earned_rate']:>8.4f}")
    print("""
Unconditional candidates destroy the attack they were submitted to complete:
whichever one lands first between the frontrun and the victim unwinds the
position and erases the price push. Flooding therefore is not a strategy on its
own -- it presupposes Theorem-11 style conditional legs, which is A3. That the
two adversaries compose rather than being alternatives is the argument for
running A11.""")

    if args.coupling:
        # 10 seeds: the effect is a few points and it bears on a headline
        # claim, so it is measured at ~2,500 attacks per cell rather than 1,000.
        results["coupling"] = coupling_study(
            list(range(1, 11)), 80 if args.quick else args.blocks)

    OUT.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nWritten to {OUT.relative_to(OUT.parent.parent)} "
          f"({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
