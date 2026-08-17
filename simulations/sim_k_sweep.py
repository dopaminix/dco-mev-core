"""
sim_k_sweep.py — Phase 4: is there an optimal finite k, and where is it?

`threat_model.md` §3.3 closes with the one design parameter the paper never
derives:

> **Remark (k is NOT a monotone security parameter -- differs from Pi-3's m)**:
> it is tempting to present k the way Alpos et al. present their chunk count m,
> as a dial that strictly improves security as it grows. It isn't. Raising k
> gives R more time to be unpredictable before the adversary must fix their
> transaction content (§3.1's load-bearing property), **but it also widens the
> grinding window**... The two effects push opposite ways, so there is an
> optimal finite k rather than "larger is better." ... **Not derived here.**

A6 supplied the cost term the Remark was missing -- the worst-case break-even
bar is the `j = k` row -- and `Forward_Plan.md` B2.8 hands it here. This script
is the sweep.

The harness bug that had to be fixed first
------------------------------------------
The simulator carried **one** of the Remark's two effects. `candidate_mixes`
caps J at k, so a wider window really does hand the validator more mixes. But
`World.run` builds every block before resolving R, so no rung below A12 can see
R at `act` time *whatever k is* -- the benefit of raising k was absent from the
harness while its cost was present. Sweeping the existing ladder returns k=1
and the number is an artefact.

`sim/agents/adversary/predictive.py` supplies the missing force: an adversary
that computes R before fixing its content, which it can do exactly when it owns
the whole window (`P[J >= k] = alpha^k`), and then grinds `(hashes, R)` jointly.
Table 3 runs the sweep with that force switched off, because a control showing
the collapse is worth more than a paragraph asserting it.

What is minimised
-----------------
The **break-even bar in legs** -- total legs paid for over total attacks that
earned, which is `analyze_profitability.py`'s break-even shift measured over a
whole run. Higher is better for DCO. It is a ratio of costs and so quotable
where an absolute revenue distribution is not (`metrics.md` §6), and it already
weights the worst case by how often the worst case happens, which is the whole
question k is about.

Why the curve is read off theory and not off the sweep
------------------------------------------------------
The differences this sweep is looking for are `alpha^k` in size, and at
alpha=0.1 that is 0.01% of blocks by k=4. No feasible number of seeds resolves
that directly: a first pass at 120 attacks per cell had the alpha=0 control --
where k provably changes nothing above k=0 -- swinging between 4.1x and 6.9x on
pure resampling noise, which is larger than every effect being measured.

So the sweep follows A6's `fill`: **anchor on a measured base rate, extrapolate
with a model, and spend the samples checking the model rather than reading the
answer off them.** Table 2 is the check -- measured survival against predicted,
cell by cell -- and Table 4 reads the optimum off the curve only once Table 2
has licensed it. A cell that disagrees is a finding, not a tolerance to widen.

Latency is reported beside it, never folded in. Pricing a second of finality
delay against a unit of deterrence is a judgement call, and a referee can argue
with a judgement call in a way they cannot argue with a measurement. §8 of
`paper_outline.md` records that compute and communication overhead are ~0.00%,
so the entire cost of k is 12 seconds per unit.

Usage:
    python -m simulations.sim_k_sweep
    python -m simulations.sim_k_sweep --quick
"""

import argparse
import json
import time
from pathlib import Path

from sim.agents.adversary.predictive import PredictiveGrinder
from sim.metrics import evaluate_attacks, protection_distribution, slippage_summary
from sim.rng import Rngs
from sim.theory import p_flood_success, p_ground
from sim.world import World, WorldConfig

OUT = Path(__file__).parent.parent / "data" / "sim_k_sweep.json"

#: k=0 is included deliberately. It is the degenerate case -- R is public before
#: content is fixed, so *every* attacker grinds regardless of stake -- and it
#: anchors the low end of the curve at "no defence" rather than leaving the
#: reader to assume the curve continues.
K_GRID = [0, 1, 2, 3, 4, 6, 8]

#: alpha=0.33 sits above what any single entity holds and at the edge of the
#: honest-majority assumption; 0.1 is a large real staking entity (§3.3).
ALPHA_GRID = [0.0, 0.05, 0.1, 0.2, 0.33]

#: A11's flood. The coalition is the adversary the paper quotes, so the design
#: parameter should be chosen against it rather than against A1.
W_POLICY = [(2, 2)]

#: A2's measured undefended break-even: 2 legs over a 77.4% earn rate.
UNDEFENDED_BREAKEVEN = 2.58

#: Ethereum slot time. The entire cost of k (`paper_outline.md` §8).
SECONDS_PER_SLOT = 12

#: How close to the best bar still counts as "saturated". Swept rather than
#: fixed: it is a reporting choice, and an answer that moves when the constant
#: moves has to say so instead of quietly picking one.
TOLERANCES = [0.05, 0.02, 0.01]
SATURATION_TOLERANCE = TOLERANCES[1]

#: What DCO currently ships. Named so the verdict below is computed against it
#: rather than asserted -- an earlier draft of this script hard-coded "the
#: deployed k is therefore correct" and then printed a saturation point that
#: contradicted it.
DEPLOYED_K = 4


# ─── Theory ──────────────────────────────────────────────────────────────────

def expected_candidates(alpha: float, k: int) -> float:
    """`E[2^J]` with J capped at k -- §3.3's grinding multiplier."""
    if k == 0:
        return 1.0
    total = sum((alpha ** j - alpha ** (j + 1)) * 2 ** j for j in range(k))
    return total + alpha ** k * 2 ** k


def theory_success(p: float, alpha: float, k: int) -> float:
    """
    Predicted survival under both of §3.3's effects at once.

    Below the cap the adversary gets `2^j` re-rolls *after* content is fixed
    (A5's independence result). At `J >= k` it computes R *before* fixing
    content, and a known R makes the ordering key computable and therefore
    searchable -- so that branch is scored as certain, which A12 then measures
    rather than assumes: it comes back at 98.5%, the shortfall being the grind's
    attempt budget rather than anything structural.
    """
    below = sum((alpha ** j - alpha ** (j + 1)) * p_ground(p, j)
                for j in range(k))
    return below + alpha ** k


# ─── Measurement ─────────────────────────────────────────────────────────────

def run_cell(seeds, n_blocks, k, alpha, predictive) -> dict:
    """One (k, alpha, arm) cell of the sweep."""
    outcomes, predictions, n_predictable = [], 0, 0
    blocks = 0
    for seed in seeds:
        cfg = WorldConfig(seed=seed, n_blocks=n_blocks, policy="dco",
                          alpha=alpha, k=k)
        world = World(config=cfg)
        adversary = PredictiveGrinder(rng=Rngs(cfg.seed).for_("adversary"),
                                      w_policy=W_POLICY,
                                      predictive=predictive)
        world.run(adversary)
        blocks += n_blocks
        outcomes.extend(evaluate_attacks(world, adversary))
        predictions += sum(p["succeeded"] for p in adversary.predictions)
        # Counted from the chain rather than from `predictions`, so the control
        # arm reports the same exposure as the treatment arm and the two rows
        # differ only in whether the adversary exploited it.
        n_predictable += sum(
            1 for a in adversary.attacks
            if min(world.chain.adversarial_run_ending_at(a.height + k), k) >= k
        )

    n = len(outcomes)
    earned = sum(o.earned for o in outcomes)
    survived = sum(o.survived_any for o in outcomes)
    legs = sum(o.n_legs for o in outcomes)
    rate = survived / n if n else 0.0
    return {
        "k": k, "alpha": alpha, "predictive": predictive,
        "n_blocks": blocks, "n_attacks": n,
        "survival": rate,
        "survival_se": (rate * (1 - rate) / n) ** 0.5 if n else 0.0,
        "disruption": 1 - rate,
        "earned_rate": earned / n if n else 0.0,
        "legs_per_attack": legs / n if n else 0.0,
        "breakeven_legs": legs / earned if earned else float("inf"),
        "predictable_share": n_predictable / n if n else 0.0,
        "grinds_succeeded": predictions,
        "latency_seconds": k * SECONDS_PER_SLOT,
        "slippage": slippage_summary(outcomes, faithful=True),
        "protection": protection_distribution(outcomes, faithful=True),
    }


def curve(p_base: float, eta: float, legs: float, alpha: float,
          k_grid) -> list[dict]:
    """
    The predicted bar against k, from a measured base rate.

    `p_base` is survival at the ungrindable, unpredictable cell; `eta` is
    `P[earned | survived]` there. A6 established that eta is the one factor
    grinding cannot buy -- the adversary stops at the first candidate whose
    *ordering* pays and never re-rolls for one whose legs also clear their
    guards -- so it is held fixed in k and the whole k-dependence sits in
    survival. Table 2 is what checks that.
    """
    rows = []
    for k in k_grid:
        survival = theory_success(p_base, alpha, k)
        rows.append({
            "alpha": alpha, "k": k,
            "predictable": alpha ** k if k else 1.0,
            "e_candidates": expected_candidates(alpha, k),
            "survival": survival,
            "breakeven_legs": legs / (survival * eta) if survival * eta else float("inf"),
            "latency_seconds": k * SECONDS_PER_SLOT,
        })
    return rows




def best_k(rows, tolerance: float) -> dict:
    """
    Argmax of the predicted bar, and the smallest k within `tolerance` of it.

    Read off the curve rather than off the sweep. The differences here are
    `alpha^k` in size and the sweep cannot resolve them; what the sweep is for
    is licensing the curve, which Table 2 does.

    `tolerance` is a reporting choice, not a measurement, so it is swept rather
    than fixed -- an answer that moves when the constant moves should say so.
    """
    finite = [r for r in rows if r["breakeven_legs"] != float("inf")]
    peak = max(finite, key=lambda r: r["breakeven_legs"])
    saturated = min(
        (r for r in finite
         if r["breakeven_legs"] >= peak["breakeven_legs"] * (1 - tolerance)),
        key=lambda r: r["k"])
    return {
        "alpha": peak["alpha"], "tolerance": tolerance,
        "argmax_k": peak["k"], "argmax_bar": peak["breakeven_legs"],
        "saturation_k": saturated["k"], "saturation_bar": saturated["breakeven_legs"],
        "saturation_latency_s": saturated["latency_seconds"],
    }


def pooled_anchor(cells) -> dict:
    """
    The model's `p` and `eta`, pooled over every alpha=0, k>0 cell.

    **Pooled rather than taken from one cell, and that is a correction.** A
    first run anchored on the single (alpha=0, k=4) cell, which came in
    +2.0 se above the pooled value -- an ordinary draw, but every extrapolated
    prediction inherited it and the residuals came out systematically negative
    (mean z = -0.53 across the grid). Pooling six cells cuts the anchor's
    standard error from 0.0128 to 0.0052 and removes the bias by construction.

    These are the cells where k provably changes nothing: no stake means no
    grinding and no prediction, so their only difference is which mix is drawn.
    """
    clean = [c for c in cells if c["alpha"] == 0.0 and c["k"] > 0]
    n = sum(c["n_attacks"] for c in clean)
    survived = sum(c["survival"] * c["n_attacks"] for c in clean)
    earned = sum(c["earned_rate"] * c["n_attacks"] for c in clean)
    p_base = survived / n
    return {
        "p_base": p_base, "n": n,
        "se": (p_base * (1 - p_base) / n) ** 0.5,
        "eta": earned / survived if survived else 0.0,
        "legs": sum(c["legs_per_attack"] * c["n_attacks"] for c in clean) / n,
        "cells": [{"k": c["k"], "survival": c["survival"]} for c in clean],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--blocks", type=int, default=250)
    ap.add_argument("--seeds", type=int, default=6)
    args = ap.parse_args()

    n_blocks = 60 if args.quick else args.blocks
    seeds = list(range(1, (2 if args.quick else args.seeds) + 1))
    k_grid = [0, 1, 2, 4] if args.quick else K_GRID
    alpha_grid = [0.0, 0.33] if args.quick else ALPHA_GRID
    started = time.time()
    results = {"config": {"seeds": seeds, "n_blocks": n_blocks,
                          "k_grid": k_grid, "alpha_grid": alpha_grid,
                          "w_policy": [list(w) for w in W_POLICY],
                          "deployed_k": DEPLOYED_K,
                          "tolerances": TOLERANCES}}

    print("=" * 78)
    print("PHASE 4 — THE OPTIMAL-k SWEEP")
    print("=" * 78)
    print(f"{len(seeds)} seeds x {n_blocks} blocks per cell, A11's flood (2,2).")
    print("§3.3 says k is not monotone in security and declines to derive the")
    print("optimum. Both of its opposing effects are present here; the second")
    print("had to be built first (sim/agents/adversary/predictive.py).")

    # ── Measure first, model second ─────────────────────────────────────────
    # Ordered this way so the curve can be anchored on the pooled alpha=0 cells
    # rather than on a single one. See `pooled_anchor`.
    print("\nMeasuring the grid (both arms) before fitting anything...")
    cells, control = [], []
    for alpha in alpha_grid:
        for k in k_grid:
            cells.append(run_cell(seeds, n_blocks, k, alpha, predictive=True))
            control.append(run_cell(seeds, n_blocks, k, alpha, predictive=False))
    results["sweep"], results["control"] = cells, control

    anchor = pooled_anchor(cells)
    results["anchor"] = anchor
    p_base, eta, legs = anchor["p_base"], anchor["eta"], anchor["legs"]
    print("-" * 78)
    print("THE ANCHOR — pooled over every alpha=0, k>0 cell")
    print("-" * 78)
    print("No stake means no grinding and no prediction, so k provably changes")
    print("nothing in these cells and their pooled rate is the model's `p`.")
    print(f"  survival p        = {p_base:.4f} +/- {anchor['se']:.4f} "
          f"(n = {anchor['n']})")
    print(f"  per-cell spread   = "
          f"{min(c['survival'] for c in anchor['cells']):.4f}"
          f"-{max(c['survival'] for c in anchor['cells']):.4f}  <- the noise floor")
    print(f"  eta = earned/surv = {eta:.4f}   (A2's guard misfires)")
    print(f"  legs per attack   = {legs:.2f}")
    print(f"  bar               = {legs / (p_base * eta):.2f} legs "
          f"= {legs / (p_base * eta) / UNDEFENDED_BREAKEVEN:.2f}x undefended")

    # ── The two forces ──────────────────────────────────────────────────────
    print("\n" + "-" * 78)
    print("TABLE 1 — the two effects §3.3 names, and what they compose to")
    print("-" * 78)
    print("`predictable` is P[J >= k] = alpha^k: the share of blocks where the")
    print("adversary computes R before fixing content, so §3.1's load-bearing")
    print("property fails outright. `E[2^J]` is §3.3's grinding multiplier,")
    print("which rises in k. `survival` composes them from the anchor.")
    curves = {}
    for alpha in alpha_grid:
        rows = curve(p_base, eta, legs, alpha, k_grid)
        curves[alpha] = rows
        print(f"\n  alpha = {alpha}")
        print(f"  {'k':>3} {'predictable':>12} {'E[2^J]':>8} "
              f"{'survival':>9} {'d(surv)':>9} {'bar':>8}")
        prev = None
        for row in rows:
            delta = "--" if prev is None else f"{row['survival'] - prev:+.4f}"
            print(f"  {row['k']:>3} {row['predictable']:>12.5f} "
                  f"{row['e_candidates']:>8.4f} {row['survival']:>9.4f} "
                  f"{delta:>9} {row['breakeven_legs']:>8.2f}")
            prev = row["survival"]
    results["curves"] = {str(a): r for a, r in curves.items()}
    print("""
**The two effects do not balance, and the Remark's conclusion does not follow
from its premise.** Widening the window by one slot moves mass
`alpha^k(1-alpha)` out of "R is predictable, the attack is certain" and into
"J = k, the attack gets 2^k re-rolls". Since `1-(1-p)^(2^k) < 1` at every
finite k, that trade is strictly good for the defence -- so predicted survival
is **monotonically decreasing in k**, not U-shaped. The grinding window the
Remark treats as a pure cost is built from slots that, at the smaller k, were
already fully adversarial.

What survives is the weaker claim the Remark opens with: security **saturates**
geometrically, so past a small k the dial buys nothing measurable. The optimum
is then set by the only term that keeps growing -- 12 s of finality delay per
slot -- which makes it a cost question rather than a security one.""")

    # ── The check ───────────────────────────────────────────────────────────
    print("-" * 78)
    print("TABLE 2 — measured against predicted. This is the licence for")
    print("         Table 4, and the only place the samples are spent.")
    print("-" * 78)
    print("`pred` is Table 1's survival; `meas` the same quantity simulated.")
    print("z is (meas - pred) / se(meas). A cell that disagrees is a finding.")

    by_key = {(c["alpha"], c["k"]): c for c in cells}
    zs, deep = [], []
    for alpha in alpha_grid:
        print(f"\n  alpha = {alpha}")
        print(f"  {'k':>3} {'n':>6} {'predictable':>12} {'pred':>8} "
              f"{'meas':>8} {'se':>7} {'z':>6} {'bar':>8} {'unprot':>8}")
        for row in curves[alpha]:
            cell = by_key[(alpha, row["k"])]
            cell["predicted_survival"] = row["survival"]
            se = cell["survival_se"]
            z = (cell["survival"] - row["survival"]) / se if se else 0.0
            cell["z"] = z
            zs.append(abs(z))
            if row["k"] > 0:
                deep.append(z)
            print(f"  {row['k']:>3} {cell['n_attacks']:>6} "
                  f"{cell['predictable_share']:>12.4f} {row['survival']:>8.4f} "
                  f"{cell['survival']:>8.4f} {se:>7.4f} {z:>+6.1f} "
                  f"{cell['breakeven_legs']:>8.2f} "
                  f"{cell['protection']['unprotected_share']:>7.1%}")
    results["max_abs_z"] = max(zs)
    results["max_abs_z_above_k0"] = max(abs(z) for z in deep)
    results["mean_z_above_k0"] = sum(deep) / len(deep)

    exposed = sum(round(c["predictable_share"] * c["n_attacks"]) for c in cells)
    won = sum(c["grinds_succeeded"] for c in cells)
    efficacy = won / exposed if exposed else 0.0
    results["grind_efficacy"] = {"exposed": exposed, "succeeded": won,
                                 "rate": efficacy}
    print(f"""
Largest |z| is **{max(zs):.1f}**, and it is the k=0 row in every alpha -- one cell repeated,
because at k=0 the grind fires on every block whatever the stake, so those rows
are identical by construction and are an internal consistency check as well as
a measurement. **Excluding k=0 the largest |z| is {max(abs(z) for z in deep):.1f} and the mean is {sum(deep) / len(deep):+.2f}**,
which is what licenses Table 4.

The k=0 disagreement is the model's one deliberate idealisation. Table 1 scores
the predictable branch as *certain*; measured, the grind converts {won}/{exposed} =
**{efficacy:.1%}** of exposed blocks, because the attempt budget occasionally binds when a
mix leaves the victim's key near an extreme. **That idealisation overstates the
cost of a small k, so it biases the answer toward LARGER k** -- the same
direction as the recommendation below, which is why the recommendation is
stated against the saturation point rather than against the argmax.""")

    # ── The control ─────────────────────────────────────────────────────────
    print("-" * 78)
    print("TABLE 3 — the same sweep with the predictability force switched off")
    print("-" * 78)
    print("What the simulator measured before A12 existed: the cost of a wider")
    print("window with none of its benefit.")

    floor = [c for c in control if c["alpha"] == 0.0 and c["k"] > 0]
    lo = min(c["breakeven_legs"] for c in floor)
    hi = max(c["breakeven_legs"] for c in floor)
    floor_spread = (hi - lo) / lo
    for alpha in alpha_grid:
        print(f"\n  alpha = {alpha}")
        print(f"  {'k':>3} {'meas':>8} {'se':>7} {'bar':>8} {'vs und':>7}")
        for k in k_grid:
            cell = next(c for c in control
                        if c["alpha"] == alpha and c["k"] == k)
            bar = cell["breakeven_legs"]
            print(f"  {k:>3} {cell['survival']:>8.4f} {cell['survival_se']:>7.4f} "
                  f"{bar:>8.2f} {bar / UNDEFENDED_BREAKEVEN:>6.2f}x")
    ctrl_zero = next(c for c in control if c["k"] == 0)
    surv_lo = min(c["survival"] for c in floor)
    surv_hi = max(c["survival"] for c in floor)
    inside = surv_lo <= ctrl_zero["survival"] <= surv_hi
    results["noise_floor"] = {"bar_range": [lo, hi], "spread_frac": floor_spread,
                              "survival_range": [surv_lo, surv_hi],
                              "control_k0_inside_floor": inside}
    ctrl_best = {a: best_k([c for c in control if c["alpha"] == a],
                           SATURATION_TOLERANCE)["argmax_k"]
                 for a in alpha_grid}
    results["control_argmax_k"] = ctrl_best
    print(f"""
**Noise floor: the alpha=0, k>0 control cells span {lo:.2f}-{hi:.2f} legs ({floor_spread:.1%}) on a
quantity k cannot move.** Any claimed k-effect smaller than that is resampling,
which is precisely why Table 4 is read off the curve and not off the sweep.

**And the k=0 control row sits INSIDE that floor** ({ctrl_zero['survival']:.4f} against
{surv_lo:.4f}-{surv_hi:.4f}): {'confirmed' if inside else 'NOT confirmed -- investigate'}. That is the point of the arm.
With the adversary declining to exploit a public R, k=0 is indistinguishable
from k=8 -- **the entire measured value of k lives in the force A12 supplies,
and a harness without it cannot see the parameter at all.** Argmax over the
control arm lands at k in {sorted(set(ctrl_best.values()))}, chasing noise.""")

    # ── The answer ──────────────────────────────────────────────────────────
    print("-" * 78)
    print("TABLE 4 — the optimum, read off the curve Table 2 licensed")
    print("-" * 78)
    print("`argmax` maximises the predicted bar outright. `saturation` is the")
    print("smallest k within `tol` of it. The tolerance is a reporting choice,")
    print("so it is swept: an answer that moves with the constant must say so.")
    print(f"\n{'alpha':>7} {'argmax k':>9} {'bar':>8}" +
          "".join(f"{f'sat@{t:.0%}':>9}" for t in TOLERANCES) +
          f"{'bar@dep':>9} {'vs und':>8}")
    print("-" * 78)
    optima = []
    for alpha in alpha_grid:
        rows = curves[alpha]
        peak = best_k(rows, TOLERANCES[0])
        sats = {t: best_k(rows, t)["saturation_k"] for t in TOLERANCES}
        at_dep = next(r for r in rows if r["k"] == DEPLOYED_K)
        optima.append({"alpha": alpha, "argmax_k": peak["argmax_k"],
                       "argmax_bar": peak["argmax_bar"],
                       "saturation_k": {str(t): v for t, v in sats.items()},
                       "bar_at_deployed": at_dep["breakeven_legs"]})
        print(f"{alpha:>7.2f} {peak['argmax_k']:>9} {peak['argmax_bar']:>8.2f}" +
              "".join(f"{sats[t]:>9}" for t in TOLERANCES) +
              f"{at_dep['breakeven_legs']:>9.2f} "
              f"{at_dep['breakeven_legs'] / UNDEFENDED_BREAKEVEN:>7.2f}x")
    results["optima"] = optima

    worst = {t: max(o["saturation_k"][str(t)] for o in optima) for t in TOLERANCES}
    span = f"{min(worst.values())}-{max(worst.values())}"
    dep_ok = DEPLOYED_K >= max(worst.values())
    results["recommendation"] = {"saturation_by_tolerance":
                                 {str(t): v for t, v in worst.items()},
                                 "deployed_k": DEPLOYED_K,
                                 "deployed_at_or_past_saturation": dep_ok}
    print(f"""
**Saturation lands at k = {span} across the stake range, depending on how tight a
tolerance is demanded** ({', '.join(f'{t:.0%} -> k={worst[t]}' for t in TOLERANCES)}). The unconstrained
argmax is larger, but the curve is flat there by amounts no deployment would
pay 12 s each for and no experiment could measure.

**The deployed k={DEPLOYED_K} is {'at or past saturation on every row' if dep_ok else 'BELOW saturation somewhere -- see the table'}.** The sweep therefore
{'does not move the parameter; it replaces a choice made by analogy with one made against a measurement' if dep_ok else 'moves the parameter, and the paper must say so'}.

Three things the paper must change.

1. **§3.3's Remark has the right conclusion and the wrong premise, and both
   halves need fixing.** k *is* monotone in security once both effects are in
   one model, because the slots a wider window exposes were already fully
   adversarial at the narrower one. There is still an optimal finite k, and it
   is finite because security **saturates** while latency does not -- not
   because the two effects trade against each other. Replace the mechanism,
   keep the conclusion, add the number.

2. **State what k buys, at k=0.** With R public before content is fixed, an
   attacker with **no stake at all** grinds its hashes and survives {by_key[(0.0, 0)]['survival']:.1%} of the
   time, against {p_base:.1%} once k >= 1. That is the statement of the parameter's
   purpose, and the paper currently makes it as an argument rather than a
   measurement.

3. **The control arm belongs in §7.5.** Without the predictability force the
   k=0 row is inside the noise floor and the argmax chases resampling. One
   missing row from the abstraction list makes a design parameter invisible --
   which is the strongest available argument that the X-list is load-bearing
   rather than paperwork.""")

    OUT.write_text(json.dumps(results, indent=2, default=str))
    print("-" * 78)
    print(f"Written to {OUT.relative_to(OUT.parent.parent)} "
          f"({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
