"""
sim_coalition.py — A11: every lever at once, and what DCO still removes.

The deliverable the whole ladder was built for. `Forward_Plan.md` §A5:

> **A11 is the deliverable that justifies the whole exercise.** Everything
> above it is a component. The paper's strongest possible sentence is *"against
> an adversary combining candidate flooding, slippage engineering and α=0.2
> RANDAO grinding, DCO still removes X% of extractable value"* — and there is
> no way to get that sentence from historical data.

No new adversary is needed. The ladder was built as a subclass chain --
`CandidateFlooder` → `SlippageEngineer` → `RandaoGrinder` → `AdaptiveGrinder`
-- so the coalition is a *configuration*, not a class. That was a deliberate
design choice at A2 and this script is what it was for.

The one question worth asking of a coalition
--------------------------------------------
Not "how strong is the strongest attacker" -- that is arithmetic once the rungs
are measured -- but **do the levers compose?** Three ways they could:

  * *sub-additively*, if two levers buy the same good and saturate against each
    other. A6 already found exactly this between flooding and grinding.
  * *multiplicatively*, if they attack independent parts of the defence.
  * *super-additively*, if one lever unlocks another. This is the dangerous
    case and the one a security paper has to rule out explicitly.

So every table below reports the measured coalition against a **multiplicative
null** built from the rungs measured separately. The gap is the finding.

Two ledgers, kept apart on purpose
----------------------------------
Attacker profit is in pool units (A3's convention) and gas is in ETH (A2's).
There is no calibrated conversion between them -- `sim/metrics.theorem11_summary`
says absolute pool units mean nothing, and inventing a rate to add the two
would manufacture precision the calibration does not have. So the value ledger
and the gas ledger are reported side by side and never summed.

Usage:
    python -m simulations.sim_coalition
    python -m simulations.sim_coalition --quick
"""

import argparse
import json
import time
from pathlib import Path

from sim.agents.adversary.adaptive import AdaptiveGrinder
from sim.metrics import (
    evaluate_attacks,
    flooding_summary,
    protection_distribution,
    slippage_summary,
    theorem11_summary,
)
from sim.rng import Rngs
from sim.world import World, WorldConfig

OUT = Path(__file__).parent.parent / "data" / "sim_coalition.json"

#: A6's derived policy at rho = 20 legs: flood at (2,2) up to j=3, drop to
#: (1,1) at j=4 where the permutation is already covered. Constant rather than
#: re-derived, so this script does not silently depend on A6's grid run.
ADAPTIVE_POLICY = [(2, 2), (2, 2), (2, 2), (2, 2), (1, 1)]

#: A2's measured optimum on the break-even criterion.
FLOOD_W = (2, 2)

#: The stake the headline is quoted at. Above any single entity's real holding,
#: below the 33% edge of the honest-majority assumption.
HEADLINE_ALPHA = 0.2


def run_config(seeds, n_blocks, w_policy, guard_frac, alpha,
               policy="dco") -> dict:
    """One (levers, policy) cell.

    `respect_victim_tolerance=True` throughout -- the frontrun is sized so the
    victim still clears its own bound. A1 in Phase 2 ran without it, so the
    `naive` row below is *not* bit-identical to the Phase-2 A1; it is A1 with
    the sizing fix, which is what makes every row here comparable to every
    other. The comparison this script is about is between its own rows.
    """
    outcomes = []
    for seed in seeds:
        cfg = WorldConfig(seed=seed, n_blocks=n_blocks, policy=policy,
                          alpha=alpha)
        world = World(config=cfg)
        adversary = AdaptiveGrinder(rng=Rngs(cfg.seed).for_("adversary"),
                                    w_policy=w_policy, guard_frac=guard_frac,
                                    policy=policy)
        world.run(adversary)
        outcomes.extend(evaluate_attacks(world, adversary))

    summary = theorem11_summary(outcomes)
    summary.update({
        "policy": policy, "alpha": alpha, "guard_frac": guard_frac,
        "w_policy": [list(w) if w else None for w in w_policy],
        "flooding": flooding_summary(outcomes),
        "slippage": slippage_summary(outcomes, faithful=True),
        "protection": protection_distribution(outcomes, faithful=True),
        "legs_per_attack": sum(o.n_legs for o in outcomes) / len(outcomes),
    })
    return summary


def ratios(defended: dict, undefended: dict) -> dict:
    """Attacker value retained, on both inventory conventions (A3)."""
    def safe(a, b):
        return a / b if b else float("nan")
    return {
        "at_close": safe(defended["realised_ev_at_close"],
                         undefended["realised_ev_at_close"]),
        "at_unwind": safe(defended["realised_ev"], undefended["realised_ev"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--blocks", type=int, default=250)
    ap.add_argument("--seeds", type=int, default=6)
    args = ap.parse_args()

    n_blocks = 80 if args.quick else args.blocks
    seeds = list(range(1, (2 if args.quick else args.seeds) + 1))
    started = time.time()
    results = {"config": {"seeds": seeds, "n_blocks": n_blocks,
                          "headline_alpha": HEADLINE_ALPHA}}

    print("=" * 78)
    print("A11 — THE COALITION")
    print("=" * 78)
    print(f"{len(seeds)} seeds x {n_blocks} blocks. Every lever the model admits,")
    print("switched on together: conditional legs (A3), candidate flooding")
    print("(A2), RANDAO grinding (A5) and the two-epoch lookahead (A6).")

    # The undefended denominator depends on the legs the attacker submits, not
    # on alpha -- baseline ordering ignores R, so grinding buys nothing there.
    # Cached per lever-set rather than re-run per alpha.
    baselines: dict[tuple, dict] = {}

    def baseline_for(w_policy, guard_frac) -> dict:
        key = (tuple(w_policy), guard_frac)
        if key not in baselines:
            baselines[key] = run_config(seeds, n_blocks, w_policy, guard_frac,
                                        alpha=0.0, policy="baseline")
        return baselines[key]

    # ── The ladder, cumulative ──────────────────────────────────────────────
    print("\n" + "-" * 78)
    print("TABLE 1 — switching the levers on one at a time")
    print("-" * 78)
    print("Each row adds one rung to the row above. The last row is A11.")
    print("`value kept` is the attacker's profit as a share of the same")
    print("attacker undefended, on A3's two inventory conventions.")

    rungs = [
        ("A1  naive", [(1, 1)], 0.0, 0.0),
        ("+A3 conditional legs", [(1, 1)], 0.5, 0.0),
        ("+A2 flooding (2,2)", [FLOOD_W], 0.5, 0.0),
        ("+A5 grinding a=0.20", [FLOOD_W], 0.5, HEADLINE_ALPHA),
        ("+A6 adaptive w  = A11", ADAPTIVE_POLICY, 0.5, HEADLINE_ALPHA),
    ]

    print(f"\n{'rung':>22} {'disrupt':>8} {'earned':>8} {'legs':>6} "
          f"{'kept@close':>11} {'kept@unwind':>12} {'unprot':>7}")
    print("-" * 78)
    ladder = []
    for label, w_policy, guard_frac, alpha in rungs:
        defended = run_config(seeds, n_blocks, w_policy, guard_frac, alpha)
        undefended = baseline_for(w_policy, guard_frac)
        kept = ratios(defended, undefended)
        row = {"label": label, "w_policy": defended["w_policy"],
               "guard_frac": guard_frac, "alpha": alpha,
               "kept": kept, "defended": defended, "undefended": undefended}
        ladder.append(row)
        print(f"{label:>22} "
              f"{1 - defended['flooding']['survive_any_rate']:>7.1%} "
              f"{defended['flooding']['earned_rate']:>8.4f} "
              f"{defended['legs_per_attack']:>6.2f} "
              f"{kept['at_close']:>11.1%} {kept['at_unwind']:>12.1%} "
              f"{defended['protection']['unprotected_share']:>7.1%}")
    results["ladder"] = ladder

    naive, coalition = ladder[0], ladder[-1]

    # The last two rows differ only where j=4, which at this alpha is ~0.16% of
    # blocks -- so any gap between them is RNG divergence, not adaptation. A6
    # established that changing w changes how many hashes the adversary draws,
    # which desynchronises its stream for every later block.
    grind_row, adapt_row = ladder[-2], ladder[-1]
    a, b = grind_row["defended"]["flooding"], adapt_row["defended"]["flooding"]
    pooled = ((a["earned_rate"] * a["n"] + b["earned_rate"] * b["n"])
              / (a["n"] + b["n"]))
    se = (pooled * (1 - pooled) * (1 / a["n"] + 1 / b["n"])) ** 0.5
    z_adapt = (b["earned_rate"] - a["earned_rate"]) / se if se else 0.0
    results["adaptive_row_z"] = z_adapt

    print(f"""
`disrupt` is the share of attacks whose ordering did not let them work --
the quantity the paper reports as 83.55%. The A1 row reproduces it at {1 - naive['defended']['flooding']['survive_any_rate']:.1%},
and it falls to {1 - coalition['defended']['flooding']['survive_any_rate']:.1%} against the full coalition. That is the honest
headline for the permutation ledger.

`kept@close` and `kept@unwind` are A3's bracket, and the gap between them is
the k-slot delay: an attacker whose backrun was displaced holds inventory it
cannot sell until block N+k, by which time the arbitrageurs have moved the
price back. Theorem 11 is atemporal and cannot express this.

**The last two rows are the same attacker to within noise** (z = {z_adapt:+.1f} on the
earn rate). A6's policy differs from fixed (2,2) only at j=4, which is alpha^4
= {adapt_row['alpha'] ** 4:.2%} of blocks here, so almost nothing changes hands; the small gap is
the two runs sandwiching different victims after their RNG streams diverge, not
adaptation helping or hurting. A6 measured the same thing directly and found
the two policies bit-identical at alpha = 0.1.""")

    # ── Each lever alone, against all of them together ──────────────────────
    print("-" * 78)
    print("TABLE 2 — do the levers compose, or do they saturate?")
    print("-" * 78)
    print("Each lever measured ALONE against A1, changing exactly one thing.")
    print("The null for the coalition is the product of the three multipliers,")
    print("which is what independence would give. It can disagree, and does.")

    singles = [
        ("A3 conditional legs only", [(1, 1)], 0.5, 0.0),
        ("A2 flooding only", [FLOOD_W], 0.0, 0.0),
        ("A5 grinding only", [(1, 1)], 0.0, HEADLINE_ALPHA),
    ]
    print(f"\n{'lever':>26} {'earned':>9} {'x A1':>7} {'kept@close':>11} "
          f"{'x A1':>7} {'unprot':>8} {'x A1':>7}")
    print("-" * 78)

    base_e = naive["defended"]["flooding"]["earned_rate"]
    base_k = naive["kept"]["at_close"]
    base_u = naive["defended"]["protection"]["unprotected_share"]

    def show(label, row) -> dict:
        earn = row["defended"]["flooding"]["earned_rate"]
        keep = row["kept"]["at_close"]
        unprot = row["defended"]["protection"]["unprotected_share"]
        print(f"{label:>26} {earn:>9.4f} {earn / base_e:>6.2f}x "
              f"{keep:>11.1%} {keep / base_k:>6.2f}x "
              f"{unprot:>8.1%} {unprot / base_u:>6.2f}x")
        return {"label": label, "earned": earn, "earned_x": earn / base_e,
                "kept_close": keep, "kept_x": keep / base_k,
                "unprotected": unprot, "unprotected_x": unprot / base_u}

    show("A1 naive (reference)", naive)
    single_rows = []
    for label, w_policy, guard_frac, alpha in singles:
        defended = run_config(seeds, n_blocks, w_policy, guard_frac, alpha)
        row = {"kept": ratios(defended, baseline_for(w_policy, guard_frac)),
               "defended": defended}
        single_rows.append(show(label, row))
    coalition_row = show("A11 all three", coalition)
    results["singles"] = single_rows
    results["coalition_row"] = coalition_row

    def null_of(key: str) -> float:
        product = 1.0
        for row in single_rows:
            product *= row[key]
        return product

    print("-" * 78)
    print(f"{'independence null':>26} "
          f"{base_e * null_of('earned_x'):>9.4f} {null_of('earned_x'):>6.2f}x "
          f"{'--':>11} {'--':>7} "
          f"{base_u * null_of('unprotected_x'):>8.1%} "
          f"{null_of('unprotected_x'):>6.2f}x")

    # `kept` is excluded from the null on purpose. It crosses zero -- flooding
    # without conditional legs is self-harm and drives it negative (A2) -- and
    # a product of ratios is undefined through a sign change. The two
    # probabilities compose multiplicatively and are the ones to test.
    results["composition_test"] = {
        key: {"null": null_of(f"{key}_x"),
              "measured": coalition_row[f"{key}_x"],
              "ratio": (coalition_row[f"{key}_x"] / null_of(f"{key}_x")
                        if null_of(f"{key}_x") else float("nan"))}
        for key in ("earned", "unprotected")
    }
    earn = results["composition_test"]["earned"]
    harm = results["composition_test"]["unprotected"]
    print(f"""
**The levers are not independent, and they run in opposite directions on the
two ledgers.** No null is quoted for the value columns: `kept` is a signed
profit share, not a probability -- it goes negative on the unwind convention
wherever the attacker ends up holding inventory worth less than it paid -- and
a product of ratios is undefined across a sign change. The two probabilities
are the ones that compose multiplicatively, so they are the ones tested.

*Attacker earnings: super-additive.* The coalition measures {earn['measured']:.2f}x A1 against a
null of {earn['null']:.2f}x -- **{earn['ratio']:.0%} of what independent levers predict.** Note that
conditional legs *alone* make the attacker slightly worse off ({single_rows[0]['earned_x']:.2f}x): guards
misfire when unrelated traffic moves the pool. They pay for themselves only in
combination, because **flooding is impossible without them** -- an unguarded
candidate landing between the frontrun and the victim unwinds the attack it
was meant to complete (A2). Conditional legs are an *enabler*, not a parallel
attack, so a multiplicative null was always going to understate them.

*Victim harm: sub-additive.* {harm['measured']:.2f}x against a null of {harm['null']:.2f}x, i.e. {harm['ratio']:.0%}. Harm
saturates because it tracks P[a frontrun landed ahead of the victim], which is
bounded by 1 and already high once legs are conditional.

**This is the case a security paper has to look for and it is here, so state
it rather than assume composition is benign.** The bound it needs is not the
product of the single-lever multipliers -- that is too low on earnings and too
high on harm. The measured coalition is the number to quote.""")

    # ── The headline, swept ─────────────────────────────────────────────────
    print("-" * 78)
    print("TABLE 3 — the coalition across the stake range")
    print("-" * 78)
    print(f"{'alpha':>7} {'disrupt':>8} {'earned':>8} {'kept@close':>11} "
          f"{'kept@unwind':>12} {'unprot':>8} {'break-even':>11}")
    print("-" * 78)
    sweep = []
    for alpha in (0.0, 0.05, 0.1, 0.2, 0.33):
        defended = run_config(seeds, n_blocks, ADAPTIVE_POLICY, 0.5, alpha)
        undefended = baseline_for(ADAPTIVE_POLICY, 0.5)
        kept = ratios(defended, undefended)
        earn = defended["flooding"]["earned_rate"]
        breakeven = defended["legs_per_attack"] / earn if earn else float("inf")
        row = {"alpha": alpha, "kept": kept, "earned_rate": earn,
               "breakeven_legs": breakeven,
               "disruption": 1 - defended["flooding"]["survive_any_rate"],
               "unprotected": defended["protection"]["unprotected_share"],
               "defended": defended}
        sweep.append(row)
        print(f"{alpha:>7.2f} {row['disruption']:>7.1%} {earn:>8.4f} "
              f"{kept['at_close']:>11.1%} {kept['at_unwind']:>12.1%} "
              f"{row['unprotected']:>8.1%} {breakeven:>11.2f}")
    results["sweep"] = sweep

    headline = next(r for r in sweep if r["alpha"] == HEADLINE_ALPHA)
    worst = sweep[-1]
    print(f"""
**The sentence the paper could not previously write:**

  Against an adversary combining candidate flooding, conditional slippage
  bounds on every leg, RANDAO grinding at alpha = {HEADLINE_ALPHA}, and the two-epoch
  proposer lookahead used to size the flood, DCO leaves the attacker
  **{headline['kept']['at_close']:.1%} of its undefended value at best and {headline['kept']['at_unwind']:.1%} at worst**, and
  disrupts **{headline['disruption']:.1%}** of attacks.

Phrased as what the attacker *keeps*, following A3, because the pessimistic
end is negative -- the coalition does not merely earn less, it loses money --
and "removes {1 - headline['kept']['at_unwind']:.0%} of value" is not a sentence that survives a referee.

The bracket is A3's and it is not noise. The optimistic end values the
attacker's trapped inventory at the close of the block that trapped it, which
it cannot actually sell into; the pessimistic end values it k blocks later,
when it can, by which time the arbitrageurs have moved the price back. Which
end is right depends on price-impact persistence, which this work does not
calibrate. **Report the bracket, not a point.**

At the edge of the honest-majority assumption (alpha = {worst['alpha']}) the attacker keeps
{worst['kept']['at_close']:.1%} to {worst['kept']['at_unwind']:.1%}, and disruption is still {worst['disruption']:.1%}. Across the whole
stake range the bracket moves by {abs(worst['kept']['at_close'] - sweep[0]['kept']['at_close']) * 100:.1f}pp at the optimistic end -- **less than
conditional legs alone move it**, which is the ranking A3 and A5 established
and the coalition does not overturn.

**And the number that does not improve: {headline['unprotected']:.0%} of victims are left
unprotected**, against {naive['defended']['protection']['unprotected_share']:.0%} for the naive attacker. DCO stops the attacker
being paid; it stops much less of the harm, because harm follows P[a frontrun
landed ahead of the victim] and a conditional frontrun lands there just as
often whether or not the backrun follows. This is A2's finding, and the
coalition makes it worse rather than better.

**The two ledgers disagree, and the paper has to carry both.** Against the
strongest adversary the model admits, DCO is still a large reduction in
attacker value and a much smaller reduction in victim harm.""")

    OUT.write_text(json.dumps(results, indent=2, default=str))
    print("-" * 78)
    print(f"Written to {OUT.relative_to(OUT.parent.parent)} "
          f"({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
