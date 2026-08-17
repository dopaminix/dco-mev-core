"""
sim_defense_comparison.py — D5. Every defence, one adversary, one environment,
one table.

This is the deliverable `Forward_Plan.md` Phase 4 promised: *"a like-for-like
DCO/Pi^3/MEVade table under one adversary in one environment, which rewrites
§9.1 from an apology into a comparison."* Everything before it in Phase 4b built
the parts; this assembles them.

The design space, not a row per system
--------------------------------------
`defense_comparison_design.md` §1 rejects a row-per-system table because "you
reimplemented our system badly" is unanswerable. What is run instead is a grid
over (randomness source x dependency handling x ordering key x granularity x
delay), with each named system a **cell** in it. The objection then becomes "you
placed X in the wrong cell", which a reviewer can check against that system's
own paper.

The empty cells are the point as much as the named ones. `dco + chunking` is
Pi^3's second mechanism ported to the account model, which §9.2 used to offer as
future work; `dco_xor` is the unsound key, kept so the flaw is measured rather
than asserted.

One criterion across every cell
-------------------------------
Disruption is computed the same way everywhere, including the chunked cells:
the position-based criterion of `measure_chunking.py` at theta = 1.0, which at
m = 1 reduces exactly to `f < v < b` and therefore to the 1/6 baseline. Using
one criterion is what makes the rows comparable at all -- `sim/metrics.py`'s
`evaluate_attacks` cannot serve here because it resolves legs by transaction
hash and chunking rewrites every hash, so it would report zero attacks on the
chunked rows rather than failing.

Victim protection is reported only where `evaluate_attacks` is valid, i.e. the
unchunked rows, and marked `n/a` with that reason elsewhere. **Reporting it as
zero would be a lie of omission**, which is the failure mode this whole phase
has been guarding against.

The gates this script is bound by
---------------------------------
* **Gate 3 (applicable adversaries).** The candidate set comes from each
  policy's own randomness source via `sim.randomness.bind_source`, so the
  grinder gets RANDAO's coset against DCO and a singleton against MEVade. The
  same adversary object runs everywhere and the *source* decides what it can
  do -- a misconfiguration is impossible rather than merely discouraged.
* **Gate 4 (isolation).** Adjacent cells differ in one dimension. The pairs
  worth reading are annotated in the output: dco/mevade isolates the nonce
  constraint, dco/dco_xor isolates the ordering key, and X/X+chunk isolates
  granularity.

Latency is reported beside, **never folded in**. Pricing 48 seconds of delayed
finality against a unit of deterrence is a judgement call, and a referee can
argue with a judgement call in a way they cannot argue with a measurement --
the same rule `sim_k_sweep.py` follows.

Usage:
    python -m simulations.sim_defense_comparison
    python -m simulations.sim_defense_comparison --quick
"""

import argparse
import json
import statistics
from pathlib import Path

from sim.agents.adversary import NaiveSandwicher
from sim.execution import check_nonce_order
from sim.randomness import POLICY_SOURCE
from sim.rng import Rngs
from sim.world import World, WorldConfig
from simulations.measure_chunking import favourable_shares

OUT = Path(__file__).parent.parent / "data" / "sim_defense_comparison.json"
K_SWEEP = Path(__file__).parent.parent / "data" / "sim_k_sweep.json"

#: (label, policy, chunks, delay in slots). Delay is a property of the design
#: being modelled, not of our harness, and is carried so the table can report
#: it beside the security columns.
CELLS = [
    ("baseline",        "baseline", 1,  0),
    ("MEVade",          "mevade",   1,  0),
    ("Pi3 (bare)",      "pi3",      1,  1),
    ("Pi3 + chunking",  "pi3",      5,  1),
    ("DCO-XOR",         "dco_xor",  1,  4),
    ("DCO",             "dco",      1,  4),
    ("DCO + chunking",  "dco",      5,  4),
]

#: Pairs differing in exactly one dimension. Gate 4 permits a causal claim only
#: from these; anything else is a summary-table observation.
ISOLATED_PAIRS = [
    ("DCO", "MEVade", "nonce constraint"),
    ("DCO", "DCO-XOR", "ordering key"),
    ("DCO", "DCO + chunking", "granularity"),
    ("Pi3 (bare)", "Pi3 + chunking", "granularity"),
    ("Pi3 (bare)", "MEVade", "randomness source only — both unconstrained"),
]


def run_cell(label: str, policy: str, m: int, delay: int,
             n_blocks: int, seeds: tuple[int, ...]) -> dict:
    """
    One cell, pooled across seeds.

    Pooling matters more here than in the single-policy experiments. The
    headline claim this table makes is a **null** -- that three independent
    uniform permutations agree -- and a null needs a standard error, or "they
    agree" is indistinguishable from "we did not look hard enough". One seed of
    300 blocks puts the standard error on a 1/6 survival rate at 2.2pp, which
    is the same size as the disagreement being ruled out.
    """
    survived = total = 0
    invalid = 0
    blocks = 0
    violations: list[int] = []
    user_gas = 0.0

    for seed in seeds:
        s, t, inv, blk, vio, gas = _one_run(policy, m, n_blocks, seed)
        survived += s
        total += t
        invalid += inv
        blocks += blk
        violations += vio
        user_gas += gas

    rate = survived / total if total else None
    se = ((rate * (1 - rate) / total) ** 0.5) if total and rate is not None else None

    return {
        "label": label,
        "policy": policy,
        "chunks": m,
        "seeds": list(seeds),
        "randomness_source": POLICY_SOURCE[policy],
        "nonce_constrained": policy in ("dco", "dco_xor", "baseline"),
        "delay_slots": delay,
        "delay_seconds": delay * 12,
        "attacks": total,
        "survival_rate": round(rate, 5) if rate is not None else None,
        "survival_se": round(se, 5) if se is not None else None,
        "disruption_rate": round(1 - rate, 5) if rate is not None else None,
        "invalid_block_rate": round(invalid / blocks, 4),
        "violations_per_block": round(statistics.fmean(violations), 2),
        "user_gas_eth": round(user_gas, 4),
    }


def _one_run(policy: str, m: int, n_blocks: int, seed: int):
    cfg = WorldConfig(seed=seed, n_blocks=n_blocks, policy=policy,
                      transform="chunk" if m > 1 else "identity", chunk_m=m)
    world = World(cfg)
    adversary = NaiveSandwicher(rng=Rngs(seed).for_("adversary"))
    world.run(adversary)

    by_height = {r.height: r for r in world.records}
    survived = total = 0
    for attack in adversary.attacks:
        record = by_height.get(attack.height)
        if record is None:
            continue
        positions = {tx.key(): i
                     for i, tx in enumerate(record.policy_result.txs)}
        shares = favourable_shares(positions, attack.frontrun.tx_hash,
                                   attack.victim.tx_hash,
                                   attack.backrun.tx_hash, m)
        if shares is None:
            continue
        total += 1
        survived += (shares[0] >= 1.0 and shares[1] >= 1.0)

    invalid = sum(1 for r in world.records
                  if check_nonce_order(r.policy_result.txs))
    violations = [len(check_nonce_order(r.policy_result.txs))
                  for r in world.records]
    user_gas = sum(tx.gas_eth for r in world.records
                   for tx in r.policy_result.txs if tx.role == "honest")

    return survived, total, invalid, len(world.records), violations, user_gas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_blocks, seeds = (40, (41, 42)) if args.quick else (300, (41, 42, 43, 44, 45))

    rows = [run_cell(*cell, n_blocks=n_blocks, seeds=seeds) for cell in CELLS]
    base_gas = next(r["user_gas_eth"] for r in rows if r["label"] == "baseline")

    head = (f"{'cell':<16}{'randomness':>14}{'nonce':>7}{'m':>3}{'atk':>6}"
            f"{'disruption':>16}{'invalid':>9}{'gas':>7}{'delay':>8}")
    print(head)
    print("-" * len(head))
    for r in rows:
        if r["disruption_rate"] is None:
            disr = "n/a"
        else:
            disr = f"{r['disruption_rate']:.1%} ± {r['survival_se'] * 100:.1f}pp"
        print(f"{r['label']:<16}{r['randomness_source']:>14}"
              f"{'yes' if r['nonce_constrained'] else 'no':>7}{r['chunks']:>3}"
              f"{r['attacks']:>6}{disr:>16}{r['invalid_block_rate']:>8.1%}"
              f"{r['user_gas_eth'] / base_gas:>6.1f}x"
              f"{r['delay_seconds']:>7}s")

    by_label = {r["label"]: r for r in rows}
    print("\nGate 4 — pairs differing in exactly one dimension:")
    pairs = []
    for a, b, dimension in ISOLATED_PAIRS:
        ra, rb = by_label[a], by_label[b]
        delta = {
            "disruption": round((rb["disruption_rate"] or 0)
                                - (ra["disruption_rate"] or 0), 5),
            "invalid_blocks": round(rb["invalid_block_rate"]
                                    - ra["invalid_block_rate"], 4),
            # b relative to a, so "5.0x" reads as "b costs 5x what a costs".
            "user_gas_b_over_a": round(rb["user_gas_eth"] / ra["user_gas_eth"], 3),
        }
        pairs.append({"a": a, "b": b, "dimension": dimension, "delta": delta})
        print(f"  {b:<16} vs {a:<16} [{dimension}]  "
              f"Δdisruption {delta['disruption']:+.3f}  "
              f"Δinvalid {delta['invalid_blocks']:+.3f}  "
              f"gas {delta['user_gas_b_over_a']}x")

    # The permutation-layer prediction, asserted rather than eyeballed. DCO,
    # Pi^3-bare and MEVade are three independent implementations of a uniform
    # permutation; if they disagree by more than sampling noise, one of them is
    # not what it claims. Tolerance is 4 standard errors of the widest cell,
    # derived rather than picked.
    uniform_labels = ("DCO", "Pi3 (bare)", "MEVade")
    uniform = [by_label[l]["disruption_rate"] for l in uniform_labels]
    spread = max(uniform) - min(uniform)
    tol = 4 * max(by_label[l]["survival_se"] for l in uniform_labels)
    print(f"\nPermutation layer — three independent uniform permutations:")
    for l in uniform_labels:
        r = by_label[l]
        print(f"  {l:<12} {r['disruption_rate']:.1%} ± {r['survival_se']*100:.1f}pp"
              f"   (theory 83.3%)")
    print(f"  spread {spread:.4f} against a {tol:.4f} tolerance (4 s.e.)")
    assert spread < tol, (
        f"three independent uniform permutations disagree by {spread:.3f}, "
        f"beyond {tol:.3f}; one of them is not implementing what it claims")

    # DCO-XOR landing on DCO is the expected result, not a broken row, and it
    # is worth printing so nobody reads the table as a bug. The XOR key's flaw
    # is that only 4 of 6 orderings are reachable per triplet -- but averaged
    # over hashes that still yields 1/6, so it is invisible to any attacker
    # that does not grind. This adversary does not. §5.2 step 3.
    xor, dco = by_label["DCO-XOR"], by_label["DCO"]
    gap = abs(xor["disruption_rate"] - dco["disruption_rate"])
    print(f"\nDCO-XOR vs DCO: {gap:.4f} apart — expected. The unsound key is "
          f"invisible\n  to a non-adaptive adversary (§5.2 step 3); the 74.88% "
          f"figure needs a grinder.")

    k_curve = None
    if K_SWEEP.exists():
        k_curve = json.loads(K_SWEEP.read_text())["optima"]
        print("\nJoined with Phase 4a's k sweep (saturation of the break-even bar):")
        for row in k_curve:
            sat = row["saturation_k"].get("0.02")
            print(f"  α={row['alpha']:<5} saturates at k={sat}  "
                  f"bar at deployed k=4: {row['bar_at_deployed']:.2f} legs")

    OUT.write_text(json.dumps(
        {"cells": rows, "isolated_pairs": pairs,
         "permutation_layer_spread": round(spread, 5),
         "k_sweep_optima": k_curve,
         "notes": {
             "criterion": "position-based, theta=1.0; reduces to f<v<b at m=1",
             "victim_protection": "not reported — evaluate_attacks resolves by "
                                  "tx hash and chunking rewrites hashes",
             "latency": "reported beside, never folded into a security score",
         }}, indent=2) + "\n")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
