"""
measure_gas_variance.py — How unpredictable is a block's gas under DCO, and
what does that unpredictability cost?

Where this came from
--------------------
Droll et al. (IEEE ICBC 2024) §V-b, verbatim:

    "With UTA in Ethereum, gas consumption cannot be predicted accurately
     during block creation. This unpredictability conceals the risk of denial
     of service attacks."

They raise it as a general property of unpredictable-arrangement schemes and do
not quantify it. It applies to DCO in full: the ordering is not determined until
slot N+k, so at build time the proposer does not know which transactions will
revert, and therefore does not know what the block will consume. A check on
2026-08-12 found the issue addressed **nowhere** in `threat_model.md` or
`paper_outline.md`. This script closes that gap with a number instead of a
concession.

Why the effect is invisible to the simulator as built
-----------------------------------------------------
`sim/execution.execute_block` charges `tx.gas_eth` on every path, revert or
not -- deliberately, because cheap failure is the whole mechanism behind
Theorem 11 (its docstring says so). Under flat gas, total block gas is a
property of the transaction *set* and is exactly invariant to ordering. Running
this measurement against the model as-is would return a variance of zero, and
that zero would be an artifact of a modelling choice rather than a finding.

So the reweighting is done **here**, post-hoc, and execution semantics are left
untouched:

    gas(order) = SUM(all gas) - (1 - rho) * SUM(gas of reverted)

where `rho` is what a reverted swap costs relative to a successful one. On
chain a revert on the min-output check still pays for the transfer-in and the
output computation and only skips the final settlement, so rho is high but not
1. **We have no corpus measurement of it** -- `data/gas_progress_*.jsonl`
carries fees paid per transaction and does not separate reverted ones -- so it
is **swept, never given a default**, on the same discipline
`WorldConfig.slippage_tolerance` follows. rho = 1.0 is carried in the sweep as
the control: it must return exactly zero variance, which is what proves the
measurement is reading ordering effects rather than noise.

What is reported
----------------
For each block, the transaction set is fixed and the randomness is redrawn
`N_DRAWS` times. Three numbers per configuration:

  * **cv** -- coefficient of variation of block gas across orderings. The raw
    unpredictability.
  * **spread** -- (max - min) / mean over the draws.
  * **headroom** -- 1 - mean/max. The operational number: a proposer that must
    never exceed the block gas limit has to pack to the *worst* ordering it
    could receive, so this is the fraction of block capacity that
    unpredictability costs. This is the figure §9.5 should quote.

`baseline` is run as a control. Its ordering is fixed, so all three must be
exactly zero at every rho.

Usage:
    python -m simulations.measure_gas_variance
    python -m simulations.measure_gas_variance --quick
"""

import argparse
import json
import statistics
from pathlib import Path

from sim.agents.adversary import NaiveSandwicher
from sim.execution import Tx, clone_pools, execute_block
from sim.policies import REGISTRY
from sim.rng import Rngs
from sim.world import World, WorldConfig

OUT = Path(__file__).parent.parent / "data" / "gas_variance.json"

#: rho = 1.0 is the control and must yield zero. The rest span "a revert is
#: nearly free" to "a revert costs almost what success costs"; the truth for a
#: slippage-check revert sits at the high end, and reporting the whole range
#: means the paper never depends on a number we cannot source.
RHO_GRID = [1.0, 0.9, 0.75, 0.5, 0.3]


def _fresh(txs: list[Tx]) -> list[Tx]:
    """Copies with execution results cleared, so each draw starts clean."""
    return [Tx(**{**t.__dict__, "amount_out": 0, "reverted": False,
                  "position": -1})
            for t in txs]


def gas_under(order_fn, txs: list[Tx], pools, R: bytes) -> tuple[float, float]:
    """(total gas at rho=1, gas attributable to reverted txs) for one ordering."""
    result = execute_block(order_fn(_fresh(txs), R), clone_pools(pools))
    reverted = sum(t.gas_eth for t in result.reverted)
    return result.gas_spent_eth, reverted


def measure(policy: str, n_blocks: int, n_draws: int, seed: int,
            with_adversary: bool, swap_share: float | None = None) -> dict:
    """
    Per-block gas distributions over `n_draws` independent values of R.

    Pool state, block shapes and the attack schedule are exactly what every
    other experiment sees. The draws are taken against a clone at each block,
    so measuring does not perturb the trajectory being measured.

    `swap_share` overrides the measured 5.3% mainnet swap density
    (`measure_swap_density.py`). Only a swap can revert on ordering, so density
    is the lever the whole effect turns on, and setting it to 1.0 gives the
    **DoS bound**: a block an adversary has filled entirely with
    ordering-sensitive transactions. That is the composition Droll et al.'s
    §V-b concern is really about, and it is not what an ordinary block looks
    like -- so both are reported and neither is presented as the other.
    """
    cfg = WorldConfig(seed=seed, n_blocks=n_blocks, policy=policy,
                      **({"swap_share": swap_share} if swap_share else {}))
    world = World(cfg)
    adversary = (NaiveSandwicher(rng=Rngs(seed).for_("adversary"))
                 if with_adversary else None)
    order_fn = REGISTRY[policy]
    draw_rng = Rngs(seed + 1).for_("gas_draws")

    per_block: list[dict] = []
    for height in range(n_blocks):
        txs = world.build_block(height, adversary)
        snapshot = clone_pools(world.pools)

        totals, reverts = [], []
        for _ in range(n_draws):
            R = draw_rng.getrandbits(256).to_bytes(32, "big")
            total, reverted = gas_under(order_fn, txs, snapshot, R)
            totals.append(total)
            reverts.append(reverted)
        per_block.append({"total": totals[0], "reverted": reverts})

        # Advance the real chain with the randomness that actually happened.
        R_real = world.chain.randomness_for(height, cfg.k)
        execute_block(order_fn(_fresh(txs), R_real), world.pools)

    rows = []
    for rho in RHO_GRID:
        cvs, spreads, headrooms = [], [], []
        for block in per_block:
            gas = [block["total"] - (1 - rho) * r for r in block["reverted"]]
            mean = statistics.fmean(gas)
            if mean <= 0:
                continue
            cvs.append((statistics.pstdev(gas) / mean))
            spreads.append((max(gas) - min(gas)) / mean)
            headrooms.append(1 - mean / max(gas))
        rows.append({
            "rho": rho,
            "cv": round(statistics.fmean(cvs), 6),
            "spread": round(statistics.fmean(spreads), 6),
            "headroom": round(statistics.fmean(headrooms), 6),
            "worst_block_headroom": round(max(headrooms), 6),
        })

    return {"policy": policy, "adversary": with_adversary,
            "n_blocks": n_blocks, "n_draws": n_draws, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    n_blocks, n_draws = (20, 30) if args.quick else (120, 80)

    results = [
        measure("baseline", n_blocks, n_draws, seed=11, with_adversary=True),
        measure("dco", n_blocks, n_draws, seed=11, with_adversary=False),
        measure("dco", n_blocks, n_draws, seed=11, with_adversary=True),
        # The DoS bound: every transaction in the block is a swap, i.e. an
        # adversary has filled it with ordering-sensitive content.
        measure("dco", n_blocks, n_draws, seed=11, with_adversary=True,
                swap_share=1.0),
    ]
    results[-1]["label"] = "dco + sandwicher, saturated block (DoS bound)"

    for r in results:
        tag = r.get("label") or (
            f"{r['policy']}{' + sandwicher' if r['adversary'] else ''}")
        print(f"\n{tag}  ({r['n_blocks']} blocks x {r['n_draws']} draws)")
        print(f"  {'rho':>5}  {'cv':>10}  {'spread':>10}  {'headroom':>10}"
              f"  {'worst block':>12}")
        for row in r["rows"]:
            print(f"  {row['rho']:>5}  {row['cv']:>10.6f}  {row['spread']:>10.6f}"
                  f"  {row['headroom']:>10.6f}  {row['worst_block_headroom']:>12.6f}")

    control = results[0]["rows"]
    assert all(row["cv"] == 0 for row in control), \
        "baseline ordering is fixed; any variance here is a bug in the harness"
    dco_control = [r for r in results[1]["rows"] if r["rho"] == 1.0]
    assert all(r["cv"] == 0 for r in dco_control), \
        "rho=1 must be exactly invariant; flat gas cannot depend on order"

    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
