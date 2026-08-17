"""
measure_chunking.py — D4. What chunking does to an ordinary sandwicher, and
what it costs the user.

The question Pi^3 does not answer
---------------------------------
`simulations/verify_pi3_bound.py` (Gate 1) reproduces their published figures
exactly, and in doing so establishes what those figures are *about*:
`p_{k,lambda}` bounds the probability that **a coalition of leaders withholding
commitment openings** ends up with positive revenue. Their own remark: *"Lemma 9
states upper bound for the adversary to have some positive revenue."*

That is an attack on their randomness source. It is not the probability that a
sandwich succeeds, and their analysis never reports one -- their Lemma 4 argues
the expected utility from ordering is zero by symmetry and moves on to the
coalition. So **the effect of chunking on an ordinary sandwicher is unmeasured
in the literature.** It is also the only quantity that can be compared
like-for-like against DCO's 83.55%, which is why `defense_comparison.md` §9.1
cannot be rewritten until it exists.

The criterion, and the correction that produced it
--------------------------------------------------
Their introduction defines the chunked event as a **bare majority**: *"a
permutation is now profitable if the majority of chunks of tx1 appear before the
chunks of tx*, and vice versa for the chunks of tx2."* Measured against that
criterion alone, chunking does **not** help -- the success rate is non-monotone
in m and never falls below the m=1 baseline. That is not a bug in the sweep; it
is the correct behaviour of the wrong statistic, and the first version of this
script reported it before the mechanism was understood.

Their §5.2 has the real mechanism. Lemma 8 bounds `P[revenue >= kappa*w]` by
`exp(-2*m*delta^2)` via Chernoff over the m per-chunk utilities, whose mean is
zero by symmetry (their Lemma 4). So **chunking does not reduce the probability
that an attack is marginally profitable -- it collapses the probability that it
is substantially profitable.** The distribution concentrates on zero. Their own
threshold is `kappa*w`, the burnt block rewards, which is materially positive
and never zero.

So the sweep is over a *threshold*, not a single event:

    v_med = median position of the victim's m chunks
    front = |{frontrun chunks before v_med}| / m
    back  = |{backrun  chunks after  v_med}| / m
    favourable at theta  <=>  front >= theta and back >= theta

theta = 0.5 is their stated bare majority; theta -> 1 approaches the fully
favourable ordering. **At m = 1 both shares are 0 or 1, so every theta collapses
to `f < v < b` and every column must read 1/6** -- the reduction that licenses
reading the m>1 columns as the same quantity, asserted in `tests/test_chunking.py`.

The victim's median is the anchor because the victim is itself m chunks and
"before the chunks of tx*" needs a single reference point.

Why the criterion and not attacker PnL
--------------------------------------
Ground-truth PnL is what this simulator is *for*, and it is the better metric.
It is not used here because `sim/metrics.evaluate_attacks` resolves legs by
transaction hash, and chunking rewrites every hash -- so a chunked run would
report zero attacks rather than fail loudly. Rather than bodge the resolution,
D4 measures the ordering event, which needs only positions and is exactly the
event Pi^3 defines. **Chunked PnL is a real refinement and is left open**, named
here so it is a stated scope boundary rather than a silent one.

Chunk hashes are recomputed from the leg hashes via the transform's own
derivation (`transforms.chunk_keys`, shared with `metrics.chunked_attacker_pnl`
so the two cannot drift), so no plumbing is threaded through the world.

Usage:
    python -m simulations.measure_chunking
    python -m simulations.measure_chunking --quick
"""

import argparse
import json
import statistics
from pathlib import Path

from sim.agents.adversary import NaiveSandwicher
from sim.rng import Rngs
from sim.metrics import chunked_attacker_pnl
from sim.transforms import chunk_keys
from sim.world import World, WorldConfig

OUT = Path(__file__).parent.parent / "data" / "chunking.json"

M_GRID = [1, 2, 3, 5, 10, 20]

#: Three arms, and the third is the point of the isolation.
#:
#:   pi3      free permutation, chunks from one sender -- nonce order is
#:            irrelevant because nothing preserves it
#:   dco      constrained sort, chunks from one sender -- m consecutive
#:            nonces, which the sort keeps in relative order. This is the cap.
#:   dco+eoa  constrained sort, chunks from m DISTINCT senders -- the escape
#:            hatch `paper_outline.md` §9.2 names and never measured
#:
#: `dco` and `dco+eoa` differ in exactly one thing: whether the m chunks share
#: a sender. So the gap between them *is* the price of the nonce guarantee,
#: measured rather than argued (Gate 4, `defense_comparison_design.md` §5).
ARMS = [
    ("pi3", "chunk"),
    ("dco", "chunk"),
    ("dco+eoa", "chunk_multi_eoa"),
]
POLICIES = ["pi3", "dco"]     # kept: the m=1 reduction asserts over these
#: 0.5 is Pi^3's stated bare majority; 1.0 is the fully favourable ordering,
#: which at m=1 is `f < v < b`. The spread between them IS the finding.
THETAS = [0.5, 0.7, 0.9, 1.0]


def favourable_shares(positions: dict, front: bytes, victim: bytes,
                      back: bytes, m: int) -> tuple[float, float] | None:
    """
    (frontrun share before the victim's median, backrun share after it).

    `None` if any leg is not fully present in the block, so a missing attack is
    skipped rather than silently counted as a failure.
    """
    f = [positions[k] for k in chunk_keys(front, m) if k in positions]
    v = [positions[k] for k in chunk_keys(victim, m) if k in positions]
    b = [positions[k] for k in chunk_keys(back, m) if k in positions]
    if len(f) < m or len(v) < m or len(b) < m:
        return None

    v_med = statistics.median(v)
    return (sum(1 for p in f if p < v_med) / m,
            sum(1 for p in b if p > v_med) / m)


def measure(arm: str, m: int, n_blocks: int, seed: int,
            transform: str = "chunk") -> dict:
    policy = arm.split("+")[0]
    cfg = WorldConfig(seed=seed, n_blocks=n_blocks, policy=policy,
                      transform=transform if m > 1 else "identity", chunk_m=m)
    world = World(cfg)
    adversary = NaiveSandwicher(rng=Rngs(seed).for_("adversary"))
    world.run(adversary)

    by_height = {r.height: r for r in world.records}
    hits = {theta: 0 for theta in THETAS}
    total = 0
    for attack in adversary.attacks:
        record = by_height.get(attack.height)
        if record is None:
            continue
        positions = {tx.key(): i for i, tx in enumerate(record.policy_result.txs)}
        shares = favourable_shares(positions, attack.frontrun.tx_hash,
                                   attack.victim.tx_hash,
                                   attack.backrun.tx_hash, m)
        if shares is None:
            continue
        total += 1
        front, back = shares
        for theta in THETAS:
            if front >= theta and back >= theta:
                hits[theta] += 1

    # Axis B8: what the split costs the people who did not ask for it. Honest
    # traffic only -- the attacker's own gas is its problem, and A2 already
    # prices that in units of one leg.
    user_gas = sum(tx.gas_eth
                   for r in world.records
                   for tx in r.policy_result.txs
                   if tx.role == "honest")

    # Ground-truth PnL, which D4 recorded as an open scope boundary because
    # `evaluate_attacks` resolves legs by hash and chunking rewrites every one.
    # `metrics.chunked_attacker_pnl` resolves through the chunk expansion
    # instead, which atomicity makes well defined -- see its docstring.
    #
    # It answers a different question from the criterion above: `rates` asks
    # whether the ORDERING favoured the attacker, this asks whether the
    # attacker was PAID. Under chunking they can disagree, and where they do
    # the PnL is the one that matters.
    pnl = chunked_attacker_pnl(world, adversary, m)

    return {
        "policy": arm,
        "m": m,
        "attacks": total,
        "rates": {str(t): round(hits[t] / total, 5) if total else None
                  for t in THETAS},
        "pnl": pnl,
        "user_gas_eth": round(user_gas, 4),
        "block_txs": sum(r.n_txs for r in world.records),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_blocks = 40 if args.quick else 300

    results = [measure(arm, m, n_blocks, seed=29, transform=tf)
               for arm, tf in ARMS for m in M_GRID]

    head = (f"{'arm':<8} {'m':>3} {'atk':>5} "
            + "".join(f"{'P[>=' + str(t) + ']':>11}" for t in THETAS)
            + f"{'gas x':>8}")
    print(head)
    print("-" * len(head))
    base_gas = {r["policy"]: r["user_gas_eth"]
                for r in results if r["m"] == 1}
    for r in results:
        cells = "".join(
            f"{r['rates'][str(t)]:>11.4f}" if r["rates"][str(t)] is not None
            else f"{'n/a':>11}" for t in THETAS)
        mult = r["user_gas_eth"] / base_gas[r["policy"]]
        print(f"{r['policy']:<8} {r['m']:>3} {r['attacks']:>5} {cells}"
              f"{mult:>7.1f}x")

    # Ground-truth PnL — D4's open scope boundary, closed. This asks whether
    # the attacker was PAID, where `rates` asks whether the ordering favoured
    # it. `retained` is attacker output over attacker spend, so 1.0 is
    # break-even before gas and the m=1 column is the un-chunked baseline.
    print("\nGround-truth attacker PnL (retained / spent, at the k-slot unwind):")
    print(f"  {'m':>3}" + "".join(f"{a:>12}" for a, _ in ARMS)
          + f"{'  share profitable (dco)':>26}")
    for m in M_GRID:
        row = {r["policy"]: r["pnl"] for r in results if r["m"] == m}
        if any(not p.get("attacks") for p in row.values()):
            continue
        cells = "".join(f"{row[a]['retained_at_unwind']:>12.4f}" for a, _ in ARMS)
        print(f"  {m:>3}{cells}{row['dco']['share_profitable']:>26.4f}")

    # The escape hatch, isolated. `dco` and `dco+eoa` differ only in whether
    # the m chunks share a sender, so the gap at theta=0.9 is the price of the
    # nonce guarantee -- and if it is ~0 the hatch does not exist and §9.2 must
    # be rewritten again.
    print("\nThe m-distinct-EOAs escape hatch (theta=0.9), isolated:")
    print(f"  {'m':>3} {'dco (1 sender)':>16} {'dco+eoa':>10} {'pi3 (free)':>12}"
          f" {'hatch closes':>14}")
    for m in M_GRID:
        row = {r["policy"]: r["rates"]["0.9"] for r in results if r["m"] == m}
        if None in row.values():
            continue
        gap = row["dco"] - row["pi3"]
        closed = (row["dco"] - row["dco+eoa"]) / gap if gap else float("nan")
        print(f"  {m:>3} {row['dco']:>16.4f} {row['dco+eoa']:>10.4f} "
              f"{row['pi3']:>12.4f} {closed:>13.0%}")

    # The m=1 reduction. At m=1 both shares are 0 or 1, so every theta is the
    # same event -- `f < v < b` -- and every column must read ~1/6. Without it
    # the m>1 columns are not measuring the same quantity as the baseline.
    for r in results:
        if r["m"] != 1 or r["attacks"] < 100:
            continue
        rates = [r["rates"][str(t)] for t in THETAS]
        assert max(rates) - min(rates) < 1e-9, (
            f"{r['policy']} at m=1: thetas disagree ({rates}); at m=1 they are "
            f"the same event and the criterion does not reduce")
        assert abs(rates[0] - 1 / 6) < 0.06, (
            f"{r['policy']} at m=1 gave {rates[0]:.4f}, not ~1/6")

    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
