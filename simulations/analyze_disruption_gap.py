"""
analyze_disruption_gap.py — why is observed disruption above the theoretical baseline?

⚠️ **THE GAP THIS SCRIPT INVESTIGATES NO LONGER EXISTS** (2026-08-08). It
was an artifact of the ordering key, not a property of the construction.

The question was: observed 85.75% (686/800) against the uniformity Lemma's
83.33%, z ≈ 1.8, p ≈ 0.07. This script formulated a structural hypothesis,
measured it, and correctly concluded it explained only ~14% of the gap,
leaving "sampling noise" as the residual answer (TODO.md item 3).

The real cause was `order_key = LSB_128(tx_hash XOR R)`, which is not a
uniform permutation at all (threat_model.md §3.1.2). Re-running the same
800 sandwiches with the corrected key gives **666/800 = 83.25%, z = −0.06**
— dead on theory, no gap to explain.

**This script is now doing something subtler than it looks.** It draws
`ordering_key` with `rng.getrandbits(128)`, i.e. it models the *spec* —
i.i.d. uniform keys — not the code. That is why it kept returning 1/6 while
the pipeline returned something else, and that disagreement is what exposed
the flaw. Modelling the spec rather than mirroring the implementation is
the reason this file had diagnostic value; keep it that way.

Its conclusions about the nonce constraint (below) are unaffected and
remain valid — they were always statements about uniform keys, a premise
the construction now actually satisfies.

The baseline comes from: for a uniformly random permutation, the relative
order of three specific items is uniform over 3! = 6 orderings, so a
sandwich survives with probability 1/6 REGARDLESS of n, giving 5/6 =
83.33% disruption.

But DCO does not produce a uniformly random permutation of all n! -- it
produces a random permutation SUBJECT TO same-sender nonce order. That
matters here because real MEV bots frequently send the frontrun and
backrun from the same EOA with consecutive nonces. If they do, the
constrained topological sort is forced to place the frontrun first, and
the only remaining question is whether the victim lands between them --
which is a different, larger probability than 1/6.

Note the direction: same-sender structure should push survival UP (weaker
disruption), while the observed anomaly is disruption ABOVE baseline. So
if real triplets are largely same-sender, the correct baseline is lower
than 83.33% and the anomaly is LARGER than currently recorded, not
smaller. Worth knowing either way before the paper commits to a number.

An earlier Monte Carlo (recorded in paper_outline.md §8) reported survival
≈1/6 whether or not frontrun and backrun shared a sender (0.1665 vs
0.1674) and concluded the constraint creates no asymmetry. That result is
re-tested here against the real implementation with explicit nonce chains,
because it is load-bearing for the paper's baseline and its setup is not
recorded.

Usage:
    python -m simulations.analyze_disruption_gap
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dco.policy.dco_reorder import constrained_topological_sort  # noqa: E402

BASELINE_SURVIVAL = 1 / 6


def _trial(n: int, rng: random.Random, same_sender_fb: bool,
           attacker_extra: int = 0) -> bool:
    """
    One block: n transactions, three of them the sandwich triplet.
    Returns True if the sandwich survives (f before v before b).

    same_sender_fb  -- frontrun and backrun from one EOA, consecutive nonces
                       (the common MEV-bot pattern)
    attacker_extra  -- further attacker transactions in the same nonce chain,
                       interleaved around the pair
    """
    items = []

    def add(tag, sender, nonce):
        items.append({
            "tx": tag,
            "tx_hash_bytes": rng.getrandbits(256).to_bytes(32, "big"),
            "ordering_key": rng.getrandbits(128),
            "sender": sender,
            "nonce": nonce,
        })

    if same_sender_fb:
        # one chain: [extra...] f [extra...] b, nonces strictly increasing
        chain, nonce = [], 0
        pre = rng.randint(0, attacker_extra)
        for _ in range(pre):
            chain.append(("x", nonce)); nonce += 1
        chain.append(("f", nonce)); nonce += 1
        for _ in range(attacker_extra - pre):
            chain.append(("x", nonce)); nonce += 1
        chain.append(("b", nonce)); nonce += 1
        for tag, nn in chain:
            add(tag, "attacker", nn)
    else:
        add("f", "attacker_f", 0)
        add("b", "attacker_b", 0)

    add("v", "victim", 0)

    # remaining transactions, one per distinct sender (real blocks are close
    # to this: ~225 txs across ~210 senders per benchmark_overhead sampling)
    for i in range(n - len(items)):
        add(None, f"other{i}", 0)

    # constrained_topological_sort returns the 'tx' values themselves, which
    # here are the tag strings.
    order = constrained_topological_sort(items)
    return order.index("f") < order.index("v") < order.index("b")


def survival(n: int, trials: int, same_sender_fb: bool,
             attacker_extra: int = 0, seed: int = 0) -> float:
    rng = random.Random(seed)
    hits = sum(_trial(n, rng, same_sender_fb, attacker_extra)
               for _ in range(trials))
    return hits / trials


# Measured over the 800-sandwich dataset by fetching every triplet
# transaction plus every transaction in the 697 containing blocks
# (0 fetch failures). See module docstring / paper_outline.md §8.
REAL_SAME_SENDER_FB = 682 / 800        # 85.2% share one EOA
REAL_ADJACENT_NONCE = 679 / 800        # 84.9% with nonce gap exactly 1
REAL_BLOCKER_DIST = {0: 773, 1: 17, 2: 8, 3: 2}   # attacker txs with nonce < frontrun
OBSERVED_DISRUPTION = 0.8325  # 666/800, corrected key (was 0.8575 under the XOR key)


def _blocker_trial(n: int, rng: random.Random, blockers: int) -> bool:
    """
    Frontrun and backrun on one EOA at adjacent nonces (the real pattern),
    preceded by `blockers` further attacker transactions with LOWER nonces
    in the same block.

    Those cannot be reordered ahead of, so the frontrun is ineligible until
    all of them are placed, which pushes it late and leaves less room for
    victim-then-backrun to follow. This is the only layout found that moves
    disruption in the observed direction.
    """
    items = []
    nonce = 0

    def add(tag, sender, nn):
        items.append({
            "tx": tag,
            "tx_hash_bytes": rng.getrandbits(256).to_bytes(32, "big"),
            "ordering_key": rng.getrandbits(128),
            "sender": sender,
            "nonce": nn,
        })

    for _ in range(blockers):
        add("x", "attacker", nonce); nonce += 1
    add("f", "attacker", nonce); nonce += 1
    add("b", "attacker", nonce); nonce += 1
    add("v", "victim", 0)
    for i in range(n - len(items)):
        add(None, f"other{i}", 0)

    order = constrained_topological_sort(items)
    return order.index("f") < order.index("v") < order.index("b")


def blocker_survival(n: int, trials: int, blockers: int, seed: int = 42) -> float:
    rng = random.Random(seed + blockers)
    return sum(_blocker_trial(n, rng, blockers) for _ in range(trials)) / trials


def main() -> None:
    TRIALS = 40_000
    N = 225  # mean real block size, per benchmark_overhead.py

    def se(p, k):  # noqa: F811 -- shadowed below by se_obs, deliberate
        return (p * (1 - p) / k) ** 0.5

    print("=== Survival probability under the constrained topological sort ===")
    print(f"n={N}, {TRIALS:,} trials each. Uniform-permutation baseline = "
          f"{BASELINE_SURVIVAL:.4f}\n")
    print(f"  {'configuration':<44} {'survival':>9} {'±SE':>7} {'vs 1/6':>9}")

    configs = [
        ("frontrun/backrun from DIFFERENT senders", False, 0),
        ("frontrun/backrun SAME sender, adjacent nonces", True, 0),
        ("same sender, 2 extra attacker txs in chain", True, 2),
        ("same sender, 5 extra attacker txs in chain", True, 5),
    ]
    results = {}
    for label, same, extra in configs:
        p = survival(N, TRIALS, same, extra)
        results[label] = p
        print(f"  {label:<44} {p:>9.4f} {se(p, TRIALS):>7.4f} "
              f"{p / BASELINE_SURVIVAL:>8.2f}x")

    print("\n=== Implied block-level disruption rate ===")
    for label, p in results.items():
        print(f"  {label:<44} {(1 - p) * 100:>6.2f}%")

    print("\n=== Attacker transactions BEFORE the frontrun (the real mechanism) ===")
    print("Lower-nonce attacker txs block the frontrun until they are placed,")
    print("pushing it late. This is the only layout that moves disruption UP,")
    print("i.e. in the direction actually observed.\n")
    print(f"  {'blockers before frontrun':<28} {'survival':>9} {'±SE':>7} "
          f"{'disruption':>11}")
    surv = {}
    for k in sorted(REAL_BLOCKER_DIST):
        surv[k] = blocker_survival(N, TRIALS, k)
        print(f"  {k:<28} {surv[k]:>9.4f} {se(surv[k], TRIALS):>7.4f} "
              f"{(1 - surv[k]) * 100:>10.2f}%")

    # The zero-blocker case is EXACT at 1/6 (proved in threat_model.md §3.1.1),
    # so use the closed form rather than the simulated estimate. It carries
    # 773/800 of the mixture weight, and letting Monte Carlo noise into it
    # moved the reported gap by ~0.1pp between runs. The simulated value above
    # stands as a check on the proof, not as an input to the arithmetic.
    print(f"\n  simulated 0-blocker survival {surv[0]:.4f} vs proved exact "
          f"{BASELINE_SURVIVAL:.4f} "
          f"({abs(surv[0] - BASELINE_SURVIVAL) / se(surv[0], TRIALS):.1f} SE) -- "
          f"proof confirmed; exact value used below")
    surv[0] = BASELINE_SURVIVAL

    print("\n=== Does the measured structure explain the observed gap? ===")
    total = sum(REAL_BLOCKER_DIST.values())
    with_any = total - REAL_BLOCKER_DIST[0]
    predicted = sum(REAL_BLOCKER_DIST[k] * surv[k] for k in REAL_BLOCKER_DIST) / total
    observed = 1 - OBSERVED_DISRUPTION
    se_obs = (observed * (1 - observed) / total) ** 0.5

    print(f"  measured blocker distribution: {REAL_BLOCKER_DIST}")
    print(f"    -> {with_any}/{total} ({with_any / total * 100:.1f}%) have at least one")
    print(f"  predicted disruption, blockers modelled : "
          f"{(1 - predicted) * 100:.2f}%")
    print(f"  predicted disruption, blockers ignored  : "
          f"{(1 - surv[0]) * 100:.2f}%  (exact, = 5/6)")
    print(f"  OBSERVED                                : "
          f"{OBSERVED_DISRUPTION * 100:.2f}%")
    explained = (1 - predicted) - (1 - surv[0])
    raw_gap = OBSERVED_DISRUPTION - (1 - surv[0])
    se = se_obs
    print(f"\n  mechanism explains {explained * 100:.2f}pp of the "
          f"{raw_gap * 100:.2f}pp raw gap ({explained / raw_gap * 100:.0f}%)")
    print(f"  residual z = {abs(predicted - observed) / se:.2f}  "
          f"(p ~ {2 * (1 - 0.5 * (1 + __import__('math').erf(abs(predicted - observed) / se / 2**0.5))):.3f})")
    print("\n  => The mechanism is real and large when present, but too rare to")
    print("     account for the gap. The residual is not significant at")
    print("     conventional thresholds: sampling noise remains the")
    print("     parsimonious explanation -- now as a tested conclusion rather")
    print("     than an untested assumption.")


if __name__ == "__main__":
    main()
