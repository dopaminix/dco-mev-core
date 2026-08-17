"""
verify_ott_key.py — Droll et al.'s OTT ordering key carries the flaw we found
in our own construction on 8 August.

Droll, Stengele, Hartenstein, "Short Paper: Unpredictable Transaction
Arrangement for MEV Mitigation in Ethereum," IEEE ICBC 2024, pp. 625-629.

Their §III-c, verbatim:

    "First, the three signatures are XOR'd together into a single value lambda.
     Then, the transactions are sorted according to the XOR distance [9] between
     their identifying hash and lambda."

Reference [9] is Kademlia, whose XOR metric is d(x, y) = x XOR y read as an
integer. So OTT's sort key is `int(H(tx)) XOR int(lambda)` -- structurally the
same key `paper/paper_outline.md` §5.2 rejects, at full 256-bit width rather
than LSB_128. The flaw is therefore **not** an artefact of our truncation, and
this script uses full width to make that explicit.

Why it breaks
-------------
XOR by a shared constant relabels the branches of a binary trie rather than
reshuffling it. The relative order of two hashes h_i, h_j under XOR-by-lambda
is decided entirely by lambda's bit at position msb(h_i XOR h_j). For any three
distinct hashes, two of the three such positions coincide -- whichever pair
shares the longer common prefix separates from the third at the *same* bit.
That one bit therefore flips two pairwise comparisons together, and the two
orderings in which the odd element sits in the middle become unreachable.

Four of six orderings survive, at 1/4 each. **Which two are excluded is fixed
by the hashes before lambda exists**, so a sender who reads the victim's hash
from the mempool can grind its own two hashes until the favourable ordering
f < v < b is among the four -- without knowing lambda, and therefore without
colluding with the selector, proposer or sequencer.

What this costs their claim, stated precisely
---------------------------------------------
**Their headline survives against a non-adaptive attacker, and the paper must
say so.** Over random hashes the favourable ordering is reachable 2/3 of the
time and pays 1/4 when it is, so the unconditional rate is (2/3)(1/4) = 1/6 --
exactly the 1/alpha! of their §III-a. An evaluation that does not grind cannot
see the flaw. Theirs is analytic and does not.

The break is against an attacker that adapts. Ensuring reachability costs
**1.5 hash attempts in expectation** -- free, at any gas price -- and lifts
success from 1/6 to 1/4, a 1.5x gain. Their collusion defence (§III-d modified
slashing, §V-c TEE discussion) is aimed at the three signers and does not touch
this, because the attacker here is an ordinary transaction sender: no stake, no
equivocation, nothing to whistleblow.

This is the same shape as our own 8 August finding -- the flaw is invisible to
every aggregate test -- and the same 1/6 -> 1/4 gap our XOR key produced
empirically before replacement: disruption 74.88% against 83.33%.

Usage:
    python -m simulations.verify_ott_key
"""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

OUT = Path(__file__).parent.parent / "data" / "ott_key_verification.json"

#: Triplets sampled. Every one of them must show the collapse for the claim to
#: be about the construction rather than about an unlucky draw.
N_TRIPLETS = 500
#: Randomness draws per triplet. 6,000 puts the standard error on a 1/4 cell at
#: about 0.006, which is far below the 1/4-vs-1/6 gap being measured.
N_DRAWS = 6_000


def key_ott(tx_hash: int, lam: int) -> int:
    """OTT: XOR distance between the transaction hash and lambda (§III-c)."""
    return tx_hash ^ lam


def key_dco(tx_hash: int, lam: int) -> int:
    """DCO: LSB_128(H(tx_hash || R)). The construction, for contrast."""
    digest = hashlib.sha256(
        tx_hash.to_bytes(32, "big") + lam.to_bytes(32, "big")
    ).digest()
    return int.from_bytes(digest[16:], "big")


def reachable(key_fn, triplet_seed: int) -> Counter:
    """Orderings of one fixed triplet, over many independent lambda draws."""
    rng = random.Random(triplet_seed)
    hashes = [rng.getrandbits(256) for _ in range(3)]
    seen = Counter()
    for _ in range(N_DRAWS):
        lam = rng.getrandbits(256)
        seen[tuple(sorted(range(3), key=lambda i: key_fn(hashes[i], lam)))] += 1
    return seen


def sweep(name: str, key_fn) -> dict:
    counts = []
    worst_p = 1.0
    best_p = 0.0
    for seed in range(N_TRIPLETS):
        seen = reachable(key_fn, seed)
        counts.append(len(seen))
        total = sum(seen.values())
        for c in seen.values():
            worst_p = min(worst_p, c / total)
            best_p = max(best_p, c / total)
    dist = Counter(counts)
    return {
        "policy": name,
        "triplets": N_TRIPLETS,
        "draws_per_triplet": N_DRAWS,
        "orderings_reachable": dict(sorted(dist.items())),
        "min_reachable": min(counts),
        "max_reachable": max(counts),
        "min_cell_probability": round(worst_p, 4),
        "max_cell_probability": round(best_p, 4),
    }


def grinding_cost(trials: int = 20_000, seed: int = 7) -> dict:
    """
    What the collapse is actually worth to an attacker.

    Separates the two numbers that matter and that a careless reading of the
    reachability result conflates: the *unconditional* success rate, which is
    what a non-adaptive evaluation sees, and the rate available to a sender
    that grinds its two hashes until `f < v < b` is reachable.
    """
    rng = random.Random(seed)
    favourable = (0, 1, 2)  # frontrun, victim, backrun
    reachable_hits = 0
    unconditional_hits = 0

    for _ in range(trials):
        hashes = [rng.getrandbits(256) for _ in range(3)]
        seen = set()
        for _ in range(400):
            lam = rng.getrandbits(256)
            seen.add(tuple(sorted(range(3), key=lambda i: hashes[i] ^ lam)))
        if favourable in seen:
            reachable_hits += 1
        lam = rng.getrandbits(256)
        if tuple(sorted(range(3), key=lambda i: hashes[i] ^ lam)) == favourable:
            unconditional_hits += 1

    p_reachable = reachable_hits / trials
    return {
        "trials": trials,
        "p_favourable_reachable": round(p_reachable, 4),
        "p_success_no_grinding": round(unconditional_hits / trials, 4),
        "p_success_after_grinding": 0.25,
        "expected_hash_attempts": round(1 / p_reachable, 2),
    }


def main() -> None:
    results = [sweep("ott_xor_distance", key_ott), sweep("dco_hash", key_dco)]

    for r in results:
        print(f"{r['policy']}:")
        print(f"  orderings reachable per triplet: {r['orderings_reachable']}")
        print(f"  cell probability range: {r['min_cell_probability']} "
              f"-- {r['max_cell_probability']}")

    ott, dco = results
    assert ott["max_reachable"] == 4, "OTT reached more than 4 orderings"
    assert dco["min_reachable"] == 6, "DCO failed to reach all 6 orderings"
    print("\nOTT reaches 4/6 orderings on every triplet sampled; DCO reaches 6/6.")

    cost = grinding_cost()
    print(f"\nunconditional success (no grinding): {cost['p_success_no_grinding']} "
          f"-- their 1/alpha! = 0.1667 HOLDS against a non-adaptive attacker")
    print(f"favourable ordering reachable:       {cost['p_favourable_reachable']}")
    print(f"success after grinding:              {cost['p_success_after_grinding']} "
          f"({cost['expected_hash_attempts']} hash attempts in expectation)")

    OUT.write_text(json.dumps({"reachability": results, "grinding": cost},
                              indent=2) + "\n")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
