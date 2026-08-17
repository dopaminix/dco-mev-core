"""
verify_randao_bound.py — Monte Carlo verification of the RANDAO-grinding /
multi-candidate composition theorem in paper/threat_model.md §3.3.

Two claims are checked here before trusting them in the paper:

1. E[2^J] = 1 + a + 2a^2 + 4a^3 + 8a^4 for k=4, where J is the length of
   the adversary's contiguous controlled slot-run ending at block N+k
   (P[J>=j] = a^j, derived in threat_model.md §3.3 from RANDAO's
   propose-or-skip last-revealer mechanic).
2. The composed bound Pr[success | J=j] <= 2^j * w/n (union bound
   over the 2^j precomputable RANDAO candidates, composed with §3.1's
   exact w/n multi-candidate-tx bound) is VALID -- but this script
   is what discovered it is NOT tight: the 2^j candidates share a common
   R_base and differ only by the adversary's own known, fixed reveal
   offsets, so they form an XOR coset rather than independent draws,
   which measurably loosens the union bound (empirical success runs
   30-80% of the bound in the tested configurations, looser as j grows).
   See threat_model.md §3.3 for the full write-up and honest framing --
   this is reported as a conservative upper bound, not an exact one.

This is a pure combinatorics check (no RPC, no on-chain data) -- doesn't
depend on dco/ or data/, deliberately isolated to test just the
mathematical claim.

Usage:
    python -m simulations.verify_randao_bound
"""

import numpy as np


def check_E_2J_formula(alpha: float, k: int = 4, trials: int = 5_000_000,
                        rng: np.random.Generator | None = None) -> tuple[float, float]:
    rng = rng or np.random.default_rng(0)
    controlled = rng.random((trials, k)) < alpha  # controlled[:,i] = slot i+1 controlled
    J = np.zeros(trials, dtype=int)
    still_running = np.ones(trials, dtype=bool)
    for i in range(k):
        still_running &= controlled[:, i]
        J += still_running.astype(int)
    empirical = float(np.mean(2.0**J))
    formula = 1 + alpha + 2 * alpha**2 + 4 * alpha**3 + 8 * alpha**4
    return empirical, formula


def check_union_bound(n: int, w: int, j: int, trials: int = 200_000, bits: int = 30,
                       rng: np.random.Generator | None = None) -> tuple[float, float]:
    rng = rng or np.random.default_rng(0)
    # index 0 = victim, indices 1..w = attacker's candidate backrun txs, rest = other txs
    H = rng.integers(0, 1 << bits, size=(trials, n), dtype=np.int64)
    R_base = rng.integers(0, 1 << bits, size=trials, dtype=np.int64)
    offsets = rng.integers(0, 1 << bits, size=(j, trials), dtype=np.int64)

    success = np.zeros(trials, dtype=bool)
    for subset in range(1 << j):
        R = R_base.copy()
        for b in range(j):
            if subset & (1 << b):
                R ^= offsets[b]
        keys = H ^ R[:, None]
        order = np.argsort(keys, axis=1)  # order[:,rank] = tx index at that rank
        pos_v = np.argmax(order == 0, axis=1)  # victim's (index 0) rank in each trial
        valid = pos_v + 1 < n
        successor = np.where(valid, order[np.arange(trials), np.minimum(pos_v + 1, n - 1)], -1)
        success |= valid & (successor >= 1) & (successor <= w)

    empirical = float(np.mean(success))
    # w/n, NOT w/(n-1): for a uniformly random permutation of n items the
    # probability that one specific item is the victim's immediate successor
    # is (n-1)!/n! = 1/n, and the w candidate events are mutually exclusive
    # (only one tx occupies that position), so they add to w/n. w/(n-1) is
    # the value conditioned on the victim not being last, which the
    # unconditional 1/n already folds in: (n-1)/n * 1/(n-1) = 1/n.
    # Confirmed empirically at j=0; see threat_model.md 3.1.
    bound = (2**j) * w / n
    return empirical, bound


def main():
    print("=== E[2^J] closed form (k=4) vs. 5M-trial Monte Carlo ===")
    for alpha in [0.05, 0.1, 0.2, 0.33]:
        emp, formula = check_E_2J_formula(alpha)
        print(f"  alpha={alpha:.2f}: empirical={emp:.5f}  formula={formula:.5f}  "
              f"diff={abs(emp - formula):.5f}")

    print()
    print("=== Composed union bound: validity + tightness (200k trials each) ===")
    print(f"  {'n':>4} {'w':>3} {'j':>2} {'bound':>10} {'empirical':>10} "
          f"{'holds?':>7} {'empirical/bound':>16}")
    configs = [(50, 3, 2), (100, 2, 3), (30, 2, 1), (200, 5, 4), (20, 1, 4), (50, 1, 4)]
    for n, w, j in configs:
        emp, bound = check_union_bound(n, w, j)
        holds = emp <= bound + 1e-9
        ratio = emp / bound if bound > 0 else float("nan")
        print(f"  {n:>4} {w:>3} {j:>2} {bound:>10.4f} {emp:>10.4f} "
              f"{str(holds):>7} {ratio:>16.4f}")


if __name__ == "__main__":
    main()
