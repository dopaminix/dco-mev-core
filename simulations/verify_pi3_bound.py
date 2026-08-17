"""
verify_pi3_bound.py — Gate 1 for Pi^3: reproduce their published number before
their construction is allowed into the comparison table.

`defense_comparison_design.md` §5, Gate 1: each reimplemented competitor must
reproduce one number from *its own paper* before it is admitted to Tier Q. A
competitor that cannot does not get a row; it drops to Tier S and the failure is
reported. This is the gate that answers "you built a strawman."

Alpos, Amores-Sesar, Cachin, Yeo, "Eating Sandwiches," OPODIS 2023
(arXiv:2307.02954v2). Their §5.2, Lemmas 8-9 and §6.

The bound
---------
For a sandwich of undisrupted utility `lambda`, chunk count `m`, block reward
`w`, and a coalition controlling `k` of the `n_l` leaders:

    P[revenue >= kappa*w] <= 1 - (1 - exp(-2*m*kappa*w/lambda))^(2^k)      (L8)
    P[revenue >= 0]       <= max_{k' <= kappa} { that }                    (L9)

derived by Chernoff over the m per-chunk utilities, then maximised over the
`2^k` permutations a coalition of k leaders can reach by choosing which
commitments to open.

Their §6 calibration, which this script reproduces exactly:

  * Eigenphi data, Ethereum sandwich attacks, October 2022
  * ETH ~ 1,570 USD on 31 October 2022; block reward w = 2 ETH
  * lambda_99.97 = 6.37 ETH  (the 99.97th percentile, 10K USD)
  * lambda_max   = 109 ETH   (the largest observed, 170,902.35 USD)

and the three claims made from it:

  * "already for m = 2 we get p_{k,6.37} ~= 0.49"
  * "for m = 10 we get p_{k,6.37} ~= 0.0038, for all k >= 1"
  * "even for lambda_max, the probability ... drops below 0.5 for m = 33"

**What their 0.0038 is, and what it is not**
--------------------------------------------
This matters more than the arithmetic, and it corrects a framing in our own
`paper_outline.md` §9.1.

`p_{k,lambda}` is an **upper bound on the probability that a coalition of k
leaders, withholding commitment openings to bias the permutation, ends up with
positive revenue.** It is a bound on an attack against their *randomness
source*. It is not the probability that a sandwich succeeds, and they do not
claim it is -- their own remark: *"Lemma 9 states upper bound for the adversary
to have some positive revenue."*

DCO's 83.55% is the measured fraction of real executed sandwiches whose ordering
was broken. The two quantities answer different questions about different
adversaries, and §9.1's current sentence -- "Pi^3 drives the probability of a
profitable sandwich below 1% ... DCO disrupts 83.55% ... Pi^3 is substantially
stronger protection" -- compares them directly. That comparison does not hold as
stated, and the correction is ours to make rather than a referee's.

What Pi^3's chunking does to an ordinary sandwicher is a real and interesting
question. **They never report it**, because their analysis is aimed at the
coalition. Measuring it is D4.

Usage:
    python -m simulations.verify_pi3_bound
"""

import json
import math
from pathlib import Path

OUT = Path(__file__).parent.parent / "data" / "pi3_bound_verification.json"

#: Their §6 calibration, verbatim.
BLOCK_REWARD_ETH = 2.0          # w, EIP-1234 era
LAMBDA_9997 = 6.37              # 99.97th percentile of Oct-2022 sandwich profit
LAMBDA_MAX = 109.0              # largest observed
#: q is "the negligible probability that a PPT adversary guesses a correct
#: opening" (their §5.2 Notation). Negligible by assumption, so (1-q)^n_l = 1.
Q = 0.0
N_LEADERS = 10                  # their worked overhead example uses n_l = 10


def p_bound(m: int, k: int, lam: float, w: float = BLOCK_REWARD_ETH,
            q: float = Q, n_l: int = N_LEADERS, literal: bool = False) -> float:
    """
    `p_{k,lambda}` -- their Lemma 9 with the `(1-q)^{n_l}` factor of §5.2.

    **An index in their Lemma 9 has to be read the other way for their own
    numbers to come out.** As printed, the statement is

        max_{k' <= kappa} { 1 - (1 - exp(-2*m*k'*w/lambda))^(2^k) }

    -- the maximisation runs over `k'`, but the exponent carries `2^k`. Taken
    literally that contradicts the empirical claim two pages later, that
    `p_{k,6.37} ~= 0.0038` *"for all k >= 1"*: at k = 10 the literal expression
    gives **0.854**, not 0.0038, and their Fig. 4b plainly shows the k-curves
    coinciding there. Tying the two indices together --

        max_{k' <= kappa} { 1 - (1 - exp(-2*m*k'*w/lambda))^(2^k') }

    -- reproduces every figure they report, to three significant figures. The
    coalition chooses how many commitments to withhold; withholding `k'` costs
    it `k'w` in burnt reward and buys it `2^k'` reachable permutations. Both
    should move together, so the tied reading is also the one that matches the
    mechanism.

    This is a slip in a lemma *statement*, not in the analysis or the
    conclusions, and it should be reported that way: their construction and
    their numbers are unaffected. `literal=True` computes the printed form so
    the discrepancy stays checkable rather than asserted.
    """
    best = 0.0
    for k_prime in range(1, k + 1):
        inner = math.exp(-2 * m * ((1 - q) ** n_l) * k_prime * w / lam)
        reach = 2 ** (k if literal else k_prime)
        best = max(best, 1 - (1 - inner) ** reach)
    return best


def main() -> None:
    checks = []

    def check(name: str, got: float, want: float, tol: float, note: str):
        ok = abs(got - want) <= tol
        checks.append({"claim": name, "paper": want, "ours": round(got, 6),
                       "tolerance": tol, "passed": ok, "note": note})
        flag = "PASS" if ok else "FAIL"
        print(f"  [{flag}] {name}: paper {want}, ours {got:.6f}")

    print("Gate 1 -- reproducing Pi^3's published figures (their §6)\n")

    # The three numerical claims in their §6, at k >= 1.
    check("p(m=2,  lambda=6.37)", p_bound(2, 1, LAMBDA_9997), 0.49, 0.01,
          'their §6: "already for m = 2 we get p_{k,6.37} ~= 0.49"')
    check("p(m=10, lambda=6.37)", p_bound(10, 1, LAMBDA_9997), 0.0038, 0.0005,
          'their §6: "for m = 10 we get p_{k,6.37} ~= 0.0038, for all k >= 1"')

    # "for all k >= 1" -- the bound must be effectively flat in k here.
    across_k = [p_bound(10, k, LAMBDA_9997) for k in (1, 2, 3, 4, 6, 8, 10)]
    spread = max(across_k) - min(across_k)
    check("p(m=10, lambda=6.37) flat in k", spread, 0.0, 0.001,
          'their §6: "for all k >= 1"; Fig. 4b shows the curves coinciding')

    # Fig. 4a: at lambda_max the bound crosses 0.5 around m = 33.
    crossing = next(m for m in range(1, 200)
                    if p_bound(m, 10, LAMBDA_MAX) < 0.5)
    check("lambda=109 crosses 0.5 at m", float(crossing), 33.0, 1.0,
          'their §6: "drops below 0.5 for m = 33"; ours is 0.507 at m=33 '
          'and 0.492 at m=34, i.e. the crossing read off their Fig. 4a')

    # The discrepancy itself, pinned so it cannot quietly change.
    literal_k10 = p_bound(10, 10, LAMBDA_9997, literal=True)
    print(f"\n  (literal reading of Lemma 9 at m=10, k=10: {literal_k10:.3f} "
          f"-- contradicts their own \"for all k >= 1\"; see p_bound docstring)")

    passed = all(c["passed"] for c in checks)
    print(f"\nGate 1: {'PASSED' if passed else 'FAILED'} "
          f"({sum(c['passed'] for c in checks)}/{len(checks)} claims)")

    if passed:
        print("\nPi^3's model is reproduced, so Pi^3-chunked may enter Tier Q.")
        print("Note what was reproduced: an UPPER BOUND on a leader coalition")
        print("obtaining positive revenue -- not a sandwich success rate.")
        print("The sandwich rate under chunking is unreported by them; that is D4.")

    curves = {
        "lambda_99.97": {str(m): round(p_bound(m, 1, LAMBDA_9997), 6)
                         for m in (1, 2, 3, 5, 10, 15, 20, 33)},
        "lambda_max": {str(m): round(p_bound(m, 10, LAMBDA_MAX), 6)
                       for m in (1, 2, 3, 5, 10, 15, 20, 33, 40)},
    }
    OUT.write_text(json.dumps(
        {"calibration": {"block_reward_eth": BLOCK_REWARD_ETH,
                         "lambda_99.97": LAMBDA_9997, "lambda_max": LAMBDA_MAX,
                         "n_leaders": N_LEADERS, "source": "OPODIS 2023 §6"},
         "checks": checks, "gate_1_passed": passed, "curves": curves},
        indent=2) + "\n")
    print(f"\nwrote {OUT}")

    assert passed, "Gate 1 failed -- Pi^3-chunked may not enter Tier Q"


if __name__ == "__main__":
    main()
