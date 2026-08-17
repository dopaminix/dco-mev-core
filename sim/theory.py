"""
theory.py — Closed-form predictions for the flooding adversary (A2).

These are derived here rather than measured, and the simulator is then checked
against them. That direction matters: `simulation_design.md` §6 makes the
simulator's job to *test* the paper's analysis, and an analytic prediction it
can fail is worth more than one it was fitted to.

What `threat_model.md` §3.1 says, and what is missing from it
------------------------------------------------------------
§3.1 derives the multi-candidate bound for the **immediate-successor** event:
the attacker wants a backrun landing directly after the victim, one specific
transaction is v's successor with probability `1/n`, the w candidate events are
mutually exclusive, so they add to **`w/n`** -- linear in w, no saturation. The
economic corollary concludes that if a sandwich earns more than `n` times a
reverting transaction's gas, the attacker should flood to `w ~ n-1` and "DCO
provides close to zero protection at that limit."

**The whole evaluation measures a different event.** Disruption -- the 5/6, the
83.55%, `Attack.survives` -- is the *relative-order* event `f < v < b`, whose
probability is 1/6 and not 1/n. That is the economically correct criterion: a
backrun five positions after the victim still sells into the price the victim
moved. §3.1's `1/n` is the probability of a strictly stronger event, so its
corollary is answering a question the attacker does not need to ask.

Redone for the criterion that pays, the conclusion inverts, for a reason §3.1
never has cause to notice: **the attacker has only one frontrun.** Flooding
buys backruns, and a backrun that lands after the victim is worthless unless a
frontrun landed before it.

Backrun-only flooding (§3.1's model, correct criterion)
------------------------------------------------------
Among `f`, `v` and `w` backrun candidates in uniformly random relative order,
success means `f` precedes `v` and at least one candidate follows it:

    P = P[f < v] - P[f < v and every candidate precedes v]
      = 1/2 - P[v is last of all w+2]
      = 1/2 - 1/(w+2)

which is 1/6 at w=1 -- agreeing with §3.1.1's Lemma, an independent check on
both -- and **converges to 1/2, never to 1.** No amount of flooding buys the
coin flip on the frontrun.

Two-sided flooding (the obvious next move, and beyond §3.1)
-----------------------------------------------------------
With `w_f` frontrun candidates and `w_b` backrun candidates, by inclusion-
exclusion on "no frontrun before v" and "no backrun after v":

    P = 1 - 1/(w_f+1) - 1/(w_b+1) + w_f! w_b! / (w_f+w_b+1)!

This *does* approach 1, so DCO is defeatable in the limit -- and the paper
should say so plainly. The question is what it costs, which is the next block.

The economics, in units of one leg's gas
----------------------------------------
`paper/metrics.md` §6 measures DCO's break-even revenue shift at **6x**
(0.0166 -> 0.0997 ETH). That number is exactly this model at `w_f = w_b = 1`:
two legs of gas divided by a 1/6 success probability is 12 gas-units against
2 undefended, and 12/2 = 6. So `breakeven_legs` below is not a new quantity --
it is the §6 figure with w exposed as a free variable.

Minimising it over w is the economic corollary done properly, and it is where
§3.1's pessimism does not survive contact with the cost term:

  * backrun-only: `(1+w)(w+2)·2/w` legs, minimised at **w = 1 or 2** (both 12),
    rising thereafter. Flooding backruns buys the attacker **nothing at all**.
  * two-sided: minimised at `w_f = w_b = 2` at ~10.9 legs against 12 -- a **9%**
    improvement, before charging the second frontrun's capital, which this
    model does not.

So the flooding attack §3.1 flags as unmitigated and potentially fatal is,
against the criterion that determines profit, worth single-digit percent. The
simulator's job is to check that under the *constrained* sort, real block
shapes and real reverts -- none of which these formulas know about.
"""

import math


def p_flood_success(w_frontrun: int = 1, w_backrun: int = 1) -> float:
    """
    P[some frontrun precedes the victim AND some backrun follows it].

    The relative-order criterion, i.e. the event `Attack.survives_any` records
    and the one the disruption metric has always measured. Assumes a uniformly
    random permutation and therefore knows nothing of the nonce constraint --
    which is precisely why the simulator is the arbiter and this is the null.
    """
    if w_frontrun < 1 or w_backrun < 1:
        raise ValueError("need at least one leg on each side")
    both = (math.factorial(w_frontrun) * math.factorial(w_backrun)
            / math.factorial(w_frontrun + w_backrun + 1))
    return 1.0 - 1.0 / (w_frontrun + 1) - 1.0 / (w_backrun + 1) + both


def p_adjacent(w_backrun: int, n: int) -> float:
    """
    `w/n` -- §3.1's bound, for the immediate-successor criterion it is about.

    Kept so the simulator can confirm §3.1 is right *about its own event* while
    showing that event is the wrong one to optimise. Capped at 1 for w >= n.
    """
    if n <= 0:
        return 0.0
    return min(1.0, w_backrun / n)


def breakeven_legs(w_frontrun: int = 1, w_backrun: int = 1) -> float:
    """
    Revenue an attack must earn to break even, in units of one leg's gas.

    Every submitted leg is paid for whether or not the ordering lets it earn --
    that asymmetry is DCO's entire economic lever, and it is what turns "flood
    to w = n-1" from free into ruinous. Undefended is 2.0 (two legs, certain
    success); `metrics.md` §6's 6x shift is `breakeven_legs(1, 1) / 2 = 6`.
    """
    return (w_frontrun + w_backrun) / p_flood_success(w_frontrun, w_backrun)


# ─── A3: Alpos et al. Theorem 11 ─────────────────────────────────────────────
#
# Theorem 11 (OPODIS 2023, Appendix B) is the attack that forecloses the word
# "eliminates". An adversary with **no** power over the permutation -- no
# grinding, no leader control, no candidate spam -- sets slippage bounds on its
# two legs so that unfavourable orderings revert cheaply, and still earns
# positive expected utility `α/6 + β/3` under a uniformly random permutation.
#
# The two terms, reconstructed from the mechanism (`related_work.md` §2):
#
#   α  the full sandwich. Requires `f < v < b`, probability 1/6.
#   β  the frontrun executed ahead of the victim but the backrun did not
#      follow, so the attacker is left holding inventory that the victim's own
#      trade then marks up. It keeps the position and unwinds later. Requires
#      `f < v` with the backrun elsewhere: orderings `f,b,v` and `b,f,v`,
#      probability 2/6 = 1/3.
#
# **This is the same event A2 found on the victim's side.** A2 measured harm at
# `P[frontrun precedes victim] = 1/2` = the three orderings `fvb + fbv + bfv`,
# and those are exactly α's support plus β's. The attacker's positive EV and
# the victim's residual harm are one phenomenon counted twice.
#
# `threat_model.md` §3.1.1's Lemma is stated about α only. The weights below
# extend it to β, where it also holds -- see `theorem11_ev`.

#: Ordering weights under a uniformly random permutation -- Theorem 11's premise.
THEOREM11_WEIGHTS_UNIFORM = {
    "fvb": 1 / 6, "fbv": 1 / 6, "vfb": 1 / 6,
    "bfv": 1 / 6, "bvf": 1 / 6, "vbf": 1 / 6,
}

#: Ordering weights under DCO's constrained sort when both legs share a sender
#: at adjacent nonces -- 85.2% of real sandwiches (`calibration.SAME_EOA_BOTH_LEGS`).
#:
#: Derived from the §3.1.1 proof, not assumed. With probability 1/2 the
#: backrun's key is below the frontrun's, and the constraint then places it
#: IMMEDIATELY after the frontrun, so the only reachable orderings in that
#: branch are `v,f,b` and `f,b,v`. Otherwise the realised order is plain key
#: order restricted to `f < b`.
#:
#: The victim is **not** equally likely on either side of that pair. Conditioning
#: on `key(b) < key(f)` makes `key(f)` the larger of two uniforms, whose mean is
#: 2/3, so the victim precedes the pair with probability 2/3 rather than 1/2:
#:
#:     P[v,f,b] = ½·⅔ + ½·⅓ = 1/2
#:     P[f,b,v] = ½·⅓ + ½·⅓ = 1/3
#:     P[f,v,b] =      ½·⅓ = 1/6
#:
#: Verified by direct simulation of the rule over 4M draws: 0.50002, 0.33336,
#: 0.16661. Getting this wrong is easy and it inverts the conclusion below.
THEOREM11_WEIGHTS_SAME_EOA = {
    "fvb": 1 / 6, "fbv": 1 / 3, "vfb": 1 / 2,
    "bfv": 0.0, "bvf": 0.0, "vbf": 0.0,
}

ALPHA_ORDERINGS = ("fvb",)
BETA_ORDERINGS = ("fbv", "bfv")


def theorem11_weights(same_eoa_rate: float = 0.0) -> dict[str, float]:
    """Ordering weights for a population that is `same_eoa_rate` single-account."""
    return {
        key: same_eoa_rate * THEOREM11_WEIGHTS_SAME_EOA[key]
        + (1 - same_eoa_rate) * THEOREM11_WEIGHTS_UNIFORM[key]
        for key in THEOREM11_WEIGHTS_UNIFORM
    }


def theorem11_ev(alpha: float, beta: float, same_eoa_rate: float = 0.0) -> float:
    """
    Expected attacker utility, `α·w_α + β·w_β`.

    At `same_eoa_rate = 0` this is Theorem 11 verbatim: `α/6 + β/3`.

    **And at every other value it is also `α/6 + β/3`.** DCO does not give
    Theorem 11 the uniform permutation it assumes, and it does not need to.
    Nonce preservation forbids `b` before `f`, deleting `b,f,v` -- weight 1/6 --
    from β's support. It compensates by placing the backrun immediately after
    the frontrun, which raises `f,b,v` from 1/6 to 1/3. The two moves cancel
    exactly, so β's total weight is 1/3 either way, and α's stays at 1/6:

        weight          uniform      same-EOA
        α  (fvb)          1/6          1/6
        β  (fbv, bfv)   1/6+1/6      1/3+0

    **This extends `threat_model.md` §3.1.1 and is worth stating as a result.**
    §3.1.1 proves nonce preservation costs nothing in *disruption*, which is
    the α term alone, and the paper presents that as its headline contribution
    being free. It is free in a stronger sense than claimed: the constraint
    leaves the attacker's entire Theorem-11 expected utility unchanged, by the
    same exact-compensation mechanism, on a term §3.1.1 never considered.

    A first pass at this derivation put β's weight at 5/12 and concluded the
    constraint *helped* the attacker by 25%. That came from assuming the victim
    falls either side of the `f,b` pair with equal probability. It does not --
    see `THEOREM11_WEIGHTS_SAME_EOA`.
    """
    weights = theorem11_weights(same_eoa_rate)
    return (alpha * sum(weights[o] for o in ALPHA_ORDERINGS)
            + beta * sum(weights[o] for o in BETA_ORDERINGS))


# ─── A6: composing flooding with grinding ────────────────────────────────────
#
# `threat_model.md` §3.3's closing Remark, in full:
#
#   block N+k's proposer schedule is public ~2 epochs ahead, so the adversary
#   knows their realized J *before* block N's transaction set is even formed. A
#   fully rational adversary would therefore choose w as a function of the known
#   j -- **submitting more candidates specifically for blocks where they know
#   their grinding power is high** -- rather than the fixed w assumed above.
#   This would push the true expected attacker advantage above the fixed-w
#   composed bound in a profit-maximizing sense.
#
# The lookahead is real and the framing is right: this *is* a profit question,
# not a security one, because per-j success is still capped by the composition.
# The predicted direction is what does not survive.
#
# Flooding and grinding buy the same good
# ---------------------------------------
# Both do one job: cover more of the permutation space. A5 established that the
# `2^j` candidate mixes behave as independent draws under `H(tx_hash ‖ R)`, so
#
#     Pr[success | w, j] = 1 - (1 - p(w))^(2^j)
#
# and the marginal candidate is worth
#
#     ∂/∂w [1 - (1-p)^(2^j)]  =  2^j · (1-p)^(2^j - 1) · ∂p/∂w
#
# The leading `2^j` is what the Remark saw: more grinding power multiplies the
# value of an extra candidate. The `(1-p)^(2^j - 1)` is what it missed, and it
# decays faster. The product rises while `2^j · p ≲ 1` and falls after, so the
# two levers are **complements at low grinding power and substitutes at high
# grinding power** -- and a profit-maximising attacker is always operating in
# the second regime, because it has already bought candidates up to the point
# where the marginal one barely pays. At the optimum `p(w*)` is large enough
# that saturation has already set in.
#
# Concretely, at the `(1,1) → (2,2)` margin (p: 0.167 → 0.367):
#
#     j        0      1      2      3      4
#     ΔP    0.200  0.293  0.321  0.207  0.053
#
# a peak at j=2 worth 1.6x the ungrindable case, then a collapse to 0.27x by
# j=4. `optimal_policy` below therefore returns a **weakly decreasing** w(j) at
# every revenue level above break-even: the attacker that knows it will get to
# grind submits *fewer* candidates, not more, and adaptation is a way to save
# gas rather than a way to attack harder.
#
# The one regime where the Remark is right
# ----------------------------------------
# Below the fixed-w break-even the choice is not how many candidates but
# **whether to attack at all**, and there w(j) does rise -- from "abstain" at
# j=0 to a full flood at j=1. That is the sharp version of the Remark and the
# one worth carrying into the paper: grinding does not make a viable attack
# much better, it makes a non-viable attack viable, over a bounded band of
# victim sizes. `adaptive_value` measures the width of that band.


def p_ground(p: float, j: int) -> float:
    """
    `1 - (1-p)^(2^j)` -- success with `2^j` independent re-rolls of the order.

    A5 measured this against the deployed key at measured/predicted 0.96-1.16
    per j and 1.00-1.05 composed, so it is used here as the truth rather than
    as an approximation. Against the *replaced* XOR key it would not hold: the
    coset structure survived into the ordering keys and the candidates were
    correlated. See `paper/adversary_ladder.md` §A5.

    **`p` here is the survival probability, not the earn probability**, and
    the two are not interchangeable. The grinder stops at the first candidate
    whose ordering survives and never re-rolls for one whose legs also clear
    their slippage guards, so the earn event does not get `2^j` draws.
    `simulations/sim_adaptive_composition.fill` carries the missing factor;
    everything in this module is the guard-free idealisation, which is what
    makes it the null the simulator is checked against rather than a model of
    it.
    """
    return 1.0 - (1.0 - p) ** (2 ** j)


def j_distribution(alpha: float, k: int = 4) -> list[float]:
    """`P[J = j]` for j in 0..k, from §3.3's `P[J >= j] = alpha^j`, capped at k.

    Capped because `Chain.candidate_mixes` caps it: a run of owned slots
    reaching further back than k was already spent before the adversary knew
    what it would want to grind for.
    """
    return [alpha ** j - alpha ** (j + 1) if j < k else alpha ** k
            for j in range(k + 1)]


def flood_profit(w_frontrun: int, w_backrun: int, j: int,
                 revenue_legs: float) -> float:
    """
    Expected profit of one attack, in units of one leg's gas.

    `revenue_legs` is the sandwich's gross take in the same units, and it is
    left as a free parameter on purpose. `analyze_profitability.py` sets
    `revenue_bound_unreliable` on the historical set -- 46% of executed attacks
    look unprofitable even *before* DCO, so the victim-slippage revenue bound
    is too loose to pin an absolute distribution to. It is loose for a reason
    that does not apply here (attacker legs spanning several pools on real
    chains, where gas covers work whose revenue we never measured), but the
    conclusion for this function is the same. What that script
    reports instead is the **break-even shift**, a ratio of costs that uses no
    revenue estimate, and every A6 figure is stated the same way.
    """
    p = p_flood_success(w_frontrun, w_backrun)
    return revenue_legs * p_ground(p, j) - (w_frontrun + w_backrun)


def breakeven_legs_ground(j: int, max_w: int = 8) -> dict:
    """
    The cheapest attack that breaks even at grinding level `j`.

    `breakeven_legs` is this at j=0. The minimum over w is the right quantity
    because an attacker choosing `w` to minimise its break-even is choosing the
    lowest-revenue victim it can profitably touch, and that threshold is what
    DCO's economic claim is about.
    """
    best = None
    for w_b in range(1, max_w + 1):
        for w_f in range(1, max_w + 1):
            p = p_ground(p_flood_success(w_f, w_b), j)
            legs = (w_f + w_b) / p
            if best is None or legs < best[2]:
                best = (w_f, w_b, legs)
    return {"j": j, "w_frontrun": best[0], "w_backrun": best[1],
            "breakeven_legs": best[2]}


def optimal_flood_given_j(j: int, revenue_legs: float, max_w: int = 8,
                          allow_abstain: bool = True) -> dict:
    """
    Best `(w_f, w_b)` at grinding level `j`, or abstention if nothing pays.

    Abstention is a strategy the attacker really has and it matters here: DCO's
    deterrence claim is precisely that some victims stop being worth attacking,
    so a model that forces an attack on every block cannot see the effect the
    Remark is about.
    """
    best = {"j": j, "w_frontrun": 0, "w_backrun": 0, "profit": 0.0,
            "abstain": True} if allow_abstain else None
    for w_b in range(1, max_w + 1):
        for w_f in range(1, max_w + 1):
            profit = flood_profit(w_f, w_b, j, revenue_legs)
            if best is None or profit > best["profit"]:
                best = {"j": j, "w_frontrun": w_f, "w_backrun": w_b,
                        "profit": profit, "abstain": False}
    return best


def optimal_policy(revenue_legs: float, k: int = 4, max_w: int = 8,
                   allow_abstain: bool = True) -> list[dict]:
    """The adaptive attacker's whole strategy: one `(w_f, w_b)` per j."""
    return [optimal_flood_given_j(j, revenue_legs, max_w, allow_abstain)
            for j in range(k + 1)]


def adaptive_value(alpha: float, revenue_legs: float, k: int = 4,
                   max_w: int = 8, allow_abstain: bool = True) -> dict:
    """
    What the two-epoch lookahead is worth: best adaptive vs best fixed `w`.

    The comparison the Remark asks for. Both attackers grind; the adaptive one
    additionally knows j before it fixes the block's contents, so it optimises
    inside the expectation rather than outside it. `gain` is therefore exactly
    `E[max_w profit] - max_w E[profit]` and is non-negative by Jensen.

    `gain_frac` is reported alongside `gain` and not instead of it, because it
    diverges where the fixed attacker's profit passes through zero -- which is
    the interesting region rather than a numerical nuisance. Read the absolute
    column there.
    """
    weights = j_distribution(alpha, k)
    policy = optimal_policy(revenue_legs, k, max_w, allow_abstain)
    adaptive = sum(w * row["profit"] for w, row in zip(weights, policy))

    fixed_best, fixed_w = (0.0, None) if allow_abstain else (None, None)
    for w_b in range(1, max_w + 1):
        for w_f in range(1, max_w + 1):
            value = sum(w * flood_profit(w_f, w_b, j, revenue_legs)
                        for j, w in enumerate(weights))
            if fixed_best is None or value > fixed_best:
                fixed_best, fixed_w = value, (w_f, w_b)

    gain = adaptive - fixed_best
    return {
        "alpha": alpha, "revenue_legs": revenue_legs,
        "fixed_profit": fixed_best,
        "fixed_w": fixed_w if fixed_best > 0 else None,
        "adaptive_profit": adaptive,
        "gain": gain,
        "gain_frac": (gain / fixed_best) if fixed_best > 1e-12 else float("inf"),
        "policy": [(row["w_frontrun"], row["w_backrun"]) if not row["abstain"]
                   else None for row in policy],
        "monotone_increasing": all(
            policy[i + 1]["w_frontrun"] + policy[i + 1]["w_backrun"]
            >= policy[i]["w_frontrun"] + policy[i]["w_backrun"]
            for i in range(k)),
    }


def optimal_flood(max_w: int = 64, two_sided: bool = True) -> dict:
    """
    The attacker's best `(w_frontrun, w_backrun)` and what it buys.

    `gain_vs_naive` is the fraction of DCO's break-even penalty that optimal
    flooding removes -- the single number the economic corollary should report.
    """
    naive = breakeven_legs(1, 1)
    best = (1, 1, naive)
    for w_b in range(1, max_w + 1):
        for w_f in (range(1, max_w + 1) if two_sided else (1,)):
            cost = breakeven_legs(w_f, w_b)
            if cost < best[2]:
                best = (w_f, w_b, cost)

    w_f, w_b, cost = best
    return {
        "w_frontrun": w_f,
        "w_backrun": w_b,
        "breakeven_legs": cost,
        "breakeven_legs_naive": naive,
        "p_success": p_flood_success(w_f, w_b),
        "gain_vs_naive": (naive - cost) / naive,
    }
