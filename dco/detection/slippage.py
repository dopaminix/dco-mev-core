"""
slippage.py — What the sandwich cost its victim, and how much of that DCO
gives back.

A sandwich hurts the victim in exactly one way: the frontrun moves the price
against it before its swap executes, so the victim receives less output for
the same input. That shortfall is measurable from the pool alone:

    clean_out    what the victim would have received swapping first
    attacked_out what it actually received, with the frontrun ahead of it
    dco_out      what it would have received under the DCO ordering

    slippage = clean_out - attacked_out          (the harm)
    residual = clean_out - dco_out               (the harm DCO leaves)
    saved    = slippage - residual

Nothing here attributes a token flow to an account, so none of this inherits
the profit-formula defect of `paper/detector_validation.md` Finding 8. This
is the economic result the evaluation can actually stand behind.

A backrun ordered before its frontrun cannot execute
----------------------------------------------------
The backrun sells what the frontrun bought. If DCO places it first, the
attacker holds none of that token and the swap's `transferFrom` reverts on
insufficient balance: gas burns, reserves are untouched. So it is excluded
from the simulated sequence rather than run in place.

This was not always so, and the omission mattered. `paper/metrics.md` §5.1
already stated the rule ("provably cannot execute") and used it to bound
attacker-side reverts, while this function simulated all three legs in
whatever order DCO produced -- two reported metrics resting on contradictory
assumptions about the same event.

The disagreement bites on exactly one ordering, `b, f, v`. With the backrun
trading, it pre-moves the price and the frontrun's push is largely cancelled,
so the victim looks nearly unharmed. With it reverting, the frontrun's push
stands undone and **the victim takes the full sandwich loss from an attack the
disruption metric counts as broken**. Over the three BPS-2 phases the
correction moves the headline reduction 85.65% -> 85.09% and the unprotected
share 16.0% -> 16.8% -- small, because b-before-f orderings are only 3.3% of
that population, but in the direction of the more defensible claim.

Why `residual` can be negative
------------------------------
Under `f, b, v` the attacker's round trip completes ahead of the victim. If
its backrun sells *more* than the frontrun bought, the price overshoots past
where it started and the victim ends up marginally **better** off than if it
had traded alone. Real effect, reported signed rather than clamped -- `saved`
is then slightly above 100% for that detection. Aggregates are taken over
sums, so these do not distort the headline the way a per-detection mean of
ratios would.

It requires the overshoot. A backrun selling exactly the frontrun's output
merely leaves the round trip's fees in the pool, which moves the price
slightly *against* the victim. And it cannot arise from `b, v, f` at all,
since that backrun never runs: on the BPS-2 phases this halves the windfall
population from 11 detections of 368 to 6.
"""

from dco.detection.pool_state import WETH, simulate_sequence

# Fractional disagreement between simulated and on-chain amounts above which
# a detection's slippage numbers are not trusted. 1% is loose enough to
# absorb V3 tick-crossing and the integer rounding of a fee taken outside
# active liquidity, and tight enough that an unrelated third-party swap
# landing between the legs will fail it.
SIM_TOLERANCE = 0.01


def legs_of(sandwich: dict) -> dict[str, dict]:
    """The three swaps of a sandwich, as simulator legs keyed f / v / b."""
    return {
        "f": {"id": "f", "direction": sandwich["frontrun_direction"],
              "amount_in": int(sandwich["frontrun_amount_in"])},
        "v": {"id": "v", "direction": sandwich["victim_direction"],
              "amount_in": int(sandwich["victim_amount_in"])},
        "b": {"id": "b", "direction": sandwich["backrun_direction"],
              "amount_in": int(sandwich["backrun_amount_in"])},
    }


def _rel_error(predicted: int, actual: int) -> float:
    if actual == 0:
        return 0.0 if predicted == 0 else 1.0
    return abs(predicted - actual) / actual


def weth_side(sandwich: dict, token0: str, token1: str) -> str | None:
    """
    Which side of the victim's trade is WETH: "in", "out", or None.

    Determines how a token-denominated shortfall becomes an ETH figure. When
    the victim sells WETH for a token the shortfall is in the token and is
    converted at the victim's own counterfactual execution price -- the
    fraction of value it lost, applied to the WETH it paid. When the victim
    sells a token for WETH the shortfall is already in WETH. When neither
    side is WETH there is no on-chain denominator, and the detection
    contributes to the fractional aggregate only. This is the same
    non-WETH-pair problem as TODO item 4, but confined here to a *conversion*
    within one pool rather than needing an external price oracle.
    """
    token_in = token0 if sandwich["victim_direction"] == "0to1" else token1
    token_out = token1 if sandwich["victim_direction"] == "0to1" else token0
    if token_in == WETH:
        return "in"
    if token_out == WETH:
        return "out"
    return None


def victim_slippage(sandwich: dict, state: dict, dco_order: list[str],
                    token0: str, token1: str,
                    tolerance: float = SIM_TOLERANCE) -> dict:
    """
    Measure the victim's slippage under the original and DCO orderings.

    Args:
        sandwich:  a detection record from `dco.detection.sandwich`
        state:     pool state immediately before the frontrun, from
                   `dco.detection.pool_state.pool_state_before`
        dco_order: the three leg ids in the order DCO placed them, e.g.
                   ["v", "f", "b"]
        token0/1:  the pool's tokens, for ETH denomination

    Returns a record with the three victim outputs, the absolute and
    fractional slippage under each ordering, the ETH-denominated figures
    where a WETH side exists, and `trusted` -- whether replaying the
    original ordering reproduced the amounts the chain recorded.
    """
    legs = legs_of(sandwich)
    order_ok = sorted(dco_order) == ["b", "f", "v"]
    if not order_ok:
        raise ValueError(f"dco_order must permute f/v/b, got {dco_order!r}")

    # 1. Original ordering, which is f < v < b by construction. Simulating all
    #    three legs (not just f and v) is what makes validation possible: the
    #    backrun's predicted output is the strongest check on the model,
    #    because it accumulates the error of both earlier legs.
    original = simulate_sequence(state, [legs["f"], legs["v"], legs["b"]])
    attacked_out = original["v"]

    sim_error = max(
        _rel_error(original["f"], int(sandwich["frontrun_amount_out"])),
        _rel_error(original["v"], int(sandwich["victim_amount_out"])),
        _rel_error(original["b"], int(sandwich["backrun_amount_out"])),
    )

    # 2. Counterfactual: the victim alone, from the same starting state.
    clean_out = simulate_sequence(state, [legs["v"]])["v"]

    # 3. DCO ordering, with one constraint the earlier version omitted: a
    #    backrun ordered ahead of its own frontrun **cannot execute**, so it
    #    must not be simulated.
    #
    #    The backrun sells what the frontrun bought. Placed first, the attacker
    #    holds none of that token, so the swap's `transferFrom` reverts on
    #    insufficient balance -- the transaction burns gas and touches no
    #    reserves. `paper/metrics.md` §5.1 already states this ("provably
    #    cannot execute") and uses it to bound attacker-side reverts; this
    #    function used to contradict it by running all three legs regardless.
    #
    #    It matters for exactly one ordering, `b, f, v`, and there it is the
    #    difference between two opposite conclusions. If the backrun trades it
    #    pre-moves the price and the frontrun's push is largely cancelled, so
    #    the victim looks nearly unharmed. If it reverts, the frontrun's push
    #    stands undone and the victim takes the FULL sandwich loss -- from an
    #    attack the disruption metric counts as broken.
    #
    #    Measured over the three BPS-2 phases (362 trusted WETH-denominated
    #    detections): 3 are `bfv` and 5 are `bvf`, so the reduction moves
    #    85.65% -> 85.09% and the unprotected share 16.0% -> 16.8%. Small,
    #    because b-before-f orderings are only 3.3% of this population -- but
    #    it is the correct direction and it removes a contradiction between two
    #    reported metrics.
    executable = list(dco_order)
    if executable.index("b") < executable.index("f"):
        executable.remove("b")
    dco_out = simulate_sequence(state, [legs[i] for i in executable])["v"]

    slippage = clean_out - attacked_out
    residual = clean_out - dco_out
    saved = slippage - residual

    record = {
        "clean_out": clean_out,
        "attacked_out": attacked_out,
        "dco_out": dco_out,
        "slippage_raw": slippage,
        "residual_raw": residual,
        "saved_raw": saved,
        "slippage_frac": slippage / clean_out if clean_out else None,
        "residual_frac": residual / clean_out if clean_out else None,
        "dco_order": "".join(dco_order),
        "state_source": state.get("state_source"),
        "pool_version": state.get("version"),
        "sim_error": sim_error,
        "trusted": sim_error <= tolerance,
    }

    # 4. ETH denomination. Deliberately not an external price feed: either the
    #    shortfall is already WETH, or it is valued at the victim's own
    #    counterfactual price in the very pool being measured.
    side = weth_side(sandwich, token0, token1)
    record["weth_side"] = side
    if side == "out":
        record["slippage_weth"] = slippage / 1e18
        record["residual_weth"] = residual / 1e18
    elif side == "in" and clean_out:
        paid = int(sandwich["victim_amount_in"])
        record["slippage_weth"] = (slippage / clean_out) * paid / 1e18
        record["residual_weth"] = (residual / clean_out) * paid / 1e18
    else:
        record["slippage_weth"] = None
        record["residual_weth"] = None

    if record["slippage_weth"] is not None:
        record["saved_weth"] = record["slippage_weth"] - record["residual_weth"]
    else:
        record["saved_weth"] = None

    return record


def dco_order_of(sandwich: dict, dco_hashes: list[str]) -> list[str] | None:
    """
    Relative order of the three legs in a DCO-reordered hash list.

    None if any leg is missing, which `replay_through_dco.py` treats the same
    way -- a permanent condition to be recorded, not retried.
    """
    def norm(h: str) -> str:
        return h.lower().removeprefix("0x")

    order = [norm(h) for h in dco_hashes]
    positions = {}
    for leg, key in (("f", "frontrun_tx"), ("v", "victim_tx"), ("b", "backrun_tx")):
        try:
            positions[leg] = order.index(norm(sandwich[key]))
        except ValueError:
            return None
    return sorted(positions, key=positions.get)


def aggregate(records: list[dict], trusted_only: bool = True) -> dict:
    """
    Roll per-detection slippage up to the numbers the paper reports.

    Two decisions are baked in here, both of which move the headline *down*:

    **Ratio of sums, not mean of ratios.** The reported reduction is total
    slippage removed over total slippage inflicted. A mean of per-detection
    percentages would weight a 0.001 ETH victim the same as a 40 ETH one,
    which is the wrong question for an economic claim.

    **Residual floored at zero.** A detection whose DCO ordering puts the
    backrun ahead of the victim leaves that victim *better* than its no-attack
    baseline (see the module docstring), so its residual is negative and,
    taken literally, it would contribute more than 100% savings and pull the
    aggregate above 100%. That windfall is an artifact of replaying the
    attacker's original amounts against an ordering it would never have
    chosen, so DCO is credited with removing the harm and nothing more. The
    unfloored figure is reported alongside as `*_signed` so the size of the
    effect stays visible rather than being quietly discarded.
    """
    used = [r for r in records if r.get("trusted")] if trusted_only else list(records)
    with_weth = [r for r in used if r.get("slippage_weth") is not None]

    total_slip = sum(r["slippage_weth"] for r in with_weth)
    total_resid = sum(max(r["residual_weth"], 0.0) for r in with_weth)
    total_resid_signed = sum(r["residual_weth"] for r in with_weth)

    # Fractional aggregate over every usable detection, including non-WETH
    # pairs, weighted by each victim's own clean output. Same ratio-of-sums
    # logic, in units of the output token, so it is only meaningful as a
    # weighted mean of fractions -- reported as a cross-check on the ETH
    # figure, not as a second headline.
    denom = sum(r["clean_out"] for r in used if r.get("clean_out"))
    frac_slip = sum(r["slippage_raw"] for r in used) / denom if denom else None
    frac_resid = (sum(max(r["residual_raw"], 0) for r in used) / denom
                  if denom else None)

    return {
        "n_records": len(records),
        "n_trusted": sum(1 for r in records if r.get("trusted")),
        "n_used": len(used),
        "n_weth_denominated": len(with_weth),
        "n_victim_better_than_baseline": sum(
            1 for r in used if (r.get("residual_raw") or 0) < 0),
        "victim_slippage_eth": total_slip,
        "residual_slippage_eth": total_resid,
        "slippage_saved_eth": total_slip - total_resid,
        "slippage_reduction": (total_slip - total_resid) / total_slip if total_slip else None,
        "residual_slippage_eth_signed": total_resid_signed,
        "slippage_reduction_signed": ((total_slip - total_resid_signed) / total_slip
                                      if total_slip else None),
        "mean_victim_slippage_pct": frac_slip,
        "mean_residual_slippage_pct": frac_resid,
        "by_version": _by(used, "pool_version"),
        "by_dco_order": _by(used, "dco_order"),
    }


PROTECTION_BANDS = (0.99, 0.90, 0.50, 0.0)


def protection_distribution(records: list[dict], trusted_only: bool = True) -> dict:
    """
    How completely is each individual victim protected?

    The aggregate reduction is a ratio of sums, which is the right headline
    but hides the shape: an 85% reduction is a different claim if it means
    "every victim recovered 85%" than if it means "85% of victims recovered
    everything and the rest recovered nothing." Reviewers ask which, and
    "91% of victims recover essentially all of their loss" is a more legible
    sentence than any aggregate percentage.

    Per victim, recovery = 1 - residual/slippage, with the residual floored
    at zero for the same reason as in `aggregate` — a victim left better than
    its no-attack baseline is fully protected, not over-protected.

    Victims with no measurable slippage are excluded rather than counted as
    protected: there was nothing to protect them from, and including them
    would inflate the figure with attacks that never bit.
    """
    used = [r for r in records if r.get("trusted")] if trusted_only else list(records)
    scored = []
    for r in used:
        inflicted = r.get("slippage_raw")
        if not inflicted or inflicted <= 0:
            continue
        residual = max(r.get("residual_raw", 0), 0)
        scored.append(1.0 - residual / inflicted)

    n = len(scored)
    bands = {}
    for b in PROTECTION_BANDS:
        label = f">={b:.0%}" if b > 0 else ">0%"
        bands[label] = {
            "n": sum(1 for x in scored if x >= b),
            "share": (sum(1 for x in scored if x >= b) / n) if n else None,
        }
    scored.sort()
    return {
        "n_scored": n,
        "fully_protected": sum(1 for x in scored if x >= 0.99),
        "unprotected": sum(1 for x in scored if x <= 0.01),
        "median_recovery": scored[n // 2] if n else None,
        "bands": bands,
    }


def _by(records: list[dict], field: str) -> dict:
    """Grouped totals, using the same floored residual as `aggregate`."""
    out: dict[str, dict] = {}
    for r in records:
        k = str(r.get(field))
        g = out.setdefault(k, {"n": 0, "slippage_eth": 0.0, "residual_eth": 0.0})
        g["n"] += 1
        if r.get("slippage_weth") is not None:
            g["slippage_eth"] += r["slippage_weth"]
            g["residual_eth"] += max(r["residual_weth"], 0.0)
    for g in out.values():
        g["reduction"] = ((g["slippage_eth"] - g["residual_eth"]) / g["slippage_eth"]
                          if g["slippage_eth"] else None)
    return out
