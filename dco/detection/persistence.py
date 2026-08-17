"""
persistence.py — How much of a price displacement is still there k blocks later.

The parameter this measures is the one thing the adaptive-attacker evaluation
cannot pin down from inside the simulator, and it is worth being precise about
why.

The question, and why it is the widest range in the paper
---------------------------------------------------------
A Theorem-11 attacker (`adversary_ladder.md` §A3) puts a price limit on its
backrun so that an unfavourable ordering makes the leg fail cheaply. When it
does fail, the attacker is not left with nothing — it is left **long the token
the victim just pushed up**. Under DCO it cannot unwind for k slots, because it
does not learn the ordering until then.

So what the attack is worth depends on what that inventory fetches at block
N+k, and `sim/metrics.py` therefore values it twice:

    at the close of the trapping block   ρ = 1, the optimistic end  (+44.8%)
    at the close of block N+k            ρ ≈ 0, the pessimistic end (−58.9%)

The simulator forces the pessimistic end, because its reference price is
exogenous and fixed, so arbitrageurs restore the pool essentially completely
within a block or two. `sim/agents/honest.py` is explicit that they *"are not a
subject of study, and no result should depend on their behaviour — if one does,
that is a bug in the experiment, not a finding."* This result does depend on
them. Rather than pick an end, the paper reports the bracket.

ρ closes it, and only the backtest can supply ρ.

The estimator
-------------
For each attacked pool, three prices:

    P_pre      immediately before the frontrun
    P_close    at the close of the sandwich block
    P_k        at the close of block N+k

    ρ_k = (P_k − P_pre) / (P_close − P_pre)

**Why the anchor is the close of the block and not the peak of the sandwich.**
The obvious estimator uses the post-frontrun price, which is where the
attacker's inventory is marked. It is also hopelessly contaminated: the backrun
executed on the real chain, and a backrun exists precisely to undo the
frontrun's displacement. Measuring decay from the peak would measure the
attacker's own unwind, not the market's.

Anchoring at the close instead turns that contamination into a cancellation.
The frontrun and backrun are a round trip in the same pool, so what is left
standing at the close is, to first order, the **victim's** own impact — a real
trade by a party with no interest in reversing it. That is the displacement
whose decay we want, and it is what "how much of a victim's price impact
survives four slots" means literally.

The residue is second-order and signed: fees mean the round trip does not
restore the price exactly, and any other trader in the block contributes too.
`sign_agreement()` is the check that the first-order story dominates — if the
close-displacement did not track the victim's own direction, this anchor would
be measuring noise, and the number would have to be thrown away.

Three ways ρ misleads, all reported rather than filtered away
-------------------------------------------------------------
1. **Tiny denominators.** If the block closes near where it opened, ρ is a
   ratio of two small numbers and can take any value at all. Handled by a
   materiality threshold on |P_close − P_pre|, swept rather than fixed.

2. **The fee band.** A displacement smaller than the pool's own fee cannot be
   arbitraged away at a profit, so it persists for a reason that is not mean
   reversion. Reported as its own split, because including it inflates ρ
   towards 1 while telling us nothing about how fast the market corrects.

3. **Nobody traded.** If the pool sees no activity between N and N+k the price
   is *identically* unchanged and ρ = 1 exactly. That is a true observation —
   the attacker really can sell into the displaced price — but the mechanism is
   "nobody looked", not "arbitrage lost the race". Flagged as `quiet` and
   reported both in and out.

ρ is not clipped to [0, 1]. ρ > 1 means the price kept moving the same way;
ρ < 0 means it overshot back past where it started. Both happen, both are real,
and clipping them would quietly turn a heavy-tailed distribution into a
flattering one. The headline statistic is the **median**, which needs no
clipping to be meaningful, and the deciles are reported so that a bimodal
result cannot hide inside a central tendency.
"""

# Horizons in blocks. k=4 is DCO's deployed delay and the one the paper needs;
# the others are here because a decay *curve* distinguishes "impact persists"
# from "our k happens to sit before the knee", and they cost one eth_call each.
HORIZONS = (1, 2, 4, 8)

#: Materiality thresholds on |P_close − P_pre| / P_pre, in basis points.
#: 0 keeps everything and is reported to show what the filter is doing.
THRESHOLDS_BPS = (0.0, 10.0, 30.0, 100.0)

#: A victim selling token0 ("0to1") raises r0 and lowers r1, so it pushes
#: price = r1/r0 **down**. The opposite for "1to0". Used by sign_agreement.
_EXPECTED_SIGN = {"0to1": -1, "1to0": +1}

#: A net price move across one block beyond 100x is not an impact measurement,
#: it is a broken pool state. Measured incidence: **1 record in 1,449** -- a V3
#: pool whose pre-state came from a prior swap event carrying a degenerate
#: `sqrt_price_x96`, giving a displacement of 1.0e33 bp.
#:
#: The bound is deliberately far above any real move rather than tuned to the
#: data. Genuine 100-550% single-block moves do occur here (thin pools, large
#: victims) and are kept: they are exactly the attacks worth measuring, and a
#: threshold tight enough to be "safe" would quietly delete them. Excluded
#: records are counted and reported, never silently dropped -- the median is
#: immune to this record either way, and it is the *mean* and any weighted
#: statistic that this protects.
DEGENERATE_BPS = 1e6


def displacement_bps(p_pre: float, p_at: float) -> float:
    """Relative displacement in basis points, signed."""
    if p_pre <= 0:
        raise ValueError("non-positive reference price")
    return 1e4 * (p_at - p_pre) / p_pre


def persistence_ratio(p_pre: float, p_close: float, p_later: float) -> float | None:
    """
    Fraction of the close-of-block displacement still standing at `p_later`.

    None when the denominator is exactly zero — the block closed at precisely
    the price it opened, so there is no displacement to decay and the question
    does not apply. Callers record that as unmeasurable rather than as 0 or 1,
    both of which would be assertions the data does not make.
    """
    denom = p_close - p_pre
    if denom == 0:
        return None
    return (p_later - p_pre) / denom


def build_record(
    p_pre: float,
    p_close: float,
    p_later: dict[int, float],
    victim_direction: str,
    fee_fraction: float,
) -> dict:
    """
    One pool-block's persistence observation.

    `p_later` maps horizon (in blocks) to the pool's closing price at N+h.
    """
    disp = displacement_bps(p_pre, p_close)
    rho = {h: persistence_ratio(p_pre, p_close, p) for h, p in sorted(p_later.items())}
    return {
        "disp_close_bps": disp,
        "abs_disp_bps": abs(disp),
        # Whether the leftover displacement was even arbitrageable. Compared
        # against the pool's own fee, not a global constant, because a 5 bps
        # V3 pool and a 30 bps V2 pool have very different correction floors.
        "arbitrageable": abs(disp) > 1e4 * fee_fraction,
        "degenerate": abs(disp) > DEGENERATE_BPS,
        "fee_bps": 1e4 * fee_fraction,
        # Exactly unchanged means not one trade touched the pool in between.
        # Float equality is the right test here rather than a tolerance: these
        # are the same reserves read twice, so they are bit-identical or the
        # pool moved.
        "quiet": {h: (p == p_close) for h, p in sorted(p_later.items())},
        "rho": rho,
        "victim_direction": victim_direction,
        "sign_agrees": _EXPECTED_SIGN.get(victim_direction, 0) * disp > 0,
    }


def sign_agreement(records: list[dict]) -> dict:
    """
    Does the close-of-block displacement track the victim's own direction?

    This is the validation that licenses the whole estimator (see the module
    docstring). The claim is that the attacker's two legs cancel and what
    remains is the victim's impact. If that holds, the sign of the residual
    displacement should follow the victim's trade direction well above chance.
    At chance, the anchor is measuring noise and no ρ computed from it means
    anything.

    Restricted to records with a material displacement, since the sign of a
    sub-basis-point residue is dust either way.
    """
    material = [r for r in records if r["abs_disp_bps"] >= 10.0]
    if not material:
        return {"n": 0, "agree": None}
    agree = sum(1 for r in material if r["sign_agrees"])
    return {"n": len(material), "n_agree": agree, "agree": agree / len(material)}


def _quantiles(xs: list[float], qs: tuple[float, ...]) -> dict[str, float]:
    """
    Nearest-rank quantiles. No interpolation and no numpy dependency in a
    module the detector imports.
    """
    if not xs:
        return {}
    s = sorted(xs)
    out = {}
    for q in qs:
        idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
        out[f"p{int(q * 100)}"] = s[idx]
    return out


def summarise(records: list[dict], horizon: int, threshold_bps: float = 30.0,
              arbitrageable_only: bool = False,
              exclude_quiet: bool = False) -> dict:
    """
    Distribution of ρ at one horizon under one set of filters.

    Deciles are always returned. The reason is `paper/metrics.md` §1.2's
    victim-protection finding, which turned out to be all-or-nothing rather
    than graded: if persistence is bimodal in the same way — some pools fully
    corrected, others untouched — then a mean or even a median is an artefact
    of the mix, the bracket is the honest answer after all, and the paper
    should say so. That has to be visible in the output, not discoverable only
    by someone who thinks to plot it.
    """
    sel = [r for r in records
           if r["abs_disp_bps"] >= threshold_bps
           and not r.get("degenerate")
           and r["rho"].get(horizon) is not None
           and (r["arbitrageable"] or not arbitrageable_only)
           and (not r["quiet"].get(horizon) or not exclude_quiet)]
    vals = [r["rho"][horizon] for r in sel]
    n_degenerate = sum(1 for r in records if r.get("degenerate"))
    if not vals:
        return {"n": 0, "horizon": horizon, "threshold_bps": threshold_bps,
                "n_degenerate": n_degenerate}

    n = len(vals)
    quiet = sum(1 for r in sel if r["quiet"].get(horizon))
    return {
        "horizon": horizon,
        "threshold_bps": threshold_bps,
        "arbitrageable_only": arbitrageable_only,
        "exclude_quiet": exclude_quiet,
        "n": n,
        "median": _quantiles(vals, (0.5,))["p50"],
        "mean": sum(vals) / n,
        "deciles": _quantiles(vals, tuple(i / 10 for i in range(11))),
        # The three-way split the bracket cares about. "Transient" and
        # "persistent" are the two ends `sim/metrics.py` already reports; the
        # middle is the mass that neither end represents.
        "frac_transient": sum(1 for v in vals if v <= 0.1) / n,
        "frac_middle": sum(1 for v in vals if 0.1 < v < 0.9) / n,
        "frac_persistent": sum(1 for v in vals if v >= 0.9) / n,
        "frac_overshoot": sum(1 for v in vals if v < 0.0) / n,
        "n_quiet": quiet,
        "frac_quiet": quiet / n,
        "n_degenerate": n_degenerate,
        # The tail is real and it is not a measurement of persistence.
        # `DEGENERATE_BPS` bounds the *denominator*, so a record can pass it
        # and still produce |ρ| in the millions when the pool is drained or
        # rugged some blocks later: the displacement was ordinary, the
        # subsequent price move was not. Measured min at k=4 is −6.8e7, which
        # drags `mean` to −25,695 while the median sits at 1.000.
        #
        # These are kept in the sample because they are true observations of
        # what happened to that pool, and excluded from no count that matters:
        # every reported statistic is a median or a share, both of which are
        # insensitive to them. `mean` is retained only so the tail cannot be
        # hidden, and `n_extreme` names it explicitly so nobody quotes the mean
        # by mistake.
        "n_extreme": sum(1 for v in vals if abs(v) > 100),
        "min": min(vals),
        "max": max(vals),
    }
