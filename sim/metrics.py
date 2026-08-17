"""
metrics.py — Ground-truth measurement over a completed run.

Every quantity here is computed from `Attack` records, which say exactly which
transactions belong to which attack. Nothing is inferred. That is the whole
advantage of the simulator over the backtest, and it is worth naming precisely
what it buys, because it is the answer to the one thing the historical work
could not settle:

`paper/detector_validation.md` Finding 8 ends with two profit methods agreeing
on 90.6% of clean detections and only 13-17% of the rest, both producing
implausible aggregates over the same 3,214 well-paired detections, and **no
ground truth available to adjudicate**. `paper/metrics.md` §6 had to
suppress the deterred-attack fractions, because bounding revenue by one
victim's slippage says 46% of executed attacks were unprofitable before DCO --
which cannot be true of attacks profit-seeking bots actually ran. (Diagnosed
2026-08-12: the cause is attacker legs swapping in several pools, so the gas
charged and the revenue measured describe different events. Restricting to
single-pool legs makes the fractions reportable, but only over that subset.)

Here the attacker is constructed, so its extraction is exact by definition and
neither problem arises.

Slippage is computed with `dco/detection/slippage.py`'s own definitions --
clean / attacked / dco victim output, ratio-of-sums aggregation, residual
floored at zero -- rather than reimplemented, so the simulated 85.65% target is
compared like for like against the historical one.
"""

import statistics as st
from dataclasses import dataclass

from dco.detection.pool_state import simulate_sequence
from sim import theory
from sim.execution import Pool, clone_pools, execute_block
from sim.transforms import chunk_keys


@dataclass
class AttackOutcome:
    """
    One attack's fate under the policy being evaluated.

    Victim harm is carried **two ways**, and the difference between them is a
    finding rather than an implementation detail. See `residual_faithful`.
    """

    height: int
    survived: bool
    backrun_before_frontrun: bool
    same_eoa: bool
    victim_amount_in: int
    victim_clean_out: int
    victim_attacked_out: int
    victim_dco_out: int            # historical convention: backrun always runs
    victim_dco_out_faithful: int   # balance-constrained: displaced backrun reverts

    # ─── A2 (flooding) ───────────────────────────────────────────────────────
    # Defaulted so every A1-era construction and test stays valid. For a
    # single-candidate attacker `survived_any == survived` identically, which
    # is what lets the flooding sweep report one criterion across the whole
    # ladder rather than switching metrics halfway.
    survived_any: bool = False       # some frontrun before v, some backrun after
    victim_successor: bool = False   # a backrun is v's IMMEDIATE successor: `w/n`
    # The mechanism variable for victim harm against a guarded attacker. Once a
    # frontrun has landed ahead of the victim, nothing the backrun does
    # afterwards changes what the victim received -- so harm tracks this alone,
    # at probability 1/2, whatever the disruption rate says.
    frontrun_before_victim: bool = False
    earned: bool = False             # ...and the legs that did it actually executed
    n_frontruns: int = 1
    n_backruns: int = 1
    n_block_txs: int = 0             # this block's n, the denominator of `w/n`

    # ─── A3 (Theorem 11) ─────────────────────────────────────────────────────
    #: Realised relative order of the designated legs, e.g. "fvb". The six
    #: values are exactly Theorem 11's six cases.
    ordering: str = ""
    #: What the attacker put in, and got back, in the frontrun's input token.
    #: `attacker_out` includes inventory the backrun did not sell, valued
    #: against the closing pool -- which is the whole `β` term.
    attacker_in: int = 0
    attacker_out: int = 0
    #: Share of `attacker_out` that is unsold inventory rather than realised
    #: proceeds. Zero for a completed sandwich.
    attacker_unsold: int = 0
    #: As `attacker_out`, but valuing that inventory k blocks later -- the
    #: first moment a DCO attacker knows it is holding any. The gap between the
    #: two is what the arbitrageurs take back, and it is most of `β`.
    attacker_out_at_unwind: int = 0

    @property
    def attacker_pnl_at_close(self) -> int:
        """Upper bound: assumes the attacker sells into the victim's own push."""
        return self.attacker_out - self.attacker_in

    @property
    def attacker_pnl(self) -> int:
        """
        Gross profit, before gas.

        Inventory is valued **at the unwind**, k blocks after the attack, which
        is the first moment a DCO attacker knows it is holding any. That is the
        defensible number; `attacker_pnl_at_close` is the upper bound.

        Gas is deliberately excluded: pool amounts are in arbitrary units
        (`WorldConfig.pool_reserve` is chosen so integer division does not
        bite, not to be ETH), so adding an ETH gas figure to them would be
        meaningless. A2 does the economics properly, in units of one leg's gas.
        Everything A3 reports is a **ratio**, which is scale-free.
        """
        return self.attacker_out_at_unwind - self.attacker_in

    @property
    def n_legs(self) -> int:
        """Legs submitted, and therefore paid for, whatever the ordering did."""
        return self.n_frontruns + self.n_backruns

    @property
    def slippage(self) -> int:
        """Harm the attack inflicted under the original ordering."""
        return self.victim_clean_out - self.victim_attacked_out

    @property
    def residual(self) -> int:
        """
        Harm left under the policy ordering, on the historical convention.

        Can be negative: if DCO puts both attacker legs ahead of the victim,
        their round trip returns the price to roughly where it started and
        leaves the attacker's fees in the pool, so the victim ends marginally
        *better* than trading alone. Real effect, reported signed here and
        floored only at aggregation -- the same treatment
        `dco/detection/slippage.aggregate` gives it.
        """
        return self.victim_clean_out - self.victim_dco_out

    @property
    def residual_faithful(self) -> int:
        """
        Harm left once a displaced backrun is required to hold what it sells.

        **The two differ, and materially.** `dco/detection/slippage.py` runs
        all three legs in whatever order DCO produced --
        `simulate_sequence(state, [legs[i] for i in dco_order])` -- so a
        backrun ordered ahead of its frontrun still trades. Under that
        convention only the ordering `f < v < b` leaves the victim harmed, so
        the unprotected share is exactly 1/6, which is precisely the 16.0% the
        historical measurement reports.

        But `paper/metrics.md` §5.1 says the opposite about the same event: a
        backrun placed ahead of its frontrun "provably cannot execute", because
        the attacker holds nothing to sell. Both statements are in the
        repository and they cannot both be true.

        It matters because the ordering `b, f, v` behaves completely
        differently under the two. If the backrun trades, it pre-moves the
        price and the frontrun's push is largely cancelled, leaving the victim
        near its clean output. If it reverts, the frontrun's push stands
        undone and **the victim takes full sandwich harm from an attack that
        was nominally disrupted**.

        Reported alongside rather than instead: the historical convention is
        what the 85.65% and 73.6%/16.0% figures were computed under, so
        matching it is what validates the instrument. The faithful figure is
        what the instrument then says.
        """
        return self.victim_clean_out - self.victim_dco_out_faithful


def _positions(result) -> dict[str, int]:
    return {tx.key(): i for i, tx in enumerate(result.txs)}


def _state_before(pool: Pool, order, frontrun_key: str) -> dict | None:
    """
    Pool state immediately before the frontrun, in the given ordering.

    Replays the block from its opening state up to the frontrun. This mirrors
    `dco/detection/pool_state.pool_state_before`, which reads the last Sync or
    Swap event earlier in the block -- same quantity, obtained by replay rather
    than by log inspection because here the block is ours.
    """
    state = pool.clone()
    for tx in order:
        if tx.key() == frontrun_key:
            return state.state()
        if tx.is_swap and tx.pool_id == pool.pool_id and not tx.reverted:
            state.apply(tx.direction, tx.amount_in)
    return None


def _attacker_pnl(attack, record, closing: Pool | None,
                  unwind: Pool | None = None) -> tuple[int, int, int, int]:
    """
    What the attacker spent and recovered, in the frontrun's input token.

    Read out of the **real block execution** rather than the isolated three-leg
    model that victim harm uses. Victim harm has to be isolated, because
    crediting DCO with an unrelated swap's damage would be wrong. Attacker
    profit is the opposite case: the attacker really does keep whatever the
    whole block left it holding, so the realised amounts are the honest ones.

    Three components, and the third is the entire point of A3:

      spent      the frontrun's input, if it executed at all
      realised   the backrun's output, if it executed
      inventory  what the frontrun bought and no backrun sold, valued at what
                 the closing pool would actually pay for it

    That last term is Alpos et al.'s `β`. An attacker whose backrun reverted is
    not left with nothing -- it is left **long the token the victim just pushed
    up**, and it unwinds in a later block. `metrics.md` §5.1's "provably cannot
    execute" is about the backrun, and has been read as though the attack
    therefore earned zero. It does not: the leg fails and the position remains.

    Valued through `quote`, so the unwind pays its own price impact rather than
    marking to mid. Returned **twice**, and the pair is the honest answer:

      at the close of the trapping block   -- an upper bound. It assumes the
          attacker can sell into the price the victim just made, which it
          cannot: under DCO it does not learn the ordering until block N+k.
      at the close of block N+k            -- when it actually finds out, by
          which point the arbitrageurs have had k blocks to put the price back.

    `simulation_design.md` §4 keeps cross-block *state* out of scope and this
    respects that -- nothing is carried forward, the same pool is simply
    photographed twice. What it still does not charge is the capital tied up
    meanwhile and the risk taken over those k slots, so even the delayed figure
    is generous.
    """
    executed = {tx.key(): tx for tx in record.policy_result.txs if not tx.reverted}

    frontrun = executed.get(attack.frontrun.key())
    if frontrun is None:
        frontrun = next((executed[t.key()] for t in attack.frontrun_candidates
                         if t.key() in executed), None)
    if frontrun is None:
        return 0, 0, 0, 0                   # never got in; nothing at risk

    backrun = next((executed[t.key()] for t in attack.backruns()
                    if t.key() in executed), None)

    spent = frontrun.amount_in
    realised = backrun.amount_out if backrun is not None else 0
    sold = backrun.amount_in if backrun is not None else 0
    inventory = max(0, frontrun.amount_out - sold)

    at_close = at_unwind = 0
    if inventory > 0:
        back_dir = "1to0" if frontrun.direction == "0to1" else "0to1"
        if closing is not None:
            at_close = closing.quote(back_dir, inventory)
        # Falls back to the close for attacks in the last k blocks of a run,
        # where no later snapshot exists. Those are a handful and the fallback
        # is the generous direction, so it cannot manufacture the finding.
        at_unwind = ((unwind or closing).quote(back_dir, inventory)
                     if (unwind or closing) is not None else 0)

    return spent, realised + at_close, at_close, realised + at_unwind


def _attacker_pnl_chunked(attack, record, m: int, closing: Pool | None = None,
                          unwind: Pool | None = None) -> tuple[int, int, int, int]:
    """
    `_attacker_pnl` for a chunked block. Closes D4's stated scope boundary.

    Why the ordinary path cannot be used
    ------------------------------------
    `_attacker_pnl` resolves a leg by `tx.key()`, which is its hash, and both
    chunk transforms rewrite every hash. So a chunked run finds no legs at all
    and reports **zero attacks rather than an error** -- caught before it
    produced a number (`advisor_checkpoint.md` Part 3f), which is why
    `measure_chunking.py` measures an ordering criterion instead and records
    PnL as open.

    Why it is tractable after all
    -----------------------------
    Atomicity does the work. Π³ §4.2 requires that *"all chunks are executed or
    no chunk is executed"*, `transform_chunk` puts every chunk of a transaction
    in one `atomic_group`, and `execute_block_atomic` voids the whole group if
    any member reverts. So a leg is still **all-or-nothing at the transaction
    level**, and because the transform conserves `amount_in` exactly, the
    chunks' amounts sum back to the original.

    That makes the chunked attacker's ledger the ordinary one over sums:

        spent      Σ amount_in  over the frontrun's executed chunks
        realised   Σ amount_out over the backrun's executed chunks
        inventory  (Σ frontrun out) − (Σ backrun in), floored at zero

    Identical in form to `_attacker_pnl`, and it must agree with it exactly at
    m=1 -- asserted in `tests/test_chunking.py`, because a variant that only
    *approximately* reduces to the validated path is a variant whose
    disagreements cannot be attributed.

    What is still not modelled: the m−1 extra base fees are charged (each chunk
    pays full gas, which is the B8 measurement), but the multi-EOA arm's
    account-funding cost happens in an earlier block and is not.
    """
    executed = {tx.key(): tx for tx in record.policy_result.txs if not tx.reverted}

    def resolve(leg) -> list:
        """A leg's executed chunks, in block order. Empty if it did not run."""
        return [executed[k] for k in chunk_keys(leg.tx_hash, m) if k in executed]

    front_chunks = resolve(attack.frontrun)
    if not front_chunks:
        for candidate in attack.frontrun_candidates:
            front_chunks = resolve(candidate)
            if front_chunks:
                break
    if not front_chunks:
        return 0, 0, 0, 0                   # never got in; nothing at risk

    back_chunks: list = []
    for candidate in attack.backruns():
        back_chunks = resolve(candidate)
        if back_chunks:
            break

    spent = sum(t.amount_in for t in front_chunks)
    bought = sum(t.amount_out for t in front_chunks)
    realised = sum(t.amount_out for t in back_chunks)
    sold = sum(t.amount_in for t in back_chunks)
    inventory = max(0, bought - sold)

    at_close = at_unwind = 0
    if inventory > 0:
        back_dir = "1to0" if front_chunks[0].direction == "0to1" else "0to1"
        if closing is not None:
            at_close = closing.quote(back_dir, inventory)
        at_unwind = ((unwind or closing).quote(back_dir, inventory)
                     if (unwind or closing) is not None else 0)

    return spent, realised + at_close, at_close, realised + at_unwind


def chunked_attacker_pnl(world, adversary, m: int) -> dict:
    """
    Ground-truth attacker PnL across a chunked run, in units of one leg's input.

    The quantity `measure_chunking.py` wanted and could not have. Its
    position-based criterion answers *"did the ordering favour the attacker?"*;
    this answers *"was the attacker paid?"*, and under chunking those diverge —
    a majority-favourable ordering can still leave the attacker short, because
    the chunks it did get filled at worse prices than a single trade would have.

    Returned in units of the attack's own spend so that runs at different `m`
    are comparable: the absolute amounts scale with the trade sizes drawn, and
    `simulation_design.md` §4 keeps those in arbitrary pool units.
    """
    by_height = {r.height: r for r in world.records}
    total_spent = total_out = total_out_unwind = 0
    n = paid = 0

    for attack in adversary.attacks:
        record = by_height.get(attack.height)
        if record is None:
            continue
        key = (attack.height, attack.pool_id)
        spent, out_close, _, out_unwind = _attacker_pnl_chunked(
            attack, record, m,
            world.closing_pools.get(key), world.unwind_pools.get(key))
        if spent <= 0:
            continue
        n += 1
        total_spent += spent
        total_out += out_close
        total_out_unwind += out_unwind
        paid += out_close > spent

    if not total_spent:
        return {"m": m, "attacks": 0}
    return {
        "m": m,
        "attacks": n,
        # >1 means the attacker ends the block holding more than it put in.
        "retained_at_close": round(total_out / total_spent, 5),
        "retained_at_unwind": round(total_out_unwind / total_spent, 5),
        "share_profitable": round(paid / n, 5),
    }


def evaluate_attacks(world, adversary) -> list[AttackOutcome]:
    """
    Per-attack outcomes, including the victim's counterfactual output.

    Three victim outputs per attack, matching `slippage.victim_slippage`:

      clean    -- the victim swapping alone from the pre-frontrun state
      attacked -- what it got in the baseline (as-submitted) ordering
      dco      -- what it got under the policy being evaluated

    All three are taken from the *same* starting state, so their differences
    are attributable to ordering alone.
    """
    by_height = {r.height: r for r in world.records}
    outcomes = []

    for attack in adversary.attacks:
        record = by_height.get(attack.height)
        if record is None:
            continue

        pool = world.opening_pools.get((attack.height, attack.pool_id))
        if pool is None:
            continue

        base_pos = _positions(record.baseline_result)
        pol_pos = _positions(record.policy_result)

        state = _state_before(pool, record.baseline_result.txs,
                              attack.frontrun.key())
        if state is None:
            continue

        # Which legs actually earned. For A1 this is the designated pair by
        # definition. For an adaptive attacker it is a fact about the
        # execution, not the permutation: candidates carry slippage guards and
        # are mutually exclusive, so at most one leg per side survives and
        # *which* one is not deducible from the ordering alone.
        eff_f, eff_b = attack.frontrun, attack.backrun
        if attack.resolve_from_execution:
            ran = {tx.key() for tx in record.policy_result.txs if not tx.reverted}
            eff_f = next((t for t in attack.frontruns() if t.key() in ran), None)
            eff_b = next((t for t in attack.backruns() if t.key() in ran), None)

        # Every victim output below comes from the SAME pre-frontrun state,
        # using only the attack's own legs. That isolation is deliberate and is
        # what `dco/detection/slippage.victim_slippage` does: taking the
        # victim's realised output from the full block instead would fold in
        # every unrelated swap that happened to land in the same pool, which is
        # harm the attack did not cause and DCO cannot be credited or charged
        # for.
        legs = {
            "v": {"id": "v", "direction": attack.victim.direction,
                  "amount_in": attack.victim.amount_in},
        }
        if eff_f is not None:
            legs["f"] = {"id": "f", "direction": eff_f.direction,
                         "amount_in": eff_f.amount_in}
        if eff_b is not None:
            legs["b"] = {"id": "b", "direction": eff_b.direction,
                         "amount_in": eff_b.amount_in}

        v_key = attack.victim.key()
        placed = [("v", pol_pos[v_key])]
        if eff_f is not None:
            placed.append(("f", pol_pos[eff_f.key()]))
        if eff_b is not None:
            placed.append(("b", pol_pos[eff_b.key()]))
        dco_order = [leg for leg, _ in sorted(placed, key=lambda p: p[1])]

        clean = simulate_sequence(state, [legs["v"]])["v"]
        # `attacked` is the intact sandwich, which the baseline splice
        # guarantees exists whatever the policy did -- so it is always built
        # from the designated legs, never from whichever candidate happened to
        # survive. It is the denominator of every harm figure.
        attacked = simulate_sequence(state, [
            {"id": "f", "direction": attack.frontrun.direction,
             "amount_in": attack.frontrun.amount_in},
            legs["v"],
            {"id": "b", "direction": attack.backrun.direction,
             "amount_in": attack.backrun.amount_in},
        ])["v"]
        dco_out = simulate_sequence(state, [legs[i] for i in dco_order])["v"]

        # Balance-faithful variant: drop the backrun if it precedes its own
        # frontrun, since the attacker cannot sell what it has not bought.
        # A leg resolved from execution already passed that test on the way in,
        # so the two conventions coincide there and only differ for A1.
        faithful_order = dco_order
        if "b" in dco_order and (
                "f" not in dco_order
                or dco_order.index("b") < dco_order.index("f")):
            faithful_order = [i for i in dco_order if i != "b"]
        dco_faithful = simulate_sequence(
            state, [legs[i] for i in faithful_order])["v"]

        earned = (
            eff_f is not None and eff_b is not None
            and pol_pos[eff_f.key()] < pol_pos[v_key] < pol_pos[eff_b.key()]
        )

        # Theorem 11's six cases, over the DESIGNATED legs: the case analysis is
        # about where the ordering put the attacker's pair, not about which
        # candidate happened to win, so it stays well-defined at every w.
        f_key, _, b_key = attack.legs()
        ordering = "".join(
            leg for leg, _ in sorted(
                (("f", pol_pos[f_key]), ("v", pol_pos[v_key]),
                 ("b", pol_pos[b_key])), key=lambda p: p[1])
        )
        key = (attack.height, attack.pool_id)
        attacker_in, attacker_out, unsold, out_at_unwind = _attacker_pnl(
            attack, record, world.closing_pools.get(key),
            world.unwind_pools.get(key),
        )

        outcomes.append(
            AttackOutcome(
                height=attack.height,
                survived=attack.survives(pol_pos),
                backrun_before_frontrun=attack.backrun_before_frontrun(pol_pos),
                same_eoa=attack.same_eoa,
                victim_amount_in=attack.victim.amount_in,
                victim_clean_out=clean,
                victim_attacked_out=attacked,
                victim_dco_out=dco_out,
                victim_dco_out_faithful=dco_faithful,
                survived_any=attack.survives_any(pol_pos),
                victim_successor=attack.victim_successor_is_ours(pol_pos),
                frontrun_before_victim=any(
                    pol_pos[t.key()] < pol_pos[v_key]
                    for t in attack.frontruns() if t.key() in pol_pos
                ),
                earned=earned,
                n_frontruns=len(attack.frontruns()),
                n_backruns=len(attack.backruns()),
                n_block_txs=record.n_txs,
                ordering=ordering,
                attacker_in=attacker_in,
                attacker_out=attacker_out,
                attacker_unsold=unsold,
                attacker_out_at_unwind=out_at_unwind,
            )
        )
        # Sanity: the baseline ordering is the as-submitted one, in which the
        # attack is intact by construction. If it is not, the attacker built a
        # malformed sandwich and the measurement below would be meaningless.
        assert attack.survives(base_pos), \
            f"attack at height {attack.height} not intact under baseline"

    return outcomes


def _victim_out(result, attack) -> int:
    """The victim's realised output in a completed block result."""
    key = attack.victim.key()
    for tx in result.txs:
        if tx.key() == key:
            return tx.amount_out
    return 0


# ─── Aggregation ─────────────────────────────────────────────────────────────

def disruption_rate(outcomes: list[AttackOutcome]) -> dict:
    """
    The headline: what share of attacks did the policy break?

    Theory is 5/6 = 83.33% -- for a uniformly random permutation the relative
    order of three specific items is uniform over 3! = 6 orderings, so the
    attack-preserving one survives with probability 1/6, independently of n.
    The historical corpus gives 83.55% over 6,330 attacks (z = +0.47).

    The z-score is against that exact baseline, computed on the survival
    proportion the same way `replay_through_dco.py` computes it.
    """
    n = len(outcomes)
    if not n:
        return {"n": 0}

    survived = sum(1 for o in outcomes if o.survived)
    disrupted = n - survived
    p_survive = survived / n
    se = (1 / 6 * 5 / 6 / n) ** 0.5

    return {
        "n": n,
        "disrupted": disrupted,
        "survived": survived,
        "disruption_rate": disrupted / n,
        "survival_rate": p_survive,
        "theory_disruption": 5 / 6,
        "z": (p_survive - 1 / 6) / se if se else 0.0,
        "se_pp": se * 100,
    }


def flooding_summary(outcomes: list[AttackOutcome]) -> dict:
    """
    A2: what candidate flooding actually buys, against what theory predicts.

    Three success criteria are reported side by side, because the paper
    currently uses two of them interchangeably and they are not the same event:

      `victim_successor` -- a backrun is the victim's IMMEDIATE successor. This
          is the event `threat_model.md` §3.1 derives `w/n` for. Reported
          against the per-block prediction `mean(w_b / n)`, so the derivation
          is checked against the *constrained* sort rather than the uniform
          permutation it was derived in.

      `survived_any` -- some frontrun precedes the victim and some backrun
          follows it. The relative-order criterion the disruption metric has
          always used, the one that determines whether value is extracted, and
          the one `sim/theory.p_flood_success` predicts. At w=1 it is the
          familiar 1/6.

      `earned` -- the same, restricted to legs that actually executed. It can
          only be lower: a slippage guard that failed to separate, or a
          candidate whose sibling already claimed the position.

    The gap between the first two is the finding. §3.1's bound is linear in w
    and unsaturating; the criterion that decides profit saturates at 1/2,
    because flooding buys backruns and the attacker still has only one shot at
    landing a frontrun ahead of the victim.
    """
    n = len(outcomes)
    if not n:
        return {"n": 0}

    with_n = [o for o in outcomes if o.n_block_txs > 0]
    predicted = (sum(min(1.0, o.n_backruns / o.n_block_txs) for o in with_n)
                 / len(with_n)) if with_n else 0.0

    def rate(pred) -> float:
        return sum(1 for o in outcomes if pred(o)) / n

    return {
        "n": n,
        "w_frontrun": outcomes[0].n_frontruns,
        "w_backrun": outcomes[0].n_backruns,
        "legs_per_attack": sum(o.n_legs for o in outcomes) / n,
        "mean_block_txs": sum(o.n_block_txs for o in outcomes) / n,
        "adjacent_rate": rate(lambda o: o.victim_successor),
        "adjacent_predicted_w_over_n": predicted,
        "survive_any_rate": rate(lambda o: o.survived_any),
        "earned_rate": rate(lambda o: o.earned),
        "designated_survive_rate": rate(lambda o: o.survived),
        # Against conditional legs these two coincide, and that is the point:
        # a victim is harmed exactly when a frontrun got ahead of it, whatever
        # became of the backrun.
        #
        # "Harmed" means keeping more than 1% of the loss the attack inflicted,
        # i.e. the complement of `protection_distribution`'s fully_protected --
        # and deliberately NOT "residual > 0". A backrun that unwinds the
        # frontrun leaves a residual of a few wei in pool fees, which is a
        # nonzero number and not a harmed victim; counting it would put the
        # guarded and unguarded attackers within 1pp of each other when they
        # differ by a factor of 2.3.
        #
        # Against a guarded attacker this rate comes out equal to the
        # *unprotected* share as well, which is a finding rather than a
        # definition: a reverted backrun leaves the frontrun's push entirely
        # unwound, so the victim keeps essentially all of its loss and there is
        # no middle ground to land in.
        "frontrun_first_rate": rate(lambda o: o.frontrun_before_victim),
        "harm_rate": rate(lambda o: o.slippage > 0
                          and max(o.residual_faithful, 0) > 0.01 * o.slippage),
    }


def theorem11_summary(outcomes: list[AttackOutcome]) -> dict:
    """
    A3: Alpos et al.'s `α/6 + β/3`, measured against DCO instead of cited.

    `related_work.md` §2 calls this the result that forecloses the word
    "eliminates" -- an adversary with no power over the permutation at all
    still has positive expected utility, so the strongest claim available to
    the paper is a *quantified reduction*. It has never been quantified.

    Returns the realised expected profit, the same quantity predicted from its
    own `α` and `β`, and the per-ordering breakdown those come from. Everything
    is reported as a ratio to the undefended attacker where a scale-free number
    is wanted, because absolute pool units mean nothing (`attacker_pnl`).
    """
    n = len(outcomes)
    if not n:
        return {"n": 0}

    def mean_pnl(keys, at_close=False) -> float:
        rows = [o for o in outcomes if o.ordering in keys]
        if not rows:
            return 0.0
        pnl = (lambda o: o.attacker_pnl_at_close) if at_close else \
            (lambda o: o.attacker_pnl)
        return sum(pnl(o) for o in rows) / len(rows)

    by_ordering = {}
    for key in ("fvb", "fbv", "vfb", "bfv", "bvf", "vbf"):
        rows = [o for o in outcomes if o.ordering == key]
        by_ordering[key] = {
            "n": len(rows),
            "share": len(rows) / n,
            "mean_pnl": sum(o.attacker_pnl for o in rows) / len(rows) if rows else 0.0,
            "mean_pnl_at_close": (
                sum(o.attacker_pnl_at_close for o in rows) / len(rows)
                if rows else 0.0),
        }

    alpha = mean_pnl(theory.ALPHA_ORDERINGS)
    beta = mean_pnl(theory.BETA_ORDERINGS)
    realised = sum(o.attacker_pnl for o in outcomes) / n
    same_eoa_rate = sum(1 for o in outcomes if o.same_eoa) / n

    return {
        "n": n,
        "alpha": alpha,
        "beta": beta,
        "beta_over_alpha": beta / alpha if alpha else 0.0,
        "realised_ev": realised,
        # The upper-bound twin: inventory valued at the close of the block that
        # trapped it, i.e. as though the attacker could sell into the victim's
        # own push. It cannot -- it does not know the ordering for k slots.
        "alpha_at_close": mean_pnl(theory.ALPHA_ORDERINGS, at_close=True),
        "beta_at_close": mean_pnl(theory.BETA_ORDERINGS, at_close=True),
        "realised_ev_at_close": sum(o.attacker_pnl_at_close
                                    for o in outcomes) / n,
        # Theorem 11 verbatim, on the uniform permutation it assumes...
        "predicted_ev_uniform": theory.theorem11_ev(alpha, beta, 0.0),
        # ...and on the ordering distribution DCO's constrained sort actually
        # produces for this population.
        "predicted_ev_dco": theory.theorem11_ev(alpha, beta, same_eoa_rate),
        "same_eoa_rate": same_eoa_rate,
        "by_ordering": by_ordering,
        # How much of the attacker's take is a position it still has to unwind.
        # A large share means the profit is real but not yet realised, and the
        # figure carries the cross-block caveat in `_attacker_pnl`.
        "unsold_share_of_out": (
            sum(o.attacker_unsold for o in outcomes)
            / sum(o.attacker_out for o in outcomes)
            if sum(o.attacker_out for o in outcomes) else 0.0
        ),
    }


def slippage_summary(outcomes: list[AttackOutcome],
                     faithful: bool = False) -> dict:
    """
    Victim harm inflicted, harm left, and the reduction between them.

    Ratio of sums, not mean of ratios, and the residual floored at zero --
    both decisions taken from `dco/detection/slippage.aggregate`, and both move
    the headline *down*. A mean of per-attack percentages would weight a dust
    victim the same as a whale; an unfloored residual would let victims left
    better-than-baseline push the aggregate above 100%.
    """
    usable = [o for o in outcomes if o.slippage > 0]
    if not usable:
        return {"n": 0}

    resid_of = (lambda o: o.residual_faithful) if faithful else (lambda o: o.residual)
    total_slip = sum(o.slippage for o in usable)
    total_resid = sum(max(resid_of(o), 0) for o in usable)

    return {
        "n": len(usable),
        "total_slippage": total_slip,
        "total_residual": total_resid,
        "slippage_reduction": (total_slip - total_resid) / total_slip,
        "n_victim_better_than_baseline": sum(1 for o in usable if resid_of(o) < 0),
        "convention": "balance-faithful" if faithful else "historical",
    }


def protection_distribution(outcomes: list[AttackOutcome],
                            faithful: bool = False) -> dict:
    """
    How completely is each individual victim protected?

    The aggregate reduction hides the shape, and the shape is the more legible
    claim. Historically protection is **all-or-nothing**: 73.6% of victims
    recover >=99% of their loss, 16.0% recover <=1%, and only 38 of 368 land in
    between -- and that unprotected 16.0% *is* the 1/6 the Lemma predicts. The
    aggregate and the per-victim distribution agree with each other and with
    theory, which is a stronger statement than either alone.
    """
    resid_of = (lambda o: o.residual_faithful) if faithful else (lambda o: o.residual)
    scored = [
        1.0 - max(resid_of(o), 0) / o.slippage
        for o in outcomes if o.slippage > 0
    ]
    n = len(scored)
    if not n:
        return {"n": 0}
    scored.sort()

    return {
        "n": n,
        "fully_protected": sum(1 for x in scored if x >= 0.99),
        "fully_protected_share": sum(1 for x in scored if x >= 0.99) / n,
        "unprotected": sum(1 for x in scored if x <= 0.01),
        "unprotected_share": sum(1 for x in scored if x <= 0.01) / n,
        "median_recovery": scored[n // 2],
        "convention": "balance-faithful" if faithful else "historical",
    }


def backrun_revert_rate(outcomes: list[AttackOutcome]) -> dict:
    """
    Share of attacks whose backrun the policy placed ahead of its frontrun.

    Deducible from the permutation alone, and the number that kills the
    block-gas-reduction claim (`metrics.md` §5.1, measured at 3.1%): because
    DCO preserves nonce order and ~85% of sandwiches put both legs on one EOA,
    the frontrun almost always still lands first, so the backrun still executes
    and still burns full gas. The gas saving cannot come from attacker legs --
    a direct consequence of the nonce-safety property that is the paper's
    headline contribution. The two are in tension, and the paper should say so
    before a reviewer does.
    """
    n = len(outcomes)
    if not n:
        return {"n": 0}
    inverted = sum(1 for o in outcomes if o.backrun_before_frontrun)
    same = [o for o in outcomes if o.same_eoa]
    return {
        "n": n,
        "backrun_before_frontrun": inverted,
        "rate": inverted / n,
        "same_eoa_share": len(same) / n,
        "inverted_among_same_eoa": sum(1 for o in same
                                       if o.backrun_before_frontrun),
    }


def disruption_by_victim_size(outcomes: list[AttackOutcome],
                              n_buckets: int = 4) -> list[dict]:
    """
    Disruption rate by victim trade size, in quantile buckets.

    Historically flat at ~83% across three orders of magnitude, which is what
    the uniformity Lemma predicts: the permutation does not know or care how
    large a trade is. Reported over *victim size* rather than attacker profit
    because size is read from a single swap and needs no attribution --
    `paper_outline.md` §8 explains why the profit-bucket breakdown was dropped.

    Quantile buckets rather than the historical ETH bands: the simulator's
    absolute amounts are in arbitrary pool units, so only the shape is
    comparable, not the boundaries.
    """
    if len(outcomes) < n_buckets * 2:
        return []

    ordered = sorted(outcomes, key=lambda o: o.victim_amount_in)
    size = len(ordered) // n_buckets
    out = []
    for i in range(n_buckets):
        chunk = ordered[i * size: (i + 1) * size if i < n_buckets - 1 else None]
        if not chunk:
            continue
        disrupted = sum(1 for o in chunk if not o.survived)
        out.append({
            "bucket": i,
            "n": len(chunk),
            "median_victim_in": st.median(o.victim_amount_in for o in chunk),
            "disruption_rate": disrupted / len(chunk),
        })
    return out


def ordinary_swap_degradation(world) -> dict:
    """
    How much worse off is an ordinary swap under the policy than the baseline?

    The paper's honesty line. `metrics.md` §5.2 can only state this as an
    **upper bound** (<=16.7% see >1% worse execution) because the sender's
    slippage tolerance lives in calldata and no log carries it -- so on chain
    it is impossible to know which degraded swaps would actually have reverted.

    Here the tolerance is an input, so the reverts are exact. The comparison is
    still reported as a *share degraded beyond 1%*, so it is directly
    comparable to the historical bound, and the simulated figure should sit at
    or below it.

    Attacker legs are excluded: this measures collateral damage to
    uninvolved users, which is the quantity in dispute.
    """
    better = worse = beyond_1pct = reverted = total = 0

    for record in world.records:
        baseline = {tx.key(): tx for tx in record.baseline_result.txs}
        for tx in record.policy_result.txs:
            if tx.role != "honest" or not tx.is_swap:
                continue
            base = baseline.get(tx.key())
            if base is None or base.reverted or base.amount_out <= 0:
                continue
            total += 1
            if tx.reverted:
                reverted += 1
                beyond_1pct += 1
                worse += 1
                continue
            delta = (tx.amount_out - base.amount_out) / base.amount_out
            if delta >= 0:
                better += 1
            else:
                worse += 1
                if -delta > 0.01:
                    beyond_1pct += 1

    if not total:
        return {"n": 0}
    return {
        "n": total,
        "better_or_equal": better,
        "better_or_equal_share": better / total,
        "worse": worse,
        "degraded_beyond_1pct": beyond_1pct,
        "degraded_beyond_1pct_share": beyond_1pct / total,
        "reverted": reverted,
        "revert_share": reverted / total,
    }
