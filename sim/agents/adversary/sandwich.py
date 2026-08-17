"""
sandwich.py — A1, the naive sandwich attacker.

The control for every experiment that follows. It attacks the way bots
attacked before DCO existed: pick a victim out of the mempool, place a
frontrun ahead of it in the same direction, sell back afterwards. It does not
adapt, does not grind, does not flood, and does not know DCO is running.

That is the point. `paper/simulation_design.md` §6 makes the validation gate
turn on this attacker reproducing the historical measurements -- 83.55%
disruption and the rest -- because everything the backtest measured was
produced by exactly this behaviour. Every *adaptive* adversary in Phase 3 is
measured against this baseline, so it has to be right first.

Calibration, all from the 6,330-detection corpus:

  * frontrun size: log-uniform between the p10 and p90 of the real
    frontrun/victim input ratio (0.134x to 29.4x, median 1.16x)
  * the backrun sells **exactly** the frontrun's output -- Qin et al.'s
    Heuristic 5 ratio has median 1.0000 to four decimals, so there is no free
    parameter here
  * **85.2%** of attacks put both legs on one EOA at adjacent nonces
    (`threat_model.md` §3.1.1)

That last figure is the one that matters structurally. When both legs share a
sender, DCO's constrained topological sort is *forced* to place the frontrun
first -- the attacker gets one of the three orderings for free. §3.1.1 proves
survival is nonetheless exactly 1/6, because the orderings the constraint
forbids (b before f) are exactly compensated by the ones it creates (b
immediately after f, which cannot be a sandwich). The simulator reproduces the
premise so it can check the conclusion.
"""

import math
import random

from sim.agents.adversary.base import Adversary, Attack
from sim.calibration import (
    FRONTRUN_VICTIM_RATIO_P10,
    FRONTRUN_VICTIM_RATIO_P90,
    SAME_EOA_BOTH_LEGS,
)
from sim.execution import Tx
from sim.rng import random_hash


class NaiveSandwicher(Adversary):
    """
    Sandwiches one victim per block, with no adaptation to the ordering policy.

    Args:
        rng:             its own stream, so its draws do not perturb the
                         honest population across a sweep
        attacker_id:     label for the bot; ground truth only
        gas_eth:         per leg, charged whether or not the leg profits
        attack_rate:     probability of attacking a block that has a victim
        same_eoa_rate:   share of attacks with both legs on one sender
        min_victim_frac: ignore victims below this fraction of pool reserve --
                         a real bot does not sandwich dust
        respect_victim_tolerance:
                         shrink the frontrun until the victim still clears its
                         own `min_amount_out`. Default **off**, so A1 and the
                         §6 validation gate are untouched; see `_sized_frontrun`
                         for why every adversary above A1 turns it on
    """

    def __init__(self, rng: random.Random, attacker_id: str = "0xattacker",
                 gas_eth: float = 0.0083, attack_rate: float = 1.0,
                 same_eoa_rate: float = SAME_EOA_BOTH_LEGS,
                 min_victim_frac: float = 0.0,
                 respect_victim_tolerance: bool = False):
        super().__init__()
        self.rng = rng
        self.attacker_id = attacker_id
        self.gas_eth = gas_eth
        self.attack_rate = attack_rate
        self.same_eoa_rate = same_eoa_rate
        self.min_victim_frac = min_victim_frac
        self.respect_victim_tolerance = respect_victim_tolerance
        self._nonce = 0
        self._eoa_counter = 0

    # ─── Victim selection ────────────────────────────────────────────────────

    def pick_victim(self, world, mempool: list[Tx]) -> Tx | None:
        """
        Choose a victim from the visible mempool.

        Assumption A1 (`threat_model.md` §2): the adversary observes the public
        mempool in real time. Only honest swaps are eligible -- sandwiching
        another bot's arbitrage, or a transaction touching no pool, is not the
        attack being modelled.

        Bigger victims are worth more, so selection is weighted by trade size
        rather than uniform. That matters for validation V6: the historical
        disruption rate is flat at ~83% across three orders of magnitude of
        victim size, and a simulator that only ever attacked tiny trades could
        not show the same thing.
        """
        candidates = [
            tx for tx in mempool
            if tx.role == "honest" and tx.is_swap and tx.amount_in > 0
        ]
        if self.min_victim_frac > 0:
            keep = []
            for tx in candidates:
                pool = world.pools[tx.pool_id]
                reserve = pool.r0 if tx.direction == "0to1" else pool.r1
                if tx.amount_in >= reserve * self.min_victim_frac:
                    keep.append(tx)
            candidates = keep
        if not candidates:
            return None

        weights = [tx.amount_in for tx in candidates]
        return self.rng.choices(candidates, weights=weights, k=1)[0]

    # ─── Leg construction ────────────────────────────────────────────────────

    def _frontrun_size(self, victim: Tx) -> int:
        """Log-uniform over the calibrated p10-p90 band of real frontruns."""
        lo, hi = math.log(FRONTRUN_VICTIM_RATIO_P10), math.log(
            FRONTRUN_VICTIM_RATIO_P90)
        ratio = math.exp(self.rng.uniform(lo, hi))
        return max(1, int(victim.amount_in * ratio))

    def _sized_frontrun(self, pool, victim: Tx) -> int:
        """
        The frontrun size, capped so the victim itself still executes.

        **A sandwich that reverts its victim extracts nothing.** The frontrun
        pushes the price the victim is about to trade into, and if it pushes
        past the victim's `min_amount_out` the victim reverts, the price never
        moves back, and the attacker is left holding a position it bought at
        the top. Real bots solve for the largest frontrun the victim tolerates;
        it is the standard optimal-sandwich sizing constraint.

        This surfaced a genuine **inconsistency between two calibrated
        inputs**. The frontrun/victim ratio is resampled from the 6,330-
        detection corpus and reaches 29.4x at p90; the victim's slippage
        tolerance is unobservable on chain (`calibration.SLIPPAGE_TOLERANCE_
        SWEEP`) and is swept. Put together at a 0.5% tolerance, **77% of
        baseline sandwiches reverted their own victim** -- which is not a
        property of sandwiching, it is the two inputs contradicting each other.
        The resolution is that victims who really were hit by a 29x frontrun
        must have carried loose tolerances; the attacker, not the sweep, is
        what has to adapt.

        Left **off by default**: A1's role is to reproduce the historical
        measurements, all of which are computed through the isolated three-leg
        model in `sim/metrics.py`, which does not model `min_amount_out` at all
        -- so A1's numbers and the §6 gate never saw this and must not move
        now. Every adversary from A2 up is measured on what actually executed,
        where a self-defeating attacker would understate the adversary and
        flatter DCO.

        Returns 0 when no frontrun at all is tolerable, i.e. the victim is
        unsandwichable at its stated tolerance and a rational bot passes.
        """
        want = self._frontrun_size(victim)
        if not self.respect_victim_tolerance or victim.min_amount_out <= 0:
            return want

        def victim_survives(size: int) -> bool:
            probe = pool.clone()
            if size > 0:
                probe.apply(victim.direction, size)
            return probe.quote(victim.direction,
                               victim.amount_in) >= victim.min_amount_out

        if victim_survives(want):
            return want
        lo, hi = 0, want
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if victim_survives(mid):
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _senders(self) -> tuple[str, int, str, int, bool]:
        """
        Sender and nonce for each leg.

        Same EOA at adjacent nonces with the calibrated probability, else two
        unrelated accounts. Qin et al. report 17.57% of real sandwiches split
        the legs across accounts specifically to evade tracking, which is the
        same order as the 14.8% implied here.
        """
        if self.rng.random() < self.same_eoa_rate:
            sender = self.attacker_id
            f_nonce = self._nonce
            b_nonce = self._nonce + 1
            self._nonce += 2
            return sender, f_nonce, sender, b_nonce, True

        self._eoa_counter += 1
        f_sender = f"{self.attacker_id}_f{self._eoa_counter}"
        b_sender = f"{self.attacker_id}_b{self._eoa_counter}"
        return f_sender, 0, b_sender, 0, False

    def act(self, world, mempool: list[Tx], height: int) -> list[Tx]:
        if self.rng.random() >= self.attack_rate:
            return []

        victim = self.pick_victim(world, mempool)
        if victim is None:
            return []

        pool = world.pools[victim.pool_id]
        f_sender, f_nonce, b_sender, b_nonce, same_eoa = self._senders()

        # The frontrun trades the SAME direction as the victim -- it only
        # extracts value by pushing the price the way the victim is about to
        # trade (Zhou et al. Fig. 3, and the condition whose absence was
        # `detector_validation.md` Finding 1).
        #
        # Identical to `_frontrun_size` unless `respect_victim_tolerance` is
        # set, which A1 leaves off; see that method for why.
        f_amount = self._sized_frontrun(pool, victim)
        if f_amount <= 0:
            return []
        frontrun = Tx(
            tx_hash=random_hash(self.rng),
            sender=f_sender, nonce=f_nonce,
            pool_id=pool.pool_id, direction=victim.direction,
            amount_in=f_amount,
            min_amount_out=0,          # A3 is where slippage bounds get used
            gas_eth=self.gas_eth,
            agent_id=self.attacker_id, role="frontrun",
        )

        # The backrun sells exactly what the frontrun bought, sized against the
        # quote the attacker sees when it submits. If the ordering is disrupted
        # the frontrun may fill differently or not first at all -- and the
        # attacker cannot recondition, because under DCO the order is unknown
        # until k slots after inclusion. That inability IS the mechanism behind
        # the 6x break-even shift.
        expected_out = pool.quote(victim.direction, f_amount)
        backrun = Tx(
            tx_hash=random_hash(self.rng),
            sender=b_sender, nonce=b_nonce,
            pool_id=pool.pool_id,
            direction="1to0" if victim.direction == "0to1" else "0to1",
            amount_in=max(1, expected_out),
            min_amount_out=0,
            # It sells what the frontrun bought, so it cannot execute unless
            # the frontrun already has. A backrun ordered first holds nothing.
            requires=frontrun.tx_hash,
            gas_eth=self.gas_eth,
            agent_id=self.attacker_id, role="backrun",
        )

        self.attacks.append(
            Attack(height=height, pool_id=pool.pool_id, frontrun=frontrun,
                   victim=victim, backrun=backrun,
                   attacker_id=self.attacker_id, same_eoa=same_eoa)
        )
        return [frontrun, backrun]
