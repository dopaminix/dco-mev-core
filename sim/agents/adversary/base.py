"""
base.py — The adversary interface and the ground-truth attack record.
"""

from dataclasses import dataclass, field

from sim.execution import Tx


@dataclass
class Attack:
    """
    Ground truth for one launched sandwich.

    This is the record that makes the simulator worth building. On chain, an
    "attack" is something a detector *infers* from Swap events, and every
    inference is contestable -- `detector_validation.md` documents four
    detector bugs found by four different mechanisms, and Finding 8 ends with
    two profit methods disagreeing and no way to settle it. Here the attack is
    a thing that was *constructed*, so which transactions belong to it is not a
    question.

    `intended_order` is (frontrun, victim, backrun). The attack SURVIVES a
    given ordering iff those three appear in that relative order; anything else
    means the attacker's frontrun no longer precedes the victim, or its backrun
    no longer follows -- and in either case there is nothing between the legs
    to extract from.
    """

    height: int
    pool_id: str
    frontrun: Tx
    victim: Tx
    backrun: Tx
    attacker_id: str
    same_eoa: bool

    # A2 and beyond. `frontrun`/`backrun` above stay the *designated* legs --
    # the ones spliced adjacent to the victim, so the baseline ordering is a
    # real sandwich and every metric defined on A1 keeps its meaning. These are
    # the extra candidates, which merely join the block.
    frontrun_candidates: list[Tx] = field(default_factory=list)
    backrun_candidates: list[Tx] = field(default_factory=list)

    # When True, `sim/metrics.evaluate_attacks` reads which legs actually
    # executed out of the block result instead of assuming the designated pair.
    # An adaptive attacker's legs carry slippage guards and exclusivity, so
    # which one of w candidates earned is a fact about the execution, not one
    # deducible from the permutation. Off for A1/A4, whose numbers the §6
    # validation gate is stated against and must not move.
    resolve_from_execution: bool = False

    def legs(self) -> tuple[str, str, str]:
        return self.frontrun.key(), self.victim.key(), self.backrun.key()

    def frontruns(self) -> list[Tx]:
        return [self.frontrun, *self.frontrun_candidates]

    def backruns(self) -> list[Tx]:
        return [self.backrun, *self.backrun_candidates]

    @property
    def n_legs(self) -> int:
        """Legs submitted, and therefore paid for, whatever the ordering does."""
        return len(self.frontruns()) + len(self.backruns())

    def survives_any(self, positions: dict[str, int]) -> bool:
        """
        Did *any* frontrun precede the victim and *any* backrun follow it?

        The flooding criterion, and the one that decides profit. It coincides
        with `survives` when there are no candidates.

        Note what it is not: `threat_model.md` §3.1's `w/n` bound is about the
        strictly stronger immediate-successor event (`victim_successor_is_ours`
        below). A backrun several positions after the victim still sells into
        the price the victim moved, so requiring adjacency understates the
        attacker -- while, as `sim/theory.py` shows, simultaneously overstating
        what flooding buys it.
        """
        v = self.victim.key()
        if v not in positions:
            return False
        pv = positions[v]
        before = any(positions[t.key()] < pv
                     for t in self.frontruns() if t.key() in positions)
        after = any(positions[t.key()] > pv
                    for t in self.backruns() if t.key() in positions)
        return before and after

    def victim_successor_is_ours(self, positions: dict[str, int]) -> bool:
        """
        Is a backrun the victim's *immediate* successor? The `w/n` event.

        Measured so §3.1's derivation can be confirmed against the real
        constrained sort rather than against the uniform-permutation
        idealisation it was derived in.
        """
        v = self.victim.key()
        if v not in positions:
            return False
        target = positions[v] + 1
        return any(positions.get(t.key()) == target for t in self.backruns())

    def survives(self, positions: dict[str, int]) -> bool:
        """
        Did the attack survive this ordering?

        A leg missing from `positions` means it was not included, which is not
        survival. In this simulator every submitted transaction is included --
        DCO reorders a fixed set and never drops anything (`threat_model.md`
        §1) -- so this guard is for policies that might.
        """
        f, v, b = self.legs()
        if f not in positions or v not in positions or b not in positions:
            return False
        return positions[f] < positions[v] < positions[b]

    def backrun_before_frontrun(self, positions: dict[str, int]) -> bool:
        """
        Was the backrun placed ahead of its own frontrun?

        Such a backrun has nothing to sell and provably cannot execute, which
        is the one attacker-side revert deducible from the permutation alone.
        `paper/metrics.md` §5.1 measures this at 3.1% on real data and uses it
        to kill the block-gas-reduction claim: because DCO preserves nonce
        order and ~85% of sandwiches put both legs on one EOA, the frontrun
        almost always still lands first, so the backrun still runs and still
        burns full gas -- earning nothing.
        """
        f, _, b = self.legs()
        if f not in positions or b not in positions:
            return False
        return positions[b] < positions[f]


@dataclass
class Adversary:
    """
    Base class. Subclasses override `act`.

    `attacks` accumulates ground truth across the run; `sim/metrics.py` reads
    it. Subclasses must append to it for anything they launch, or the attack is
    invisible to measurement -- which would understate, never overstate, the
    defence.
    """

    attacks: list[Attack] = field(default_factory=list)

    def act(self, world, mempool: list[Tx], height: int) -> list[Tx]:
        raise NotImplementedError
