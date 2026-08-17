"""
chain.py — Slots, proposers, and the RANDAO accumulator.

Models the consensus mechanics DCO's security actually depends on, and nothing
else. The mechanics here were confirmed against `ethereum/consensus-specs`
(`process_randao` / `get_randao_mix`) and are written up in
`paper/threat_model.md` §0.

The one mechanic that matters
-----------------------------
    R(s) = R(s-1) XOR H(reveal_s)   if the slot-s proposer reveals
    R(s) = R(s-1)                   if it withholds

That binary choice per controlled slot is the whole of the last-revealer
attack. An adversary controlling j *consecutive* slots ending at the randomness
slot can precompute 2^j candidate values of R and pick among them, which is
where `threat_model.md` §3.3's bound `Pr[success | J=j] <= 2^j * w/n` comes
from.

Two details that are easy to get wrong, and both are already-paid-for lessons:

  * **Delay is measured in SLOTS, not block numbers.** Execution-layer block
    numbers have no gaps for missed slots, so `block_number + k` lands *more*
    than k slots ahead whenever a slot in the window was missed -- silently
    widening the window the security bound is stated over. This cost the
    project a fix once already (`threat_model.md` §0, `TODO.md` item 1).

  * **A missed slot leaves the mix unchanged.** The beacon state's randao_mix
    exists at every slot whether or not a block was proposed, so the mix "as
    of slot s" is the last revealed value at or before s. This is the
    `mix_unchanged` policy, matching `dco_reorder.resolve_randomness_block`,
    and it is protocol-faithful: it *is* the propose-or-skip mechanic the
    grinding analysis already models.

Proposers are drawn i.i.d. Bernoulli(alpha) adversarial. That idealisation is
Alpturer & Weinberg's (their footnote 9, justified by most validators holding
maximum effective balance) and is adopted here for the same reason
`threat_model.md` §3.3 adopts it: it is the precedented assumption in this
literature, not a convenience.
"""

from dataclasses import dataclass, field

from web3 import Web3

from sim.calibration import K_DELAY_SLOTS, MISSED_SLOT_RATE


@dataclass
class Slot:
    """One consensus slot."""

    number: int
    adversarial: bool = False
    proposed: bool = True          # False == missed slot, or a withheld reveal
    mix: bytes = b"\x00" * 32      # RANDAO mix as of this slot
    # H(reveal) for this slot's proposer, kept whether or not it was applied.
    # An adversary holds this value for its own slots before deciding to use
    # it, and that is exactly what makes propose-or-skip a *choice*: the 2^J
    # candidate mixes in `candidate_mixes` are built from these.
    contribution: bytes = b"\x00" * 32


@dataclass
class Chain:
    """
    A sequence of slots carrying a RANDAO accumulator.

    Built lazily: `ensure(slot)` extends the chain as far as needed, so a
    caller can ask for the randomness k slots ahead of the block it is
    ordering without pre-generating the whole run.
    """

    rng: object                       # random.Random
    alpha: float = 0.0                # adversarial stake fraction
    missed_slot_rate: float = MISSED_SLOT_RATE
    genesis_mix: bytes = b"\x00" * 32
    slots: list[Slot] = field(default_factory=list)

    def __post_init__(self):
        if not self.slots:
            self.slots.append(Slot(number=0, mix=self.genesis_mix))

    # ─── Building ────────────────────────────────────────────────────────────

    def _reveal(self) -> bytes:
        """
        A proposer's RANDAO contribution.

        Real reveals are deterministic BLS signatures over (epoch, domain), so
        they are unpredictable only to someone without that validator's key --
        which is exactly why an adversary can precompute its *own* future
        contributions but not an honest proposer's. Modelled as a fresh random
        draw; what matters downstream is only that the adversary knows its own
        and not others', which the adversary implementations enforce.
        """
        return self.rng.getrandbits(256).to_bytes(32, "big")

    def _extend_one(self) -> Slot:
        prev = self.slots[-1]
        number = prev.number + 1
        adversarial = self.rng.random() < self.alpha
        proposed = self.rng.random() >= self.missed_slot_rate

        contribution = Web3.keccak(self._reveal())
        if proposed:
            mix = bytes(a ^ b for a, b in zip(prev.mix, contribution))
        else:
            # Missed slot: the mix simply does not advance.
            mix = prev.mix

        slot = Slot(number=number, adversarial=adversarial,
                    proposed=proposed, mix=mix, contribution=contribution)
        self.slots.append(slot)
        return slot

    def ensure(self, slot_number: int) -> None:
        """Extend the chain so that `slot_number` exists."""
        while self.slots[-1].number < slot_number:
            self._extend_one()

    # ─── Reading ─────────────────────────────────────────────────────────────

    def at(self, slot_number: int) -> Slot:
        self.ensure(slot_number)
        return self.slots[slot_number]

    def randomness_for(self, block_slot: int, k: int = K_DELAY_SLOTS) -> bytes:
        """
        The RANDAO mix DCO uses to order a block proposed at `block_slot`.

        The target is slot `block_slot + k`. Under `mix_unchanged` a missed
        target slot contributes nothing, so the mix at that slot is simply the
        last revealed value -- which the accumulator above already encodes, so
        no walk is needed here (unlike the on-chain case, where the walk exists
        to map slots back to execution-layer block numbers).
        """
        return self.at(block_slot + k).mix

    def adversarial_run_ending_at(self, slot_number: int) -> int:
        """
        J -- the length of the adversary's contiguous run of controlled slots
        ending exactly at `slot_number`.

        This is the quantity `threat_model.md` §3.3 bounds with
        `P[J >= j] = alpha^j`, and the one the grinding adversary uses to
        decide how many candidate mixes it can precompute (2^J).

        It is a *suffix* run for a reason worth remembering: the adversary can
        only precompute candidates for slots where every later contribution is
        already public, which is exactly a run of its own slots ending at the
        randomness slot.
        """
        self.ensure(slot_number)
        j = 0
        s = slot_number
        while s >= 0 and self.slots[s].adversarial:
            j += 1
            s -= 1
        return j


    def candidate_mixes(self, target_slot: int,
                        max_run: int = K_DELAY_SLOTS) -> list[bytes]:
        """
        Every value of R the adversary could force at `target_slot`.

        This is the `2^J` of `threat_model.md` §3.3, constructed rather than
        assumed. The adversary controls a contiguous run of `J` slots ending at
        the target; for each it may reveal or withhold, and withholding leaves
        the mix unadvanced. So the reachable set is

            { R_base XOR (XOR of any subset of the run's contributions) }

        a **coset** of the span of its own J contributions -- not `2^J` fresh
        uniform draws. §3.3 is careful about that distinction because the union
        bound it proves has to hold for any dependence structure. Whether the
        dependence actually bites is an empirical question, and A5 answers it.

        `max_run` caps J at k for a reason: the adversary can only grind a slot
        whose choice is still open *after* block N's contents are fixed, and
        that is the k slots between N and N+k. A longer run of its own slots
        reaching further back was already spent before it knew what it would
        want. The returned list always contains the mix that actually happened.
        """
        j = min(self.adversarial_run_ending_at(target_slot), max_run)
        if j <= 0:
            return [self.at(target_slot).mix]

        base = self.at(target_slot - j).mix if target_slot - j >= 0 \
            else self.genesis_mix
        contributions = [self.at(s).contribution
                         for s in range(target_slot - j + 1, target_slot + 1)]

        candidates = [base]
        for contribution in contributions:
            candidates += [bytes(a ^ b for a, b in zip(c, contribution))
                           for c in candidates]
        return candidates


def slots_spanned(n_blocks: int, missed_rate: float = MISSED_SLOT_RATE) -> float:
    """Expected slots spanned by `n_blocks` consecutive blocks. Diagnostics only."""
    return n_blocks / (1.0 - missed_rate)
