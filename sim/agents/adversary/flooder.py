"""
flooder.py — A2, the multi-candidate flooding attacker.

The adversary `threat_model.md` §3.1 derives a bound for and explicitly does
**not** mitigate: rather than submit one backrun and hope the ordering favours
it, submit `w` of them from `w` distinct accounts so that one lands where it
pays. §0.4 records the decision to "quantify as a bounded, explicit limitation"
and report it plainly. This is the code that quantifies it.

Two mechanisms make flooding coherent, and both had to be built
---------------------------------------------------------------
Naively submitting w unconditional backruns does not attack anything -- it is
self-harm. A candidate that lands between the frontrun and the victim executes,
sells the position back, erases the price push and destroys the sandwich the
attacker just paid to set up. So a real flooder needs:

  1. **Slippage guards.** Each backrun candidate carries a `min_amount_out`
     that only the post-victim price clears, so candidates landing early revert
     on gas instead of unwinding the attack. Each frontrun candidate carries
     the mirror bound, clearing only at the pre-victim price. This is the same
     primitive Alpos et al.'s Theorem 11 turns into a full attack (A3), used
     here for the narrower job of making candidates conditional.

  2. **Exclusivity.** The attacker bought the position once, so exactly one
     backrun can sell it (`Tx.exclusive_group`). Without this the simulated
     attacker would extract w times what it could.

`guard=False` is kept switchable because measuring the self-harm is itself a
result -- it is why "flood the block" is not the free lunch the corollary in
§3.1 makes it sound.

What this is for
----------------
`sim/theory.py` derives the closed forms; the simulator's job is to check them
where they are silent -- under the *constrained* topological sort, on real
heavy-tailed block shapes, with real reverts. In particular §3.1's nonce note
predicts that candidates sharing one sender queue behind each other and cannot
independently compete, which makes `w` distinct accounts a requirement rather
than a convenience. `distinct_eoas=False` measures how much that costs.
"""

import random

from sim.agents.adversary.base import Attack
from sim.agents.adversary.sandwich import NaiveSandwicher
from sim.calibration import SAME_EOA_BOTH_LEGS
from sim.execution import Tx
from sim.rng import random_hash


class CandidateFlooder(NaiveSandwicher):
    """
    Sandwiches one victim per block with `w_frontrun` + `w_backrun` legs.

    At `w_frontrun=1, w_backrun=1, guard=False` it is A1 exactly, which is the
    regression check that the extra machinery costs the baseline nothing.

    Args:
        w_frontrun:    frontrun legs submitted, of which at most one executes
        w_backrun:     backrun candidates submitted, of which at most one earns
        guard:         set slippage bounds so a mistimed leg reverts rather
                       than unwinding the attack
        distinct_eoas: one account per candidate (what §3.1's bound requires),
                       or all candidates on one account (where the nonce
                       constraint makes them queue)
        guard_frac:    where between the two prices to set the bound; 0.5 is
                       the midpoint and nothing depends on the exact value
    """

    def __init__(self, rng: random.Random, attacker_id: str = "0xattacker",
                 gas_eth: float = 0.0083, attack_rate: float = 1.0,
                 same_eoa_rate: float = SAME_EOA_BOTH_LEGS,
                 min_victim_frac: float = 0.0,
                 respect_victim_tolerance: bool = True,
                 w_frontrun: int = 1, w_backrun: int = 1,
                 guard: bool = True, distinct_eoas: bool = True,
                 guard_frac: float = 0.5):
        super().__init__(rng=rng, attacker_id=attacker_id, gas_eth=gas_eth,
                         attack_rate=attack_rate, same_eoa_rate=same_eoa_rate,
                         min_victim_frac=min_victim_frac,
                         respect_victim_tolerance=respect_victim_tolerance)
        if w_frontrun < 1 or w_backrun < 1:
            raise ValueError("need at least one leg on each side")
        self.w_frontrun = w_frontrun
        self.w_backrun = w_backrun
        self.guard = guard
        self.distinct_eoas = distinct_eoas
        self.guard_frac = guard_frac
        self._candidate_counter = 0

    # ─── Guards ──────────────────────────────────────────────────────────────

    def _between(self, worse: int, better: int) -> int:
        """
        A bound clearing at `better` but not at `worse`.

        Returns 0 when the two do not separate -- a victim too small to move the
        price past integer resolution gives the attacker nothing to condition
        on, and an unsatisfiable bound would revert every leg and silently zero
        the attack rather than measuring it.
        """
        if not self.guard or better <= worse:
            return 0
        return worse + max(1, int((better - worse) * self.guard_frac))

    # ─── Leg construction ────────────────────────────────────────────────────

    def _candidate_sender(self, tag: str, index: int) -> tuple[str, int]:
        """
        Sender and nonce for candidate `index`.

        Distinct accounts leave candidates free to compete independently, which
        is the premise of `w/n`. Sharing one account puts them in a nonce chain,
        and the constrained sort will only ever consider the lowest unplaced
        one -- §3.1's "nonce-constraint side effect", never measured until now.
        """
        if self.distinct_eoas:
            self._candidate_counter += 1
            return f"{self.attacker_id}_{tag}{self._candidate_counter}", 0
        return f"{self.attacker_id}_{tag}pool", index

    def act(self, world, mempool: list[Tx], height: int) -> list[Tx]:
        if self.rng.random() >= self.attack_rate:
            return []

        victim = self.pick_victim(world, mempool)
        if victim is None:
            return []

        pool = world.pools[victim.pool_id]

        # Draw order matches `NaiveSandwicher.act` deliberately: senders first,
        # then size. The two adversaries then consume their stream identically
        # at w=1, so A1 and this attacker sandwich the *same victims with the
        # same legs* and a difference between them is the mechanism under test
        # rather than two unrelated worlds. That is the whole point of the
        # named-substream discipline in `sim/rng.py`, applied across adversaries
        # instead of within one.
        f_sender, f_nonce, b_sender, b_nonce, same_eoa = self._senders()

        # Sized so the victim still clears its own bound: a reverted victim
        # yields nothing to extract. Zero means this victim is unsandwichable
        # at its tolerance, and a rational bot spends no gas on it.
        f_amount = self._sized_frontrun(pool, victim)
        if f_amount <= 0:
            return []

        back_dir = "1to0" if victim.direction == "0to1" else "0to1"
        group = f"{self.attacker_id}:{height}"

        # The three pool states an adaptive attacker can price against, all
        # knowable when it submits: now, after its own frontrun, and after the
        # victim. What it cannot know is the ordering -- that is the point.
        after_victim = pool.clone()
        after_victim.apply(victim.direction, victim.amount_in)

        after_frontrun = pool.clone()
        expected_out = after_frontrun.apply(victim.direction, f_amount)
        back_in = max(1, expected_out)

        after_both = after_frontrun.clone()
        after_both.apply(victim.direction, victim.amount_in)

        # A frontrun is worth running only ahead of the victim, so bound it by a
        # price the victim's trade destroys. A backrun is worth running only
        # behind it, so bound it by a price only the victim's trade creates.
        f_bound = self._between(after_victim.quote(victim.direction, f_amount),
                                pool.quote(victim.direction, f_amount))
        b_bound = self._between(after_frontrun.quote(back_dir, back_in),
                                after_both.quote(back_dir, back_in))

        frontruns = []
        for i in range(self.w_frontrun):
            sender, nonce = ((f_sender, f_nonce) if i == 0
                             else self._candidate_sender("F", i))
            frontruns.append(Tx(
                tx_hash=random_hash(self.rng),
                sender=sender, nonce=nonce,
                pool_id=pool.pool_id, direction=victim.direction,
                amount_in=f_amount, min_amount_out=f_bound,
                exclusive_group=f"{group}:f",
                gas_eth=self.gas_eth,
                agent_id=self.attacker_id,
                role="frontrun" if i == 0 else "candidate",
            ))

        backruns = []
        for i in range(self.w_backrun):
            sender, nonce = ((b_sender, b_nonce) if i == 0
                             else self._candidate_sender("B", i))
            backruns.append(Tx(
                tx_hash=random_hash(self.rng),
                sender=sender, nonce=nonce,
                pool_id=pool.pool_id, direction=back_dir,
                amount_in=back_in, min_amount_out=b_bound,
                # A backrun sells what a frontrun bought, so it cannot execute
                # until one has. Pointed at the frontrun *group* rather than a
                # specific hash: with w_frontrun > 1 the attacker cannot know
                # which of its frontruns the ordering will admit, and only one
                # of them will (they are mutually exclusive).
                requires_group=f"{group}:f",
                exclusive_group=f"{group}:b",
                gas_eth=self.gas_eth,
                agent_id=self.attacker_id,
                role="backrun" if i == 0 else "candidate",
            ))

        self.attacks.append(Attack(
            height=height, pool_id=pool.pool_id,
            frontrun=frontruns[0], victim=victim, backrun=backruns[0],
            attacker_id=self.attacker_id, same_eoa=same_eoa,
            frontrun_candidates=frontruns[1:],
            backrun_candidates=backruns[1:],
            resolve_from_execution=True,
        ))
        return frontruns + backruns
