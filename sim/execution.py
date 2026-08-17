"""
execution.py — The simulator's execution layer: pools, accounts, and what a
transaction does when it lands.

Scope is deliberately narrow (`paper/simulation_design.md` §4, rows X1-X3): no
EVM, no multi-hop routing, no ERC-20 exotica. A transaction is a single-pool
exact-input swap carrying a minimum-output bound. That is the whole model, and
it is enough for every adversary in the ladder.

The pool arithmetic is NOT reimplemented
----------------------------------------
`cpmm_amount_out` and `apply_swap` come from `dco/detection/pool_state.py` --
the same functions the empirical pipeline uses, already covered by
`tests/test_slippage.py` and already validated against the chain per-detection
via the `sim_error`/`trusted` mechanism in `dco/detection/slippage.py`.

This matters beyond saving work. It means a disagreement between the simulator
and the backtest cannot be an artifact of two different AMM implementations,
which removes an entire class of explanation when the §6 validation gate is
run. `simulation_design.md` §3.2 states this as part of the validation
argument, so it should stay true: **do not fork this arithmetic.**

Why `min_amount_out` is a first-class field
-------------------------------------------
It is the one thing the historical pipeline structurally cannot see. Slippage
tolerance lives in transaction calldata and no log carries it, which is why
`paper/metrics.md` §5.2 can only bound ordinary-user reverts at <=16.7% rather
than measure them. Here it is an input, so reverts are exact.

It is also what makes Alpos et al.'s Theorem 11 expressible at all: that attack
is *defined* by choosing asymmetric slippage bounds so unfavourable orderings
revert cheaply and favourable ones execute. Without this field, the paper's
stated baseline vulnerability could not be simulated.
"""

from dataclasses import dataclass, field

from dco.detection.pool_state import apply_swap, cpmm_amount_out  # noqa: F401
from sim.calibration import V2_FEE_DEN, V2_FEE_NUM, V3_FEE_DEN


@dataclass
class Pool:
    """
    A constant-product pool.

    V3 is represented the same way the empirical pipeline represents it: as a
    constant-product curve over the *virtual* reserves implied by active
    liquidity. Exact inside one tick range, approximate across a boundary --
    the same approximation `pool_state.py` makes and validates.
    """

    pool_id: str
    r0: int
    r1: int
    fee_num: int = V2_FEE_NUM
    fee_den: int = V2_FEE_DEN
    version: str = "v2"

    def state(self) -> dict:
        """The dict shape `pool_state.apply_swap` expects."""
        return {"r0": self.r0, "r1": self.r1,
                "fee_num": self.fee_num, "fee_den": self.fee_den,
                "version": self.version}

    def quote(self, direction: str, amount_in: int) -> int:
        """Output for a swap, without applying it."""
        if direction == "0to1":
            return cpmm_amount_out(amount_in, self.r0, self.r1,
                                   self.fee_num, self.fee_den)
        return cpmm_amount_out(amount_in, self.r1, self.r0,
                               self.fee_num, self.fee_den)

    def apply(self, direction: str, amount_in: int) -> int:
        """Apply a swap, mutating reserves. Returns the output amount."""
        new, out = apply_swap(self.state(), direction, amount_in)
        self.r0, self.r1 = new["r0"], new["r1"]
        return out

    def price(self) -> float:
        """Price of token0 in units of token1. For arbitrageurs and diagnostics."""
        return self.r1 / self.r0 if self.r0 else 0.0

    def clone(self) -> "Pool":
        return Pool(self.pool_id, self.r0, self.r1,
                    self.fee_num, self.fee_den, self.version)


def v3_pool(pool_id: str, r0: int, r1: int, fee_tier: int = 3000) -> Pool:
    """A V3 pool with the given fee tier, in hundredths of a bip."""
    return Pool(pool_id, r0, r1, fee_num=fee_tier, fee_den=V3_FEE_DEN,
                version="v3")


@dataclass
class Tx:
    """
    One simulated transaction.

    `tx_hash` is 32 bytes and is what DCO's ordering key is derived from. It is
    drawn independently of content (`sim/rng.random_hash`) because the
    hash-grinding adversary works by choosing it.

    `agent_id` and `role` are ground truth -- who sent this and what it is for.
    Nothing in the ordering or execution path may read them; they exist so that
    metrics need no attribution, which is the whole reason simulated profit is
    exact where the historical profit formula was not
    (`detector_validation.md` Finding 8).
    """

    tx_hash: bytes
    sender: str
    nonce: int
    pool_id: str              # "" == not a swap; see `is_swap`
    direction: str            # "0to1" | "1to0"
    amount_in: int
    min_amount_out: int = 0
    # Hash of a transaction that must have executed SUCCESSFULLY earlier in
    # this block, or this one reverts. A minimal stand-in for a token-balance
    # dependency, which is the only balance constraint the attacks here create:
    # a sandwich's backrun sells what its frontrun bought, so a backrun ordered
    # first holds nothing to sell.
    #
    # `paper/metrics.md` §5.1 relies on exactly this being true -- it calls such
    # a backrun one that "provably cannot execute", deducible from the
    # permutation alone with no execution needed. Without modelling it, a
    # displaced backrun would trade phantom tokens and move the price, which
    # understated the victim-slippage reduction by ~12 points.
    requires: bytes | None = None
    # Transactions sharing a non-empty group are MUTUALLY EXCLUSIVE: at most one
    # of them executes per block, and the rest revert on gas. This is what makes
    # candidate flooding (A2) a coherent strategy rather than a self-inflicted
    # wound. An attacker submitting w backrun candidates has bought the tokens
    # *once*, so exactly one candidate can sell them; without this, w candidates
    # would each sell the full position and the simulated attacker would extract
    # w times what it actually could.
    #
    # Real bots implement this with a shared contract flag, a shared capital
    # pool, or same-nonce alternatives. `requires` is the orthogonal constraint
    # (must follow a specific transaction); a backrun candidate carries both.
    exclusive_group: str = ""
    # As `requires`, but satisfied by ANY successful member of the named
    # exclusive group. A flooder submitting several frontruns does not know
    # which one the ordering will let through, and its backruns spend whatever
    # that one bought -- so naming a specific hash would make two-sided
    # flooding fail for the wrong reason.
    requires_group: str = ""
    # Transactions sharing a non-empty atomic group execute ALL-OR-NOTHING:
    # if any one of them would revert, every one of them reverts. This is Pi^3's
    # chunking guarantee -- their §4.2, "The execution of transactions explained
    # above guarantees atomicity: all chunks are executed or no chunk is
    # executed" -- and it is not the same constraint as `exclusive_group`, which
    # lets at most one member through. Empty by default, so every path that
    # existed before chunking is bit-identical.
    #
    # Enforced by `execute_block_atomic`, not by `execute_block`, because it
    # needs a lookahead that a single sequential pass structurally cannot have.
    atomic_group: str = ""
    gas_eth: float = 0.0
    agent_id: str = ""
    role: str = "honest"      # honest | frontrun | victim | backrun | arb | candidate | filler

    # Filled in by `execute_block`.
    amount_out: int = 0
    reverted: bool = False
    position: int = -1

    def key(self) -> str:
        return self.tx_hash.hex()

    @property
    def is_swap(self) -> bool:
        """
        False for the non-swap majority of a block.

        Measured: only **5.3%** of mainnet transactions in the evaluation range
        emit a Uniswap V2/V3 Swap event (`measure_swap_density.py`). The rest
        are transfers, approvals, NFT activity and everything else. They are
        modelled because they are most of `n` -- and `n` is the denominator of
        the `w/n` multi-candidate bound, which `threat_model.md` §3.1 is
        explicit must count *every* transaction in the block, not the
        DEX-relevant subset. Getting that wrong once already made the attack
        look an order of magnitude easier than it is.

        They also carry nonces, so they contribute the multi-transaction sender
        chains the constrained topological sort has to respect.
        """
        return bool(self.pool_id)


@dataclass
class BlockResult:
    """Outcome of executing one ordering of one block."""

    txs: list[Tx]
    reverted: list[Tx] = field(default_factory=list)
    nonce_violations: list[tuple[str, int, int]] = field(default_factory=list)
    gas_spent_eth: float = 0.0

    @property
    def n_reverted(self) -> int:
        return len(self.reverted)

    @property
    def nonce_order_preserved(self) -> bool:
        return not self.nonce_violations


def check_nonce_order(order: list[Tx]) -> list[tuple[str, int, int]]:
    """
    Nonce-order violations in a proposed ordering.

    Returns (sender, expected_nonce, found_nonce) per violation. A real chain
    would reject such a block outright; here it is *reported* rather than
    raised, because producing one is the expected behaviour of the MEVade-style
    policy (`simulation_design.md` §3.4) and therefore a result to measure, not
    a crash to avoid.
    """
    last: dict[str, int] = {}
    violations = []
    for tx in order:
        prev = last.get(tx.sender)
        if prev is not None and tx.nonce <= prev:
            violations.append((tx.sender, prev + 1, tx.nonce))
        last[tx.sender] = tx.nonce
    return violations


def execute_block_atomic(order: list[Tx], pools: dict[str, Pool]) -> BlockResult:
    """
    `execute_block`, plus Pi^3's all-or-nothing guarantee over atomic groups.

    Their §4.2 describes chunk execution in two stages, and the reason is
    structural rather than stylistic: whether chunk 7 of a transaction succeeds
    depends on the pool state left by everything ordered before it, so "do all
    of these succeed?" cannot be answered by the sequential pass that is busy
    answering it. So this runs the block twice --

      1. on a **clone**, to find which atomic groups contain a revert;
      2. on the real pools, with every member of those groups voided.

    -- which is the same shape as their stage-1/stage-2 split. A voided chunk
    still burns gas, exactly as a reverted one does: the asymmetry that makes
    Theorem 11 work is not suspended just because the failure came from a
    sibling.

    Blocks with no atomic groups take one pass and are bit-identical to
    `execute_block`, so nothing that predates chunking pays for this.
    """
    grouped = {tx.atomic_group for tx in order if tx.atomic_group}
    if not grouped:
        return execute_block(order, pools)

    probe = execute_block(
        [Tx(**{**t.__dict__, "amount_out": 0, "reverted": False,
               "position": -1}) for t in order],
        clone_pools(pools),
    )
    doomed = {t.atomic_group for t in probe.reverted if t.atomic_group}
    void = {t.tx_hash for t in order if t.atomic_group in doomed}
    return execute_block(order, pools, void=void)


def execute_block(order: list[Tx], pools: dict[str, Pool],
                  void: set[bytes] | None = None) -> BlockResult:
    """
    Execute `order` against `pools`, mutating pool reserves in place.

    Semantics, and each is load-bearing for some claim:

      * **Exact-input swap.** Each transaction spends the amount it carries.
        This is the same "replay as executed" assumption the empirical pipeline
        makes (`pool_state.simulate_sequence`). An adaptive attacker would
        resize its legs -- and that is exactly what the adversary ladder does
        explicitly, rather than being smuggled in here.

      * **Revert on min_amount_out.** State is unchanged, but **gas is still
        charged**. Cheap failure is the entire mechanism behind Theorem 11:
        the attacker sets bounds so bad orderings cost only gas.

      * **Reverts do not move the price.** A reverted swap leaves reserves
        untouched, so a later transaction in the same block sees the pre-revert
        state -- which is what makes ordering matter in the first place.

      * **At most one member of an exclusive group executes.** The attacker's
        capital is spent once however many candidates it submitted. Claimed on
        success only: a candidate that reverted spent nothing and does not
        block its siblings.

    Callers wanting a counterfactual ordering must pass cloned pools; this
    function does not snapshot for them.
    """
    result = BlockResult(txs=order)
    result.nonce_violations = check_nonce_order(order)
    succeeded: set[bytes] = set()
    claimed_groups: set[str] = set()

    for position, tx in enumerate(order):
        tx.position = position

        # Non-swap transactions occupy a position and burn gas but touch no
        # pool, so ordering cannot make them fail. They are ~95% of a block.
        if not tx.is_swap:
            tx.reverted = False
            tx.amount_out = 0
            succeeded.add(tx.tx_hash)
            result.gas_spent_eth += tx.gas_eth
            continue

        # Unmet dependency: the transaction this one spends the output of has
        # not executed yet, so there is nothing to spend. A sibling candidate
        # having already claimed the group is the same failure for the same
        # reason -- the position was sold once and is gone.
        unmet = tx.requires is not None and tx.requires not in succeeded
        if tx.requires_group and tx.requires_group not in claimed_groups:
            unmet = True
        taken = bool(tx.exclusive_group) and tx.exclusive_group in claimed_groups
        # Voided by a sibling's failure under Pi^3 atomicity. Gas is still
        # burned -- see `execute_block_atomic`.
        voided = void is not None and tx.tx_hash in void
        if unmet or taken or voided:
            tx.reverted = True
            tx.amount_out = 0
            result.reverted.append(tx)
            result.gas_spent_eth += tx.gas_eth
            continue

        pool = pools[tx.pool_id]
        quoted = pool.quote(tx.direction, tx.amount_in)
        if quoted < tx.min_amount_out:
            tx.reverted = True
            tx.amount_out = 0
            result.reverted.append(tx)
        else:
            tx.reverted = False
            tx.amount_out = pool.apply(tx.direction, tx.amount_in)
            succeeded.add(tx.tx_hash)
            if tx.exclusive_group:
                claimed_groups.add(tx.exclusive_group)

        # Gas is charged either way -- that asymmetry is the point.
        result.gas_spent_eth += tx.gas_eth

    return result


def clone_pools(pools: dict[str, Pool]) -> dict[str, Pool]:
    """Independent copies, for running a counterfactual ordering."""
    return {pid: p.clone() for pid, p in pools.items()}
