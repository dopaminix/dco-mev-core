"""
world.py — Assembles chain, pools, agents and policy into a running simulation.

This is the driver the experiment scripts call. One `World` = one seeded run of
one configuration. Everything stochastic goes through `sim.rng.Rngs`, so a run
is fully reproducible from `(seed, config)` -- which `simulation_design.md` §7
requires, because a figure that cannot be regenerated does not go in the paper.

The one structural decision worth stating
-----------------------------------------
Each block is executed **twice**: once under the policy being evaluated, and
once under the baseline, from identical starting pool state via
`clone_pools`. Only the policy run's result is committed to the world.

That gives every block its own counterfactual, which is what makes victim harm
measurable without attribution -- the same trick `dco/detection/slippage.py`
uses on real data, where it compares the victim's realised output against what
it would have received had it traded alone. Attribution is the thing that
defeated the historical profit numbers (`detector_validation.md` Finding 8), so
the simulator avoids needing it at all rather than doing it better.
"""

from dataclasses import dataclass, field

from sim.agents.honest import arbitrage_swaps, honest_txs
from sim.calibration import (
    ATTACKER_GAS_PER_LEG_ETH,
    HONEST_GAS_ETH,
    K_DELAY_SLOTS,
    ARBITRAGE_THRESHOLD,
    HONEST_SWAP_SHARE,
    POOLS_TOUCHED_PER_BLOCK,
    V3_POOL_SHARE,
    BlockShapeSampler,
)
from sim.chain import Chain
from sim.execution import (
    BlockResult,
    Pool,
    Tx,
    clone_pools,
    execute_block,
    execute_block_atomic,
    v3_pool,
)
from sim.policies import REGISTRY
from sim.randomness import bind_source, candidate_set
from sim.rng import Rngs
from sim.transforms import REGISTRY as TRANSFORMS


@dataclass
class WorldConfig:
    """One experiment's parameters. Everything a figure depends on lives here."""

    seed: int = 0
    n_blocks: int = 100
    # A pool universe far larger than the ~16 touched per block, so that which
    # pools see traffic varies block to block the way it does on chain. Eight
    # pools meant every pool was hot every block, which is what produced the
    # 40% revert rate the density measurement diagnosed.
    n_pools: int = 120
    pools_touched_per_block: int = int(POOLS_TOUCHED_PER_BLOCK)
    swap_share: float = HONEST_SWAP_SHARE
    arbitrage_threshold: float = ARBITRAGE_THRESHOLD
    policy: str = "dco"
    # Transaction-set transform applied before ordering, to BOTH the policy and
    # the baseline counterfactual (`sim/transforms.py`). "identity" is every
    # experiment before Phase 4; "chunk" is the Pi^3-style split.
    transform: str = "identity"
    chunk_m: int = 1
    # Where R comes from, and therefore what the adversary may grind
    # (`sim/randomness.py`). None means "whatever this policy was designed
    # over" -- Gate 3. Set it explicitly only to occupy a deliberate cell of
    # the design space, e.g. DCO's ordering rule over MEVade's randomness.
    randomness_source: str | None = None
    k: int = K_DELAY_SLOTS
    alpha: float = 0.0                    # adversarial stake fraction
    slippage_tolerance: float = 0.005     # SWEPT, never treated as a default
    max_txs_per_block: int = 1100   # max observed on chain: 1006
    honest_gas_eth: float = HONEST_GAS_ETH
    attacker_gas_eth: float = ATTACKER_GAS_PER_LEG_ETH
    arbitrage: bool = True

    # Reserve scale. Absolute size is arbitrary because trades are sized as a
    # fraction of reserves; what matters is that it is large enough that
    # integer floor division in the CPMM does not bite.
    pool_reserve: int = 10**23


@dataclass
class BlockRecord:
    """Per-block ground truth. Everything metrics need, nothing they don't."""

    height: int
    slot: int
    n_txs: int
    randomness: bytes
    policy_result: BlockResult
    baseline_result: BlockResult
    adversarial_run: int = 0


@dataclass
class World:
    config: WorldConfig
    rngs: Rngs = field(init=False)
    chain: Chain = field(init=False)
    pools: dict[str, Pool] = field(init=False)
    reference_prices: dict[str, float] = field(init=False)
    records: list[BlockRecord] = field(default_factory=list)
    # Opening pool state, keyed (height, pool_id), for pools an attack targets.
    # `sim/metrics.py` needs the state before the frontrun to compute the
    # victim's counterfactual output, and it cannot be recovered afterwards
    # because the block has already been applied. Only attacked pools are
    # snapshotted -- one clone per attack rather than 120 per block.
    opening_pools: dict[tuple[int, str], Pool] = field(default_factory=dict)
    # The same pools after the block executed. A3 needs them: a Theorem-11
    # attacker whose backrun reverts is left holding inventory rather than
    # nothing, and what that inventory is worth is the `β` term of
    # `α/6 + β/3`. Valuing it against the closing pool prices the position at
    # what the victim's own trade did to it.
    closing_pools: dict[tuple[int, str], Pool] = field(default_factory=dict)
    #: The same pools `k` blocks later -- when the attacker first *learns* the
    #: ordering and can therefore act on it. An attacker left holding inventory
    #: cannot unwind at the closing price of the block that trapped it: under
    #: DCO it does not know it was trapped until block N+k, and the
    #: arbitrageurs have had k blocks to put the price back. Valuing `β` here
    #: instead of at the close is the difference between an upper bound and an
    #: estimate, and A3's headline moves a long way between them.
    unwind_pools: dict[tuple[int, str], Pool] = field(default_factory=dict)
    #: height -> pool ids an attack touched, so the closing snapshot is O(1) in
    #: the block rather than a scan of every attack so far.
    attacked_pools: dict[int, set[str]] = field(default_factory=dict)
    _shapes: BlockShapeSampler = field(init=False)
    _next_sender: int = 0

    def __post_init__(self):
        cfg = self.config
        self.rngs = Rngs(cfg.seed)
        self.chain = Chain(rng=self.rngs.for_("chain"), alpha=cfg.alpha)
        self._shapes = BlockShapeSampler()

        pool_rng = self.rngs.for_("pools")
        self.pools = {}
        for i in range(cfg.n_pools):
            pid = f"pool{i}"
            if pool_rng.random() < V3_POOL_SHARE:
                self.pools[pid] = v3_pool(pid, cfg.pool_reserve, cfg.pool_reserve)
            else:
                self.pools[pid] = Pool(pid, cfg.pool_reserve, cfg.pool_reserve)
        self.reference_prices = {pid: p.price() for pid, p in self.pools.items()}

    # ─── Block assembly ──────────────────────────────────────────────────────

    def build_block(self, height: int, adversary=None) -> list[Tx]:
        """
        The transaction *set* for one block, before ordering.

        Order of assembly matters: honest traffic first, then arbitrage, then
        the adversary -- because a sandwich attacker picks its victim out of
        traffic that already exists, which is exactly assumption A1 (the
        adversary observes the mempool in real time).
        """
        cfg = self.config
        pools = list(self.pools.values())

        shape = self._shapes.sample_capped(
            self.rngs.for_("shape"), cfg.max_txs_per_block
        )
        txs = honest_txs(
            self.rngs.for_("honest"),
            shape,
            pools,
            cfg.honest_gas_eth,
            cfg.slippage_tolerance,
            swap_share=cfg.swap_share,
            pools_touched=cfg.pools_touched_per_block,
            start_index=self._next_sender,
        )
        self._next_sender += len(shape)

        if cfg.arbitrage:
            arbs = arbitrage_swaps(
                self.rngs.for_("arb"), pools, self.reference_prices,
                cfg.honest_gas_eth, self._next_sender,
                threshold=cfg.arbitrage_threshold,
            )
            self._next_sender += len(pools)
            txs.extend(arbs)

        if adversary is not None:
            before = len(adversary.attacks)
            extra = adversary.act(self, txs, height)
            self._next_sender += len(extra)

            for attack in adversary.attacks[before:]:
                # **The attacker gets the position it paid for.** A sandwich
                # arrives as an atomic bundle through MEV-Boost with its legs
                # already adjacent to the victim, so the un-defended ordering
                # is f, v, b -- not "the attacker's transactions, somewhere".
                # Appending them instead put the frontrun *after* its victim,
                # which is not a sandwich at all; the baseline-intact assertion
                # in `sim/metrics.evaluate_attacks` is what caught it.
                #
                # This placement IS the baseline's defining property, and it is
                # what DCO takes away.
                self._splice_attack(txs, attack)

                key = (height, attack.pool_id)
                if key not in self.opening_pools:
                    self.opening_pools[key] = self.pools[attack.pool_id].clone()
                self.attacked_pools.setdefault(height, set()).add(attack.pool_id)

            # Anything the adversary emitted that is not part of a spliced
            # triplet -- flooding candidates, decoys -- simply joins the block.
            placed = {t.key() for a in adversary.attacks[before:]
                      for t in (a.frontrun, a.backrun)}
            txs.extend(t for t in extra if t.key() not in placed)

        return txs

    @staticmethod
    def _splice_attack(txs: list[Tx], attack) -> None:
        """Place the frontrun immediately before its victim, the backrun after."""
        victim_key = attack.victim.key()
        index = next(i for i, t in enumerate(txs) if t.key() == victim_key)
        txs.insert(index, attack.frontrun)
        txs.insert(index + 2, attack.backrun)

    # ─── Running ─────────────────────────────────────────────────────────────

    def run(self, adversary=None) -> list[BlockRecord]:
        """
        Advance `n_blocks`, recording ground truth for each.

        One block per slot. Missed slots still consume a slot number (the chain
        handles that) but the simulator proposes at every height -- modelling
        the *randomness* effect of a missed slot, which is what DCO depends on,
        rather than the liveness effect, which it does not.
        """
        cfg = self.config
        order_fn = REGISTRY[cfg.policy]
        transform_fn = TRANSFORMS[cfg.transform]
        source = bind_source(cfg.policy, cfg.randomness_source)

        for height in range(cfg.n_blocks):
            slot = height
            # The transform runs here, before anything reads the set: the
            # policy, the baseline counterfactual and the grinder must all see
            # the same transactions, or the comparison stops being like-for-like.
            txs = transform_fn(self.build_block(height, adversary), cfg.chunk_m)
            R = self.chain.randomness_for(slot, cfg.k)

            # A5. A validator adversary owning the run of slots ending at the
            # randomness slot may reveal or withhold at each, so it chooses R
            # from a reachable set instead of receiving it. Offered only to
            # adversaries that implement the hook, so every earlier rung is
            # untouched -- and the choice is made *here*, after the block's
            # contents are fixed, which is exactly the information order the
            # attack has on chain.
            # The candidate set is decided by the *randomness source*, not by
            # the adversary -- so pairing the RANDAO grinder with MEVade hands
            # it a singleton and it grinds nothing, by construction rather than
            # by our remembering not to (Gate 3, `sim/randomness.py`).
            grind = getattr(adversary, "choose_randomness", None)
            if grind is not None:
                R = grind(self, height, txs, R,
                          candidate_set(source, self.chain, slot + cfg.k, R,
                                        cfg.k, self.rngs.for_("grind")))

            # Counterfactual first, on a clone: what the baseline would do from
            # this same starting state.
            baseline_pools = clone_pools(self.pools)
            baseline_txs = [
                Tx(**{**t.__dict__, "amount_out": 0, "reverted": False,
                      "position": -1})
                for t in txs
            ]
            baseline_result = execute_block_atomic(
                REGISTRY["baseline"](baseline_txs, R), baseline_pools
            )

            # Then the policy under evaluation, against the real pools.
            policy_result = execute_block_atomic(
                order_fn(list(txs), R), self.pools)

            # Closing state of every pool an attack touched this block, for the
            # inventory valuation in `sim/metrics.py`. Taken after the policy
            # ordering executed, so it is the price the attacker would actually
            # face -- including whatever the victim did to it.
            for pool_id in self.attacked_pools.get(height, ()):
                self.closing_pools[(height, pool_id)] = self.pools[pool_id].clone()

            # ...and the same pools as of k blocks after the attack, which is
            # the first moment the attacker knows the ordering went against it
            # and can do anything about the position it is holding.
            trapped = height - cfg.k
            for pool_id in self.attacked_pools.get(trapped, ()):
                self.unwind_pools[(trapped, pool_id)] = self.pools[pool_id].clone()

            self.records.append(
                BlockRecord(
                    height=height,
                    slot=slot,
                    n_txs=len(txs),
                    randomness=R,
                    policy_result=policy_result,
                    baseline_result=baseline_result,
                    adversarial_run=self.chain.adversarial_run_ending_at(
                        slot + cfg.k
                    ),
                )
            )

        return self.records
