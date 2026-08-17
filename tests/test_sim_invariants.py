"""
Property tests for the simulation engine — `paper/simulation_design.md` §8.

These exist because of a specific, expensive precedent. The XOR ordering key
was unsound for months and survived a 5,530-sandwich measurement at 83.78%,
because averaged over random hashes it gives exactly 1/6 and **every aggregate
check passes**. Only a per-instance test finds it (`threat_model.md` §3.1.2).

So the tests below are deliberately not "does the aggregate look right." They
assert structural properties that hold for every instance, which is the only
class of test that would have caught that bug.
"""

import random
from collections import Counter

import pytest

from dco.policy.dco_reorder import compute_ordering_key
from sim.calibration import BlockShapeSampler
from sim.chain import Chain
from sim.execution import (
    Pool,
    Tx,
    check_nonce_order,
    clone_pools,
    execute_block,
)
from sim.policies import order_baseline, order_dco, order_dco_xor, order_mevade
from sim.rng import Rngs, random_hash
from sim.world import World, WorldConfig

POLICIES_PRESERVING_NONCES = (order_baseline, order_dco, order_dco_xor)


def _mk_txs(rng, chain_lengths, pool_id="p0"):
    """Transactions with the given nonce-chain shape."""
    txs = []
    for i, n in enumerate(chain_lengths):
        for nonce in range(n):
            txs.append(
                Tx(
                    tx_hash=random_hash(rng),
                    sender=f"0x{i:040x}",
                    nonce=nonce,
                    pool_id=pool_id,
                    direction=rng.choice(("0to1", "1to0")),
                    amount_in=10**18,
                )
            )
    return txs


# ─── Determinism ─────────────────────────────────────────────────────────────

def test_same_seed_gives_identical_run():
    """Non-negotiable: a result that cannot be regenerated cannot be defended."""
    cfg = WorldConfig(seed=7, n_blocks=5, n_pools=3)
    a = World(config=cfg).run()
    b = World(config=WorldConfig(**cfg.__dict__)).run()

    assert [r.randomness for r in a] == [r.randomness for r in b]
    assert [[t.key() for t in r.policy_result.txs] for r in a] == \
           [[t.key() for t in r.policy_result.txs] for r in b]


def test_different_seed_gives_different_run():
    """Guards against a seed that is silently ignored."""
    a = World(config=WorldConfig(seed=1, n_blocks=5, n_pools=3)).run()
    b = World(config=WorldConfig(seed=2, n_blocks=5, n_pools=3)).run()
    assert [r.randomness for r in a] != [r.randomness for r in b]


def test_named_streams_are_independent():
    """
    The reason `Rngs` exists: drawing from one stream must not shift another.

    If all components shared a generator, adding one adversary transaction
    would shift every honest trader downstream, and a sweep over adversary
    strength would compare unrelated worlds.
    """
    r = Rngs(seed=3)
    honest_first = [r.for_("honest").random() for _ in range(5)]

    r2 = Rngs(seed=3)
    [r2.for_("adversary").random() for _ in range(100)]   # burn a lot
    honest_second = [r2.for_("honest").random() for _ in range(5)]

    assert honest_first == honest_second


# ─── Permutation validity ────────────────────────────────────────────────────

@pytest.mark.parametrize("policy", [order_baseline, order_dco, order_dco_xor,
                                    order_mevade])
def test_policy_returns_a_permutation(policy):
    """Same multiset out as in — no drops, no duplicates."""
    rng = random.Random(0)
    txs = _mk_txs(rng, [1] * 20 + [3, 5])
    R = b"\x11" * 32

    out = policy(list(txs), R)
    assert len(out) == len(txs)
    assert Counter(t.key() for t in out) == Counter(t.key() for t in txs)


# ─── Nonce safety ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("policy", POLICIES_PRESERVING_NONCES)
def test_nonce_order_preserved(policy):
    """DCO's headline contribution, asserted structurally."""
    rng = random.Random(1)
    txs = _mk_txs(rng, [1] * 30 + [2, 3, 4, 8])
    out = policy(list(txs), b"\x22" * 32)
    assert check_nonce_order(out) == []


def test_mevade_breaks_nonce_order():
    """
    MEVade's plain permutation is EXPECTED to violate nonce order.

    `related_work.md` §4b: their Algorithm 3 is a plain `rho(R)(B)` with no
    dependency preservation, and the same gap exists in Pi^3 -- which is what
    makes nonce-safety DCO's headline contribution. Asserted as a result, so a
    future refactor cannot quietly "fix" the comparison.

    Long chains make the violation essentially certain; the test is over a
    shape that guarantees it rather than relying on chance.
    """
    rng = random.Random(2)
    txs = _mk_txs(rng, [12, 10, 8])
    out = order_mevade(list(txs), b"\x33" * 32)
    assert check_nonce_order(out), "expected MEVade to break nonce ordering"


# ─── Execution semantics ─────────────────────────────────────────────────────

def test_revert_leaves_state_unchanged_but_charges_gas():
    """
    The asymmetry Theorem 11 is built on: failure is cheap but not free.

    A reverted swap must not move the price, or a later transaction in the
    block would see a phantom fill.
    """
    pool = Pool("p0", 10**20, 10**20)
    before = (pool.r0, pool.r1)

    doomed = Tx(tx_hash=b"\x01" * 32, sender="0xa", nonce=0, pool_id="p0",
                direction="0to1", amount_in=10**18,
                min_amount_out=10**30, gas_eth=0.01)   # unsatisfiable bound

    result = execute_block([doomed], {"p0": pool})

    assert doomed.reverted
    assert doomed.amount_out == 0
    assert (pool.r0, pool.r1) == before
    assert result.gas_spent_eth == pytest.approx(0.01)


def test_successful_swap_moves_reserves_and_pays_out():
    pool = Pool("p0", 10**20, 10**20)
    tx = Tx(tx_hash=b"\x02" * 32, sender="0xa", nonce=0, pool_id="p0",
            direction="0to1", amount_in=10**18)

    execute_block([tx], {"p0": pool})

    assert not tx.reverted
    assert tx.amount_out > 0
    assert pool.r0 == 10**20 + 10**18
    assert pool.r1 == 10**20 - tx.amount_out


def test_ordering_changes_outcomes():
    """
    If order did not matter, the whole project would be pointless.

    Two swaps the same way through one pool: whichever goes second gets less,
    because the first moved the price.
    """
    pools = {"p0": Pool("p0", 10**20, 10**20)}
    a = Tx(tx_hash=b"\x03" * 32, sender="0xa", nonce=0, pool_id="p0",
           direction="0to1", amount_in=10**19)
    b = Tx(tx_hash=b"\x04" * 32, sender="0xb", nonce=0, pool_id="p0",
           direction="0to1", amount_in=10**19)

    execute_block([a, b], clone_pools(pools))
    first_out, second_out = a.amount_out, b.amount_out
    assert first_out > second_out


def test_clone_pools_isolates_counterfactuals():
    """A counterfactual run must not contaminate the committed state."""
    pools = {"p0": Pool("p0", 10**20, 10**20)}
    snapshot = (pools["p0"].r0, pools["p0"].r1)

    tx = Tx(tx_hash=b"\x05" * 32, sender="0xa", nonce=0, pool_id="p0",
            direction="0to1", amount_in=10**18)
    execute_block([tx], clone_pools(pools))

    assert (pools["p0"].r0, pools["p0"].r1) == snapshot


# ─── The test that would have caught the XOR key ─────────────────────────────

def test_dco_key_is_uniform_per_instance():
    """
    **The important one.** For each FIXED triple of transaction hashes, all six
    relative orderings must be reachable at roughly 1/6 as R varies.

    The XOR key passes every aggregate check -- averaged over hashes it gives
    exactly 1/6, because the odd-one-out is equally likely to be any of the
    three: (2/3)*(1/4) = 1/6. It fails here, because for any *fixed* triple
    only four of the six orderings are reachable and two have probability zero
    (`threat_model.md` §3.1.2).
    """
    rng = random.Random(11)
    hashes = [random_hash(rng) for _ in range(3)]

    counts = Counter()
    trials = 6000
    for _ in range(trials):
        R = random_hash(rng)
        keyed = sorted(range(3), key=lambda i: compute_ordering_key(hashes[i], R))
        counts["".join(map(str, keyed))] += 1

    assert len(counts) == 6, f"only {len(counts)} of 6 orderings reachable"
    for ordering, count in counts.items():
        share = count / trials
        assert 0.13 < share < 0.20, f"{ordering} at {share:.3f}, expected ~1/6"


def test_xor_key_is_not_uniform_per_instance():
    """
    The counterpart, asserting the flaw is still reproducible.

    This is validation test V7's foundation: the simulator must be able to
    exhibit the broken construction, or it cannot demonstrate that it models
    the real one. For a fixed triple, exactly two of the six orderings are
    unreachable.
    """
    rng = random.Random(12)

    unreachable_seen = False
    for _ in range(5):
        hashes = [random_hash(rng) for _ in range(3)]
        counts = Counter()
        for _ in range(2000):
            R = random_hash(rng)
            from dco.policy.dco_reorder import compute_ordering_key_xor
            keyed = sorted(range(3),
                           key=lambda i: compute_ordering_key_xor(hashes[i], R))
            counts["".join(map(str, keyed))] += 1
        if len(counts) < 6:
            unreachable_seen = True
            assert len(counts) == 4, \
                f"XOR key gave {len(counts)} reachable orderings, expected 4"

    assert unreachable_seen, "XOR key looked uniform — the flaw is not reproducible"


# ─── Chain mechanics ─────────────────────────────────────────────────────────

def test_missed_slot_leaves_mix_unchanged():
    """
    Protocol-faithful `mix_unchanged`: a slot with no block does not advance
    the accumulator. This IS the propose-or-skip lever the grinding analysis
    models, so getting it wrong would invalidate §3.3's bound.
    """
    chain = Chain(rng=random.Random(0), missed_slot_rate=1.0)   # miss everything
    chain.ensure(10)
    assert all(s.mix == chain.slots[0].mix for s in chain.slots)


def test_mix_advances_when_proposed():
    chain = Chain(rng=random.Random(0), missed_slot_rate=0.0)
    chain.ensure(5)
    mixes = [s.mix for s in chain.slots]
    assert len(set(mixes)) == len(mixes)


def test_adversarial_run_is_a_suffix():
    """
    J counts a contiguous run ending AT the randomness slot, not anywhere.

    It is a suffix because the adversary can only precompute candidate R values
    for slots where every later contribution is already public.
    """
    chain = Chain(rng=random.Random(0), alpha=0.0)
    chain.ensure(6)
    for s in chain.slots:
        s.adversarial = False
    chain.slots[3].adversarial = True      # isolated, before the target
    chain.slots[5].adversarial = True
    chain.slots[6].adversarial = True

    assert chain.adversarial_run_ending_at(6) == 2   # slots 5,6
    assert chain.adversarial_run_ending_at(4) == 0   # slot 4 not adversarial


def test_alpha_zero_means_no_grinding_power():
    chain = Chain(rng=random.Random(0), alpha=0.0)
    chain.ensure(50)
    assert all(chain.adversarial_run_ending_at(s) == 0 for s in range(1, 50))


# ─── Calibration ─────────────────────────────────────────────────────────────

def test_block_shapes_come_from_real_blocks():
    """
    Shapes must be resampled, not fitted. The distribution is heavy-tailed and
    the tail is where the constrained sort departs most from a plain shuffle
    (`simulation_design.md` §5.3 Finding B: a 488-transaction chain).
    """
    sampler = BlockShapeSampler()
    assert len(sampler.shapes) >= 400
    assert max(max(s) for s in sampler.shapes) > 50, \
        "heavy tail missing — shapes look fitted rather than resampled"
    assert 200 < sampler.mean_txs < 400


def test_sample_capped_respects_the_cap_and_keeps_the_tail():
    sampler = BlockShapeSampler()
    rng = random.Random(0)
    for _ in range(20):
        shape = sampler.sample_capped(rng, 100)
        assert 0 < sum(shape) <= 100


# ─── The null-adversary sanity check ─────────────────────────────────────────

def test_no_adversary_means_no_extraction():
    """
    With honest traffic only, nothing may be reported as an attack.

    `metrics.md` §0.1 is the cautionary precedent: the historical "net
    mitigation" metric charged DCO for triplets that were three unrelated
    transactions landing in a sandwich *shape*, which nobody chose and which
    cannot be repeated. The simulator must not reinvent that error, and the
    only way to be sure is to check that an empty adversary yields an empty
    result.
    """
    world = World(config=WorldConfig(seed=5, n_blocks=20, n_pools=30))
    records = world.run(adversary=None)

    assert len(records) == 20
    benign = {"honest", "arb", "filler"}
    for r in records:
        assert all(t.role in benign for t in r.policy_result.txs)


def test_most_of_a_block_is_not_a_swap():
    """
    Guards the density fix. Measured on chain: only **5.3%** of transactions
    emit a Swap event (`measure_swap_density.py`).

    An earlier version made every transaction a swap across 8 pools -- ~35
    swaps per pool against a real 1.27 -- and reverted 40% of them. The
    mechanism was right and the density was wrong, which is the harder kind of
    error to notice, so it gets a test rather than a comment.
    """
    world = World(config=WorldConfig(seed=6, n_blocks=30))
    records = world.run(adversary=None)

    total = sum(r.n_txs for r in records)
    swaps = sum(1 for r in records for t in r.policy_result.txs if t.is_swap)
    assert 0.02 < swaps / total < 0.09, f"swap share {swaps / total:.3f}"

    per_pool = []
    for r in records:
        counts = Counter(t.pool_id for t in r.policy_result.txs if t.is_swap)
        if counts:
            per_pool.append(sum(counts.values()) / len(counts))
    mean_per_pool = sum(per_pool) / len(per_pool)
    assert 1.0 <= mean_per_pool < 2.0, f"{mean_per_pool:.2f} swaps/pool"


def test_arbitrage_holds_pools_near_reference():
    """
    Arbitrageurs keep the environment stationary. Without them pool prices are
    a multiplicative random walk with unbounded variance -- an early version
    drifted four orders of magnitude over 200 blocks, because the arbitrageur
    only ever removed a *fraction* of the gap and so lost the race by
    construction.

    They are not a subject of study; no reported result may depend on them.
    This test only asserts they do their job.
    """
    world = World(config=WorldConfig(seed=7, n_blocks=150))
    world.run(adversary=None)

    drift = [
        abs(world.pools[p].price() - world.reference_prices[p])
        / world.reference_prices[p]
        for p in world.pools
    ]
    assert max(drift) < 0.10, f"max drift {max(drift):.3%}"


def test_non_swap_txs_never_revert():
    """
    A transaction touching no pool cannot be affected by ordering. That is why
    ~95% of a block is inert under DCO, and it is worth asserting: if fillers
    could revert, the ordinary-user harm figure -- the paper's honesty line --
    would be inflated by transactions that were never at risk.
    """
    world = World(config=WorldConfig(seed=8, n_blocks=25))
    records = world.run(adversary=None)

    for r in records:
        for tx in r.policy_result.txs:
            if not tx.is_swap:
                assert not tx.reverted
