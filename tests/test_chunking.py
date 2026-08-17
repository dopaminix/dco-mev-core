"""
Tests for the chunking measurement (D4).

Two of these are controls on the criterion; the third pins the finding, which
is the one that changes `paper_outline.md` §9.2 and so must not be allowed to
rot silently.
"""

import pytest

from sim.execution import Pool, Tx, execute_block, execute_block_atomic
from simulations.measure_chunking import THETAS, favourable_shares, measure


def _tx(h: bytes, sender: str, nonce: int, **kw) -> Tx:
    return Tx(tx_hash=h, sender=sender, nonce=nonce, pool_id="p0",
              direction="0to1", amount_in=10**18, gas_eth=0.001, **kw)


# ─── The criterion ───────────────────────────────────────────────────────────

def test_criterion_reduces_to_fvb_at_m_equals_one():
    """
    At m=1 both shares are 0 or 1, so every theta is the same event: f < v < b.
    Without this the m>1 columns are not the same quantity as the 1/6 baseline
    and the whole sweep is unreadable.
    """
    f, v, b = b"\x01" * 32, b"\x02" * 32, b"\x03" * 32
    favourable = {f.hex(): 0, v.hex(): 1, b.hex(): 2}
    assert favourable_shares(favourable, f, v, b, 1) == (1.0, 1.0)

    reversed_ = {b.hex(): 0, v.hex(): 1, f.hex(): 2}
    assert favourable_shares(reversed_, f, v, b, 1) == (0.0, 0.0)


def test_missing_legs_are_skipped_not_counted_as_failures():
    f, v, b = b"\x01" * 32, b"\x02" * 32, b"\x03" * 32
    assert favourable_shares({f.hex(): 0, v.hex(): 1}, f, v, b, 1) is None


# ─── Atomicity ───────────────────────────────────────────────────────────────

def test_atomic_group_is_all_or_nothing():
    """
    Pi^3 §4.2: "all chunks are executed or no chunk is executed." One chunk
    that cannot meet its bound must take its siblings down with it.
    """
    pools = {"p0": Pool("p0", 10**23, 10**23)}
    good = _tx(b"\x01" * 32, "a", 0, atomic_group="g")
    doomed = _tx(b"\x02" * 32, "a", 1, atomic_group="g",
                 min_amount_out=10**30)          # unmeetable
    result = execute_block_atomic([good, doomed], pools)
    assert all(t.reverted for t in result.txs), "atomicity not enforced"
    assert result.gas_spent_eth == pytest.approx(0.002), "voided chunks skip gas"


def test_execution_without_atomic_groups_is_unchanged():
    """The pre-chunking path must be bit-identical, or 378 tests are lying."""
    def run(fn):
        pools = {"p0": Pool("p0", 10**23, 10**23)}
        txs = [_tx(bytes([i + 1]) * 32, f"s{i}", 0) for i in range(6)]
        r = fn(txs, pools)
        return [t.amount_out for t in r.txs], r.gas_spent_eth

    assert run(execute_block) == run(execute_block_atomic)


# ─── The finding ─────────────────────────────────────────────────────────────

def test_nonce_constraint_blunts_chunking():
    """
    **The D4 result.** Chunking collapses the probability of a strongly
    favourable ordering under an unconstrained permutation, and does not under
    a nonce-constrained one.

    The mechanism: a user splitting one trade into m pieces in an account model
    must use m consecutive nonces from one sender, and DCO's constrained
    topological sort keeps a sender's transactions in relative order. So the
    three chunk-blocks stay internally coherent instead of being scattered, and
    the favourable orderings chunking is supposed to destroy survive.

    Pi^3 is a UTXO construction and never pays this, which is exactly why its
    chunking works and why `paper_outline.md` §9.2 cannot offer the same
    extension for DCO without qualification.

    Small n here -- this is a regression guard on the direction, not the
    measurement. The numbers live in `data/chunking.json`.
    """
    m = 10
    pi3 = measure("pi3", m, n_blocks=60, seed=29)
    dco = measure("dco", m, n_blocks=60, seed=29)

    strong = str(0.9)
    assert pi3["rates"][strong] < dco["rates"][strong], (
        f"expected the nonce constraint to preserve strongly favourable "
        f"orderings: pi3={pi3['rates'][strong]}, dco={dco['rates'][strong]}"
    )
    assert pi3["rates"][strong] < 0.02, (
        f"chunking should crush strong orderings under a free permutation, "
        f"got {pi3['rates'][strong]}")


def test_chunking_costs_the_user_m_times_the_gas():
    """Axis B8, end to end rather than on a synthetic transaction."""
    one = measure("dco", 1, n_blocks=40, seed=29)
    five = measure("dco", 5, n_blocks=40, seed=29)
    assert five["user_gas_eth"] / one["user_gas_eth"] == pytest.approx(5.0, abs=0.05)


# ─── Ground-truth PnL under chunking (item 34) ───────────────────────────────
#
# D4 recorded chunked PnL as an open scope boundary: `_attacker_pnl` resolves
# legs by hash, chunking rewrites every hash, and a chunked run would have
# reported ZERO ATTACKS rather than failing. `_attacker_pnl_chunked` resolves
# through the chunk expansion instead, which atomicity makes well defined.


def test_chunked_pnl_reduces_exactly_to_the_validated_path_at_m1():
    """
    The reduction that licenses the whole measurement. At m=1 the chunk
    expansion is the transaction's own key, so the two functions must agree
    **exactly** -- not approximately. A variant that only nearly reduces is one
    whose disagreements at m>1 cannot be attributed.

    Measured over a real run: 60 of 60 attacks agree on all four components.
    """
    from sim.agents.adversary import NaiveSandwicher
    from sim.metrics import _attacker_pnl, _attacker_pnl_chunked
    from sim.rng import Rngs
    from sim.world import World, WorldConfig

    world = World(WorldConfig(seed=29, n_blocks=40, policy="dco",
                              transform="identity", chunk_m=1))
    adversary = NaiveSandwicher(rng=Rngs(29).for_("adversary"))
    world.run(adversary)

    by_height = {r.height: r for r in world.records}
    compared = 0
    for attack in adversary.attacks:
        record = by_height.get(attack.height)
        if record is None:
            continue
        key = (attack.height, attack.pool_id)
        closing = world.closing_pools.get(key)
        unwind = world.unwind_pools.get(key)
        assert (_attacker_pnl(attack, record, closing, unwind)
                == _attacker_pnl_chunked(attack, record, 1, closing, unwind))
        compared += 1
    assert compared > 20


def test_chunked_pnl_resolves_every_attack_rather_than_silently_none():
    """
    The failure this exists to prevent. Before the chunk-aware resolution a
    chunked run reported zero attacks and no error, so the metric would have
    looked like a perfect defence.
    """
    from sim.agents.adversary import NaiveSandwicher
    from sim.metrics import chunked_attacker_pnl
    from sim.rng import Rngs
    from sim.world import World, WorldConfig

    world = World(WorldConfig(seed=29, n_blocks=40, policy="dco",
                              transform="chunk", chunk_m=5))
    adversary = NaiveSandwicher(rng=Rngs(29).for_("adversary"))
    world.run(adversary)

    pnl = chunked_attacker_pnl(world, adversary, 5)
    assert pnl["attacks"] > 20
    assert pnl["retained_at_unwind"] > 0


def test_chunked_pnl_conserves_spend_across_m():
    """
    Chunking splits the same trade, so the attacker's total input must not
    depend on m. If it did, `retained` would not be comparable across the
    sweep and the m columns would be measuring different attackers.
    """
    from sim.agents.adversary import NaiveSandwicher
    from sim.metrics import _attacker_pnl_chunked
    from sim.rng import Rngs
    from sim.world import World, WorldConfig

    spends = {}
    for m in (1, 5):
        world = World(WorldConfig(seed=29, n_blocks=30, policy="dco",
                                  transform="chunk" if m > 1 else "identity",
                                  chunk_m=m))
        adversary = NaiveSandwicher(rng=Rngs(29).for_("adversary"))
        world.run(adversary)
        by_height = {r.height: r for r in world.records}
        total = 0
        for attack in adversary.attacks:
            record = by_height.get(attack.height)
            if record is None:
                continue
            total += _attacker_pnl_chunked(attack, record, m)[0]
        spends[m] = total

    # Exact conservation is not available -- a chunk set is voided as a unit,
    # so a different m can change WHICH attacks execute at all. The bound is
    # that it cannot change the scale.
    assert 0.5 < spends[5] / spends[1] < 2.0
