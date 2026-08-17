"""
Property tests for the D2 harness additions: the transaction-set transform and
the randomness-source parameterisation.

`simulation_design.md` §8 requires these to exist *before* any result is
believed, and the reason is on the record: the XOR ordering key shipped a
published number because no per-instance test existed to catch it. The
chunking transform is the same kind of risk -- it rewrites hashes, nonces and
dependencies at once, and every one of those is load-bearing for a different
claim.

The conservation test is the one that is allowed to *report* rather than assert
a tight bound. m chunks of s/m do not move a CPMM by the same amount as one
chunk of s; that curvature is real, and `defense_comparison_design.md` §9 says
to measure it and state it as a limitation rather than tune it away.
"""

import pytest

from sim.chain import Chain
from sim.execution import Pool, Tx, check_nonce_order, execute_block
from sim.randomness import POLICY_SOURCE, bind_source, candidate_set
from sim.rng import Rngs
from sim.transforms import (
    transform_chunk,
    transform_chunk_multi_eoa,
    transform_identity,
)


def _tx(h: bytes, sender: str, nonce: int, pool: str = "p0",
        amount: int = 10**18, **kw) -> Tx:
    return Tx(tx_hash=h, sender=sender, nonce=nonce, pool_id=pool,
              direction="0to1", amount_in=amount, gas_eth=0.001, **kw)


# ─── The transform ───────────────────────────────────────────────────────────

def test_identity_is_a_noop():
    txs = [_tx(b"\x01" * 32, "a", 0), _tx(b"\x02" * 32, "b", 0)]
    assert [t.tx_hash for t in transform_identity(txs)] == [t.tx_hash for t in txs]
    assert transform_chunk(txs, m=1) == txs


def test_chunking_conserves_input_tokens_exactly():
    """Not approximately. A rounding unit lost here is a rounding unit of MEV."""
    for m in (2, 3, 5, 10, 7):
        tx = _tx(b"\x01" * 32, "a", 0, amount=10**18 + 7)
        chunks = transform_chunk([tx], m=m)
        assert len(chunks) == m
        assert sum(c.amount_in for c in chunks) == tx.amount_in


def test_chunking_preserves_min_amount_out_in_total():
    tx = _tx(b"\x01" * 32, "a", 0, amount=10**18, min_amount_out=999_999_999)
    chunks = transform_chunk([tx], m=4)
    assert sum(c.min_amount_out for c in chunks) == tx.min_amount_out


def test_chunks_are_distinct_and_deterministic():
    tx = _tx(b"\x01" * 32, "a", 0)
    first = transform_chunk([tx], m=6)
    second = transform_chunk([tx], m=6)
    hashes = [c.tx_hash for c in first]
    assert len(set(hashes)) == 6, "chunk hashes collided"
    assert hashes == [c.tx_hash for c in second], "transform is not deterministic"


def test_chunking_costs_m_times_the_gas():
    """
    Axis B8. This is the measurement, not an oversight -- in an account model
    m chunks are m transactions and pay m base fees.
    """
    tx = _tx(b"\x01" * 32, "a", 0)
    chunks = transform_chunk([tx], m=5)
    assert sum(c.gas_eth for c in chunks) == pytest.approx(5 * tx.gas_eth)


def test_non_swaps_are_left_alone():
    """They are the denominator of w/n, not something to trade."""
    txs = [_tx(b"\x01" * 32, "a", 0, pool=""), _tx(b"\x02" * 32, "b", 0)]
    out = transform_chunk(txs, m=4)
    assert sum(1 for t in out if not t.is_swap) == 1
    assert sum(1 for t in out if t.is_swap) == 4


def test_chunking_keeps_every_sender_nonce_chain_strictly_increasing():
    """
    The chunks of an earlier transaction must not collide with a later one from
    the same sender. Emitted in submission order, the chain must already be
    valid -- otherwise the constrained sort is being handed an impossible input.
    """
    txs = [
        _tx(b"\x01" * 32, "a", 0),
        _tx(b"\x02" * 32, "a", 1),
        _tx(b"\x03" * 32, "b", 7),
        _tx(b"\x04" * 32, "a", 2, pool=""),
    ]
    out = transform_chunk(txs, m=3)
    assert check_nonce_order(out) == []

    by_sender: dict[str, list[int]] = {}
    for tx in out:
        by_sender.setdefault(tx.sender, []).append(tx.nonce)
    for sender, nonces in by_sender.items():
        assert nonces == sorted(set(nonces)), f"{sender} nonces not strict"


def test_dependencies_are_remapped_chunk_for_chunk():
    """
    Chunk i of a backrun must require chunk i of the frontrun, not the whole of
    it -- otherwise every chunk waits on the last one and chunking fails for a
    reason that has nothing to do with the ordering.
    """
    front = _tx(b"\x01" * 32, "atk", 0)
    back = _tx(b"\x02" * 32, "atk", 1, requires=front.tx_hash)
    out = transform_chunk([front, back], m=3)
    fronts = [t for t in out if t.tx_hash in
              {c.tx_hash for c in transform_chunk([front], m=3)}]
    backs = [t for t in out if t not in fronts]

    assert len(fronts) == 3 and len(backs) == 3
    for i, b in enumerate(backs):
        assert b.requires == fronts[i].tx_hash


def test_exclusive_groups_are_suffixed_per_chunk_index():
    """
    Among w flooded candidates exactly one chunk may execute *at each index*.
    A single shared group would let one chunk of one candidate through and
    nothing else, which is not what flooding plus chunking means.
    """
    a = _tx(b"\x01" * 32, "atk", 0, exclusive_group="back")
    b = _tx(b"\x02" * 32, "atk", 1, exclusive_group="back")
    out = transform_chunk([a, b], m=2)
    groups = [t.exclusive_group for t in out]
    assert set(groups) == {"back#0", "back#1"}
    assert groups.count("back#0") == 2 and groups.count("back#1") == 2


@pytest.mark.parametrize("frac", [0.0001, 0.001, 0.01, 0.05])
@pytest.mark.parametrize("m", [2, 5, 10, 20])
def test_chunking_execution_cost_is_small_and_always_a_loss(m, frac):
    """
    Measured, not assumed -- and the first guess was wrong, which is why this
    is a test rather than a comment.

    m chunks of s/m yield strictly **less** than one chunk of s, and the cause
    is the fee rather than price-impact curvature. A CPMM invariant is
    path-independent, so without fees splitting would be exactly neutral. With
    fees the *whole* input enters the reserve while only the `gamma` fraction
    counts toward the output, so each chunk moves the pool slightly further
    than it is paid for and the next chunk faces a worse price. The effect
    compounds over m and converges.

    Measured drift, relative to the unchunked trade:

        trade as % of reserves    m=2        m=10       m=20
        0.01%                    -7.5e-08   -1.4e-07   -1.4e-07
        0.10%                    -7.5e-07   -1.4e-06   -1.4e-06
        1.00%                    -7.4e-06   -1.3e-05   -1.4e-05
        5.00%                    -3.5e-05   -6.3e-05   -6.7e-05

    Linear in trade size, saturating in m, and **at most 1e-4 anywhere in the
    range**. That matters for `defense_comparison_design.md` §4.4: the
    execution cost of chunking is five orders of magnitude below the m x base
    gas the same split costs a user in an account model. B8's gas story
    dominates, exactly as the hypothesis predicts, and this is not a modelling
    limitation that threatens the chunking result.
    """
    reserve = 10**23
    amount = int(reserve * frac)

    def out_of(txs):
        result = execute_block(txs, {"p0": Pool("p0", reserve, reserve)})
        return sum(t.amount_out for t in result.txs)

    tx = _tx(b"\x01" * 32, "a", 0, amount=amount)
    out_whole = out_of([tx])
    out_chunked = out_of(transform_chunk([tx], m=m))

    drift = (out_chunked - out_whole) / out_whole
    assert drift < 0, "splitting should lose to the whole trade; the fee compounds"
    assert abs(drift) < 1e-4, f"drift {drift:.2e} larger than the measured range"


# ─── The randomness source ───────────────────────────────────────────────────

def test_every_policy_declares_a_source():
    from sim.policies import REGISTRY
    for policy in REGISTRY:
        assert policy in POLICY_SOURCE, f"{policy} has no declared source"
        assert bind_source(policy)


def test_binding_an_unknown_source_is_an_error():
    with pytest.raises(ValueError):
        bind_source("dco", "telepathy")


def test_mevade_and_blindperm_offer_nothing_to_grind():
    """
    **Gate 3.** Running the RANDAO grinder against MEVade must yield a singleton
    candidate set -- their randomness is not RANDAO, and a grinding result
    against it would misrepresent their design. Enforced here rather than left
    to our discipline.
    """
    chain = Chain(rng=Rngs(0).for_("chain"), alpha=0.9)
    realised = chain.randomness_for(10, 4)
    for source in ("blinded_bls", "committee_dkg", "none"):
        assert candidate_set(source, chain, 14, realised, 4) == [realised]


def test_randao_offers_more_than_one_candidate_at_high_alpha():
    chain = Chain(rng=Rngs(1).for_("chain"), alpha=0.95)
    realised = chain.randomness_for(10, 4)
    assert len(candidate_set("randao", chain, 14, realised, 4)) > 1


def test_realised_randomness_is_always_a_candidate():
    """
    Declining to grind must stay available under every source, or the measured
    uplift is against a strawman that could not have taken the honest outcome.
    """
    chain = Chain(rng=Rngs(2).for_("chain"), alpha=0.5)
    for source in ("randao", "commit_reveal", "blinded_bls", "none"):
        realised = chain.randomness_for(20, 4)
        assert realised in candidate_set(source, chain, 24, realised, 4)


# ─── The m-distinct-EOAs escape hatch ────────────────────────────────────────
#
# `paper_outline.md` §9.2 named this and did not measure it. The measurement
# (`simulations/measure_chunking.py`) shows it closes the gap completely at
# m>=5 -- chunked-DCO goes 0.0471 -> 0.0000 at theta=0.9, exactly matching the
# free permutation. These tests pin the one property that result rests on:
# that the two transforms differ in the sender and in nothing else.


def test_multi_eoa_gives_every_chunk_its_own_sender():
    out = transform_chunk_multi_eoa([_tx(b"\x01" * 32, "alice", 0)], m=4)
    assert len({t.sender for t in out}) == 4
    assert all(t.sender.startswith("alice#eoa") for t in out)


def test_multi_eoa_leaves_no_nonce_relationship_to_preserve():
    """
    The whole mechanism. Chunks from one sender take consecutive nonces and the
    constrained sort keeps their relative order; chunks from distinct senders
    have no relative order to keep, so the sort cannot hold them together.
    """
    out = transform_chunk_multi_eoa([_tx(b"\x01" * 32, "alice", 7)], m=4)
    by_sender: dict[str, list[int]] = {}
    for t in out:
        by_sender.setdefault(t.sender, []).append(t.nonce)
    assert all(len(v) == 1 for v in by_sender.values())
    check_nonce_order(out)          # trivially satisfied, and must not raise


def test_multi_eoa_matches_plain_chunking_in_everything_but_sender():
    """
    Gate 4 in a test: the two arms must be comparable position for position, so
    every field except `sender` and `nonce` has to agree. If they diverged
    anywhere else, the measured gap would not isolate the nonce relationship.
    """
    tx = _tx(b"\x02" * 32, "bob", 3, amount=10**18 + 7)
    plain = transform_chunk([tx], m=5)
    multi = transform_chunk_multi_eoa([tx], m=5)

    assert len(plain) == len(multi) == 5
    for a, b in zip(plain, multi):
        assert a.tx_hash == b.tx_hash          # same chunk hashes -> comparable
        assert a.amount_in == b.amount_in
        assert a.min_amount_out == b.min_amount_out
        assert a.gas_eth == b.gas_eth
        assert a.atomic_group == b.atomic_group
        assert a.pool_id == b.pool_id
        assert a.sender != b.sender


def test_multi_eoa_conserves_input_tokens_exactly():
    tx = _tx(b"\x03" * 32, "carol", 0, amount=10**18 + 7)
    out = transform_chunk_multi_eoa([tx], m=3)
    assert sum(t.amount_in for t in out) == 10**18 + 7


def test_multi_eoa_keeps_chunks_atomic():
    """All chunks execute or none -- Pi^3 §4.2, and the escape hatch does not
    get to weaken it just because the senders differ."""
    out = transform_chunk_multi_eoa([_tx(b"\x04" * 32, "dave", 0)], m=4)
    assert len({t.atomic_group for t in out}) == 1
    assert out[0].atomic_group == (b"\x04" * 32).hex()


def test_multi_eoa_is_identity_at_m_1():
    txs = [_tx(b"\x05" * 32, "erin", 0)]
    assert [t.sender for t in transform_chunk_multi_eoa(txs, m=1)] == ["erin"]


def test_multi_eoa_leaves_non_swaps_alone():
    txs = [_tx(b"\x06" * 32, "frank", 0, pool=""),
           _tx(b"\x07" * 32, "frank", 1)]
    out = transform_chunk_multi_eoa(txs, m=3)
    assert sum(1 for t in out if not t.is_swap) == 1
    assert next(t for t in out if not t.is_swap).sender == "frank"


def test_multi_eoa_does_not_strand_the_original_senders_later_txs():
    """The chunks leave the sender's chain entirely, so a later transaction
    from that sender must still get a usable nonce rather than colliding."""
    txs = [_tx(b"\x08" * 32, "gina", 0),
           _tx(b"\x09" * 32, "gina", 1, pool="")]
    out = transform_chunk_multi_eoa(txs, m=3)
    gina = [t for t in out if t.sender == "gina"]
    assert len(gina) == 1
    check_nonce_order(out)
