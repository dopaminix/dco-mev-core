"""
test_sandwich.py — the Tier-1 sandwich detector.

The detector is the ground truth for the whole empirical evaluation, so its
correctness is load-bearing for the paper (paper/detector_validation.md).
It has had two confirmed bugs, both found by external cross-checks rather
than by tests:

  Finding 1 — missing frontrun/victim same-direction condition, 6/36 (16.7%)
              of the pilot dataset were false positives
  Finding 5 — aggregator/settlement contracts misattributed as attackers,
              surfaced by CoW Protocol Settlement appearing as an "attacker"

Both have explicit regression tests below, marked REGRESSION.

No RPC: detect_sandwiches() takes an already-decoded swap list, and the
decoders take raw log dicts, so everything here is constructed in-process.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from dco.detection.sandwich import (  # noqa: E402
    ROUTERS,
    _decode_v2_swap,
    _decode_v3_swap,
    _log_data_bytes,
    _same_party,
    detect_sandwiches,
)

POOL = "0xaaaa000000000000000000000000000000000001"
POOL_B = "0xaaaa000000000000000000000000000000000002"
ATTACKER = "0xbbbb000000000000000000000000000000000001"
VICTIM = "0xcccc000000000000000000000000000000000001"
OTHER = "0xdddd000000000000000000000000000000000001"

UNI_V2_ROUTER = "0x7a250d5630b4cf539739df2c5dacb4c659f2488d"
COW_SETTLEMENT = "0x9008d19f58aabd9ed0d60971565aa8510560ab41"


# ─── Fixture builders ─────────────────────────────────────────────────────

def word(value: int) -> bytes:
    """Encode an int as one 32-byte EVM word (two's complement if negative)."""
    return (value & ((1 << 256) - 1)).to_bytes(32, "big")


def topic_addr(addr: str) -> bytes:
    """An address left-padded into a 32-byte topic."""
    return bytes(12) + bytes.fromhex(addr.removeprefix("0x"))


def v2_log(amount0_in, amount1_in, amount0_out, amount1_out, to, as_str=False):
    data = word(amount0_in) + word(amount1_in) + word(amount0_out) + word(amount1_out)
    return {
        "data": "0x" + data.hex() if as_str else data,
        "topics": [b"\x00" * 32, topic_addr(OTHER), topic_addr(to)],
        "address": POOL,
    }


def v3_log(amount0, amount1, recipient, as_str=False):
    data = word(amount0) + word(amount1) + word(0) + word(0) + word(0)
    return {
        "data": "0x" + data.hex() if as_str else data,
        "topics": [b"\x00" * 32, topic_addr(OTHER), topic_addr(recipient)],
        "address": POOL,
    }


def swap(tx_index, owner, direction, *, pool=POOL, tx_from=None, tx_to=None,
         amount_in=100, amount_out=90, log_index=0, tx_hash=None):
    """A decoded swap as get_swap_events_in_block() would emit it."""
    return {
        "tx_hash": tx_hash or f"0x{tx_index:064x}",
        "tx_index": tx_index,
        "log_index": log_index,
        "pool_address": pool,
        "version": "v3",
        "direction": direction,
        "amount_in": amount_in,
        "amount_out": amount_out,
        "to": owner,
        "tx_from": tx_from if tx_from is not None else owner,
        "tx_to": tx_to,
    }


# ─── Qin et al. Heuristic 4: party identity ───────────────────────────────

BOT = "0xeeee000000000000000000000000000000000001"
EOA_A = "0xf00d000000000000000000000000000000000001"
EOA_B = "0xf00d000000000000000000000000000000000002"


PUBLIC_ROUTER = UNI_V2_ROUTER


def test_h4_does_not_merge_strangers_through_a_public_router():
    """
    REGRESSION, Finding 12. Qin H4's same-contract clause is written for a
    bot contract. Applied to a public router it merges unrelated users:
    40 of 412 phase-3 detections named Uniswap V2 Router02 as the attacker.
    Two strangers trading opposite ways through one router, with a third
    stranger between them, is not a sandwich.
    """
    events = [
        swap(10, OTHER, "0to1", tx_from=EOA_A, tx_to=PUBLIC_ROUTER),
        swap(11, VICTIM, "0to1", tx_from=VICTIM),
        swap(12, OTHER, "1to0", tx_from=EOA_B, tx_to=PUBLIC_ROUTER),
    ]
    assert detect_sandwiches(1, events) == []


def test_h4_does_not_merge_strangers_through_an_unlisted_venue():
    """
    The list cannot be the only defence -- it fails by omission, and new
    aggregators ship constantly. A contract driven by more than two
    distinct EOAs in one block is a venue whether or not anyone listed it.
    """
    unlisted = "0x9999000000000000000000000000000000000009"
    crowd = [swap(i, OTHER, "0to1", pool=POOL_B,
                  tx_from=f"0xe0a{i:037x}", tx_to=unlisted) for i in range(1, 4)]
    events = crowd + [
        swap(10, OTHER, "0to1", tx_from=EOA_A, tx_to=unlisted),
        swap(11, VICTIM, "0to1", tx_from=VICTIM),
        swap(12, OTHER, "1to0", tx_from=EOA_B, tx_to=unlisted),
    ]
    assert detect_sandwiches(1, events) == []


def test_h4_still_merges_a_genuine_bot_contract():
    """
    The guard must not cost the recall H4 was adopted for: Qin et al.
    report 17.57% of sandwiches split legs across accounts. A contract
    driven by only its operator's few EOAs is still one party.
    """
    events = [
        swap(10, OTHER, "0to1", tx_from=EOA_A, tx_to=BOT),
        swap(11, VICTIM, "0to1", tx_from=VICTIM),
        swap(12, OTHER, "1to0", tx_from=EOA_B, tx_to=BOT),
    ]
    assert len(detect_sandwiches(1, events)) == 1


def test_h4_two_eoas_driving_one_bot_contract_are_one_party():
    """
    Qin H4's second clause: "two different user addresses send TA1 and TA2
    to the same smart contract". Qin et al. report 17.57% of sandwiches
    split the legs across accounts specifically to evade tracking, so
    missing this loses real attacks.
    """
    events = [
        swap(10, OTHER, "0to1", tx_from=EOA_A, tx_to=BOT),
        swap(11, VICTIM, "0to1", tx_from=VICTIM),
        swap(12, OTHER, "1to0", tx_from=EOA_B, tx_to=BOT),
    ]
    found = detect_sandwiches(100, events)
    assert len(found) == 1
    assert found[0]["attacker_address"] == BOT   # labelled by contract, not EOA


def test_h4_two_eoas_on_different_contracts_are_not_one_party():
    events = [
        swap(10, OTHER, "0to1", tx_from=EOA_A, tx_to=BOT),
        swap(11, VICTIM, "0to1", tx_from=VICTIM),
        swap(12, OTHER, "1to0", tx_from=EOA_B, tx_to=ATTACKER),
    ]
    assert detect_sandwiches(100, events) == []


def test_h4_victim_sharing_the_attackers_bot_is_rejected():
    """A swap through the same bot contract is the attacker, not a victim."""
    events = [
        swap(10, OTHER, "0to1", tx_from=EOA_A, tx_to=BOT),
        swap(11, OTHER, "0to1", tx_from=EOA_B, tx_to=BOT),
        swap(12, OTHER, "1to0", tx_from=EOA_A, tx_to=BOT),
    ]
    assert detect_sandwiches(100, events) == []


def test_identity_no_longer_depends_on_the_router_list():
    """
    The point of adopting Qin H4: identity is decided by tx.from/tx.to, so
    an aggregator absent from ROUTERS can no longer collapse unrelated
    parties. Here the recipient is an address NOT in ROUTERS, and the
    distinct senders are still recognised as distinct.
    """
    unknown_aggregator = "0x9999000000000000000000000000000000009999"
    assert unknown_aggregator not in ROUTERS
    events = [
        swap(10, unknown_aggregator, "0to1", tx_from=ATTACKER),
        swap(11, unknown_aggregator, "0to1", tx_from=VICTIM),
        swap(12, unknown_aggregator, "1to0", tx_from=OTHER),
    ]
    assert detect_sandwiches(100, events) == []


# ─── Qin et al. Heuristic 2: one-to-one pairing ────────────────────────────

def test_h2_one_backrun_cannot_serve_two_frontruns():
    """
    REGRESSION (Finding 8): block 25688731 produced four detections sharing
    a single backrun, each with a fabricated ~20 ETH profit. Qin et al.
    impose H2 explicitly "to avoid double counting revenues".
    """
    events = [
        swap(10, ATTACKER, "0to1"),
        swap(11, VICTIM, "0to1"),
        swap(12, ATTACKER, "0to1"),
        swap(13, OTHER, "0to1"),
        swap(14, ATTACKER, "1to0"),   # the single shared backrun candidate
    ]
    found = detect_sandwiches(100, events)
    assert len(found) == 1, f"expected one triplet, got {len(found)}"


def test_h2_pairing_is_block_global_not_per_pool():
    """
    One transaction touching two pools must not be counted as an attack in
    each. The sets are block-wide, so the same backrun hash cannot be
    reused across pools.
    """
    shared = "0x" + "ab" * 32
    events = [
        swap(10, ATTACKER, "0to1", pool=POOL),
        swap(11, VICTIM, "0to1", pool=POOL),
        swap(12, ATTACKER, "1to0", pool=POOL, tx_hash=shared),
        swap(20, ATTACKER, "0to1", pool=POOL_B),
        swap(21, VICTIM, "0to1", pool=POOL_B),
        swap(22, ATTACKER, "1to0", pool=POOL_B, tx_hash=shared),
    ]
    found = detect_sandwiches(100, events)
    assert len(found) == 1, f"shared backrun counted {len(found)} times"


def test_h2_a_frontrun_cannot_also_be_a_backrun():
    events = [
        swap(10, ATTACKER, "0to1"),
        swap(11, VICTIM, "0to1"),
        swap(12, ATTACKER, "1to0"),
        swap(13, VICTIM, "1to0"),
        swap(14, ATTACKER, "0to1"),
    ]
    found = detect_sandwiches(100, events)
    used = [h for t in found for h in (t["frontrun_tx"], t["backrun_tx"])]
    assert len(used) == len(set(used)), "a transaction was reused across roles"


# ─── Log data extraction ──────────────────────────────────────────────────

def test_log_data_accepts_bytes():
    assert _log_data_bytes({"data": word(100)}) == word(100)


def test_log_data_accepts_hex_string():
    assert _log_data_bytes({"data": "0x" + word(100).hex()}) == word(100)


def test_log_data_string_path_preserves_leading_zeros():
    """
    REGRESSION: lstrip('0x') strips leading ZEROS as well as the prefix, so
    '0x00..0064' collapsed to '64' -- one byte instead of 32, and every
    amount silently decoded as 0. Masked while web3 returns HexBytes, but
    fatal for logs round-tripped through JSON.
    """
    raw = "0x" + word(100).hex()
    assert raw.lstrip("0x") == "64", "premise of the bug"      # the old path
    assert len(_log_data_bytes({"data": raw})) == 32           # the fix


# ─── V2 decoding ──────────────────────────────────────────────────────────

def test_v2_decode_token0_for_token1():
    d = _decode_v2_swap(v2_log(1000, 0, 0, 950, VICTIM))
    assert d == {"version": "v2", "direction": "0to1", "amount_in": 1000,
                 "amount_out": 950, "to": VICTIM}


def test_v2_decode_token1_for_token0():
    d = _decode_v2_swap(v2_log(0, 500, 480, 0, VICTIM))
    assert d["direction"] == "1to0"
    assert (d["amount_in"], d["amount_out"]) == (500, 480)


def test_v2_decode_identical_from_bytes_and_string():
    assert (_decode_v2_swap(v2_log(1000, 0, 0, 950, VICTIM))
            == _decode_v2_swap(v2_log(1000, 0, 0, 950, VICTIM, as_str=True)))


# ─── V3 decoding ──────────────────────────────────────────────────────────

def test_v3_decode_negative_amount0_is_1to0():
    """amount0 < 0 means token0 left the pool: user paid token1, got token0."""
    d = _decode_v3_swap(v3_log(-950, 1000, VICTIM))
    assert d["direction"] == "1to0"
    assert (d["amount_in"], d["amount_out"]) == (1000, 950)
    assert d["to"] == VICTIM


def test_v3_decode_positive_amount0_is_0to1():
    d = _decode_v3_swap(v3_log(1000, -950, VICTIM))
    assert d["direction"] == "0to1"
    assert (d["amount_in"], d["amount_out"]) == (1000, 950)


def test_v3_twos_complement_roundtrip_at_scale():
    """Real amounts are ~1e18; check the sign decoding at that magnitude."""
    d = _decode_v3_swap(v3_log(-(10**18), 3 * 10**18, VICTIM))
    assert (d["amount_in"], d["amount_out"]) == (3 * 10**18, 10**18)


def test_v3_decode_identical_from_bytes_and_string():
    assert (_decode_v3_swap(v3_log(-950, 1000, VICTIM))
            == _decode_v3_swap(v3_log(-950, 1000, VICTIM, as_str=True)))


# ─── The router set ───────────────────────────────────────────────────────
#
# The three tests that exercised `_owner()` went with it on 2026-08-12. It had
# been dead since Finding 10 replaced it with Heuristic 4, so they pinned
# nothing that runs. The two below survive because they are about `ROUTERS`,
# which is still live: `public_contracts` unions it with the distinct-sender
# signal, and `_same_party` gates Qin's second clause on the result.


def test_cow_settlement_is_in_the_router_exclusion_set():
    """
    REGRESSION (Finding 5): CoW Protocol Settlement is a batch-auction
    contract designed to PREVENT MEV. It was being read as the beneficial
    owner of every swap it routed, collapsing unrelated users into one
    apparent attacker.

    The owner rule is gone, but the membership still matters — `_same_party`
    must not treat two strangers settling through CoW as one party.
    """
    assert COW_SETTLEMENT in ROUTERS
    a = swap(1, COW_SETTLEMENT, "0to1", tx_from=VICTIM)
    b = swap(2, COW_SETTLEMENT, "0to1", tx_from=OTHER)
    a["tx_to"] = b["tx_to"] = COW_SETTLEMENT
    assert _same_party(a, b) is False


def test_router_set_is_lowercase():
    """Membership is tested against decoded (lowercased) addresses, so an
    entry in mixed case would silently never match."""
    assert all(r == r.lower() for r in ROUTERS)


# ─── Sandwich detection: the positive case ────────────────────────────────

def canonical_triplet():
    return [
        swap(10, ATTACKER, "0to1"),   # frontrun
        swap(11, VICTIM, "0to1"),     # victim, same direction
        swap(12, ATTACKER, "1to0"),   # backrun, opposite
    ]


def test_detects_a_canonical_sandwich():
    found = detect_sandwiches(100, canonical_triplet())
    assert len(found) == 1
    t = found[0]
    assert t["mev_type"] == "sandwich"
    assert t["block_number"] == 100
    assert t["attacker_address"] == ATTACKER
    assert t["victim_address"] == VICTIM
    assert t["pool_address"] == POOL
    assert (t["frontrun_tx_index"], t["victim_tx_index"], t["backrun_tx_index"]) == (10, 11, 12)


def test_detection_is_order_independent_of_input_list():
    """Events are sorted internally, so input order must not matter."""
    shuffled = list(reversed(canonical_triplet()))
    assert detect_sandwiches(100, shuffled) == detect_sandwiches(100, canonical_triplet())


# ─── Sandwich detection: each condition must be load-bearing ──────────────

def test_rejects_frontrun_victim_direction_mismatch():
    """
    REGRESSION (Finding 1): the frontrun only extracts value if it pushes
    the price the way the victim is about to trade (Zhou et al. Fig. 3).
    Without this check, an arbitrage bot's round-trip that happens to
    bracket an opposite-direction victim is scored as a sandwich -- 6/36
    (16.7%) of the pilot dataset, all of which also had negative profit.
    """
    events = [
        swap(10, ATTACKER, "1to0"),   # frontrun
        swap(11, VICTIM, "0to1"),     # victim trades the OTHER way
        swap(12, ATTACKER, "0to1"),   # backrun
    ]
    assert detect_sandwiches(100, events) == []


def test_rejects_backrun_not_opposite_to_frontrun():
    events = [
        swap(10, ATTACKER, "0to1"),
        swap(11, VICTIM, "0to1"),
        swap(12, ATTACKER, "0to1"),   # same direction, not a round-trip
    ]
    assert detect_sandwiches(100, events) == []


def test_rejects_victim_owned_by_the_attacker():
    """An attacker round-tripping against themselves is not a sandwich."""
    events = [
        swap(10, ATTACKER, "0to1"),
        swap(11, ATTACKER, "0to1"),
        swap(12, ATTACKER, "1to0"),
    ]
    assert detect_sandwiches(100, events) == []


def test_rejects_triplet_spanning_two_pools():
    events = [
        swap(10, ATTACKER, "0to1"),
        swap(11, VICTIM, "0to1", pool=POOL_B),   # different pool
        swap(12, ATTACKER, "1to0"),
    ]
    assert detect_sandwiches(100, events) == []


def test_rejects_backrun_before_victim():
    """Ordering must be frontrun < victim < backrun."""
    events = [
        swap(10, ATTACKER, "0to1"),
        swap(11, ATTACKER, "1to0"),   # backrun lands first
        swap(12, VICTIM, "0to1"),
    ]
    assert detect_sandwiches(100, events) == []


def test_rejects_pool_with_fewer_than_three_swaps():
    assert detect_sandwiches(100, [swap(10, ATTACKER, "0to1"),
                                   swap(11, VICTIM, "0to1")]) == []


# ─── Finding 5: the full false-positive scenario ──────────────────────────

def test_unrelated_users_sharing_an_aggregator_are_not_a_sandwich():
    """
    REGRESSION (Finding 5), end to end. The real shape of the false
    positive: two UNRELATED users both routed through CoW Settlement, so
    the settlement contract was read as the beneficial owner of both legs
    and collapsed them into one recurring "attacker", while a third user
    trading directly supplied the "victim". The structural triplet
    conditions were all satisfied by three independent people's trades.

    Note the two aggregator-routed legs must have DIFFERENT tx_from for
    this to be a real regression test -- if all three swaps shared one
    recipient, the same-owner check would reject the triplet anyway and
    the test would pass for the wrong reason.
    """
    events = [
        swap(10, COW_SETTLEMENT, "0to1", tx_from=ATTACKER),   # user A
        swap(11, VICTIM, "0to1"),                             # user B, direct
        swap(12, COW_SETTLEMENT, "1to0", tx_from=OTHER),      # user C
    ]
    assert detect_sandwiches(100, events) == []


def test_aggregator_routing_still_detects_a_real_sandwich():
    """
    The mirror case -- the fix must not suppress genuine detections where
    the attacker really does route through an aggregator on both legs.
    """
    events = [
        swap(10, COW_SETTLEMENT, "0to1", tx_from=ATTACKER),
        swap(11, VICTIM, "0to1"),
        swap(12, COW_SETTLEMENT, "1to0", tx_from=ATTACKER),
    ]
    found = detect_sandwiches(100, events)
    assert len(found) == 1
    assert found[0]["attacker_address"] == ATTACKER


# ─── Greedy matching behaviour ────────────────────────────────────────────

def test_one_triplet_per_frontrun_transaction():
    """
    detect_sandwiches breaks out once a frontrun finds a valid (victim,
    backrun). Two candidate victims yield one triplet, not two. Documented
    in paper_outline.md §8 -- this greediness affected both precision AND
    recall pre-Finding-1-fix, so pin the behaviour.
    """
    events = [
        swap(10, ATTACKER, "0to1"),
        swap(11, VICTIM, "0to1"),
        swap(12, OTHER, "0to1"),
        swap(13, ATTACKER, "1to0"),
    ]
    found = detect_sandwiches(100, events)
    assert len(found) == 1
    assert found[0]["victim_address"] == VICTIM   # the earliest valid victim


def test_two_independent_sandwiches_in_one_block():
    """Separate pools are grouped independently."""
    events = [
        swap(10, ATTACKER, "0to1"),
        swap(11, VICTIM, "0to1"),
        swap(12, ATTACKER, "1to0"),
        swap(20, OTHER, "0to1", pool=POOL_B),
        swap(21, VICTIM, "0to1", pool=POOL_B),
        swap(22, OTHER, "1to0", pool=POOL_B),
    ]
    found = detect_sandwiches(100, events)
    assert len(found) == 2
    assert {t["pool_address"] for t in found} == {POOL, POOL_B}


def test_empty_input():
    assert detect_sandwiches(100, []) == []


# ─── Emitted fields ───────────────────────────────────────────────────────

def test_emits_the_fields_the_replay_harness_reads():
    """
    replay_through_dco.py's evaluate() indexes on exactly these keys; a
    rename here would break the evaluation silently.
    """
    t = detect_sandwiches(100, canonical_triplet())[0]
    for key in ("block_number", "frontrun_tx", "victim_tx", "backrun_tx"):
        assert key in t, f"missing {key}"


def test_emits_amounts_used_by_the_profit_calculation():
    """collect_sandwiches.py's _profit() reads these."""
    t = detect_sandwiches(100, canonical_triplet())[0]
    for key in ("frontrun_amount_in", "frontrun_amount_out",
                "backrun_amount_in", "backrun_amount_out"):
        assert key in t, f"missing {key}"


@pytest.mark.parametrize("direction", ["0to1", "1to0"])
def test_detects_sandwiches_in_both_directions(direction):
    opposite = "1to0" if direction == "0to1" else "0to1"
    events = [
        swap(10, ATTACKER, direction),
        swap(11, VICTIM, direction),
        swap(12, ATTACKER, opposite),
    ]
    found = detect_sandwiches(100, events)
    assert len(found) == 1
    assert found[0]["frontrun_direction"] == direction
    assert found[0]["backrun_direction"] == opposite
