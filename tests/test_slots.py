"""
test_slots.py — slot derivation and slot-based randomness resolution.

Covers the fix for paper/threat_model.md §0 / §5 item 4: the randomness
block must be resolved from the target SLOT (s_N + k), not from the
execution-layer block number (N + k), because EL block numbers are
contiguous and silently absorb missed slots.

No RPC — a synthetic chain with deliberately missed slots is injected via
a fake w3, so the missed-slot paths are actually exercised (on mainnet
they occur in well under 1% of windows and would rarely be hit by chance).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from dco.policy.dco_reorder import (  # noqa: E402
    BEACON_GENESIS_TIME,
    MERGE_BLOCK,
    SECONDS_PER_SLOT,
    _SLOT_CACHE,
    resolve_randomness_block,
    slot_of,
)


class FakeEth:
    def __init__(self, slots_by_number):
        self._slots = slots_by_number
        self.calls = 0

    def get_block(self, number, full_transactions=False):
        self.calls += 1
        if number not in self._slots:
            raise ValueError(f"no such block: {number}")
        return {
            "number": number,
            "timestamp": BEACON_GENESIS_TIME + self._slots[number] * SECONDS_PER_SLOT,
        }


class FakeW3:
    def __init__(self, slots_by_number):
        self.eth = FakeEth(slots_by_number)


def chain(start_number, slots):
    """Build {block_number: slot} for consecutive block numbers."""
    return {start_number + i: s for i, s in enumerate(slots)}


@pytest.fixture(autouse=True)
def _clear_cache():
    _SLOT_CACHE.clear()
    yield
    _SLOT_CACHE.clear()


# ─── slot_of ──────────────────────────────────────────────────────────────

def test_slot_of_is_exact_at_the_merge():
    """The Merge block is slot 4700013 — a fixed, checkable anchor."""
    assert slot_of({"number": MERGE_BLOCK, "timestamp": 1663224179}) == 4700013


def test_slot_of_rejects_pre_merge():
    with pytest.raises(ValueError, match="pre-Merge"):
        slot_of({"number": MERGE_BLOCK - 1, "timestamp": 1663224167})


def test_slot_of_rejects_unaligned_timestamp():
    """A non-slot-aligned timestamp must raise, not silently truncate."""
    with pytest.raises(ValueError, match="not slot-aligned"):
        slot_of({"number": MERGE_BLOCK, "timestamp": 1663224179 + 5})


# ─── The normal case: no missed slots ─────────────────────────────────────

def test_no_missed_slots_matches_old_block_arithmetic():
    """
    With every slot filled, slot-based resolution lands on N+k — i.e. the
    fix is a no-op in the common case, so it does not perturb existing
    results except where a slot was actually missed.
    """
    n = 20_000_000
    w3 = FakeW3(chain(n, [1_000_000 + i for i in range(10)]))

    for policy in ("mix_unchanged", "extend"):
        r = resolve_randomness_block(w3, n, k=4, missed_slot_policy=policy)
        assert r["randomness_block"] == n + 4
        assert r["slot_delay"] == 4
        assert r["missed_slots"] == 0
        assert r["randomness_slot"] == r["target_slot"]


# ─── Missed slots inside the window ───────────────────────────────────────

def test_missed_slot_in_window_makes_block_arithmetic_overshoot():
    """
    The actual bug. Slot 1_000_002 is missed, so block N+4 sits at slot
    1_000_005 — five slots after N, not four. Resolving by slot corrects
    this to the block at slot 1_000_004.
    """
    n = 20_000_000
    slots = [1_000_000, 1_000_001, 1_000_003, 1_000_004, 1_000_005, 1_000_006]
    w3 = FakeW3(chain(n, slots))

    r = resolve_randomness_block(w3, n, k=4)

    assert r["target_slot"] == 1_000_004
    assert r["randomness_block"] == n + 3          # NOT n + 4
    assert r["randomness_slot"] == 1_000_004
    assert r["slot_delay"] == 4                    # exactly k, as analyzed
    assert r["missed_slots"] == 0

    # The old behaviour would have used n + 4, which is 5 slots out.
    assert slot_of(w3.eth.get_block(n + 4)) - 1_000_000 == 5


def test_target_slot_itself_missed_mix_unchanged():
    """
    Target slot 1_000_004 has no block. Protocol-faithful semantics: the
    mix at a missed slot is unchanged from the previous slot, so use the
    last block at slot <= target. Realized delay is then SHORTER than k.
    """
    n = 20_000_000
    slots = [1_000_000, 1_000_001, 1_000_003, 1_000_005, 1_000_006, 1_000_007]
    w3 = FakeW3(chain(n, slots))

    r = resolve_randomness_block(w3, n, k=4, missed_slot_policy="mix_unchanged")

    assert r["target_slot"] == 1_000_004
    assert r["randomness_block"] == n + 2
    assert r["randomness_slot"] == 1_000_003
    assert r["slot_delay"] == 3
    assert r["missed_slots"] == 1


def test_target_slot_itself_missed_extend():
    """
    Same chain under "extend": take the first block at slot >= target, so
    the delay is never shorter than k (here 5 slots).
    """
    n = 20_000_000
    slots = [1_000_000, 1_000_001, 1_000_003, 1_000_005, 1_000_006, 1_000_007]
    w3 = FakeW3(chain(n, slots))

    r = resolve_randomness_block(w3, n, k=4, missed_slot_policy="extend")

    assert r["target_slot"] == 1_000_004
    assert r["randomness_block"] == n + 3
    assert r["randomness_slot"] == 1_000_005
    assert r["slot_delay"] == 5
    assert r["missed_slots"] == -1


def test_policies_diverge_only_when_target_slot_is_missed():
    """The two policies agree whenever the target slot has a block."""
    n = 20_000_000
    # slot 1_000_002 missed, but the target (1_000_004) exists
    w3 = FakeW3(chain(n, [1_000_000, 1_000_001, 1_000_003, 1_000_004, 1_000_005]))

    a = resolve_randomness_block(w3, n, k=4, missed_slot_policy="mix_unchanged")
    b = resolve_randomness_block(w3, n, k=4, missed_slot_policy="extend")
    assert a == b


def test_long_run_of_missed_slots():
    """A four-slot gap: every candidate above the target is walked past."""
    n = 20_000_000
    slots = [1_000_000, 1_000_001, 1_000_006, 1_000_007, 1_000_008, 1_000_009]
    w3 = FakeW3(chain(n, slots))

    r = resolve_randomness_block(w3, n, k=4, missed_slot_policy="mix_unchanged")
    assert r["randomness_block"] == n + 1      # last block at slot <= 1_000_004
    assert r["randomness_slot"] == 1_000_001
    assert r["slot_delay"] == 1
    assert r["missed_slots"] == 3


def test_walk_never_descends_below_the_origin_block():
    """
    Degenerate guard: if the whole window is missed, the walk must stop at
    block N rather than running off the start of the chain.
    """
    n = 20_000_000
    w3 = FakeW3(chain(n, [1_000_000, 1_000_050, 1_000_051, 1_000_052, 1_000_053]))

    r = resolve_randomness_block(w3, n, k=4, missed_slot_policy="mix_unchanged")
    assert r["randomness_block"] == n
    assert r["slot_delay"] == 0


# ─── Misc ─────────────────────────────────────────────────────────────────

def test_unknown_policy_rejected():
    w3 = FakeW3(chain(20_000_000, [1_000_000 + i for i in range(10)]))
    with pytest.raises(ValueError, match="unknown missed_slot_policy"):
        resolve_randomness_block(w3, 20_000_000, k=4, missed_slot_policy="nearest")


def test_slot_cache_avoids_refetching():
    n = 20_000_000
    w3 = FakeW3(chain(n, [1_000_000 + i for i in range(10)]))

    resolve_randomness_block(w3, n, k=4)
    first = w3.eth.calls
    resolve_randomness_block(w3, n, k=4)
    assert w3.eth.calls == first, "second identical resolve should be fully cached"
