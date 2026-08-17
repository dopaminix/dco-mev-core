"""
Property tests for Pi^3's bare permutation.

Two jobs. The ordinary one is the property-test contract from
`simulation_design.md` §8 -- valid permutation, determinism, per-instance
uniformity -- which every policy owes before any number derived from it is
believed.

The interesting one is `test_pi3_and_mevade_are_distributionally_identical`.
`defense_comparison.md` predicts, before the sweep is run, that DCO, Pi^3 and
MEVade all produce uniform permutations and therefore disrupt at the same rate:
the permutation layer is not where these designs differ. That prediction is
load-bearing for how §9.1 gets written, so it is asserted here rather than
discovered later in a table.
"""

import random
from collections import Counter

import pytest

from sim.execution import Tx, check_nonce_order
from sim.policies import order_dco, order_mevade, order_pi3
from sim.policies.pi3 import _perm_from_rand_bits

TRIPLET_ORDERINGS = 6
DRAWS = 30_000


def _tx(i: int, sender: str, nonce: int) -> Tx:
    return Tx(tx_hash=bytes([i + 1]) * 32, sender=sender, nonce=nonce,
              pool_id="p0", direction="0to1", amount_in=10**18)


def _R(rng: random.Random) -> bytes:
    return rng.getrandbits(256).to_bytes(32, "big")


# ─── The property-test contract ──────────────────────────────────────────────

def test_pi3_returns_a_valid_permutation():
    txs = [_tx(i, f"s{i}", 0) for i in range(40)]
    rng = random.Random(0)
    for _ in range(200):
        out = order_pi3(list(txs), _R(rng))
        assert len(out) == len(txs)
        assert Counter(t.tx_hash for t in out) == Counter(t.tx_hash for t in txs)


def test_pi3_is_deterministic_in_the_seed():
    txs = [_tx(i, f"s{i}", 0) for i in range(25)]
    R = b"\x5a" * 32
    first = [t.tx_hash for t in order_pi3(list(txs), R)]
    second = [t.tx_hash for t in order_pi3(list(txs), R)]
    assert first == second


def test_perm_from_rand_bits_uses_the_whole_seed():
    """
    Two seeds differing only in their high bits must give different
    permutations. Truncating the seed would quietly shrink the permutation
    space, which is the class of defect that cost this project a headline once.
    """
    a = (1 << 255).to_bytes(32, "big")
    b = (0).to_bytes(32, "big")
    assert _perm_from_rand_bits(30, a) != _perm_from_rand_bits(30, b)


def test_pi3_is_uniform_per_instance_not_merely_on_average():
    """
    The exact test the XOR ordering key failed. A triplet's relative order must
    reach all six orderings for THIS triplet, not merely across triplets --
    averaging hid a defect that only a per-instance check could see
    (`paper_outline.md` §5.2, step 3).
    """
    txs = [_tx(i, f"s{i}", 0) for i in range(3)]
    rng = random.Random(11)
    seen = Counter()
    for _ in range(DRAWS):
        out = order_pi3(list(txs), _R(rng))
        seen[tuple(t.tx_hash[0] for t in out)] += 1

    assert len(seen) == TRIPLET_ORDERINGS, (
        f"only {len(seen)}/6 orderings reachable -- the XOR-key failure mode")
    for count in seen.values():
        assert count / DRAWS == pytest.approx(1 / 6, abs=0.01)


# ─── The prediction that decides how §9.1 is written ─────────────────────────

def test_pi3_and_mevade_are_distributionally_identical():
    """
    Different algorithms, same distribution.

    Pi^3 seeds a PRG and runs one global Fisher-Yates; MEVade sorts by
    `H(tx_hash || R)`. They are implemented independently and share no code, and
    they must still agree, because both are uniform permutations. This is the
    evidence for the claim that the permutation layer is not the differentiator
    between these designs -- what differs is the randomness source, the validity
    of the resulting block, and whether chunking sits on top.
    """
    txs = [_tx(i, f"s{i}", 0) for i in range(3)]
    rng = random.Random(23)

    def distribution(order_fn) -> dict:
        seen = Counter()
        local = random.Random(99)
        for _ in range(DRAWS):
            out = order_fn(list(txs), _R(local))
            seen[tuple(t.tx_hash[0] for t in out)] += 1
        return {k: v / DRAWS for k, v in seen.items()}

    pi3, mevade = distribution(order_pi3), distribution(order_mevade)
    assert set(pi3) == set(mevade) == set(distribution(order_dco))
    for ordering in pi3:
        assert pi3[ordering] == pytest.approx(mevade[ordering], abs=0.015)
        assert pi3[ordering] == pytest.approx(1 / 6, abs=0.015)


def test_pi3_does_not_import_mevade():
    """
    They coincide distributionally and must still be separate systems: a change
    to one must not silently change the other
    (`defense_comparison_design.md` §4.2). Structural, so it cannot rot.
    """
    import sim.policies.pi3 as module
    source = open(module.__file__).read()
    assert "from sim.policies.mevade" not in source
    assert "import mevade" not in source


# ─── The measurement this policy exists to produce ───────────────────────────

def test_pi3_breaks_nonce_ordering():
    """
    Asserted, per the design freeze's property-test list: nonce order must be
    *violated* here, not preserved. If this ever passes cleanly, the policy has
    stopped modelling an unconstrained permutation and the C11 measurement built
    on it is void.
    """
    txs = [_tx(i, "shared", i) for i in range(12)]
    rng = random.Random(7)
    violated = sum(1 for _ in range(200)
                   if check_nonce_order(order_pi3(list(txs), _R(rng))))
    assert violated > 190, (
        f"only {violated}/200 orderings broke nonce order; a 12-transaction "
        f"sender should almost never survive an unconstrained shuffle")
