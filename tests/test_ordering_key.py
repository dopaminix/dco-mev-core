"""
test_ordering_key.py — the ordering key must induce a uniform permutation.

DCO's entire security argument rests on one claim: that the ordering is a
uniformly random permutation, so a sandwich survives with probability 1/6
and an attacker who cannot predict R cannot do better. The key construction
is where that claim is either earned or lost.

The original construction, `LSB_128(tx_hash XOR R)`, lost it. XOR with a
shared constant relabels the leaves of a binary trie, and the resulting
order is a *trie* order — which can never place a key between two others
that share a longer prefix with each other. For three fixed transactions
only four of the six orderings are reachable, each at probability 1/4, and
which two are unreachable is fixed by the hashes *before R exists*. An
attacker reads the victim's hash from the mempool and re-signs its own two
until it lands in the favourable case: survival 1/6 -> 1/4, disruption
83.3% -> 75.0%, with no knowledge of R required.

These tests pin the fixed construction (`H(tx_hash || R)`) and keep the
broken one measurable, so the finding stays reproducible rather than
becoming a claim in a document nobody can check.
"""

import collections
import hashlib
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from dco.policy.dco_reorder import (  # noqa: E402
    compute_ordering_key,
    compute_ordering_key_xor,
)

ORDERINGS = ("fvb", "fbv", "vfb", "vbf", "bfv", "bvf")


def order_distribution(keyfn, hashes: dict, draws: int, rng) -> dict:
    """How often each of the 6 orderings arises, over random R."""
    counts = collections.Counter()
    for _ in range(draws):
        R = rng.getrandbits(256).to_bytes(32, "big")
        k = {t: keyfn(hashes[t], R) for t in "fvb"}
        counts["".join(sorted("fvb", key=lambda t: k[t]))] += 1
    return {o: counts[o] / draws for o in ORDERINGS}


def random_hashes(rng) -> dict:
    return {t: rng.getrandbits(256).to_bytes(32, "big") for t in "fvb"}


class TestTheBrokenXorKey:
    """Characterisation tests: they document the flaw, and they must keep
    passing, because the whole finding is that this behaviour is real."""

    def test_two_of_six_orderings_are_unreachable(self):
        rng = random.Random(3)
        for _ in range(5):
            dist = order_distribution(compute_ordering_key_xor,
                                      random_hashes(rng), 4000, rng)
            impossible = [o for o in ORDERINGS if dist[o] == 0.0]
            assert len(impossible) == 2, dist

    def test_the_four_reachable_orderings_are_equally_likely(self):
        rng = random.Random(4)
        dist = order_distribution(compute_ordering_key_xor,
                                  random_hashes(rng), 20000, rng)
        reachable = [p for p in dist.values() if p > 0]
        assert len(reachable) == 4
        assert all(abs(p - 0.25) < 0.02 for p in reachable), dist

    def test_which_orderings_are_impossible_is_fixed_before_R_exists(self):
        """
        The heart of the attack: the reachable set is a function of the
        hashes only, so an attacker can choose it. Two independent samples
        of R must yield the same impossible set.
        """
        rng = random.Random(5)
        h = random_hashes(rng)
        a = order_distribution(compute_ordering_key_xor, h, 3000, random.Random(11))
        b = order_distribution(compute_ordering_key_xor, h, 3000, random.Random(22))
        assert ({o for o in ORDERINGS if a[o] == 0} ==
                {o for o in ORDERINGS if b[o] == 0})

    def test_averaged_over_hashes_it_still_gives_one_sixth(self):
        """
        Why this went unnoticed: the aggregate is right. Averaging over
        random hashes, survival is 1/6 — so a large empirical disruption
        rate matches theory even though every individual instance is 0 or
        1/4. Only a per-instance test finds it.
        """
        rng = random.Random(6)
        total = sum(order_distribution(compute_ordering_key_xor,
                                       random_hashes(rng), 600, rng)["fvb"]
                    for _ in range(200)) / 200
        assert abs(total - 1 / 6) < 0.02

    def test_an_attacker_can_grind_survival_up_to_one_quarter(self):
        """The exploit, end to end: victim hash known, own hashes chosen."""
        rng = random.Random(7)
        hv = rng.getrandbits(256).to_bytes(32, "big")
        for i in range(400):
            hf = hashlib.sha256(f"f{i}".encode() + hv).digest()
            hb = hashlib.sha256(f"b{i}".encode() + hv).digest()
            dist = order_distribution(compute_ordering_key_xor,
                                      {"f": hf, "v": hv, "b": hb}, 400, rng)
            if dist["fvb"] > 0.2:
                break
        else:
            pytest.fail("no favourable hash pair found in 400 tries")
        confirmed = order_distribution(compute_ordering_key_xor,
                                       {"f": hf, "v": hv, "b": hb}, 8000, rng)
        assert confirmed["fvb"] > 0.23   # 1/4, versus 1/6 honest


class TestTheFixedKey:
    def test_every_ordering_is_reachable_and_equally_likely(self):
        rng = random.Random(8)
        dist = order_distribution(compute_ordering_key, random_hashes(rng), 30000, rng)
        assert all(abs(p - 1 / 6) < 0.015 for p in dist.values()), dist

    def test_survival_is_one_sixth_for_every_individual_triple(self):
        """
        The property the XOR key lacked. Not just on average across
        transactions — for each specific set of three.
        """
        rng = random.Random(9)
        for _ in range(6):
            dist = order_distribution(compute_ordering_key, random_hashes(rng), 8000, rng)
            assert abs(dist["fvb"] - 1 / 6) < 0.025, dist

    def test_grinding_buys_the_attacker_nothing(self):
        rng = random.Random(10)
        hv = rng.getrandbits(256).to_bytes(32, "big")
        best = 0.0
        for i in range(300):
            hf = hashlib.sha256(f"f{i}".encode() + hv).digest()
            hb = hashlib.sha256(f"b{i}".encode() + hv).digest()
            best = max(best, order_distribution(compute_ordering_key,
                                                {"f": hf, "v": hv, "b": hb}, 400, rng)["fvb"])
        # The best of 300 candidates measured at 400 draws each is noisy;
        # what matters is that it stays near 1/6 rather than reaching 1/4.
        assert best < 0.24

    def test_keys_are_deterministic(self):
        h = b"\x11" * 32
        R = b"\x22" * 32
        assert compute_ordering_key(h, R) == compute_ordering_key(h, R)

    def test_key_fits_in_128_bits(self):
        rng = random.Random(12)
        for _ in range(200):
            k = compute_ordering_key(rng.getrandbits(256).to_bytes(32, "big"),
                                     rng.getrandbits(256).to_bytes(32, "big"))
            assert 0 <= k < (1 << 128)

    def test_changing_either_input_changes_the_key(self):
        h, R = b"\x11" * 32, b"\x22" * 32
        assert compute_ordering_key(h, R) != compute_ordering_key(b"\x12" + h[1:], R)
        assert compute_ordering_key(h, R) != compute_ordering_key(h, b"\x23" + R[1:])

    def test_it_is_not_the_old_key(self):
        """Guards against the fix being reverted by a bad merge."""
        h, R = b"\x11" * 32, b"\x22" * 32
        assert compute_ordering_key(h, R) != compute_ordering_key_xor(h, R)

    def test_concatenation_order_is_not_symmetric(self):
        """
        H(tx || R), not H(R || tx) and not H(tx XOR R): the point is that
        the digest destroys the trie structure the XOR preserved.
        """
        h, R = b"\x11" * 32, b"\x22" * 32
        from web3 import Web3
        assert compute_ordering_key(h, R) == int.from_bytes(
            Web3.keccak(h + R)[16:], "big")
        assert compute_ordering_key(h, R) != int.from_bytes(
            Web3.keccak(R + h)[16:], "big")


class TestUniformityAtScale:
    """
    The permutation over a whole block, not just a triple: with the fixed
    key, sorting a block by key must be indistinguishable from a uniform
    shuffle. Checked by the position of one marked transaction.
    """

    def test_a_marked_transaction_lands_uniformly(self):
        rng = random.Random(13)
        n, draws = 20, 6000
        hashes = [rng.getrandbits(256).to_bytes(32, "big") for _ in range(n)]
        positions = collections.Counter()
        for _ in range(draws):
            R = rng.getrandbits(256).to_bytes(32, "big")
            keys = sorted(range(n), key=lambda i: compute_ordering_key(hashes[i], R))
            positions[keys.index(0)] += 1
        expected = draws / n
        assert all(abs(c - expected) < 4 * expected ** 0.5 for c in positions.values())

    def test_the_xor_key_fails_even_the_marginal_test(self):
        """
        Worse than the triple-level defect: under XOR a *single* marked
        transaction's position is not uniform either. Its rank is pinned by
        where it sits in the trie of the block's hashes, and no choice of R
        moves it far — R only relabels branches, it cannot restructure them.

        So the XOR key does not merely fail to be a uniform permutation on
        triples; it fails to be one on singletons. Asserted here so the
        claim in `paper/threat_model.md` §3.1.2 is backed by a running test
        rather than by prose.
        """
        rng = random.Random(14)
        n, draws = 20, 6000
        hashes = [rng.getrandbits(256).to_bytes(32, "big") for _ in range(n)]
        positions = collections.Counter()
        for _ in range(draws):
            R = rng.getrandbits(256).to_bytes(32, "big")
            keys = sorted(range(n), key=lambda i: compute_ordering_key_xor(hashes[i], R))
            positions[keys.index(0)] += 1
        expected = draws / n
        worst = max(abs(c - expected) for c in positions.values())
        assert worst > 8 * expected ** 0.5, (
            f"expected a large deviation from uniform, saw {worst:.0f}")
