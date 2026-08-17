"""
grinder.py — A4, the hash-grinding sandwich attacker.

Exists to run validation test V7, which is the test that decides whether the
simulator models DCO or a flattering cartoon of it.

The attack, from `paper/threat_model.md` §3.1.2. Under the old ordering key
`LSB_128(tx_hash XOR R)`, XOR by a shared constant does not shuffle a set of
keys -- it relabels the branches of a binary trie, and a trie order cannot
place a key between two keys agreeing on a longer prefix. So for any three
fixed transactions only **four of the six orderings are reachable**, each with
probability 1/4, and *which two are impossible is determined by the hashes
alone, before R exists*.

An attacker reads the victim's transaction, and therefore its hash, out of the
mempool. Re-signing its own two legs is free. So it grinds them until the
victim is not the trie odd-one-out, which makes `f < v < b` one of the four
reachable orderings instead of one of the two impossible ones. Measured over
60 grinding attackers against 60 honest ones: survival 0.1668 -> 0.2512,
disruption **83.32% -> 74.88%**.

**The reason this is critical rather than untidy: the grinding needs no
knowledge of R.** The reachable set is fixed by the hashes. So k -- the
ordering delay that is DCO's entire defence against grinding -- does not touch
this attack at all, and it works identically at k=4, k=32 or k=infinity. Every
bound in §3.3 is about predicting R and is simply silent here.

Against the corrected key `LSB_128(H(tx_hash || R))` this attacker must gain
**nothing**, because hashing the concatenation destroys the trie structure and
the keys become independent uniform values. Both halves are the test: grinding
must collapse disruption under `dco_xor` and must be null under `dco`.
"""

import random

from sim.agents.adversary.sandwich import NaiveSandwicher
from sim.execution import Tx
from sim.rng import random_hash


# The ordering key keeps only the LOW 128 bits -- `compute_ordering_key_xor`
# returns `xored[16:]`. The high 128 bits are discarded and carry no
# information about the resulting order, so the trie whose structure decides
# reachability is the one over bytes 16..31.
#
# Getting this wrong is not a subtle degradation, it is the difference between
# an attack and nothing: measured over 300 triples against the real key, a
# prefix taken over the full hash predicts whether `f < v < b` is reachable
# **53.3%** of the time (a coin flip), and one taken over the low 128 bits
# predicts it **100%** of the time. The first version of this grinder used the
# full hash and had no effect on disruption at all.
KEY_OFFSET = 16


def _shared_prefix_bits(a: bytes, b: bytes) -> int:
    """Length of the common binary prefix of two byte strings."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i * 8 + (8 - (x ^ y).bit_length())
    return len(a) * 8


def victim_is_odd_one_out(f: bytes, v: bytes, b: bytes) -> bool:
    """
    Is the victim the trie odd-one-out among the three ordering keys?

    Under a trie order the two keys sharing the longest prefix are always
    adjacent -- nothing can be ordered between them. If the *attacker's* two
    legs are that close pair, the victim can never land between them, and
    `f < v < b` is unreachable no matter what R turns out to be.

    The attacker therefore wants the opposite: the victim paired closely with
    one of its own legs, so that the inseparable pair includes the victim
    rather than excludes it.

    Compared over the key bits only -- see `KEY_OFFSET`.
    """
    fk, vk, bk = f[KEY_OFFSET:], v[KEY_OFFSET:], b[KEY_OFFSET:]
    fb = _shared_prefix_bits(fk, bk)
    return fb > _shared_prefix_bits(fk, vk) and fb > _shared_prefix_bits(vk, bk)


class HashGrindingSandwicher(NaiveSandwicher):
    """
    A naive sandwicher that re-signs its legs until the trie structure is
    favourable.

    Grinding is cheap and needs no knowledge of R, so the only limit is the
    attempt budget. 64 is generous: each attempt is one pair of hashes, and the
    favourable case is common enough that most attacks find it in a handful.
    """

    def __init__(self, *args, max_attempts: int = 64, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_attempts = max_attempts
        self.ground_attempts: list[int] = []

    def act(self, world, mempool: list[Tx], height: int) -> list[Tx]:
        emitted = super().act(world, mempool, height)
        if not emitted:
            return emitted

        attack = self.attacks[-1]
        v_hash = attack.victim.tx_hash

        # Re-sign both legs until the victim is no longer the odd one out.
        # Nothing else about the attack changes -- same victim, same sizes,
        # same senders -- so any difference in outcome is attributable to the
        # hashes alone.
        attempts = 0
        while (attempts < self.max_attempts
               and victim_is_odd_one_out(attack.frontrun.tx_hash, v_hash,
                                         attack.backrun.tx_hash)):
            attack.frontrun.tx_hash = random_hash(self.rng)
            attack.backrun.tx_hash = random_hash(self.rng)
            attempts += 1

        self.ground_attempts.append(attempts)
        return emitted
