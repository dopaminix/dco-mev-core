"""
rng.py — Deterministic randomness discipline for the simulator.

`paper/simulation_design.md` §7 makes determinism non-negotiable: the same seed
must produce byte-identical output. That is not a nicety. Every result the
simulator produces is meant to go in a paper, and a result that cannot be
regenerated cannot be defended.

The failure mode this module exists to prevent is subtle and common. If every
component draws from one shared generator, then adding a single extra draw
anywhere -- one more honest trader, one more candidate transaction -- shifts
the entire downstream stream, and two runs that should differ in one variable
differ in all of them. Comparing "DCO at k=4" against "DCO at k=8" then
compares two unrelated worlds and the difference is noise, not effect.

The fix is named substreams: each component draws from its own generator,
derived deterministically from the master seed and the component's name. The
honest traders' stream is unaffected by how many candidates an adversary
submits, so a sweep over adversary strength holds the rest of the world fixed.

Usage:
    rngs = Rngs(seed=0)
    rngs.for_("honest").random()
    rngs.for_("adversary").getrandbits(256)
"""

import hashlib
import random


def derive_seed(master: int, name: str) -> int:
    """
    A stable child seed for `name`.

    Hash-derived rather than `master + hash(name)`: Python's `hash()` for str
    is randomised per process unless PYTHONHASHSEED is fixed, which would make
    runs irreproducible across machines in exactly the way this module exists
    to prevent.
    """
    payload = f"{master}:{name}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


class Rngs:
    """
    Named, independent, deterministic random streams.

    Generators are memoised, so `for_("honest")` returns the same object across
    calls within a run and the stream advances as the caller consumes it.
    """

    def __init__(self, seed: int = 0):
        self.seed = seed
        self._streams: dict[str, random.Random] = {}

    def for_(self, name: str) -> random.Random:
        if name not in self._streams:
            self._streams[name] = random.Random(derive_seed(self.seed, name))
        return self._streams[name]

    def fork(self, name: str) -> "Rngs":
        """
        A fresh `Rngs` whose master seed is derived from this one and `name`.

        For nesting a sub-experiment (one point of a parameter sweep, say)
        without its draws perturbing the parent's streams.
        """
        return Rngs(derive_seed(self.seed, f"fork:{name}"))


def random_hash(rng: random.Random) -> bytes:
    """
    A 32-byte stand-in for a transaction hash.

    Real transaction hashes are keccak over signed content. The simulator does
    not sign anything, so hashes are drawn uniformly -- which is exactly the
    idealisation `paper/threat_model.md` §3.1 already makes ("idealize each
    tx_hash as an independent uniform draw over {0,1}^256").

    Deliberately NOT derived from transaction content. The hash-grinding
    adversary (A4) works by *choosing* its hashes, so content-derived hashes
    would silently fix the one input that adversary manipulates.
    """
    return rng.getrandbits(256).to_bytes(32, "big")
