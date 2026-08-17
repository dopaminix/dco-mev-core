"""
Tests for the adversary ladder and ground-truth metrics.

The theme: an adversary that does not really attack, or a metric that flatters
the defence, would make every Phase 3 result meaningless while looking fine.
So the checks here are mostly about the *baseline* -- an attack must actually
work when nothing defends against it, and must be measured as working.
"""

import pytest

from sim.agents.adversary import Attack, HashGrindingSandwicher, NaiveSandwicher
from sim.agents.adversary.grinder import (
    _shared_prefix_bits,
    victim_is_odd_one_out,
)
from sim.metrics import (
    backrun_revert_rate,
    disruption_by_victim_size,
    disruption_rate,
    evaluate_attacks,
    ordinary_swap_degradation,
    protection_distribution,
    slippage_summary,
)
from sim.rng import Rngs
from sim.world import World, WorldConfig


def _run(policy="dco", seed=0, n_blocks=250, grinding=False):
    world = World(config=WorldConfig(seed=seed, n_blocks=n_blocks, policy=policy))
    cls = HashGrindingSandwicher if grinding else NaiveSandwicher
    adversary = cls(rng=Rngs(seed).for_("adversary"))
    world.run(adversary=adversary)
    return world, adversary, evaluate_attacks(world, adversary)


# ─── The attack has to work when undefended ──────────────────────────────────

def test_attack_always_survives_the_baseline():
    """
    With no defence, a sandwich must survive every time.

    This is the check that caught the first real modelling error: the
    adversary's legs were appended to the end of the block, so the frontrun
    landed *after* its victim and the "attack" was not a sandwich at all. A
    bundle arrives through MEV-Boost with its legs already adjacent to the
    victim -- the attacker gets the position it paid for, and that placement is
    the baseline's defining property.
    """
    _, _, outcomes = _run(policy="baseline")
    assert outcomes
    assert all(o.survived for o in outcomes)
    assert disruption_rate(outcomes)["disruption_rate"] == 0.0


def test_attack_harms_its_victim_under_the_baseline():
    """
    Surviving is not enough -- the victim must actually lose something, or
    "slippage reduction" would be a ratio of zeros.
    """
    _, _, outcomes = _run(policy="baseline")
    harmed = [o for o in outcomes if o.slippage > 0]
    assert len(harmed) > 0.9 * len(outcomes)
    assert all(o.victim_attacked_out < o.victim_clean_out for o in harmed)


def test_dco_disrupts_about_five_sixths():
    """The headline, at loose tolerance -- the gate script tests it properly."""
    _, _, outcomes = _run(policy="dco")
    rate = disruption_rate(outcomes)["disruption_rate"]
    assert 0.78 < rate < 0.89, rate


# ─── Nonce structure ─────────────────────────────────────────────────────────

def test_same_eoa_legs_get_adjacent_nonces():
    """
    The premise of threat_model.md §3.1.1, which proves survival is still
    exactly 1/6 when the constrained sort is forced to place the frontrun
    first. The simulator must reproduce the premise to test the conclusion.
    """
    _, adversary, _ = _run()
    same = [a for a in adversary.attacks if a.same_eoa]
    assert same
    for a in same:
        assert a.frontrun.sender == a.backrun.sender
        assert a.backrun.nonce == a.frontrun.nonce + 1


def test_same_eoa_attacks_never_invert_their_legs():
    """
    When both legs share a sender, the constrained sort CANNOT place the
    backrun first. This is why the backrun-inversion rate is bounded by the
    different-EOA share, and it is the mechanical reason the gas-reduction
    claim fails (`metrics.md` §5.1).
    """
    _, _, outcomes = _run()
    for o in outcomes:
        if o.same_eoa:
            assert not o.backrun_before_frontrun


def test_backrun_inversion_only_among_split_eoa():
    _, _, outcomes = _run()
    b = backrun_revert_rate(outcomes)
    split_share = 1.0 - b["same_eoa_share"]
    # Every inversion comes from the split-EOA population, and at most all of
    # them can invert.
    assert b["rate"] <= split_share + 1e-9
    assert b["inverted_among_same_eoa"] == 0


# ─── The hash grinder and the ordering key ───────────────────────────────────

def test_shared_prefix_bits():
    assert _shared_prefix_bits(b"\x00" * 16, b"\x00" * 16) == 128
    assert _shared_prefix_bits(b"\x00" * 16, b"\x80" + b"\x00" * 15) == 0
    assert _shared_prefix_bits(b"\x00" * 16, b"\x01" + b"\x00" * 15) == 7


def _hash_with_key(first_key_byte: int) -> bytes:
    """
    A 32-byte hash whose ORDERING KEY starts with the given byte.

    The key is the low 128 bits (`xored[16:]`), so byte 16 is the key's most
    significant byte. Everything before it is discarded and cannot affect the
    order -- which is exactly what the first version of the grinder got wrong.
    """
    return b"\xff" * 16 + bytes([first_key_byte]) + b"\x00" * 15


def test_odd_one_out_compares_key_bits_not_hash_bits():
    """
    The attacker loses when ITS OWN two legs share the longest key prefix,
    because a trie order cannot place the victim between them -- `f < v < b`
    is then unreachable whatever R turns out to be.

    The high 128 bits must be ignored. Measured against the real key over 300
    triples, a prefix over the full hash predicts reachability 53.3% of the
    time -- a coin flip -- and one over the key bits predicts it 100%.
    """
    f = _hash_with_key(0b1010_0000)
    b = _hash_with_key(0b1010_0001)     # key very close to f
    v = _hash_with_key(0b0101_0000)     # key far from both
    assert victim_is_odd_one_out(f, v, b)

    # Swap roles: the victim's key is now the close one, which is what the
    # attacker grinds for, so it is no longer the odd one out.
    assert not victim_is_odd_one_out(f, b, v)


def test_high_hash_bits_do_not_affect_the_verdict():
    """The discarded 128 bits must make no difference."""
    f, v, b = (_hash_with_key(x) for x in (0b1010_0000, 0b0101_0000, 0b1010_0001))
    scrambled = [bytes(range(16)) + h[16:] for h in (f, v, b)]
    assert victim_is_odd_one_out(f, v, b) == victim_is_odd_one_out(*scrambled)


def _pooled_disruption(policy: str, grinding: bool, seeds=(0, 1, 2)) -> float:
    """
    Disruption pooled over several seeds.

    Pooling rather than comparing two single runs: at ~250 attacks the standard
    error on the survival proportion is ~2.4pp, so two noisy runs differ by 3-5
    points routinely and a test built on their difference fails at random.
    """
    disrupted = total = 0
    for seed in seeds:
        _, _, outcomes = _run(policy=policy, seed=seed, grinding=grinding)
        disrupted += sum(1 for o in outcomes if not o.survived)
        total += len(outcomes)
    return disrupted / total


def test_grinding_collapses_disruption_under_the_xor_key():
    """
    **V7's core.** Under the unsound XOR key, grinding hashes must measurably
    break DCO -- driving disruption from ~83.3% toward the 74.9% that
    `threat_model.md` §3.1.2 measured.

    And it needs no knowledge of R, which is why no value of k defends against
    it: the reachable orderings are fixed by the hashes alone, before R exists.
    """
    ground = _pooled_disruption("dco_xor", grinding=True)
    assert ground < 0.80, ground


def test_grinding_is_useless_against_the_corrected_key():
    """
    The other half of V7, and the half that justifies the construction:
    hashing the concatenation destroys the trie structure the XOR preserved,
    so grinding buys nothing and disruption does NOT collapse.

    Asserted as "does not collapse" rather than "equals the naive rate",
    because the meaningful failure is the collapse -- and comparing two noisy
    run means tests sampling luck instead.
    """
    ground = _pooled_disruption("dco", grinding=True)
    assert ground > 0.80, ground


# ─── Metrics ─────────────────────────────────────────────────────────────────

def test_slippage_reduction_is_zero_under_the_baseline():
    """No defence, no harm removed. Guards against a metric that flatters."""
    _, _, outcomes = _run(policy="baseline")
    assert slippage_summary(outcomes)["slippage_reduction"] == 0.0


def test_protection_is_all_or_nothing():
    """
    Historically 73.6% of victims recover >=99% and 16.0% recover <=1%, with
    only 38 of 368 in between. Protection is close to binary, which is not what
    "an 85% reduction" suggests, and is worth asserting as a shape.
    """
    _, _, outcomes = _run()
    p = protection_distribution(outcomes)
    in_between = 1.0 - p["fully_protected_share"] - p["unprotected_share"]
    assert in_between < 0.20, in_between


def test_unprotected_share_tracks_the_survival_rate():
    """
    The unprotected share IS the 1/6 the Lemma predicts -- the aggregate and
    the per-victim distribution have to agree, or one of them is wrong.
    """
    _, _, outcomes = _run()
    survival = disruption_rate(outcomes)["survival_rate"]
    unprotected = protection_distribution(outcomes)["unprotected_share"]
    assert abs(unprotected - survival) < 0.08, (survival, unprotected)


def test_faithful_convention_is_never_kinder_than_the_historical_one():
    """
    Requiring a displaced backrun to hold what it sells can only leave the
    victim the same or worse off, never better -- the backrun's trade is what
    partially undoes the frontrun's price push.
    """
    _, _, outcomes = _run()
    for o in outcomes:
        assert o.residual_faithful >= o.residual - 1


def test_ordinary_swaps_are_mostly_unharmed():
    """
    The honesty line. Historically <=16.7% of ordinary swaps see >1% worse
    execution, stated as an upper bound because tolerance is unobservable on
    chain. The simulator should sit at or below it.
    """
    world, _, _ = _run()
    g = ordinary_swap_degradation(world)
    assert g["n"] > 100
    assert g["degraded_beyond_1pct_share"] <= 0.167


def test_disruption_is_flat_across_victim_size():
    """
    The uniformity Lemma predicts the permutation does not know or care how
    large a trade is. Historically flat at ~83% over three orders of magnitude.
    """
    _, _, outcomes = _run(n_blocks=500)
    buckets = disruption_by_victim_size(outcomes)
    assert len(buckets) == 4
    rates = [b["disruption_rate"] for b in buckets]
    assert max(rates) - min(rates) < 0.15, rates


def test_attack_record_survival_logic():
    """`Attack.survives` is the definition everything else rests on."""
    from sim.execution import Tx

    def tx(h):
        return Tx(tx_hash=bytes([h]) * 32, sender="0xa", nonce=0,
                  pool_id="p0", direction="0to1", amount_in=1)

    f, v, b = tx(1), tx(2), tx(3)
    attack = Attack(height=0, pool_id="p0", frontrun=f, victim=v, backrun=b,
                    attacker_id="0xa", same_eoa=True)

    assert attack.survives({f.key(): 0, v.key(): 1, b.key(): 2})
    assert not attack.survives({f.key(): 0, v.key(): 2, b.key(): 1})
    assert not attack.survives({f.key(): 2, v.key(): 1, b.key(): 0})
    assert not attack.survives({f.key(): 0, v.key(): 1})       # leg missing
    assert attack.backrun_before_frontrun({f.key(): 2, v.key(): 1, b.key(): 0})
