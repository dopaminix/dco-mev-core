"""
Controls for the D5 head-to-head table.

The table's headline claim is a **null** — that three independently implemented
uniform permutations agree — and a null is only worth reporting if the
instrument could have detected a difference. These check both halves: that the
agreement holds, and that the harness would notice if it did not.
"""

import pytest

from simulations.sim_defense_comparison import CELLS, ISOLATED_PAIRS, run_cell

SEEDS = (41, 42)
BLOCKS = 40


@pytest.fixture(scope="module")
def rows():
    return {label: run_cell(label, policy, m, delay,
                            n_blocks=BLOCKS, seeds=SEEDS)
            for label, policy, m, delay in CELLS}


def test_every_isolated_pair_names_real_cells(rows):
    """Gate 4 is only meaningful if its pairs exist."""
    for a, b, _ in ISOLATED_PAIRS:
        assert a in rows and b in rows


def test_uniform_permutations_agree(rows):
    """
    DCO's constrained sort, Π³'s PRG shuffle and MEVade's keyed sort share no
    code and must still land together, because all three are uniform
    permutations. Disagreement means one of them is not what it claims.
    """
    labels = ("DCO", "Pi3 (bare)", "MEVade")
    rates = [rows[l]["disruption_rate"] for l in labels]
    tol = 4 * max(rows[l]["survival_se"] for l in labels)
    assert max(rates) - min(rates) < tol


def test_only_the_unconstrained_policies_produce_invalid_blocks(rows):
    """
    The single dimension separating the first three rows. If a nonce-safe
    policy ever invalidates a block, or an unconstrained one stops doing so,
    the comparison's central column is meaningless.
    """
    for label, row in rows.items():
        if row["nonce_constrained"]:
            assert row["invalid_block_rate"] == 0, f"{label} invalidated a block"
        else:
            assert row["invalid_block_rate"] > 0.9, (
                f"{label} is unconstrained but kept nonce order — the policy "
                f"has stopped modelling a free permutation")


def test_chunking_costs_five_times_the_user_gas(rows):
    """Axis B8, read straight off the comparison table."""
    assert (rows["DCO + chunking"]["user_gas_eth"]
            / rows["DCO"]["user_gas_eth"]) == pytest.approx(5.0, abs=0.05)


def test_xor_key_is_invisible_without_a_grinder(rows):
    """
    Not a bug. Only 4 of 6 orderings are reachable under the XOR key, but that
    averages back to 1/6 over hashes, so a non-adaptive adversary cannot see
    it — which is exactly §5.2's methodological point. If this test ever starts
    failing, either the adversary has gained grinding or the key has changed.
    """
    gap = abs(rows["DCO-XOR"]["disruption_rate"] - rows["DCO"]["disruption_rate"])
    tol = 4 * max(rows["DCO-XOR"]["survival_se"], rows["DCO"]["survival_se"])
    assert gap < tol, (
        f"DCO-XOR and DCO differ by {gap:.3f}; the XOR flaw should be "
        f"invisible to this adversary")
