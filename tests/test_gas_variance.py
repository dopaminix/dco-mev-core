"""
Controls for the gas-unpredictability measurement.

The measurement reweights gas post-hoc rather than changing execution
semantics, so it is only trustworthy if it returns exactly zero in the two
cases where zero is provable. Both are checked here rather than only inside the
script, so a change to ordering, execution or gas accounting that breaks the
invariant fails in the suite rather than silently in a figure.
"""

from simulations.measure_gas_variance import measure


def test_fixed_ordering_has_no_gas_variance():
    """
    The baseline permutes nothing, so redrawing R cannot change which
    transactions revert. Any variance here is a harness bug, not a finding.
    """
    result = measure("baseline", n_blocks=8, n_draws=12, seed=5,
                     with_adversary=True)
    for row in result["rows"]:
        assert row["cv"] == 0, f"baseline varied at rho={row['rho']}"
        assert row["spread"] == 0


def test_flat_gas_is_invariant_to_ordering():
    """
    At rho = 1 a revert costs exactly what a success costs, so block gas is a
    property of the transaction *set* alone. This is what `execute_block`
    implements (its docstring: gas is charged either way), and it is the reason
    the reweighting has to happen outside it -- a nonzero value here would mean
    the measurement is reading something other than reverts.
    """
    result = measure("dco", n_blocks=8, n_draws=12, seed=5, with_adversary=True)
    flat = [row for row in result["rows"] if row["rho"] == 1.0]
    assert flat, "rho=1.0 control missing from the grid"
    for row in flat:
        assert row["cv"] == 0
        assert row["spread"] == 0


def test_variance_is_monotone_in_revert_discount_and_density():
    """
    Two sanity directions. Cheaper reverts must widen the spread, and a block
    with more swaps in it must too -- only a swap can revert on ordering, which
    is the structural reason the effect is small on real blocks.
    """
    ordinary = measure("dco", n_blocks=8, n_draws=12, seed=5,
                       with_adversary=True)
    saturated = measure("dco", n_blocks=8, n_draws=12, seed=5,
                        with_adversary=True, swap_share=1.0)

    spreads = [row["spread"] for row in ordinary["rows"]]
    assert spreads == sorted(spreads), "spread should grow as rho falls"

    for a, b in zip(ordinary["rows"], saturated["rows"]):
        assert b["spread"] >= a["spread"], (
            f"saturated block not worse at rho={a['rho']}")
