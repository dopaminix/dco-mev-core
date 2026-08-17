"""
test_persistence.py — the price-impact-persistence estimator.

The measurement this backs is the one that collapses A3's +44.8%/−58.9%
bracket, so the tests are written against the two ways it could produce a
confident wrong number: a mis-signed price convention (which would make ρ
meaningless while still looking like a plausible distribution) and a
denominator small enough to manufacture any ρ at all.
"""

import pytest

from dco.detection.persistence import (
    HORIZONS,
    build_record,
    displacement_bps,
    persistence_ratio,
    sign_agreement,
    summarise,
)
from dco.detection.pool_state import price_from_state


# ─── price conventions ───────────────────────────────────────────────────────

def test_v2_price_is_token1_per_token0():
    state = {"version": "v2", "r0": 100, "r1": 300}
    assert price_from_state(state) == 3.0


def test_v3_price_from_sqrt_price_matches_virtual_reserves():
    """
    The two definitions are algebraically identical; this pins that they agree
    numerically too, because `price_from_state` deliberately takes the
    sqrt-price path and the virtual reserves are what everything else uses.
    """
    from dco.detection.pool_state import virtual_reserves

    liquidity, sqrt_price = 10**18, 3 * (1 << 96)   # price 9.0
    r0, r1 = virtual_reserves(liquidity, sqrt_price)
    state = {"version": "v3", "sqrt_price_x96": sqrt_price, "r0": r0, "r1": r1}

    assert price_from_state(state) == pytest.approx(9.0)
    assert r1 / r0 == pytest.approx(9.0, rel=1e-9)


def test_v3_price_survives_zero_liquidity():
    """
    Price is well defined with no liquidity in range; virtual reserves are not.
    A pool that empties out is exactly the case that must not be dropped
    silently, so the sqrt-price path is the one that has to work.
    """
    state = {"version": "v3", "sqrt_price_x96": 2 * (1 << 96)}
    assert price_from_state(state) == pytest.approx(4.0)


# ─── the estimator ───────────────────────────────────────────────────────────

def test_displacement_bps_signed():
    assert displacement_bps(100.0, 101.0) == pytest.approx(100.0)
    assert displacement_bps(100.0, 99.0) == pytest.approx(-100.0)
    assert displacement_bps(100.0, 100.0) == 0.0


def test_persistence_fully_persistent_is_one():
    assert persistence_ratio(100.0, 110.0, 110.0) == pytest.approx(1.0)


def test_persistence_fully_reverted_is_zero():
    assert persistence_ratio(100.0, 110.0, 100.0) == pytest.approx(0.0)


def test_persistence_half_reverted():
    assert persistence_ratio(100.0, 110.0, 105.0) == pytest.approx(0.5)


def test_persistence_is_sign_invariant():
    """A downward displacement decaying halfway must give the same ρ as an
    upward one. If it did not, ρ would be a function of trade direction and
    the pooled median would be meaningless."""
    up = persistence_ratio(100.0, 110.0, 105.0)
    down = persistence_ratio(100.0, 90.0, 95.0)
    assert up == pytest.approx(down)


def test_persistence_not_clipped():
    """ρ>1 (kept moving) and ρ<0 (overshot back past the start) are real
    observations, and clipping them would flatter the distribution."""
    assert persistence_ratio(100.0, 110.0, 120.0) == pytest.approx(2.0)
    assert persistence_ratio(100.0, 110.0, 90.0) == pytest.approx(-1.0)


def test_persistence_none_on_zero_denominator():
    """Not 0.0, not 1.0 — both would assert something the data does not say."""
    assert persistence_ratio(100.0, 100.0, 105.0) is None


# ─── the sign convention, which is the estimator's licence ───────────────────

@pytest.mark.parametrize("direction,p_close,expected", [
    # Victim sells token0: r0 up, r1 down, so price = r1/r0 falls.
    ("0to1", 99.0, True),
    ("0to1", 101.0, False),
    # Victim sells token1: price rises.
    ("1to0", 101.0, True),
    ("1to0", 99.0, False),
])
def test_sign_agreement_follows_victim_direction(direction, p_close, expected):
    rec = build_record(100.0, p_close, {4: p_close}, direction, 0.003)
    assert rec["sign_agrees"] is expected


def test_sign_agreement_reports_rate_over_material_records_only():
    """Sub-basis-point residues are dust and must not vote."""
    material_agree = build_record(100.0, 99.0, {4: 99.0}, "0to1", 0.003)
    material_disagree = build_record(100.0, 101.0, {4: 101.0}, "0to1", 0.003)
    dust = build_record(100.0, 100.0001, {4: 100.0001}, "0to1", 0.003)

    sa = sign_agreement([material_agree, material_disagree, dust])
    assert sa["n"] == 2
    assert sa["agree"] == pytest.approx(0.5)


# ─── the three ways ρ misleads ───────────────────────────────────────────────

def test_quiet_pool_is_flagged_and_gives_rho_exactly_one():
    """No trade between N and N+k means bit-identical reserves. That is a true
    ρ=1, but by a mechanism ('nobody looked') distinct from arbitrage losing,
    so it has to be separable."""
    rec = build_record(100.0, 110.0, {4: 110.0}, "1to0", 0.003)
    assert rec["quiet"][4] is True
    assert rec["rho"][4] == pytest.approx(1.0)


def test_moved_pool_is_not_quiet():
    rec = build_record(100.0, 110.0, {4: 109.999}, "1to0", 0.003)
    assert rec["quiet"][4] is False


def test_arbitrageable_compares_against_the_pools_own_fee():
    """A 5 bps V3 pool and a 30 bps V2 pool have different correction floors,
    so a global constant would misclassify one of them."""
    disp_10bps = 100.0 * (1 + 10 / 1e4)
    cheap = build_record(100.0, disp_10bps, {4: disp_10bps}, "1to0", 0.0005)
    dear = build_record(100.0, disp_10bps, {4: disp_10bps}, "1to0", 0.003)
    assert cheap["arbitrageable"] is True
    assert dear["arbitrageable"] is False


def test_threshold_filters_small_denominators():
    tiny = build_record(100.0, 100.01, {4: 100.02}, "1to0", 0.003)   # 1 bp
    big = build_record(100.0, 110.0, {4: 105.0}, "1to0", 0.003)      # 1000 bp

    kept_all = summarise([tiny, big], 4, threshold_bps=0.0)
    kept_material = summarise([tiny, big], 4, threshold_bps=30.0)
    assert kept_all["n"] == 2
    assert kept_material["n"] == 1
    assert kept_material["median"] == pytest.approx(0.5)


# ─── aggregation ─────────────────────────────────────────────────────────────

def _rec(rho_at_4: float, disp_bps: float = 1000.0) -> dict:
    """A record whose ρ at every horizon is `rho_at_4`."""
    p_close = 100.0 * (1 + disp_bps / 1e4)
    p_later = 100.0 + rho_at_4 * (p_close - 100.0)
    return build_record(100.0, p_close, {h: p_later for h in HORIZONS},
                        "1to0", 0.003)


def test_summarise_three_way_split_partitions_the_sample():
    recs = [_rec(r) for r in (0.0, 0.05, 0.5, 0.95, 1.0)]
    s = summarise(recs, 4, threshold_bps=30.0)
    assert s["n"] == 5
    assert s["frac_transient"] + s["frac_middle"] + s["frac_persistent"] == \
        pytest.approx(1.0)
    assert s["frac_transient"] == pytest.approx(2 / 5)
    assert s["frac_persistent"] == pytest.approx(2 / 5)


def test_summarise_median_is_robust_to_a_heavy_tail():
    """One absurd ρ must move the mean and not the median — the reason the
    median is the reported statistic."""
    recs = [_rec(r) for r in (0.1, 0.2, 0.3)] + [_rec(500.0)]
    s = summarise(recs, 4, threshold_bps=30.0)
    assert s["median"] < 1.0
    assert s["mean"] > 100.0


def test_summarise_reports_deciles_so_bimodality_cannot_hide():
    """A 50/50 mix of fully-transient and fully-persistent has a median near
    the middle that no single observation supports. The deciles are what make
    that visible."""
    recs = [_rec(0.0) for _ in range(50)] + [_rec(1.0) for _ in range(50)]
    s = summarise(recs, 4, threshold_bps=30.0)
    assert s["frac_middle"] == 0.0
    assert s["deciles"]["p10"] == pytest.approx(0.0)
    assert s["deciles"]["p90"] == pytest.approx(1.0)


def test_summarise_empty_selection_is_not_an_error():
    s = summarise([_rec(0.5, disp_bps=1.0)], 4, threshold_bps=30.0)
    assert s["n"] == 0
    assert "median" not in s


def test_exclude_quiet_removes_untraded_pools():
    quiet = build_record(100.0, 110.0, {4: 110.0}, "1to0", 0.003)
    traded = build_record(100.0, 110.0, {4: 105.0}, "1to0", 0.003)
    assert summarise([quiet, traded], 4, threshold_bps=30.0)["n"] == 2
    assert summarise([quiet, traded], 4, threshold_bps=30.0,
                     exclude_quiet=True)["n"] == 1


# ─── the checkpoint round-trip ───────────────────────────────────────────────

def test_normalise_restores_int_horizon_keys_after_json_roundtrip():
    """
    Regression: `json.dumps` stringifies dict keys, so a resumed run mixes
    string-keyed cached records with int-keyed fresh ones. `summarise` looks
    up by int, so without normalisation the cached majority is silently
    dropped and the report prints a smaller n with no error.
    """
    import json as _json

    from simulations.measure_persistence import normalise

    rec = build_record(100.0, 110.0, {h: 105.0 for h in HORIZONS}, "1to0", 0.003)
    roundtripped = _json.loads(_json.dumps(rec))

    assert summarise([roundtripped], 4, threshold_bps=30.0)["n"] == 0
    assert summarise([normalise(roundtripped)], 4, threshold_bps=30.0)["n"] == 1
    assert normalise(roundtripped)["rho"][4] == pytest.approx(0.5)


# ─── degenerate pool states ──────────────────────────────────────────────────

def test_degenerate_displacement_is_flagged_and_excluded():
    """
    One record in 1,449 of the real data is a V3 pool whose pre-state carried a
    garbage sqrt_price, giving a 1.0e33 bp "move". The median shrugs it off;
    the mean and any weighted statistic do not.
    """
    sane = _rec(0.5)
    broken = build_record(1e-30, 1.0, {h: 1.0 for h in HORIZONS}, "1to0", 0.003)

    assert broken["degenerate"] is True
    assert sane["degenerate"] is False

    s = summarise([sane, broken], 4, threshold_bps=30.0)
    assert s["n"] == 1
    assert s["n_degenerate"] == 1
    assert s["mean"] == pytest.approx(0.5)


def test_large_but_real_moves_are_kept():
    """A 550% single-block move happens in thin pools with large victims, and
    those are the attacks most worth measuring. The guard must not eat them."""
    rec = _rec(0.5, disp_bps=5.5e4)
    assert rec["degenerate"] is False
    assert summarise([rec], 4, threshold_bps=30.0)["n"] == 1


def test_extreme_rho_is_counted_not_silently_averaged():
    """
    A pool drained some blocks after the attack yields |ρ| in the millions.
    That is a true observation about that pool and not a measurement of impact
    decay, and it passes the degeneracy guard because the guard bounds the
    *denominator*. It must not be able to hide inside an aggregate.
    """
    recs = [_rec(r) for r in (0.9, 1.0, 1.0)] + [_rec(-6.8e7)]
    s = summarise(recs, 4, threshold_bps=30.0)
    assert s["n"] == 4
    assert s["n_extreme"] == 1
    assert s["median"] == pytest.approx(1.0)
    assert s["min"] == pytest.approx(-6.8e7)
    assert s["mean"] < -1e6          # the statistic the report refuses to print
