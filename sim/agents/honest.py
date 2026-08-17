"""
honest.py — Ordinary traders and the arbitrageurs that keep pools sane.

Honest traders are the background population. They matter for three reasons
beyond realism:

  1. They set **n**, the block size, which is the denominator of the
     multi-candidate bound `w/n`.
  2. They are the **collateral damage** measurement. `paper/metrics.md` §5.2
     can only bound ordinary-user harm at "<=16.7% see >1% worse execution",
     because slippage tolerance is unobservable on chain. Here it is an input,
     so the bound becomes a measurement -- and it is the paper's honesty line,
     so it needs to be right.
  3. They provide the **nonce chains** that make the constrained sort do
     anything at all. Shapes are resampled from real blocks
     (`sim/calibration.BlockShapeSampler`) rather than fitted, because the
     distribution is heavy-tailed and the tail is where the sort departs most
     from a plain shuffle.

Arbitrageurs exist for one narrow purpose: without them, pool prices random-
walk away from anything sensible after a few thousand blocks and trade sizes
stop meaning what they meant when they were calibrated. They keep the
environment stationary. **They are not a subject of study**, and no result
should depend on their behaviour -- if one does, that is a bug in the
experiment, not a finding.
"""

import random

from sim.calibration import POOLS_TOUCHED_PER_BLOCK, SWAP_TX_SHARE
from sim.execution import Pool, Tx
from sim.rng import random_hash


def make_trader_id(index: int) -> str:
    """A stable pseudo-address. Hex-shaped for legibility in dumps."""
    return f"0x{index:040x}"


def honest_txs(
    rng: random.Random,
    chain_lengths: list[int],
    pools: list[Pool],
    gas_eth: float,
    slippage_tolerance: float,
    swap_share: float = SWAP_TX_SHARE,
    pools_touched: int = int(POOLS_TOUCHED_PER_BLOCK),
    size_frac_range: tuple[float, float] = (0.0001, 0.01),
    start_index: int = 0,
) -> list[Tx]:
    """
    One block's worth of honest traffic: mostly non-swap, a thin layer of swaps.

    `chain_lengths` is the block's nonce-chain shape from `BlockShapeSampler`
    -- one entry per sender, giving how many transactions that sender sends.
    Each sender's transactions are emitted in nonce order, which is what the
    ordering policies are then obliged to preserve.

    **Only `swap_share` of transactions touch a pool at all** (measured: 5.3%).
    The rest are `role="filler"` -- they occupy positions, carry nonces and
    burn gas, but cannot be affected by ordering. Modelling them is not
    decoration: they are most of `n`, and `n` is the denominator of the `w/n`
    multi-candidate bound, which `threat_model.md` §3.1 insists must count the
    whole block rather than the DEX-relevant subset.

    Swaps are confined to a **random subset of `pools_touched` pools** rather
    than spread over all of them, because that is what the chain does: ~16
    pools per block at ~1.27 swaps each. Concentrating traffic into a few pools
    instead produced ~35 swaps per pool and a 40% revert rate -- realistic
    density is what keeps ordinary-user harm at a believable level, and that
    harm figure is the paper's honesty line.

    Trade size is a fraction of the pool's input-side reserve, so a trade means
    the same thing in a large pool as a small one.

    `min_amount_out` is built from the quote *at submission time* against the
    sender's tolerance, which is how a real DEX UI builds it. This is the field
    that makes ordinary-user reverts measurable, and it is why
    `slippage_tolerance` must be swept rather than fixed
    (`simulation_design.md` §5.2).
    """
    txs: list[Tx] = []
    lo, hi = size_frac_range
    active = rng.sample(pools, min(pools_touched, len(pools)))

    for i, chain_len in enumerate(chain_lengths):
        sender = make_trader_id(start_index + i)
        for nonce in range(chain_len):
            if rng.random() >= swap_share:
                txs.append(
                    Tx(
                        tx_hash=random_hash(rng),
                        sender=sender,
                        nonce=nonce,
                        pool_id="",           # not a swap
                        direction="0to1",
                        amount_in=0,
                        gas_eth=gas_eth,
                        agent_id=sender,
                        role="filler",
                    )
                )
                continue

            pool = rng.choice(active)
            direction = rng.choice(("0to1", "1to0"))
            reserve_in = pool.r0 if direction == "0to1" else pool.r1
            amount_in = max(1, int(reserve_in * rng.uniform(lo, hi)))

            quoted = pool.quote(direction, amount_in)
            txs.append(
                Tx(
                    tx_hash=random_hash(rng),
                    sender=sender,
                    nonce=nonce,
                    pool_id=pool.pool_id,
                    direction=direction,
                    amount_in=amount_in,
                    min_amount_out=int(quoted * (1.0 - slippage_tolerance)),
                    gas_eth=gas_eth,
                    agent_id=sender,
                    role="honest",
                )
            )
    return txs


def rebalance_amount(pool: Pool, reference_price: float) -> tuple[str, int]:
    """
    The exact swap that restores `pool` to `reference_price`, ignoring fees.

    For a constant-product pool with reserves (x, y), invariant k = xy and
    price p = y/x, swapping to reach a target price p* means reaching reserves
    x* = sqrt(k / p*), y* = sqrt(k * p*). So:

        x* > x  =>  sell (x* - x) of token0   ("0to1")
        x* < x  =>  sell (y* - y) of token1   ("1to0")

    Solving exactly rather than nudging is the whole point. An earlier version
    traded a fraction of the reserve proportional to the gap, capped at 5%,
    which cannot close a large gap in one block -- so gaps compounded and
    prices drifted by four orders of magnitude over 200 blocks. Log-price under
    proportional trading is a multiplicative random walk with unbounded
    variance, so an arbitrageur that only ever removes a *fraction* of the gap
    loses the race by construction.

    Fees mean the restored price lands slightly short of the target, inside the
    fee band. That is correct behaviour, not residual error: real arbitrage is
    unprofitable within the spread, which is exactly why pools sit near, not
    at, the reference price.
    """
    k = pool.r0 * pool.r1
    if k <= 0 or reference_price <= 0:
        return "0to1", 0

    target_r0 = int((k / reference_price) ** 0.5)
    if target_r0 > pool.r0:
        return "0to1", target_r0 - pool.r0

    target_r1 = int((k * reference_price) ** 0.5)
    return "1to0", max(0, target_r1 - pool.r1)


def arbitrage_swaps(
    rng: random.Random,
    pools: list[Pool],
    reference_prices: dict[str, float],
    gas_eth: float,
    start_index: int,
    threshold: float = 0.002,
) -> list[Tx]:
    """
    One swap per pool that has drifted more than `threshold` from reference.

    Their job is to keep the environment stationary -- without them, pool
    prices random-walk away from the scale the trade sizes were calibrated
    against, and a "1% trade" stops meaning what it meant. **They are not a
    subject of study**; no reported result may depend on their behaviour.

    Each arbitrageur is a distinct single-transaction sender, so they add to
    `n` without adding nonce chains, matching the real pattern where 95% of
    senders send exactly one transaction per block.
    """
    txs: list[Tx] = []
    for j, pool in enumerate(pools):
        ref = reference_prices.get(pool.pool_id)
        if not ref or pool.r0 <= 0:
            continue
        if abs((pool.price() - ref) / ref) < threshold:
            continue

        direction, amount_in = rebalance_amount(pool, ref)
        if amount_in <= 0:
            continue

        sender = make_trader_id(start_index + j)
        txs.append(
            Tx(
                tx_hash=random_hash(rng),
                sender=sender,
                nonce=0,
                pool_id=pool.pool_id,
                direction=direction,
                amount_in=amount_in,
                min_amount_out=0,       # arbitrage takes what it gets
                gas_eth=gas_eth,
                agent_id=sender,
                role="arb",
            )
        )
    return txs
