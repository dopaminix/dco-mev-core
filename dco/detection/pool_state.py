"""
pool_state.py — Reconstruct AMM pool state and simulate swaps against it.

This is the machinery behind the victim-slippage metric (see
`simulations/measure_slippage.py`). The question it answers is
counterfactual: *what would the victim have received had the frontrun not
been placed ahead of it?* Answering that needs (a) the pool's state at the
moment just before the attacker's frontrun executed, and (b) a model of
the pool that can be run forward over an arbitrary ordering of the three
sandwich transactions.

Why this metric and not attacker profit
---------------------------------------
Attacker profit requires attributing token flows to an account, which is
where `paper/detector_validation.md` Finding 8 bites: the per-pool formula
`backrun_out - frontrun_in` manufactures values on multi-hop routes, and
full attribution needs traces. Victim slippage needs none of that. It is
computed from the pool's own reserves and the victim's own trade size, so
it is well defined for every detection regardless of how the attacker
routed. It also measures the quantity a reader actually cares about —
harm to users — rather than gain to attackers.

Fidelity, and how it is checked
-------------------------------
Uniswap V2 is modelled exactly: the pool *is* a constant-product curve
with a 0.3% fee, and `Sync` events give true reserves.

Uniswap V3 is modelled as a constant-product curve over the *virtual*
reserves implied by the active liquidity, x = L/sqrt(P) and y = L*sqrt(P).
This is exact while the swap stays inside one tick range (L constant) and
approximate once it crosses a tick boundary. Rather than assume that, every
simulation is **validated against the chain**: the original ordering is
replayed and the predicted outputs are compared with the amounts the Swap
events actually recorded. A detection whose replay does not reproduce the
observed amounts is flagged and excluded from the headline aggregate. That
turns a modelling assumption into a measured, per-detection property, and
it catches the other thing that breaks a simulation — an unrelated third
party trading the same pool in between the sandwich legs.
"""

from data.rpc_client import w3

WETH = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"

# Uniswap V2 emits Sync(uint112 reserve0, uint112 reserve1) from _update() on
# every state change -- swap, mint, burn, skim -- which makes it a more
# reliable reserve source than replaying Swap events alone.
SYNC_TOPIC = w3.keccak(text="Sync(uint112,uint112)").hex()

# Selectors are derived rather than pasted so a typo cannot silently return
# the wrong storage slot.
def _sel(sig: str) -> str:
    return "0x" + w3.keccak(text=sig)[:4].hex()


SEL_TOKEN0 = _sel("token0()")
SEL_TOKEN1 = _sel("token1()")
SEL_GET_RESERVES = _sel("getReserves()")
SEL_SLOT0 = _sel("slot0()")
SEL_LIQUIDITY = _sel("liquidity()")
SEL_FEE = _sel("fee()")

# Uniswap V2 and every fork we detect (Sushi, etc.) charge 30 bps, taken from
# the input amount: amount_in_after_fee = amount_in * 997 / 1000.
V2_FEE_NUM, V2_FEE_DEN = 3, 1000
V3_FEE_DEN = 1_000_000  # V3 fee() is in hundredths of a bip


# ─── Pure math: no RPC below this line until _call() ─────────────────────────

def cpmm_amount_out(amount_in: int, reserve_in: int, reserve_out: int,
                    fee_num: int = V2_FEE_NUM, fee_den: int = V2_FEE_DEN) -> int:
    """
    Constant-product output for an exact-input swap, with the fee taken on
    the way in. This is Uniswap V2's `getAmountOut` with the fee left as a
    parameter so the same function serves V3's virtual reserves.

    Integer arithmetic and floor division throughout, matching the contract.
    """
    if amount_in <= 0 or reserve_in <= 0 or reserve_out <= 0:
        return 0
    amount_in_with_fee = amount_in * (fee_den - fee_num)
    numerator = amount_in_with_fee * reserve_out
    denominator = reserve_in * fee_den + amount_in_with_fee
    return numerator // denominator


def apply_swap(state: dict, direction: str, amount_in: int) -> tuple[dict, int]:
    """
    Run one exact-input swap through `state`, returning (new_state, amount_out).

    `direction` follows the detector's convention: "0to1" sells token0 for
    token1. The returned state is a new dict; the input is not mutated, so a
    caller can replay several orderings from the same starting point.
    """
    r0, r1 = state["r0"], state["r1"]
    fee_num, fee_den = state["fee_num"], state["fee_den"]

    if direction == "0to1":
        out = cpmm_amount_out(amount_in, r0, r1, fee_num, fee_den)
        new = {**state, "r0": r0 + amount_in, "r1": r1 - out}
    else:
        out = cpmm_amount_out(amount_in, r1, r0, fee_num, fee_den)
        new = {**state, "r0": r0 - out, "r1": r1 + amount_in}

    # cpmm_amount_out is strictly below reserve_out for any positive input, so
    # a well-formed leg cannot drain the pool. This guard is for a malformed
    # one -- a negative or absurd amount from a corrupted record -- where the
    # alternative is negative reserves silently producing nonsense economics
    # downstream instead of an error here.
    if new["r0"] <= 0 or new["r1"] <= 0:
        raise ValueError("simulated swap drains the pool")
    return new, out


def simulate_sequence(state: dict, legs: list[dict]) -> dict[str, int]:
    """
    Apply `legs` in order to `state`, returning {leg id: amount_out}.

    Each leg is {"id": str, "direction": "0to1"|"1to0", "amount_in": int}.
    Exact-input semantics: every leg spends the amount it actually spent
    on-chain, which is the same "replay as executed" assumption
    `simulations/replay_through_dco.py` makes -- an attacker facing DCO
    would size its legs differently, but that is an adaptive-attacker
    question, deliberately out of scope here.
    """
    outs: dict[str, int] = {}
    cur = state
    for leg in legs:
        cur, out = apply_swap(cur, leg["direction"], leg["amount_in"])
        outs[leg["id"]] = out
    return outs


def virtual_reserves(liquidity: int, sqrt_price_x96: int) -> tuple[int, int]:
    """
    Uniswap V3 active liquidity as constant-product virtual reserves.

    With P the price of token0 in units of token1 and sqrt(P) held in Q64.96
    fixed point, the invariant inside a tick range is x*y = L^2 with
        x = L / sqrt(P)   (token0)
        y = L * sqrt(P)   (token1)
    """
    if liquidity <= 0 or sqrt_price_x96 <= 0:
        raise ValueError("degenerate V3 state (zero liquidity or price)")
    q96 = 1 << 96
    r0 = (liquidity * q96) // sqrt_price_x96
    r1 = (liquidity * sqrt_price_x96) // q96
    if r0 <= 0 or r1 <= 0:
        raise ValueError("V3 virtual reserves underflow to zero")
    return r0, r1


# ─── Chain access ────────────────────────────────────────────────────────────

_call_cache: dict[tuple[str, str, int | str], bytes] = {}


def _call(pool: str, selector: str, block: int | str = "latest") -> bytes:
    key = (pool, selector, block)
    if key not in _call_cache:
        _call_cache[key] = bytes(w3.eth.call(
            {"to": w3.to_checksum_address(pool), "data": selector},
            block_identifier=block,
        ))
    return _call_cache[key]


def _words(raw: bytes) -> list[int]:
    return [int.from_bytes(raw[i:i + 32], "big") for i in range(0, len(raw), 32)]


def pool_tokens(pool: str) -> tuple[str, str]:
    """(token0, token1), lowercase. Immutable, so cached without a block tag."""
    t0 = "0x" + _call(pool, SEL_TOKEN0)[-20:].hex()
    t1 = "0x" + _call(pool, SEL_TOKEN1)[-20:].hex()
    return t0.lower(), t1.lower()


def v3_fee(pool: str) -> int:
    """V3 fee in hundredths of a bip (3000 == 0.30%). Immutable per pool."""
    return _words(_call(pool, SEL_FEE))[0]


_logs_cache: dict[tuple[int, str], dict[str, list]] = {}


def _pool_logs(pool: str, block_number: int, topic: str) -> list:
    """
    Logs of one topic emitted by one pool in one block.

    Queried block-wide and indexed by address rather than filtered per pool
    at the node: a block holding three sandwiches in three pools then costs
    one eth_getLogs instead of three, and the blocks in this dataset were
    selected precisely because they hold several.
    """
    key = (block_number, topic)
    if key not in _logs_cache:
        logs = w3.eth.get_logs({
            "fromBlock": block_number, "toBlock": block_number, "topics": [topic],
        })
        index: dict[str, list] = {}
        for log in logs:
            index.setdefault(log["address"].lower(), []).append(log)
        _logs_cache[key] = index
    return _logs_cache[key].get(pool.lower(), [])


def _last_before(logs: list, tx_index: int):
    """
    The latest log strictly before transaction `tx_index`.

    Compared per transaction, not per log: in UniswapV2Pair.swap() `_update`
    (which emits Sync) runs *before* `emit Swap`, so the frontrun's own Sync
    carries POST-frontrun reserves. Anything from the frontrun's transaction
    is therefore too late to serve as the pre-frontrun state, and so is
    excluded -- this also handles a frontrun that touches the same pool
    twice, where the state we want is the one before its first hop.
    """
    best = None
    for log in logs:
        if log["transactionIndex"] >= tx_index:
            continue
        if best is None or (log["transactionIndex"], log["logIndex"]) > \
                (best["transactionIndex"], best["logIndex"]):
            best = log
    return best


def v2_state_before(pool: str, block_number: int, tx_index: int) -> dict:
    """
    V2 reserves immediately before transaction `tx_index` of `block_number`.

    Preferred source is the last Sync event earlier in the same block, which
    is the reserves the contract itself recorded. When the sandwich is the
    first thing to touch the pool in that block there is no such event, and
    the reserves at the close of block N-1 are exactly the opening reserves
    of block N, so `getReserves()` there is equivalent (and needs archive
    state, which Alchemy serves on all tiers).
    """
    sync = _last_before(_pool_logs(pool, block_number, SYNC_TOPIC), tx_index)
    if sync is not None:
        data = sync["data"]
        raw = bytes(data) if isinstance(data, bytes) else \
            bytes.fromhex(data.removeprefix("0x"))
        r0, r1 = _words(raw)[0], _words(raw)[1]
        source = "sync"
    else:
        words = _words(_call(pool, SEL_GET_RESERVES, block_number - 1))
        r0, r1 = words[0], words[1]
        source = "getReserves@N-1"

    if r0 <= 0 or r1 <= 0:
        raise ValueError(f"empty V2 reserves for {pool} at {block_number}")
    return {"r0": r0, "r1": r1, "fee_num": V2_FEE_NUM, "fee_den": V2_FEE_DEN,
            "version": "v2", "state_source": source}


def v3_state_before(pool: str, block_number: int, tx_index: int,
                    swap_topic: str) -> dict:
    """
    V3 virtual reserves immediately before transaction `tx_index`.

    A V3 Swap event carries the post-swap `sqrtPriceX96` and the active
    `liquidity`, so the last Swap earlier in the block gives the state we
    want directly. Failing that, `slot0()` and `liquidity()` at the close of
    block N-1 give the opening state.

    Unlike the V2 case this is a *local* model of the pool: liquidity is
    taken as constant across the simulated swaps. Whether that held is not
    assumed -- the caller validates the replay against the observed amounts.
    """
    prev = _last_before(_pool_logs(pool, block_number, swap_topic), tx_index)
    if prev is not None:
        data = prev["data"]
        raw = bytes(data) if isinstance(data, bytes) else \
            bytes.fromhex(data.removeprefix("0x"))
        words = _words(raw)
        sqrt_price, liquidity = words[2], words[3]
        source = "swap_event"
    else:
        sqrt_price = _words(_call(pool, SEL_SLOT0, block_number - 1))[0]
        liquidity = _words(_call(pool, SEL_LIQUIDITY, block_number - 1))[0]
        source = "slot0@N-1"

    r0, r1 = virtual_reserves(liquidity, sqrt_price)
    fee = v3_fee(pool)
    return {"r0": r0, "r1": r1, "fee_num": fee, "fee_den": V3_FEE_DEN,
            "version": "v3", "state_source": source,
            "liquidity": liquidity, "sqrt_price_x96": sqrt_price}


def price_from_state(state: dict) -> float:
    """
    Price of token0 in units of token1, from a state dict.

    For V3 this reads `sqrt_price_x96` directly rather than dividing the
    virtual reserves. The two are algebraically identical -- r1/r0 =
    (L*sqrt(P)/2^96) / (L*2^96/sqrt(P)) = (sqrt(P)/2^96)^2 -- but the
    reserves are computed with floor division and, more importantly, are
    undefined when active liquidity is zero. Price is still perfectly well
    defined there, and a pool with no liquidity in range is exactly the
    situation `measure_persistence.py` must not silently drop.

    Raw token units, not decimal-adjusted. Every consumer here takes ratios
    of price *differences*, so the decimals cancel.
    """
    if state["version"] == "v3":
        return (state["sqrt_price_x96"] / (1 << 96)) ** 2
    return state["r1"] / state["r0"]


def pool_price_at_close(pool: str, version: str, block_number: int) -> float:
    """
    Price at the **close** of `block_number`, i.e. after it has executed.

    `eth_call` at block N runs against post-block-N state, so this is one
    call and needs no log scan. That is the difference that makes a
    multi-horizon sweep affordable: `pool_state_before` would cost an
    `eth_getLogs` per horizon per pool to find a log it is then guaranteed
    not to use.

    Deliberately *not* built on `pool_state_before(..., tx_index=0)`. That
    would work -- no log has index < 0, so it falls through to the
    `getReserves()@N-1` path -- but it would be correct by accident, and it
    would fetch and discard a block's worth of logs each time.
    """
    if version == "v2":
        words = _words(_call(pool, SEL_GET_RESERVES, block_number))
        r0, r1 = words[0], words[1]
        if r0 <= 0 or r1 <= 0:
            raise ValueError(f"empty V2 reserves for {pool} at close of {block_number}")
        return r1 / r0
    if version == "v3":
        sqrt_price = _words(_call(pool, SEL_SLOT0, block_number))[0]
        if sqrt_price <= 0:
            raise ValueError(f"degenerate V3 price for {pool} at close of {block_number}")
        return (sqrt_price / (1 << 96)) ** 2
    raise ValueError(f"unknown pool version {version!r}")


def pool_fee_fraction(pool: str, version: str) -> float:
    """
    The pool's swap fee as a fraction (0.003 for a 30 bps pool).

    Used as the materiality threshold in `persistence.py`: a displacement
    smaller than the fee cannot be arbitraged away at a profit, so it
    survives for a reason that has nothing to do with how quickly the market
    corrects. Separating those is the difference between measuring mean
    reversion and measuring the fee band.
    """
    if version == "v2":
        return V2_FEE_NUM / V2_FEE_DEN
    if version == "v3":
        return v3_fee(pool) / V3_FEE_DEN
    raise ValueError(f"unknown pool version {version!r}")


def pool_state_before(pool: str, version: str, block_number: int,
                      tx_index: int, swap_topic: str | None = None) -> dict:
    """Version-dispatching wrapper over v2_state_before / v3_state_before."""
    if version == "v2":
        return v2_state_before(pool, block_number, tx_index)
    if version == "v3":
        if swap_topic is None:
            from dco.detection.sandwich import V3_SWAP_TOPIC
            swap_topic = V3_SWAP_TOPIC
        return v3_state_before(pool, block_number, tx_index, swap_topic)
    raise ValueError(f"unknown pool version {version!r}")
