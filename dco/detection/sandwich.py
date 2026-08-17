"""
sandwich.py — Detect sandwich MEV attacks from Uniswap V2/V3 Swap events.

A valid sandwich triplet (f, v, b) satisfies all of:
  1. f and b interact with the SAME pool
  2. f and b are the same trading party, by Qin et al. (S&P 2022)
     Heuristic 4: the same EOA sends both, OR two different EOAs send both
     to the same smart contract (see _same_party)
  3. v is a DIFFERENT party by the same test
  4. f and b are in OPPOSITE swap directions (token0->token1 vs token1->token0)
  5. f and v are in the SAME direction — the frontrun only extracts value from
     the victim if it pushes the price the way the victim is about to trade;
     see Zhou, Qin, Torres, Le, Gervais, "High-Frequency Trading on
     Decentralized On-Chain Exchanges" (IEEE S&P 2021), Fig. 3, where
     T_A1 (frontrun) and T_V (victim) are both TransactXforY. Without this
     condition, an unrelated round-trip (e.g. an arbitrage bot) trading
     opposite the victim can be mistaken for a sandwich.
  6. v appears between f and b in block order (tx_index: f < v < b)
  7. one-to-one pairing (Qin et al. Heuristic 2): each transaction acts as
     frontrun or backrun in at most one triplet, block-wide

  NOT checked, deliberately: Torres et al. (USENIX Sec 2021) Heuristic 6
  requires gas_price(f) > gas_price(v) >= gas_price(b), valid when 95% of
  miners ordered by gas price. Post-Merge, builders order by bundle value
  and sandwich bundles are submitted privately through MEV-Boost, so the
  condition no longer holds. Omitted with a reason, not overlooked.
"""

from data.rpc_client import w3

# Uniswap V2: Swap(address indexed sender, uint256 amount0In, uint256 amount1In,
#                   uint256 amount0Out, uint256 amount1Out, address indexed to)

V2_SWAP_TOPIC = w3.keccak(text="Swap(address,uint256,uint256,uint256,uint256,address)").hex()

# Uniswap V3: Swap(address indexed sender, address indexed recipient,
#                   int256 amount0, int256 amount1, uint160 sqrtPriceX96,
#                   uint128 liquidity, int24 tick)

V3_SWAP_TOPIC = w3.keccak(
    text="Swap(address,address,int256,int256,uint160,uint128,int24)").hex()

# Known router/aggregator/settlement addresses. When a Swap event's
# 'to'/'recipient' is one of these, it's not the real beneficial owner (just
# an intermediary forwarding tokens onward to the actual end user) — fall
# back to tx.from instead.
#
# Originally just the 3 Uniswap routers, which under-covered the ecosystem:
# on a real scan, CoW Protocol's Settlement contract (a batch-auction
# mechanism specifically designed to PREVENT MEV) got misattributed as a
# single "attacker" across multiple unrelated users' batched orders that
# happened to route through the same pool -- see
# paper/detector_validation.md Finding 5. Expanded using mev-inspect-py's
# own known_router_addresses list (github.com/flashbots/mev-inspect-py,
# mev_inspect/tokenflow.py) plus the CoW Settlement contract found here.

ROUTERS = {
    "0x7a250d5630b4cf539739df2c5dacb4c659f2488d",  # Uniswap V2 Router02
    "0xe592427a0aece92de3edee1f18e0157c05861564",  # Uniswap V3 SwapRouter
    "0x68b3465833fb72a70ecdf485e0e4c7bd8665fc45",  # Uniswap V3 SwapRouter02
    "0xd9e1ce17f2641f24ae83637ab66a2cca9c378b9f",  # Sushiswap V2 Router02
    "0x9008d19f58aabd9ed0d60971565aa8510560ab41",  # CoW Protocol: Settlement
    "0x11111254369792b2ca5d084ab5eea397ca8fa48b",  # 1inch v1 router
    "0x111111125434b319222cdbf8c261674adb56f3ae",  # 1inch v2 router
    "0x11111112542d85b3ef69ae05771c2dccff4faa26",  # 1inch v3 router
    "0xdef1c0ded9bec7f1a1670819833240f027b25eff",  # 0x proxy
    "0x9509665d015bfe3c77aa5ad6ca20c8afa1d98989",  # Paraswap
    "0x86969d29f5fd327e1009ba66072be22db6017cc6",  # Paraswap v2
    "0xf90e98f3d8dce44632e5020abf2e122e0f99dfab",  # Paraswap v3
    "0x1bd435f3c054b6e901b7b108a0ab7617c808677b",  # Paraswap v4
    "0x881d40237659c251811cec9c364ef91dc08d300c",  # MetaMask Swap
    "0x3e66b66fd1d0b02fda6c811da9e0547970db2f21",  # Balancer exchange proxy
    "0xa356867fdcea8e71aeaf87805808803806231fdc",  # DODO
}


def _log_data_bytes(log: dict) -> bytes:
    """
    Raw non-indexed data of a log, as bytes.

    web3 hands back HexBytes (a bytes subclass), but logs that have been
    round-tripped through JSON -- a cache file, a different provider, an
    archived dataset -- come back as '0x...' strings. Both must work.

    Note removeprefix, NOT lstrip: lstrip('0x') strips every leading '0'
    and 'x' character, so a word like '0x00..0064' collapses to '64' and
    the whole payload silently decodes to zeros instead of raising.
    """
    data = log["data"]
    if isinstance(data, bytes):
        return bytes(data)
    return bytes.fromhex(data.removeprefix("0x"))


def _decode_v2_swap(log: dict) -> dict:
    """
    Decode a raw Uniswap V2 Swap log.

    Non-indexed data layout (4 x uint256): amount0In | amount1In | amount0Out | amount1Out
    Indexed topics: topics[1] = sender, topics[2] = to
    """
    data = _log_data_bytes(log)
    amount0_in = int.from_bytes(data[0:32], "big") #big-endian integer
    amount1_in = int.from_bytes(data[32:64], "big")
    amount0_out = int.from_bytes(data[64:96], "big")
    amount1_out = int.from_bytes(data[96:128], "big")

    if amount0_in > 0 and amount1_out > 0:
        direction = "0to1"  # sold token0, bought token1
        amount_in, amount_out = amount0_in, amount1_out
    else:
        direction = "1to0"  # sold token1, bought token0
        amount_in, amount_out = amount1_in, amount0_out

    to_addr = "0x" + log["topics"][2].hex()[-40:] #get the last 20 bytes of the address from the topics[2] which is the 'to' address

    return {
        "version": "v2",
        "direction": direction,
        "amount_in": amount_in,
        "amount_out": amount_out,
        "to": to_addr.lower(),
    }


def _decode_v3_swap(log: dict) -> dict:
    """
    Decode a raw Uniswap V3 Swap log.

    Non-indexed data layout: int256 amount0 | int256 amount1 | uint160 sqrtPriceX96 |
                              uint128 liquidity | int24 tick
    Indexed topics: topics[1] = sender, topics[2] = recipient
    Negative amount = tokens left the pool (pool paid out); positive = tokens entered the pool.
    """
    data = _log_data_bytes(log)

    # standard two's complement decoding 
    def to_signed(b: bytes) -> int:
        v = int.from_bytes(b, "big")
        return v - (1 << 256) if v >= (1 << 255) else v

    amount0 = to_signed(data[0:32])
    amount1 = to_signed(data[32:64])

    if amount0 < 0:
        direction = "1to0"  # token0 left the pool -> user paid token1, received token0
        amount_in, amount_out = amount1, abs(amount0)
    else:
        direction = "0to1"
        amount_in, amount_out = amount0, abs(amount1)

    recipient = "0x" + log["topics"][2].hex()[-40:] #get the last 20 bytes of the address from the topics[2] which is the 'recipient' address

    return {
        "version": "v3",
        "direction": direction,
        "amount_in": amount_in,
        "amount_out": amount_out,
        "to": recipient.lower(),
    }


def get_swap_events_in_block(block_number: int, with_parties: bool = True) -> list[dict]:
    """
    Fetch and decode all Uniswap V2 and V3 Swap events in a block.

    Returns a list of dicts, each with: tx_hash, tx_index, log_index, pool_address,
    version, direction, amount_in, amount_out, to (beneficial recipient per the event),
    tx_from (msg.sender of the transaction -- may be a router, not the real trader).

    `with_parties=False` skips the per-transaction lookups that fill tx_from
    and tx_to, leaving both None. Those lookups are one RPC round-trip per
    unique transaction and dominate the cost of this function -- a dense
    block needs a hundred of them against two for the logs themselves. Any
    caller doing pool arithmetic rather than party attribution (see
    `simulations/measure_ordering_impact.py`) does not need them, and
    skipping them turns a block from ~100 calls into 2.

    Detection needs them: `detect_sandwiches` cannot apply Qin H4 without
    tx_from/tx_to, so it must be called with the default.
    """
    logs_v2 = w3.eth.get_logs(
        {"fromBlock": block_number, "toBlock": block_number, "topics": [V2_SWAP_TOPIC]}
    )
    logs_v3 = w3.eth.get_logs(
        {"fromBlock": block_number, "toBlock": block_number, "topics": [V3_SWAP_TOPIC]}
    )

    # Neither tx.from nor tx.to is in the log, so fetch once per unique tx and
    # cache. tx.to is what Qin et al.'s Heuristic 4 needs: it identifies the
    # bot CONTRACT, which is how an attacker operating several EOAs is
    # recognised as one party.
    all_logs = list(logs_v2) + list(logs_v3)
    tx_party_cache: dict[str, tuple[str | None, str | None]] = {}
    for log in all_logs:
        tx_hash = log["transactionHash"].hex()
        if tx_hash in tx_party_cache:
            continue
        if not with_parties:
            tx_party_cache[tx_hash] = (None, None)
            continue
        tx = w3.eth.get_transaction(tx_hash)
        to = tx.get("to")
        tx_party_cache[tx_hash] = (tx["from"].lower(), to.lower() if to else None)

    swaps = []
    for log in logs_v2:
        try:
            decoded = _decode_v2_swap(log)
        except Exception:
            continue
        tx_hash = log["transactionHash"].hex()
        swaps.append(
            {
                "tx_hash": tx_hash,
                "tx_index": log["transactionIndex"],
                "log_index": log["logIndex"],
                "pool_address": log["address"].lower(),
                "tx_from": tx_party_cache[tx_hash][0],
                "tx_to": tx_party_cache[tx_hash][1],
                **decoded,
            }
        )

    for log in logs_v3:
        if len(log["topics"]) < 3:
            continue
        try:
            decoded = _decode_v3_swap(log)
        except Exception:
            continue
        tx_hash = log["transactionHash"].hex()
        swaps.append(
            {
                "tx_hash": tx_hash,
                "tx_index": log["transactionIndex"],
                "log_index": log["logIndex"],
                "pool_address": log["address"].lower(),
                "tx_from": tx_party_cache[tx_hash][0],
                "tx_to": tx_party_cache[tx_hash][1],
                **decoded,
            }
        )

    return swaps


# There was an `_owner()` here -- the beneficial-owner rule, resolving a swap
# to its event recipient unless that recipient was a known router. It was
# **replaced** by Qin et al.'s Heuristic 4 in Finding 10 and has been dead
# since: nothing in the detection path called it, and only its own tests did.
#
# Removed 2026-08-12 rather than left labelled. It encoded a rule the project
# examined and rejected, it passed its tests, and a reader looking for how
# routers are handled would find it first and conclude the problem was solved
# there -- which is exactly the misreading that cost an afternoon while
# closing TODO 19b. The rule that replaced it is `_same_party`, and the reason
# the router problem needs two signals rather than a list is in
# `public_contracts`.


def _opposite(direction: str) -> str:
    return "1to0" if direction == "0to1" else "0to1"


# A contract driven by more than this many distinct EOAs within a single
# block is treated as a shared venue rather than one party's bot. Sandwich
# bots are driven by their operator: Qin et al.'s own motivation for the
# same-contract clause is an attacker *rotating* a handful of accounts. A
# public router serves whoever turns up.
MAX_SENDERS_PER_BOT = 2


def public_contracts(swaps: list[dict]) -> set[str]:
    """
    Contracts in this block that are shared venues, not one party's bot.

    Two independent signals, unioned:
      * the known-router list, which catches a venue even when only one or
        two people used it in this particular block; and
      * a count of distinct senders, which catches venues the list has
        never heard of -- and there will always be some, because a list
        fails by omission and new aggregators ship constantly.

    Neither alone is enough, and each covers the other's failure mode.
    """
    senders: dict[str, set[str]] = {}
    for s in swaps:
        to = s.get("tx_to")
        if to:
            senders.setdefault(to, set()).add(s["tx_from"])
    return {c for c, eoas in senders.items()
            if len(eoas) > MAX_SENDERS_PER_BOT} | ROUTERS


def _same_party(a: dict, b: dict, public: set[str] | None = None) -> bool:
    """
    Are two swaps by the same trading party? Qin et al. Heuristic 4.

    Their rule, verbatim: "Either the same user address sends transactions
    TA1 and TA2, or two different user addresses send TA1 and TA2 to the
    same smart contract." So a party is identified by its EOA, or by the
    bot contract it drives -- which is how an attacker rotating EOAs is
    still recognised as one party.

    **The second clause needs a guard Qin et al. do not state**, because a
    *public* contract is sent to by unrelated users all day. Applying the
    clause literally made the Uniswap V2 Router the "attacker" in 40 of 412
    phase-3 detections (`detector_validation.md` Finding 12) -- two
    strangers swapping opposite ways through the same router, with a third
    stranger in between, read as a sandwich. That is Finding 5 exactly, let
    back in through a different door. So the clause applies only when the
    shared contract is not a shared venue; see `public_contracts`.

    Clause 1 -- the same EOA sending both legs -- is never gated. It cannot
    misfire this way, and it is the clause that carries most detections, so
    a gap in the venue set costs recall on the weaker clause only.
    """
    if a["tx_from"] == b["tx_from"]:
        return True
    to = a.get("tx_to")
    if to is None or to != b.get("tx_to"):
        return False
    return to not in (public or ROUTERS)


def _party_id(swap: dict) -> str:
    """
    Label for the party behind a swap: the bot contract if there is one,
    else the EOA. Used for reporting, not for matching -- matching goes
    through _same_party. Prefers the contract because that is what
    third-party MEV-bot labels are usually attached to.
    """
    return swap.get("tx_to") or swap["tx_from"]


def detect_sandwiches(block_number: int, swaps: list[dict]) -> list[dict]:
    """
    Find sandwich triplets (f, v, b) among swaps in the same block.

    Swaps are grouped by pool and sorted by position, then every (f, v, b)
    combination is checked against the conditions at the top of this file.

    Party identity uses Qin et al.'s Heuristic 4 via `_same_party` rather
    than a beneficial-owner recipient rule -- see that function for why, and
    the note above it for what was removed.

    One-to-one pairing (Qin et al. Heuristic 2, imposed by them explicitly
    "to avoid double counting revenues"): a frontrun and a backrun each
    participate in at most ONE triplet, and the sets are block-global
    rather than per-pool. Scoping them per pool let a single backrun serve
    several frontruns -- block 25688731 produced four detections sharing
    one backrun, each with a fabricated ~20 ETH profit
    (detector_validation.md Finding 8). Global scope also prevents one
    transaction being counted as an attack in each of the pools it touches,
    which is the same double-counting Qin et al. are guarding against.
    """
    by_pool: dict[str, list[dict]] = {}
    for s in swaps:
        by_pool.setdefault(s["pool_address"], []).append(s)

    # Computed once per block, over every swap in it rather than per pool:
    # a router's shared-venue nature shows up across the whole block, and a
    # single pool may not have enough traffic to reveal it.
    public = public_contracts(swaps)

    triplets = []
    used_as_frontrun: set[str] = set()   # block-global, per Qin H2
    used_as_backrun: set[str] = set()

    for pool, events in sorted(by_pool.items()):
        if len(events) < 3:
            continue
        events.sort(key=lambda e: (e["tx_index"], e["log_index"]))  #orders swaps exactly as they appear in the block

        for i in range(len(events) - 2):
            f = events[i]
            if f["tx_hash"] in used_as_frontrun or f["tx_hash"] in used_as_backrun:
                continue

            for j in range(i + 1, len(events) - 1):
                v = events[j]
                if v["tx_hash"] == f["tx_hash"]:
                    continue
                if _same_party(f, v, public):
                    continue  # victim must be a different party than the frontrunner
                if v["direction"] != f["direction"]:
                    continue  # frontrun only harms the victim if it pushes price the same way

                found_backrun = False
                for k in range(j + 1, len(events)):
                    b = events[k]
                    if b["tx_hash"] in (f["tx_hash"], v["tx_hash"]):
                        continue
                    if b["tx_hash"] in used_as_backrun or b["tx_hash"] in used_as_frontrun:
                        continue  # Qin H2: one backrun serves one frontrun only

                    if _same_party(b, f, public) and b["direction"] == _opposite(f["direction"]):
                        triplets.append(
                            {
                                "mev_type": "sandwich",
                                "block_number": block_number,
                                "pool_address": pool,
                                "pool_version": f["version"],
                                "attacker_address": _party_id(f),
                                "victim_address": _party_id(v),
                                "frontrun_tx": f["tx_hash"],
                                "frontrun_tx_index": f["tx_index"],
                                "frontrun_direction": f["direction"],
                                "frontrun_amount_in": f["amount_in"],
                                "frontrun_amount_out": f["amount_out"],
                                "victim_tx": v["tx_hash"],
                                "victim_tx_index": v["tx_index"],
                                "victim_direction": v["direction"],
                                "victim_amount_in": v["amount_in"],
                                "victim_amount_out": v["amount_out"],
                                "backrun_tx": b["tx_hash"],
                                "backrun_tx_index": b["tx_index"],
                                "backrun_direction": b["direction"],
                                "backrun_amount_in": b["amount_in"],
                                "backrun_amount_out": b["amount_out"],
                            }
                        )
                        used_as_frontrun.add(f["tx_hash"])
                        used_as_backrun.add(b["tx_hash"])
                        found_backrun = True
                        break  # only the first matching backrun per (f, v) pair

                if found_backrun:
                    break  # only one victim per frontrun

    return triplets
