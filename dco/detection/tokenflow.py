"""
tokenflow.py — True per-transaction token P&L from ERC-20 Transfer logs.

Fixes the profit formula that `simulations/collect_sandwiches._profit`
uses (see paper/detector_validation.md Findings 3 and 8). That formula
computes `backrun_amount_out - frontrun_amount_in` from a SINGLE pool's
Swap events. When the transaction routes through several pools, those two
numbers are quantities of different tokens at different points in the
route, and subtracting them manufactures a large spurious profit -- which
is why 100% of detected attacks above 1 ETH fail Qin et al.'s Heuristic 5
in both datasets, with observed sell/buy ratios up to 709 where a clean
sandwich gives ~1.

The right measurement is net flow at the transaction boundary, regardless
of what happens internally: whatever route the attacker took, count what
went in and what came out.

mev-inspect-py does this with `debug_trace`-style internal call traces.
That is unavailable here -- both `debug_traceTransaction` and
`trace_transaction` are gated behind Alchemy's paid tiers -- so this uses
ERC-20 `Transfer` event logs from the transaction receipt instead, which
every RPC exposes.

Known limitation, stated rather than hidden: Transfer logs capture ERC-20
movement only, so **raw ETH** (as opposed to WETH) is invisible. Sandwich
bots overwhelmingly operate in WETH internally because AMM pools hold
WETH, so this covers the common case, but a bot that settles in raw ETH
would show an incomplete balance. Trace-based accounting remains the
complete fix if trace access is ever available.
"""

from collections import defaultdict

from data.rpc_client import w3
from dco.detection.sandwich import (V2_SWAP_TOPIC, V3_SWAP_TOPIC,
                                    _log_data_bytes)

# Transfer(address indexed from, address indexed to, uint256 value)
TRANSFER_TOPIC = w3.keccak(text="Transfer(address,address,uint256)").hex()

WETH = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"

# Pools are identified by the Swap events they emit, so the exclusion set is
# derived per transaction rather than maintained as a list.
SWAP_TOPICS = {
    V2_SWAP_TOPIC.removeprefix("0x").lower(),
    V3_SWAP_TOPIC.removeprefix("0x").lower(),
}


def _topic_addr(topic) -> str:
    h = topic.hex() if hasattr(topic, "hex") else topic
    return "0x" + h[-40:].lower()


def _norm_topic(t) -> str:
    h = t.hex() if hasattr(t, "hex") else t
    return h.removeprefix("0x").lower()


def transfer_flows(receipt) -> dict[str, dict[str, int]]:
    """
    Net ERC-20 flow per (account, token) for one transaction receipt.

    Returns {account: {token: signed_amount}}, positive meaning the
    account received. Every account touched by a Transfer appears, so the
    caller can decide which one represents the attacker without refetching.
    """
    flows: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for log in receipt["logs"]:
        topics = log["topics"]
        if len(topics) < 3 or _norm_topic(topics[0]) != TRANSFER_TOPIC.removeprefix("0x"):
            continue
        try:
            data = _log_data_bytes(log)
            if len(data) < 32:
                continue  # not a standard ERC-20 Transfer payload
            value = int.from_bytes(data[:32], "big")
        except Exception:
            continue
        token = log["address"].lower()
        src, dst = _topic_addr(topics[1]), _topic_addr(topics[2])
        if src != dst:
            flows[src][token] -= value
            flows[dst][token] += value
    return {a: dict(t) for a, t in flows.items()}


def _candidate_accounts(tx) -> list[str]:
    """
    Addresses that could hold the attacker's balance, most likely first.

    MEV bots settle into a bot CONTRACT, not the EOA that pays gas, so the
    transaction's `to` is the usual holder; `from` covers bots that trade
    directly from an EOA.
    """
    out = []
    if tx.get("to"):
        out.append(tx["to"].lower())
    out.append(tx["from"].lower())
    return out


def sandwich_profit(frontrun_tx: str, backrun_tx: str) -> dict:
    """
    Attacker P&L across a sandwich's two legs, netted per token.

    Sums signed token flow over both transactions for whichever candidate
    account actually carries the position, then reports the WETH component
    as profit. A clean sandwich nets ~0 of the traded token (bought in the
    frontrun, sold back in the backrun) and a positive WETH balance.

    Returns dict with:
      profit_weth_raw  -- net WETH in wei (None if the account never touches WETH)
      account          -- address the flow was measured at
      residual_tokens  -- non-WETH tokens left with a non-zero balance, as
                          {token: amount}. A genuine sandwich should leave
                          near-nothing here; a large residual means the two
                          legs are not a matched pair, which is itself a
                          detection-quality signal.
      gas_wei          -- combined gas cost of both legs
    """
    legs = []
    for h in (frontrun_tx, backrun_tx):
        h = h if h.startswith("0x") else "0x" + h
        legs.append((w3.eth.get_transaction(h), w3.eth.get_transaction_receipt(h)))

    gas_wei = sum(r["gasUsed"] * r.get("effectiveGasPrice", 0) for _, r in legs)
    per_tx_flows = [transfer_flows(r) for _, r in legs]

    def net_for(account: str) -> dict[str, int]:
        net: dict[str, int] = defaultdict(int)
        for f in per_tx_flows:
            for token, amt in f.get(account, {}).items():
                net[token] += amt
        return dict(net)

    # Candidates in order of confidence. Restricting to `to`/`from` misses
    # bots that hold the position in a contract which is neither -- the
    # transaction may enter through a router or a proxy. So fall back to any
    # address that appears in BOTH legs' transfers, which is the signature of
    # the party carrying the position across the sandwich, and among those
    # take the largest absolute WETH movement.
    # Pools must be excluded before anything else. A pool is the counterparty
    # on BOTH legs, so it always satisfies the "appears in both" test below,
    # and its net flow is the negative of the traders' aggregate. Selecting
    # one produced spurious losses up to -99.6 ETH (e.g. account
    # 0x76a411f14a..., which is the pool in block 25688731, not a bot) and
    # dragged the corrected total across 3,376 sandwiches to -251 ETH despite
    # a +0.00058 ETH median. Any contract emitting a Swap in these
    # transactions is a pool by definition, so derive the exclusion set from
    # the receipts rather than maintaining a list.
    pools = {
        log["address"].lower()
        for _, r in legs
        for log in r["logs"]
        if log["topics"] and _norm_topic(log["topics"][0]) in SWAP_TOPICS
    }

    ordered = [a for a in _candidate_accounts(legs[0][0]) + _candidate_accounts(legs[1][0])
               if a not in pools]
    both_legs = (set(per_tx_flows[0]) & set(per_tx_flows[1])) - pools
    extra = sorted(both_legs - set(ordered),
                   key=lambda a: -abs(net_for(a).get(WETH, 0)))

    best = None
    for cand in ordered + extra:
        net = net_for(cand)
        if net.get(WETH):
            best = (cand, net)
            break
        if best is None and net:
            best = (cand, net)

    if best is None:
        return {"profit_weth_raw": None, "account": None,
                "residual_tokens": {}, "gas_wei": gas_wei}

    account, net = best
    residual = {t: v for t, v in net.items() if t != WETH and v != 0}
    return {
        "profit_weth_raw": net.get(WETH),
        "account": account,
        "residual_tokens": residual,
        "gas_wei": gas_wei,
    }
