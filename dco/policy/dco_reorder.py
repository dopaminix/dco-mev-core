"""
dco_reorder.py — Delayed Canonical Ordering reordering module.


Design decisions for evaluation:
  - Ordering unit: individual transactions (no bundle abstraction)
  - Ordering key:  LSB_128( H(tx_hash) XOR R_{s+k} )
  - Randomness:    R_s = randao_mix_s (prevRandao at slot s)
  - Nonce safety:  constrained topological sort — same-sender nonce order preserved
  - Delay param:   k = 4 **consensus-layer slots** (not execution-layer blocks)

Slots vs. block numbers (see paper/threat_model.md §0, §5 item 4): an
earlier version resolved the randomness block as `block_number + k` in
execution-layer block numbers. EL block numbers are contiguous and have
no gaps for missed slots, so whenever a slot between N and N+k was
missed, `block_number + k` landed *more* than k slots ahead of N. That
does not weaken security (more delay only helps), but it means the
measured k did not match the k the security analysis is written in
terms of — §3.3's `P[J >= j] = alpha^j` bound is over the adversary's
contiguous run of *slots* ending at the randomness slot, so a window
that is silently wider than k slots gives the adversary more slots to
control than the k=4 bound accounts for.

Fixed here: slots are derived exactly from block timestamps (post-Merge
every EL block's timestamp is its slot's start time), and the randomness
is resolved to the RANDAO mix *as of slot s_N + k*.

Randomness source, and why: per paper/threat_model.md §0.2, an earlier
version XORed in H(proposer_address || slot) as a stand-in for a VRF.
That term contributes no entropy — the proposer for slot s is public
~1 epoch ahead (see get_seed's MIN_SEED_LOOKAHEAD=1 in the consensus
spec), well before k=4 slots. Dropped; R is randao_mix alone. This is
weaker than a real VRF/VDF (inherits RANDAO's known last-revealer bias,
see paper/related_work.md §5) but that's the security bound the paper
analyzes rather than a security property being claimed here.

Known limitation (not fixed here, see paper/threat_model.md §3-3.2):
this construction is a uniformly random permutation, which Alpos et al.
(OPODIS 2023, Appendix B, Theorem 11) show is insufficient on its own —
an adversary using asymmetric slippage bounds gets positive expected
sandwich profit even under honest random permutation. The multi-candidate
extension of that attack is bounded in the threat model at w/(n-1) for
w attacker-submitted candidates. No chunking-style mitigation is
implemented.

Usage:
    from dco_reorder import dco_reorder_block
    original_txs = [...]   # list of tx dicts with 'hash', 'from', 'nonce'
    reordered = dco_reorder_block(original_txs, randomness_block_number, w3)
"""

import os
import sys
from collections import defaultdict

from dotenv import load_dotenv
from web3 import Web3

load_dotenv()

# ─── Protocol Parameters ─────────────────────────────────────────────────

K_DELAY = 4  # Ordering delay parameter, in consensus-layer SLOTS.

# Mainnet beacon-chain genesis, Unix seconds. Post-Merge, every execution
# block's timestamp is exactly its slot's start time, so
#   slot = (timestamp - BEACON_GENESIS_TIME) / SECONDS_PER_SLOT
# is exact and needs only an execution-layer RPC (no beacon API).
BEACON_GENESIS_TIME = 1606824023
SECONDS_PER_SLOT = 12

# The Merge (mainnet). Before this, blocks have no prevRandao and their
# timestamps are miner-chosen rather than slot-aligned, so neither the
# slot derivation nor the randomness source is meaningful.
MERGE_BLOCK = 15537394


# ─── Slot / Block-Number Conversion ───────────────────────────────────────

def slot_of(block) -> int:
    """
    Consensus-layer slot of a post-Merge execution-layer block.

    Post-Merge the execution payload's timestamp is fixed by the consensus
    layer to its slot's start time, so this is an exact conversion, not an
    estimate. The modulo check is a real invariant — if it ever fails, the
    block is pre-Merge or from a chain with different slot timing, and
    silently returning a wrong slot would corrupt the delay measurement.

    Args:
        block: a web3 block object/dict with 'number' and 'timestamp'
    """
    number = block["number"]
    if number < MERGE_BLOCK:
        raise ValueError(
            f"block {number} is pre-Merge (< {MERGE_BLOCK}); slots and "
            f"prevRandao are undefined there"
        )

    offset = block["timestamp"] - BEACON_GENESIS_TIME
    if offset < 0 or offset % SECONDS_PER_SLOT != 0:
        raise ValueError(
            f"block {number} timestamp {block['timestamp']} is not slot-aligned "
            f"(offset {offset} not a multiple of {SECONDS_PER_SLOT}) — not a "
            f"post-Merge mainnet block?"
        )
    return offset // SECONDS_PER_SLOT


# Block number -> slot. The randomness walk re-reads neighbouring blocks,
# and replay_through_dco.py resolves thousands of overlapping windows, so
# caching keeps this to roughly one header fetch per distinct block.
_SLOT_CACHE: dict[int, int] = {}


def _slot_of_number(w3: Web3, block_number: int) -> int:
    """slot_of() for a block number, memoized. Header fetch only."""
    if block_number not in _SLOT_CACHE:
        _SLOT_CACHE[block_number] = slot_of(w3.eth.get_block(block_number))
    return _SLOT_CACHE[block_number]


def resolve_randomness_block(
    w3: Web3,
    block_number: int,
    k: int = K_DELAY,
    missed_slot_policy: str = "mix_unchanged",
) -> dict:
    """
    Resolve which execution block carries the RANDAO mix for slot s_N + k.

    The target is a *slot*, s_N + k. That slot may have no block (a missed
    slot), so a policy is needed. Two are supported:

      "mix_unchanged" (default, protocol-faithful):
          The beacon state's randao_mix exists at every slot whether or not
          a block is proposed — a missed slot simply leaves the mix
          unchanged (R(b) = R(b-1) when the proposer withholds). So the mix
          "as of slot s_N + k" is the prevRandao of the LAST block at slot
          <= s_N + k. This matches the propose-or-skip mechanic that
          paper/threat_model.md §3.3 already models as the adversary's
          binary choice, so the existing last-revealer analysis covers it
          unchanged.

      "extend":
          Take the FIRST block at slot >= s_N + k, guaranteeing at least k
          slots of delay at the cost of a variable window. This is a
          *different protocol* (the delay adapts to missed slots) and would
          need its own analysis — provided for comparison, not as the
          default.

    The two agree exactly whenever slot s_N + k has a block, which is the
    overwhelmingly common case on mainnet.

    Search: slot(b) is strictly increasing in b and advances by at least 1
    per block, so block N+k is always at slot >= s_N + k. That makes N+k a
    valid upper bound to walk down from, and the walk is as long as the
    number of missed slots in the window (usually zero).

    Returns a dict with:
        randomness_block  — EL block number whose prevRandao to use
        target_slot       — s_N + k
        randomness_slot   — actual slot of randomness_block
        slot_delay        — randomness_slot - s_N (realized delay, in slots)
        missed_slots      — target_slot - randomness_slot (0 in the normal case;
                            negative under "extend" if the target slot was missed)
    """
    if missed_slot_policy not in ("mix_unchanged", "extend"):
        raise ValueError(f"unknown missed_slot_policy: {missed_slot_policy!r}")

    origin_slot = _slot_of_number(w3, block_number)
    target_slot = origin_slot + k

    # slot(N+k) >= slot(N) + k = target_slot always, so N+k is an upper
    # bound for BOTH policies and both walk downwards from it.
    b = block_number + k
    cand_slot = _slot_of_number(w3, b)

    if missed_slot_policy == "mix_unchanged":
        # Last block at slot <= target_slot. Terminates at or above
        # block_number itself, whose slot is <= target for any k >= 0.
        while cand_slot > target_slot and b > block_number:
            b -= 1
            cand_slot = _slot_of_number(w3, b)
    else:  # "extend" — the FIRST (lowest) block at slot >= target_slot
        while b > block_number:
            prev_slot = _slot_of_number(w3, b - 1)
            if prev_slot < target_slot:
                break
            b -= 1
            cand_slot = prev_slot

    return {
        "randomness_block": b,
        "target_slot": target_slot,
        "randomness_slot": cand_slot,
        "slot_delay": cand_slot - origin_slot,
        "missed_slots": target_slot - cand_slot,
    }


# ─── Randomness Construction ──────────────────────────────────────────────

def fetch_randomness(w3: Web3, block_number: int) -> bytes:
    """
    Fetch the ordering randomness R from a given execution-layer block.

    R_s = randao_mix_s

    NOTE: `block_number` here is an execution-layer block number, and the
    caller is responsible for having resolved it from the target *slot*
    s_N + k — use resolve_randomness_block() rather than `block_number + k`.
    This function just reads the mix out of whatever block it is given.

    randao_mix_s is the RANDAO mix from the beacon chain at slot s,
    read via the execution-layer block's prevRandao (post-Merge; the
    field is still exposed under the legacy name mixHash by some
    clients/web3 versions). This is a live accumulator that updates
    every block within an epoch as each proposer XORs in their reveal
    (confirmed against ethereum/consensus-specs process_randao/
    get_randao_mix — see paper/threat_model.md §0), not a value frozen
    for the whole epoch.

    No VRF term: the proposer of block s is public knowledge roughly one
    epoch ahead (get_seed's MIN_SEED_LOOKAHEAD offset), so hashing in the
    proposer address adds no unpredictability an attacker doesn't already
    have. See module docstring.

    Returns: 32 bytes of ordering randomness.
    """
    block = w3.eth.get_block(block_number)

    randao_mix = block.get("mixHash", block.get("prevRandao", b"\x00" * 32))
    if isinstance(randao_mix, str):
        randao_mix = bytes.fromhex(randao_mix.replace("0x", ""))

    return randao_mix


# ─── Ordering Key Computation ──────────────────────────────────────────────

def compute_ordering_key(tx_hash: bytes, randomness: bytes) -> int:
    """
    Compute the DCO ordering key for a single transaction.

    order_key(tx) = LSB_128( H( tx_hash || R ) )

    **This used to be `LSB_128(tx_hash XOR R)` and that was unsound.** XOR
    with a shared constant does not produce a uniformly random permutation:
    it relabels the leaves of a binary trie, so the induced order is a
    trie order, and a trie order cannot separate two keys that share a long
    prefix. Concretely, for any three fixed transactions only **four of the
    six orderings are reachable at all**, each with probability 1/4, and
    *which two are impossible is determined by the transaction hashes
    alone, before R exists*. Verified: see `tests/test_ordering_key.py` and
    `paper/threat_model.md` §3.1.2.

    The consequence is an attack. A sandwich attacker sees the victim's
    transaction — and therefore its hash — in the mempool, and chooses its
    own two hashes freely by re-signing. Grinding them so that the victim
    is not the trie-odd-one-out moves the sandwich's survival probability
    from 1/6 to 1/4, dropping disruption from 83.3% to 75.0%. It costs a
    handful of re-signings, and, fatally, **it needs no knowledge of R** —
    so the k-slot delay, which is the entire defence against grinding,
    does not touch it.

    Hashing the concatenation fixes it: the keys are then independent
    uniform values, every ordering of every triple is reachable with equal
    probability, and an attacker who cannot predict R cannot bias the
    result at all.

    Args:
        tx_hash:    32 bytes — the transaction hash
        randomness: 32 bytes — the ordering randomness R_{i+k}

    Returns:
        int — the 128-bit ordering key (low 128 bits of the digest)
    """
    return int.from_bytes(Web3.keccak(tx_hash + randomness)[16:], byteorder="big")


def compute_ordering_key_xor(tx_hash: bytes, randomness: bytes) -> int:
    """
    The original, unsound XOR key. Retained ONLY so the flaw above can be
    demonstrated and measured rather than merely asserted, and so the
    pre-fix datasets remain reproducible. Not used by the construction.
    """
    xored = bytes(a ^ b for a, b in zip(tx_hash, randomness))
    return int.from_bytes(xored[16:], byteorder="big")


# ─── Constrained Topological Sort ──────────────────────────────────────────

def constrained_topological_sort(txs_with_keys: list[dict]) -> list[dict]:
    """
    Sort transactions by DCO ordering key while preserving same-sender nonce order.

    Algorithm:
      1. Group txs by sender.
      2. Within each sender, sort by nonce (ascending) — these are dependency chains.
      3. Use a priority queue: initially enqueue the first (lowest-nonce) tx from each sender.
      4. Pop the tx with the smallest ordering key.
      5. If that sender has more txs, enqueue the next one.
      6. Repeat until all txs are placed.

    This is a constrained topological sort where:
      - Nonce dependencies form directed edges (nonce_n → nonce_{n+1} for same sender)
      - DCO ordering keys serve as priority weights

    Args:
        txs_with_keys: list of dicts with keys: 'tx', 'ordering_key', 'sender', 'nonce'

    Returns:
        list of tx dicts in DCO order
    """
    import heapq

    # Group by sender, sort each group by nonce
    by_sender: dict[str, list[dict]] = defaultdict(list)
    for item in txs_with_keys:
        by_sender[item["sender"]].append(item)

    for sender in by_sender:
        by_sender[sender].sort(key=lambda x: x["nonce"])

    # Track next-to-process index for each sender
    sender_idx: dict[str, int] = {sender: 0 for sender in by_sender}

    # Priority queue: (ordering_key, full_tx_hash_as_tiebreaker, sender, item)
    # The full tx hash is the deterministic tie-breaker per the DCO spec
    heap = []

    for sender, items in by_sender.items():
        first = items[0]
        tx_hash_int = int.from_bytes(first["tx_hash_bytes"], byteorder="big")
        heapq.heappush(heap, (first["ordering_key"], tx_hash_int, sender, first))
        sender_idx[sender] = 1

    result = []

    while heap:
        _, _, sender, item = heapq.heappop(heap)
        result.append(item["tx"])

        idx = sender_idx[sender]
        items = by_sender[sender]
        if idx < len(items):
            next_item = items[idx]
            tx_hash_int = int.from_bytes(next_item["tx_hash_bytes"], byteorder="big")
            heapq.heappush(heap, (next_item["ordering_key"], tx_hash_int, sender, next_item))
            sender_idx[sender] = idx + 1

    return result


# ─── Main Reordering Function ──────────────────────────────────────────────

def dco_reorder_block(
    block_number: int,
    w3: Web3,
    k: int = K_DELAY,
    transactions: list[dict] | None = None,
    missed_slot_policy: str = "mix_unchanged",
) -> dict:
    """
    Apply DCO reordering to all transactions in a given block.

    Steps:
      1. Fetch all transactions from block N (or use provided list)
      2. Resolve the randomness block by SLOT (s_N + k), not block number
      3. Fetch ordering randomness from it
      4. Compute ordering key for each tx
      5. Constrained topological sort (preserving nonce order per sender)
      6. Return the reordered transaction list

    Args:
        block_number:       the block containing the transactions
        w3:                 Web3 instance connected to an Ethereum node
        k:                  delay parameter, in SLOTS (default 4)
        transactions:       optional pre-fetched tx list; if None, fetched from chain
        missed_slot_policy: how to resolve a missed target slot — see
                            resolve_randomness_block()

    Returns:
        dict with:
          - 'original_order':   list of tx hashes in original order
          - 'dco_order':        list of tx hashes in DCO order
          - 'randomness_block': EL block number the randomness came from
          - 'randomness_hex':   hex string of R
          - 'target_slot':      s_N + k
          - 'randomness_slot':  actual slot of randomness_block
          - 'slot_delay':       realized delay in slots (== k in the normal case)
          - 'missed_slots':     target_slot - randomness_slot (0 in the normal case)
          - 'transactions':     full reordered tx dicts
    """
    # 1. Fetch transactions from the block
    if transactions is None:
        block = w3.eth.get_block(block_number, full_transactions=True)
        transactions = list(block["transactions"])

    # 2. Resolve the randomness block by slot. Done before the empty-block
    #    early return so the reported slot fields are meaningful either way.
    resolved = resolve_randomness_block(
        w3, block_number, k=k, missed_slot_policy=missed_slot_policy
    )
    randomness_block = resolved["randomness_block"]

    if not transactions:
        return {
            "original_order": [],
            "dco_order": [],
            "randomness_hex": "0x",
            "transactions": [],
            **resolved,
        }

    # 3. Fetch ordering randomness from the resolved block
    R = fetch_randomness(w3, randomness_block)

    # 3. Compute ordering key for each transaction
    txs_with_keys = []
    original_order = []

    for tx in transactions:
        tx_hash = tx["hash"]
        if isinstance(tx_hash, str):
            tx_hash_bytes = bytes.fromhex(tx_hash.replace("0x", ""))
        else:
            tx_hash_bytes = bytes(tx_hash)

        ordering_key = compute_ordering_key(tx_hash_bytes, R)
        sender = tx["from"].lower() if isinstance(tx["from"], str) else tx["from"].lower()

        txs_with_keys.append({
            "tx": tx,
            "tx_hash_bytes": tx_hash_bytes,
            "ordering_key": ordering_key,
            "sender": sender,
            "nonce": tx["nonce"],
        })

        original_order.append(tx_hash.hex() if isinstance(tx_hash, bytes) else tx_hash)

    # 4. Constrained topological sort
    reordered_txs = constrained_topological_sort(txs_with_keys)

    # 5. Build reordered hash list
    dco_order = []
    for tx in reordered_txs:
        h = tx["hash"]
        dco_order.append(h.hex() if isinstance(h, bytes) else h)

    return {
        "original_order": original_order,
        "dco_order": dco_order,
        "randomness_hex": "0x" + R.hex(),
        "transactions": reordered_txs,
        **resolved,
    }


# ─── CLI Test ────────────────────────────────────────────────────────────────

def main():
    """Quick test: reorder a known MEV block and show how ordering changes."""
    import json
    from pathlib import Path

    ALCHEMY_RPC_URL = os.getenv("ALCHEMY_RPC_URL")
    if not ALCHEMY_RPC_URL:
        print("ERROR: Set ALCHEMY_RPC_URL in .env")
        sys.exit(1)

    w3 = Web3(Web3.HTTPProvider(ALCHEMY_RPC_URL))
    assert w3.is_connected(), "Cannot connect to Alchemy RPC"

    # Load a sample MEV block from our data
    data_file = Path(__file__).parent.parent.parent / "data" / "mev_blocks.json"
    if not data_file.exists():
        print("No mev_blocks.json found. Run collect_sandwiches.py first.")
        sys.exit(1)

    with open(data_file) as f:
        sandwiches = json.load(f)

    # Pick the first sandwich
    sample = sandwiches[0]
    block_num = sample["block_number"]
    print(f"Testing DCO reorder on block {block_num}")
    print(f"Sandwich: attacker={sample['attacker_address']}")
    print(f"  frontrun tx index: {sample['frontrun_tx_index']}")
    print(f"  victim tx index:   {sample['victim_tx_index']}")
    print(f"  backrun tx index:  {sample['backrun_tx_index']}")
    print()

    # Reorder
    result = dco_reorder_block(block_num, w3, k=K_DELAY)

    print(f"Randomness from block: {result['randomness_block']} "
          f"(slot {result['randomness_slot']}, target slot {result['target_slot']})")
    print(f"Realized delay: {result['slot_delay']} slots "
          f"(k={K_DELAY}; missed slots in window: {result['missed_slots']})")
    print(f"R = {result['randomness_hex'][:18]}...")
    print(f"Total transactions: {len(result['original_order'])}")
    print()

    # Show where the sandwich txs ended up
    frontrun_hash = sample["frontrun_tx"]
    victim_hash = sample["victim_tx"]
    backrun_hash = sample["backrun_tx"]

    orig_positions = {
        "frontrun": result["original_order"].index(frontrun_hash),
        "victim": result["original_order"].index(victim_hash),
        "backrun": result["original_order"].index(backrun_hash),
    }

    dco_positions = {}
    for label, h in [("frontrun", frontrun_hash), ("victim", victim_hash), ("backrun", backrun_hash)]:
        try:
            dco_positions[label] = result["dco_order"].index(h)
        except ValueError:
            dco_positions[label] = "NOT FOUND"

    print("=== ORIGINAL ORDER ===")
    print(f"  frontrun: position {orig_positions['frontrun']}")
    print(f"  victim:   position {orig_positions['victim']}")
    print(f"  backrun:  position {orig_positions['backrun']}")
    print(f"  → sandwich intact: frontrun < victim < backrun = "
          f"{orig_positions['frontrun'] < orig_positions['victim'] < orig_positions['backrun']}")

    print()
    print("=== DCO ORDER ===")
    print(f"  frontrun: position {dco_positions['frontrun']}")
    print(f"  victim:   position {dco_positions['victim']}")
    print(f"  backrun:  position {dco_positions['backrun']}")

    if all(isinstance(v, int) for v in dco_positions.values()):
        sandwich_intact = (
            dco_positions["frontrun"] < dco_positions["victim"] < dco_positions["backrun"]
        )
        print(f"  → sandwich intact: frontrun < victim < backrun = {sandwich_intact}")
        if not sandwich_intact:
            print("  → DCO DISRUPTED THE SANDWICH!")
        else:
            print("  → Sandwich survived (attacker got lucky with randomness)")
    print()


if __name__ == "__main__":
    main()
