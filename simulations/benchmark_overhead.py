"""
benchmark_overhead.py — measure DCO's runtime overhead.

paper_outline.md §8 lists overhead as a TODO; Alpos et al. present Π³'s
cost as the security/overhead tradeoff knob (~724·n_ℓ bits/block of
commitments, O(m log m) compute, τ1+τ2+d blocks of added latency), and
DCO's evaluation needs the same treatment to be comparable.

DCO's overhead has three components, and only one of them is measured
here because the other two are structurally zero or fixed:

  communication — ZERO. DCO adds no messages, no commitments, no extra
                  chain state. It reads randao_mix, which every client
                  already has. This is the headline difference from Π³,
                  which needs a bespoke commit-reveal sub-protocol.
  latency       — k slots (fixed, k=4 => 48s), plus delayed-finality
                  semantics: block N's transactions are pending until
                  N+k. Not measured, it IS the parameter.
  compute       — O(n log n) per block. Measured below.

What is timed is the pure ordering computation: key derivation for every
transaction plus the constrained topological sort. RPC time is excluded
deliberately -- a real client reads its own state, so network latency is
an artifact of this backtesting harness, not a protocol cost.

CAVEAT, stated because it materially affects the numbers: the ordering key is
one keccak per transaction, through Python's binding, which carries per-call
overhead a native client does not -- and the derivation is embarrassingly
parallel while everything here is single-threaded. The measured figures are
therefore an UPPER bound on a production cost. The synthetic sweep below
separates key derivation from the sort so the paper can say which term
dominates; since the key was corrected from XOR to H(tx || R)
(threat_model.md §3.1.2) the answer is the keys, not the sort.

Usage:
    python -m simulations.benchmark_overhead              # real blocks + sweep
    python -m simulations.benchmark_overhead --sweep-only # no RPC needed
"""

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from web3 import Web3

sys.path.insert(0, str(Path(__file__).parent.parent))

from dco.policy.dco_reorder import (  # noqa: E402
    compute_ordering_key,
    compute_ordering_key_xor,
    constrained_topological_sort,
)

load_dotenv()

CACHE = Path(__file__).parent.parent / "data" / "block_tx_metadata.json"
EVAL_RANGE = (25638011, 25643510)


def _prepare(txs: list[dict], R: bytes) -> list[dict]:
    """Key derivation for every transaction in a block."""
    out = []
    for tx in txs:
        h = tx["tx_hash_bytes"]
        out.append({
            "tx": tx,
            "tx_hash_bytes": h,
            "ordering_key": compute_ordering_key(h, R),
            "sender": tx["sender"],
            "nonce": tx["nonce"],
        })
    return out


def time_block(txs: list[dict], R: bytes, repeats: int) -> tuple[float, float]:
    """Return (key_derivation_ms, sort_ms), best-of-`repeats` for each phase."""
    key_best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        prepared = _prepare(txs, R)
        key_best = min(key_best, time.perf_counter() - t0)

    sort_best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        constrained_topological_sort(prepared)
        sort_best = min(sort_best, time.perf_counter() - t0)

    return key_best * 1000, sort_best * 1000


# ─── Real blocks ──────────────────────────────────────────────────────────

def fetch_metadata(sample: int) -> list[dict]:
    """Cache (hash, sender, nonce) for a sample of real blocks."""
    if CACHE.exists():
        cached = json.loads(CACHE.read_text())
        if len(cached) >= sample:
            return cached[:sample]

    w3 = Web3(Web3.HTTPProvider(os.getenv("ALCHEMY_RPC_URL")))
    rng = random.Random(0)
    numbers = rng.sample(range(*EVAL_RANGE), sample)

    blocks = []
    for i, n in enumerate(sorted(numbers), 1):
        block = w3.eth.get_block(n, full_transactions=True)
        txs = [
            {
                "hash": tx["hash"].hex(),
                "sender": tx["from"].lower(),
                "nonce": tx["nonce"],
            }
            for tx in block["transactions"]
        ]
        if txs:
            blocks.append({"block_number": n, "txs": txs})
        print(f"  fetched {i}/{sample} (block {n}, {len(txs)} txs)", file=sys.stderr)

    CACHE.write_text(json.dumps(blocks))
    return blocks


def bench_real(sample: int, repeats: int) -> None:
    blocks = fetch_metadata(sample)
    R = bytes(range(32))

    rows = []
    for b in blocks:
        txs = [
            {
                "tx_hash_bytes": bytes.fromhex(t["hash"].removeprefix("0x")),
                "sender": t["sender"],
                "nonce": t["nonce"],
            }
            for t in b["txs"]
        ]
        key_ms, sort_ms = time_block(txs, R, repeats)
        senders = len({t["sender"] for t in txs})
        rows.append((len(txs), senders, key_ms, sort_ms, key_ms + sort_ms))

    rows.sort()
    totals = [r[4] for r in rows]
    ns = [r[0] for r in rows]

    print(f"\n=== Real mainnet blocks (n={len(rows)} sampled from "
          f"{EVAL_RANGE[0]}-{EVAL_RANGE[1]}) ===")
    print(f"  {'txs':>6} {'senders':>8} {'keys ms':>9} {'sort ms':>9} {'total ms':>9}")
    for n, s, k, so, t in rows[:5]:
        print(f"  {n:>6} {s:>8} {k:>9.3f} {so:>9.3f} {t:>9.3f}")
    print(f"  {'...':>6}")
    for n, s, k, so, t in rows[-5:]:
        print(f"  {n:>6} {s:>8} {k:>9.3f} {so:>9.3f} {t:>9.3f}")

    q = lambda p, v: sorted(v)[int(p * (len(v) - 1))]
    print(f"\n  transactions/block: mean {statistics.mean(ns):.1f}  "
          f"median {q(0.5, ns)}  max {max(ns)}")
    print(f"  TOTAL ordering cost: mean {statistics.mean(totals):.3f} ms  "
          f"median {q(0.5, totals):.3f} ms  p95 {q(0.95, totals):.3f} ms  "
          f"max {max(totals):.3f} ms")
    print(f"  as a fraction of one 12s slot: "
          f"{max(totals) / 12_000 * 100:.5f}% (worst observed block)")


# ─── Synthetic scaling ────────────────────────────────────────────────────

def bench_sweep(repeats: int) -> None:
    """Confirm O(n log n) and show which phase dominates, well past real n."""
    R = bytes(range(32))
    rng = random.Random(0)

    print("\n=== Synthetic scaling (senders ~ n/3, geometric nonce chains) ===")
    print(f"  {'n':>7} {'keys ms':>9} {'sort ms':>9} {'total ms':>9} "
          f"{'total/(n log n)':>17}")
    import math
    for n in (100, 250, 500, 1_000, 2_500, 5_000, 10_000, 25_000):
        senders = [f"0x{i:040x}" for i in range(max(1, n // 3))]
        counts = {s: 0 for s in senders}
        txs = []
        for _ in range(n):
            s = rng.choice(senders)
            txs.append({
                "tx_hash_bytes": rng.getrandbits(256).to_bytes(32, "big"),
                "sender": s,
                "nonce": counts[s],
            })
            counts[s] += 1
        key_ms, sort_ms = time_block(txs, R, repeats)
        total = key_ms + sort_ms
        norm = total / (n * math.log2(n)) * 1e6
        print(f"  {n:>7} {key_ms:>9.3f} {sort_ms:>9.3f} {total:>9.3f} "
              f"{norm:>17.3f}")
    print("  (last column in ns; flat => O(n log n) holds)")


def bench_key_headroom(repeats: int) -> None:
    """
    What the key derivation costs, and what it used to cost.

    The key is now `LSB_128(H(tx_hash || R))`. It was `LSB_128(tx_hash XOR R)`
    until that was found to be unsound -- XOR relabels a binary trie instead
    of shuffling, so only four of the six orderings of any three transactions
    were reachable and an attacker could grind its own hashes into the
    favourable case without knowing R at all (paper/threat_model.md §3.1.2).

    The fix is not free: a keccak per transaction costs more than an XOR, and
    since key derivation dominates the reorder, that lands directly on the
    headline overhead. Measured here rather than assumed, with the old
    construction timed alongside so the price of correctness is explicit.

    Two caveats keep this an upper bound. Python's keccak binding carries
    per-call overhead a Go or Rust client does not, and the cost is perfectly
    parallel across transactions while the numbers below are single-threaded.
    """
    R = bytes(range(32))
    rng = random.Random(0)
    hashes = [rng.getrandbits(256).to_bytes(32, "big") for _ in range(10_000)]

    def timed(fn) -> float:
        best = float("inf")
        for _ in range(repeats):
            t0 = time.perf_counter()
            for h in hashes:
                fn(h, R)
            best = min(best, time.perf_counter() - t0)
        return best

    now = timed(compute_ordering_key)
    old = timed(compute_ordering_key_xor)

    # The two must NOT agree -- if they do, the fix has been reverted.
    assert compute_ordering_key(hashes[0], R) != compute_ordering_key_xor(hashes[0], R)

    print("\n=== Key-derivation cost (10k keys) ===")
    print(f"  H(tx || R), current:            {now * 1000:>8.3f} ms")
    print(f"  tx XOR R, the unsound original: {old * 1000:>8.3f} ms")
    print(f"  price of correctness:           {now / old:>8.1f}x")
    print(f"  per key:                        {now / len(hashes) * 1e6:>8.1f} us")
    print("  => still far inside a 12s slot at any realistic block size;")
    print("     see the sweep above for the totals that matter.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=40,
                    help="real blocks to sample (default 40)")
    ap.add_argument("--repeats", type=int, default=5,
                    help="timing repeats per phase, best-of (default 5)")
    ap.add_argument("--sweep-only", action="store_true",
                    help="skip the RPC-backed real-block benchmark")
    args = ap.parse_args()

    if not args.sweep_only:
        bench_real(args.sample, args.repeats)
    bench_sweep(args.repeats)
    bench_key_headroom(args.repeats)


if __name__ == "__main__":
    main()
