"""
diagnose_survival.py — Why does a dataset's survival rate differ from 1/6?

`threat_model.md` §3.1.1 proves that a sandwich whose frontrun and backrun
sit on one sender at adjacent nonces survives DCO with probability exactly
1/6 — the same as if there were no nonce constraint at all. The proof turns
on a sharp claim:

    the DCO position order of the triplet equals the plain KEY order of the
    triplet, except when key(b) < key(f), in which case the backrun lands
    immediately after the frontrun and the sandwich cannot survive either
    way.

So survival should equal `P(key_f < key_v < key_b)`, which is 1/6 for
independent uniform keys. Two things can break that, and this script
separates them:

  * **the keys are not behaving uniformly** — survival by key order alone
    already deviates from 1/6, and the sort is innocent; or
  * **the constraint is doing something the proof does not model** —
    survival by key order is 1/6 but survival by realized position is not,
    which means some leg is being delayed by a nonce chain the proof
    assumes away (an attacker with more transactions in the block, or a
    victim that is not the head of its own chain).

The second is the interesting case, and the breakdowns below name the
culprit: how many in-block transactions each leg's sender has, how many are
forced between the frontrun and backrun, and whether each leg is the head of
its chain.

Usage:
    python -m simulations.diagnose_survival [dataset.json] [replay_progress.jsonl]
"""

import collections
import json
import random
import sys
import time
from pathlib import Path

from data.rpc_client import w3
from dco.policy.dco_reorder import K_DELAY, compute_ordering_key, dco_reorder_block

MAX_RETRIES = 6
BACKOFF_BASE = 0.75


def _norm(h: str) -> str:
    return h.lower().removeprefix("0x")


def _with_retry(fn, what: str):
    for attempt in range(MAX_RETRIES):
        try:
            return fn()
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                print(f"{what}: FAILED ({e})", file=sys.stderr)
                return None
            time.sleep(BACKOFF_BASE * (2 ** attempt) * (0.5 + random.random()))
    return None


def diagnose_block(block_number: int, group: list[dict]) -> list[dict] | None:
    """Per-triplet key order, realized order, and nonce-chain context."""
    r = _with_retry(lambda: dco_reorder_block(block_number, w3, k=K_DELAY),
                    f"block {block_number} reorder")
    if r is None:
        return None
    blk = _with_retry(lambda: w3.eth.get_block(block_number, full_transactions=True),
                      f"block {block_number} fetch")
    if blk is None:
        return None

    pos = {h: i for i, h in enumerate(_norm(x) for x in r["dco_order"])}
    R = bytes.fromhex(r["randomness_hex"].removeprefix("0x"))

    txmap, nonces = {}, collections.defaultdict(list)
    for t in blk["transactions"]:
        h = _norm(t["hash"].hex() if isinstance(t["hash"], bytes) else t["hash"])
        txmap[h] = t
        nonces[t["from"].lower()].append(t["nonce"])

    out = []
    for s in group:
        f, v, b = (_norm(s[k]) for k in ("frontrun_tx", "victim_tx", "backrun_tx"))
        if not all(x in pos and x in txmap for x in (f, v, b)):
            continue
        kf, kv, kb = (compute_ordering_key(bytes.fromhex(x), R) for x in (f, v, b))

        sf, sv, sb = (txmap[x]["from"].lower() for x in (f, v, b))
        same_sender = sf == sb
        between = (sum(1 for n in nonces[sf]
                       if min(txmap[f]["nonce"], txmap[b]["nonce"]) < n
                       < max(txmap[f]["nonce"], txmap[b]["nonce"]))
                   if same_sender else None)

        out.append({
            "key_survives": kf < kv < kb,
            "pos_survives": pos[f] < pos[v] < pos[b],
            "kb_below_kf": kb < kf,
            "same_sender_fb": same_sender,
            "forced_between": between,
            # Is each leg the head of its sender's in-block chain? A leg that
            # is not is delayed by its predecessors, which is exactly what the
            # proof assumes away.
            "f_is_head": txmap[f]["nonce"] == min(nonces[sf]),
            "v_is_head": txmap[v]["nonce"] == min(nonces[sv]),
            "b_chain_len": len(nonces[sb]),
            "v_chain_len": len(nonces[sv]),
        })
    return out


def _rate(rows, pred=lambda r: True, field="pos_survives"):
    sel = [r for r in rows if pred(r)]
    return len(sel), (sum(r[field] for r in sel) / len(sel) if sel else None)


def _line(label, rows, pred=lambda r: True):
    n, p = _rate(rows, pred)
    nk, pk = _rate(rows, pred, "key_survives")
    fmt = lambda x: "  n/a " if x is None else f"{x:.1%}"  # noqa: E731
    print(f"  {label:<38} n={n:>5}   by key {fmt(pk):>7}   by position {fmt(p):>7}")


def report(rows: list[dict]) -> None:
    n = len(rows)
    print(f"\n{'=' * 78}\nSURVIVAL DIAGNOSIS — {n:,} triplets\n{'=' * 78}")
    print("\nTheory: survival == P(key_f < key_v < key_b) == 1/6 == 16.7%")
    print("If 'by key' is 16.7% and 'by position' is not, the nonce constraint")
    print("is doing something §3.1.1 does not model.\n")

    _line("ALL", rows)
    print()
    _line("frontrun+backrun same sender", rows, lambda r: r["same_sender_fb"])
    _line("  ... adjacent nonces (0 between)", rows,
          lambda r: r["same_sender_fb"] and r["forced_between"] == 0)
    _line("  ... with txs forced between", rows,
          lambda r: r["same_sender_fb"] and (r["forced_between"] or 0) > 0)
    _line("frontrun+backrun different senders", rows, lambda r: not r["same_sender_fb"])
    print()
    _line("key(b) < key(f)  [constraint binds]", rows, lambda r: r["kb_below_kf"])
    _line("key(b) > key(f)  [does not bind]", rows, lambda r: not r["kb_below_kf"])
    print()
    _line("victim heads its own chain", rows, lambda r: r["v_is_head"])
    _line("victim does NOT head its chain", rows, lambda r: not r["v_is_head"])
    _line("frontrun heads its own chain", rows, lambda r: r["f_is_head"])
    _line("frontrun does NOT head its chain", rows, lambda r: not r["f_is_head"])

    disagree = [r for r in rows if r["key_survives"] != r["pos_survives"]]
    print(f"\n  key order and realized order disagree on {len(disagree):,}/"
          f"{n:,} ({len(disagree) / n:.1%}) triplets")
    if disagree:
        c = collections.Counter(
            ("key says survive, position says not" if r["key_survives"]
             else "position says survive, key says not") for r in disagree)
        for k, cnt in c.most_common():
            print(f"    {k}: {cnt:,}")
        print("  The proof permits ONLY the first direction, and only when"
              "\n  key(b) < key(f). Anything else is outside the model.")
        rogue = [r for r in disagree if r["pos_survives"] and not r["key_survives"]]
        if rogue:
            print(f"\n  {len(rogue):,} triplet(s) survive the sort but not the keys:")
            print(f"    victim not chain head: "
                  f"{sum(1 for r in rogue if not r['v_is_head']):,}")
            print(f"    frontrun not chain head: "
                  f"{sum(1 for r in rogue if not r['f_is_head']):,}")
            print(f"    victim sender has >1 tx: "
                  f"{sum(1 for r in rogue if r['v_chain_len'] > 1):,}")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "bps2_phase1.json"
    data_dir = Path(__file__).parent.parent / "data"
    with open(data_dir / name) as f:
        sandwiches = json.load(f)

    by_block: dict[int, list[dict]] = {}
    for s in sandwiches:
        by_block.setdefault(s["block_number"], []).append(s)

    rows: list[dict] = []
    for i, (b, group) in enumerate(sorted(by_block.items()), 1):
        got = diagnose_block(b, group)
        if got:
            rows.extend(got)
        if i % 50 == 0:
            print(f"  {i:,}/{len(by_block):,} blocks", flush=True)

    report(rows)


if __name__ == "__main__":
    main()
