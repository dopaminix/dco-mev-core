"""
h2_retrofit.py — What Qin et al.'s Heuristic 2 does to the existing headline,
without re-scanning.

The 800- and 5,530-sandwich datasets were collected *before* commit 912b873
made one-to-one pairing block-global (`detector_validation.md` Finding 10).
Under the old per-pool scoping a single transaction could be the frontrun of
detections in two different pools; under the new rule it cannot. The two
datasets still carry 37 and 241 such frontrun collisions respectively, so
they are the product of a detector the repository no longer contains — while
the re-measured BPS-2 phases are the product of the current one. Comparing
them without saying so would be comparing two different instruments.

The obvious fix is a re-scan, which is roughly thirteen hours of RPC. This
script avoids it. Post-H2 detections are a *subset* of pre-H2 ones — the
rule only ever removes — and the rule is deterministic, so the subset can be
reconstructed offline by replaying the detector's own iteration order over
the recorded detections. Combined with the replay verdicts already on disk,
that gives the post-H2 disruption rate exactly, for free.

What it cannot do: recover a detection the old detector *missed*. H2 only
removes, so the reconstruction is exact for the H2 change alone. The H4
party-identity change in the same commit can both add and remove, and is not
modelled here — see the caveat printed with the results.

Usage:
    python -m simulations.h2_retrofit [dataset.json]
"""

import json
import math
import sys
from pathlib import Path

from simulations.replay_through_dco import _key, _load_replay_progress


def apply_h2(sandwiches: list[dict]) -> list[dict]:
    """
    The subset of `sandwiches` a block-global one-to-one rule would keep.

    Replays `detect_sandwiches`'s own traversal: pools in sorted order, and
    within a pool, candidate frontruns in ascending block position. A
    detection survives only if neither its frontrun nor its backrun has
    already been claimed by an earlier one — the same combined test the
    detector applies, where a transaction used as a backrun is equally
    unavailable to serve as a frontrun.
    """
    by_block: dict[int, list[dict]] = {}
    for s in sandwiches:
        by_block.setdefault(s["block_number"], []).append(s)

    kept = []
    for _, group in sorted(by_block.items()):
        group.sort(key=lambda s: (s["pool_address"], s["frontrun_tx_index"],
                                  s["backrun_tx_index"]))
        used: set[str] = set()
        for s in group:
            f, b = s["frontrun_tx"], s["backrun_tx"]
            if f in used or b in used:
                continue
            used.add(f)
            used.add(b)
            kept.append(s)
    return kept


def rate_from_verdicts(sandwiches: list[dict], cached: dict[int, dict]) -> dict:
    """Disruption rate over `sandwiches`, using replay verdicts already on disk."""
    disrupted = survived = errors = 0
    for s in sandwiches:
        rec = cached.get(s["block_number"])
        if rec is None:
            errors += 1
            continue
        intact = rec["r"].get(_key(s))
        if intact is None:
            errors += 1
            continue
        disrupted += not intact
        survived += intact
    total = disrupted + survived
    return {"n": total, "disrupted": disrupted, "survived": survived,
            "rate": disrupted / total if total else None, "errors": errors}


def z_against_theory(disrupted: int, n: int, p0: float = 5 / 6) -> tuple[float, float]:
    """
    One-sample z for the observed disruption rate against the 5/6 the
    uniformity Lemma predicts, with the two-sided p. Same test as the
    headline table in `paper/paper_outline.md` §8.
    """
    if n == 0:
        return float("nan"), float("nan")
    se = math.sqrt(p0 * (1 - p0) / n)
    z = (disrupted / n - p0) / se
    p = math.erfc(abs(z) / math.sqrt(2))
    return z, p


#: The two datasets behind the paper's headline. Pooled by `--combined`,
#: because the headline is quoted over their union and so the correction has
#: to be available in the same units the paper uses.
HEADLINE_DATASETS = ("mev_blocks_corrected.json", "mev_blocks_50k_corrected.json")


def _load(name: str, data_dir: Path):
    with open(data_dir / name) as f:
        sandwiches = json.load(f)
    # Replay progress is keyed to the raw dataset name, not the _corrected one.
    stem = Path(name).stem.removesuffix("_corrected")
    cached = _load_replay_progress(data_dir / f"replay_progress_{stem}.jsonl")
    return sandwiches, cached


def combined() -> None:
    """
    The headline figure, pre- and post-H2, over the pooled datasets.

    The paper quotes **n = 6,330**, which is the pre-H2 count -- a sample the
    current detector would not produce, since block-global one-to-one pairing
    removes 531 of them. Finding 11 concluded that "the counts change and
    should be reported post-H2; the rate does not", and that conclusion was
    never applied to the write-ups. This prints the number to apply.

    H2 only removes, so the reconstruction is exact for that rule. H4 is not
    modelled and only a re-scan settles it -- the same caveat as the
    per-dataset path.
    """
    data_dir = Path(__file__).parent.parent / "data"
    pre_d = pre_n = post_d = post_n = 0
    removed = total = 0

    for name in HEADLINE_DATASETS:
        sandwiches, cached = _load(name, data_dir)
        if not cached:
            print(f"no replay progress for {name} — run replay_through_dco first")
            sys.exit(1)
        kept = apply_h2(sandwiches)
        before = rate_from_verdicts(sandwiches, cached)
        after = rate_from_verdicts(kept, cached)
        pre_d += before["disrupted"]; pre_n += before["n"]
        post_d += after["disrupted"]; post_n += after["n"]
        removed += len(sandwiches) - len(kept); total += len(sandwiches)

    print(f"COMBINED HEADLINE — {' + '.join(HEADLINE_DATASETS)}\n")
    print(f"  block-global one-to-one pairing removes {removed:,} of {total:,} "
          f"({removed / total:.2%})\n")
    for label, d, n in (("pre-H2  (what the paper quotes)", pre_d, pre_n),
                        ("post-H2 (what it should quote)", post_d, post_n)):
        z, p = z_against_theory(d, n)
        print(f"  {label}: {d:,}/{n:,} = {d / n:.2%}  (z={z:+.2f}, p={p:.3f})")
    print(f"\n  Change in the rate: "
          f"{(post_d / post_n - pre_d / pre_n) * 100:+.2f} percentage points")
    print("  The rate is unmoved, as Finding 11 found. What changes is n, and")
    print("  n is what the paper states as its sample size.")


def main():
    args = [a for a in sys.argv[1:] if a != "--combined"]
    if "--combined" in sys.argv[1:]:
        combined()
        return

    name = args[0] if args else "mev_blocks_50k_corrected.json"
    data_dir = Path(__file__).parent.parent / "data"

    sandwiches, cached = _load(name, data_dir)
    if not cached:
        stem = Path(name).stem.removesuffix("_corrected")
        print(f"no replay progress for {stem} — run replay_through_dco first")
        sys.exit(1)

    kept = apply_h2(sandwiches)
    before = rate_from_verdicts(sandwiches, cached)
    after = rate_from_verdicts(kept, cached)

    print(f"{name}: {len(sandwiches):,} detections from the pre-H2 detector")
    print(f"  block-global one-to-one pairing removes {len(sandwiches) - len(kept):,}"
          f" ({(len(sandwiches) - len(kept)) / len(sandwiches):.2%})")
    print(f"  {len(kept):,} remain\n")

    for label, r in (("pre-H2  (as collected)", before), ("post-H2 (retrofitted)", after)):
        z, p = z_against_theory(r["disrupted"], r["n"])
        print(f"  {label}: {r['disrupted']:,}/{r['n']:,} disrupted = "
              f"{r['rate']:.2%}  (z={z:+.2f}, p={p:.3f})")

    if before["rate"] is not None and after["rate"] is not None:
        delta = (after["rate"] - before["rate"]) * 100
        print(f"\n  Change in the headline: {delta:+.2f} percentage points")
        print("  Heuristic 2 removes detections; whether it moves the RATE is"
              "\n  the question, and this answers it exactly for that change.")

    print("\n  Caveat: this models Heuristic 2 only. Heuristic 4 (party identity"
          "\n  via tx.to) landed in the same commit and can both add and remove"
          "\n  detections, so it cannot be retrofitted — only a re-scan settles it."
          "\n  The re-measured BPS-2 phases are collected with both in force.")


if __name__ == "__main__":
    main()
