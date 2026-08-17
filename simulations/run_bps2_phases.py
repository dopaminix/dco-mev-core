"""
run_bps2_phases.py — Re-run the three BPS-2 report phases end to end.

The April 2026 report (`BPS_2_report.pdf`) evaluated DCO over three block
ranges, all in 2023, none of which overlaps the 2026 range the current
datasets cover. Its numbers therefore predate every detector fix in
`paper/detector_validation.md` Findings 1-10 and cannot be compared to the
current headline directly. This script re-measures those exact ranges with
the current pipeline so the two are finally like-for-like.

Two things to keep in view when reading the output:

  1. **The ranges were selected for density.** Phase 1 was "chosen for its
     well-documented sandwich density (>1 attack/block)" and Phase 3 is "the
     highest observed MEV density period in our archive". They measure peak
     conditions, not typical ones — the 55,500-block 2026 scan measures
     typical ones at roughly a sixteenth the density. Both are worth having;
     neither should be presented as the other.

  2. **The orderings cannot be reproduced exactly.** The report drew
     randomness from `Hash(randao_mix XOR vrf || s)`; the current code uses
     `randao_mix` alone, the VRF term having been dropped as vacuous
     (`paper/threat_model.md` §0.2). Same distribution, different draw. The
     statistics are comparable; a specific block's permutation is not.

Runs collection, replay, slippage and mitigation for each phase. Every stage
is independently checkpointed, so this is safe to interrupt and re-run.

Usage:
    python -m simulations.run_bps2_phases [WORKERS] [--skip-collect]
"""

import json
import sys
from pathlib import Path

from simulations.collect_sandwiches import scan_range_resumable
from simulations.measure_mitigation import measure_range
from simulations.measure_slippage import measure
from simulations.replay_through_dco import evaluate

DATA = Path(__file__).parent.parent / "data"

# name, start, end, and what the BPS-2 report reported for the phase, kept
# alongside so the comparison is visible at the point of measurement rather
# than assembled by hand afterwards. `report_n` is its sandwich count.
PHASES = [
    {"name": "phase1", "start": 18500000, "end": 18500199,
     "label": "Phase 1 (Nov 2023, selected for >1 attack/block)",
     "report_n": 224, "report_nonce_survival": 0.1823, "report_new_triplets": 13},
    {"name": "phase2", "start": 18123005, "end": 18123015,
     "label": "Phase 2 (Sep 2023, 11-block spot check)",
     "report_n": 14, "report_nonce_survival": 0.1429, "report_new_triplets": 0},
    {"name": "phase3", "start": 17076000, "end": 17076199,
     "label": "Phase 3 (Apr 2023, PEPE launch, peak density)",
     "report_n": 530, "report_nonce_survival": 0.1780, "report_new_triplets": 91},
]


def run_phase(phase: dict, workers: int, skip_collect: bool) -> dict:
    name, start, end = phase["name"], phase["start"], phase["end"]
    dataset = DATA / f"bps2_{name}.json"

    print(f"\n{'=' * 70}\n{phase['label']}\n"
          f"blocks {start}-{end} ({end - start + 1})\n{'=' * 70}")

    if not skip_collect or not dataset.exists():
        print("\n[1/4] collecting sandwiches")
        sandwiches = scan_range_resumable(start, end, workers=workers)
        with open(dataset, "w") as f:
            json.dump(sandwiches, f, indent=2)
    else:
        with open(dataset) as f:
            sandwiches = json.load(f)
        print(f"\n[1/4] reusing {dataset.name}: {len(sandwiches):,} sandwich(es)")

    print("\n[2/4] replaying through DCO")
    replay = evaluate(sandwiches,
                      progress_path=DATA / f"replay_progress_bps2_{name}.jsonl",
                      workers=workers)

    print("\n[3/4] measuring victim slippage")
    _, slippage = measure(sandwiches,
                          progress_path=DATA / f"slippage_progress_bps2_{name}.jsonl",
                          workers=workers)

    print("\n[4/4] measuring net mitigation and gas waste")
    mitigation = measure_range(start, end,
                               progress_path=DATA / f"mitigation_progress_{start}_{end}.jsonl",
                               workers=workers)

    return {"phase": phase, "n_detected": len(sandwiches), "replay": replay,
            "slippage": slippage, "mitigation": mitigation}


def _pct(x, digits=2):
    return "n/a" if x is None else f"{x * 100:.{digits}f}%"


def _print_demoted_reasons() -> None:
    """
    Why each demoted metric is demoted, printed next to the numbers.

    The audit lives in `paper/metrics.md` §0 and was applied to the write-ups
    on 2026-08-12, but a table printed by a script gets pasted into places the
    prose does not reach. The reasons travel with the numbers.
    """
    print("""
  net mitigation      A "structurally new triplet" is three unrelated
                      transactions landing in the f/v/b shape by chance.
                      Nobody chose it, the amounts fit nothing, and it cannot
                      be repeated -- so `1 - after/before` measures the
                      DETECTOR's false-positive rate against a random
                      permutation, not DCO's effectiveness. Reporting it
                      understates the result AND concedes that DCO
                      manufactures sandwiches. Keep the triplet COUNT for a
                      defensive paragraph; drop the ratio.

  gas waste rate      Largely restates disruption weighted by gas, and
                      "waste" is a stretch: attackers spent that gas before
                      DCO too. The meaningful version is the break-even
                      shift -- gas that bought a certainty now buys a
                      one-in-six chance.

  block-gas saving    An upper bound on a reduction that is not reportable at
                      all. Only 3.1% of attacker backruns revert under DCO
                      (nonce order is preserved, so the frontrun lands and the
                      backrun still executes), so the saving cannot come from
                      attackers -- any that appears comes from ordinary users'
                      trades failing, which is a cost dressed as a benefit.
                      See `metrics.md` §5 and TODO item 28.""")


def _print_comparison(results: list[dict]) -> None:
    print(f"\n\n{'=' * 78}\nBPS-2 PHASES, RE-MEASURED WITH THE CURRENT PIPELINE\n{'=' * 78}")

    print(f"\n{'':<26}{'phase 1':>16}{'phase 2':>16}{'phase 3':>16}")
    rows = [
        ("blocks", lambda r: f"{r['mitigation']['blocks']:,}"),
        ("sandwiches (report)", lambda r: f"{r['phase']['report_n']:,}"),
        ("sandwiches (now)", lambda r: f"{r['n_detected']:,}"),
        ("density /block", lambda r: f"{r['n_detected'] / max(r['mitigation']['blocks'], 1):.2f}"),
        ("", lambda r: ""),
        ("disruption rate", lambda r: _pct(r["replay"]["disruption_rate"])),
        ("victim slippage (ETH)", lambda r: f"{r['slippage']['victim_slippage_eth']:.4f}"),
        ("... left by DCO (ETH)", lambda r: f"{r['slippage']['residual_slippage_eth']:.4f}"),
        ("slippage reduction", lambda r: _pct(r["slippage"]["slippage_reduction"])),
    ]
    # `metrics.md` §0 audited thirteen metrics down to six results. The rest are
    # still computed -- they are how the BPS-2 report's table is reconciled --
    # but they are printed under their own heading so that a number demoted for
    # a stated reason cannot be lifted out of a results table by someone who
    # did not read §0. The reasons, one line each, are in `_print_demoted`.
    demoted = [
        ("net mitigation", lambda r: _pct(r["mitigation"]["net_mitigation"])),
        ("new triplets (report)", lambda r: f"{r['phase']['report_new_triplets']:,}"),
        ("new triplets (now)", lambda r: f"{r['mitigation']['triplets_new']:,}"),
        ("", lambda r: ""),
        ("attacker gas (ETH)", lambda r: f"{r['mitigation']['attacker_eth_spent']:.4f}"),
        ("... wasted (ETH)", lambda r: f"{r['mitigation']['attacker_eth_wasted']:.4f}"),
        ("gas waste rate", lambda r: _pct(r["mitigation"]["gas_waste_rate"])),
        ("", lambda r: ""),
        ("sandwich gas share", lambda r: _pct(r["mitigation"]["attacker_gas_share"])),
        ("max block-gas saving", lambda r: _pct(r["mitigation"]["max_block_gas_reduction"])),
    ]
    validation = [
        ("slippage sim trusted", lambda r: _pct(
            r["slippage"]["n_trusted"] / r["slippage"]["n_records"]
            if r["slippage"]["n_records"] else None)),
    ]

    for label, fn in rows:
        print(f"{label:<26}" + "".join(f"{fn(r):>16}" for r in results))

    print(f"\n{'--- VALIDATION, not results ---':<26}")
    for label, fn in validation:
        print(f"{label:<26}" + "".join(f"{fn(r):>16}" for r in results))

    print(f"\n{'--- DEMOTED OR DROPPED (metrics.md §0) — do not quote as results ---'}")
    for label, fn in demoted:
        print(f"{label:<26}" + "".join(f"{fn(r):>16}" for r in results))
    _print_demoted_reasons()

    # Pooled figures, which is what a paper section would quote.
    tot_slip = sum(r["slippage"]["victim_slippage_eth"] for r in results)
    tot_resid = sum(r["slippage"]["residual_slippage_eth"] for r in results)
    tot_before = sum(r["mitigation"]["triplets_before"] for r in results)
    tot_after = sum(r["mitigation"]["triplets_after"] for r in results)
    tot_spent = sum(r["mitigation"]["attacker_eth_spent"] for r in results)
    tot_wasted = sum(r["mitigation"]["attacker_eth_wasted"] for r in results)
    dis = sum(r["replay"]["disrupted"] for r in results)
    tot = sum(r["replay"]["total_evaluated"] for r in results)

    print(f"\n{'-' * 78}\nPOOLED ACROSS ALL THREE PHASES — the reportable figures\n{'-' * 78}")
    print(f"  sandwiches evaluated:   {tot:,}")
    print(f"  disruption rate:        {_pct(dis / tot if tot else None)}")
    print(f"  victim slippage:        {tot_slip:.4f} ETH inflicted, "
          f"{tot_resid:.4f} ETH left by DCO")
    print(f"  slippage reduction:     {_pct((tot_slip - tot_resid) / tot_slip if tot_slip else None)}")

    # The count to keep is the number of triplets the detector finds in the
    # REORDERED blocks -- 63 across the three phases -- because that is the
    # figure the defensive paragraph needs: "none of these is an attack, and
    # here is why". `tot_before - tot_after` is a different quantity (the net
    # reduction) and printing it here read as though DCO had gained triplets.
    tot_new = sum(r["mitigation"]["triplets_new"] for r in results)
    print(f"\n  Demoted, for the reconciliation only — not results:")
    print(f"    net mitigation:       "
          f"{_pct(1 - tot_after / tot_before if tot_before else None)}"
          f"   (from {tot_new:,} structurally new triplets — quote that count,"
          f" not this ratio)")
    print(f"    attacker gas wasted:  {tot_wasted:.4f} of {tot_spent:.4f} ETH "
          f"({_pct(tot_wasted / tot_spent if tot_spent else None)})")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    workers = int(args[0]) if args else 2
    skip_collect = "--skip-collect" in sys.argv

    results = [run_phase(p, workers, skip_collect) for p in PHASES]
    _print_comparison(results)

    out = DATA / "bps2_rerun_summary.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=1, default=str)
    print(f"\nSaved to data/{out.name}")


if __name__ == "__main__":
    main()
