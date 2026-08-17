"""
cross_validate_labels.py — Cross-reference detected sandwich attacker
addresses against Etherscan's public MEV-related address labels.

Etherscan's own API only exposes name tags on the paid Pro Plus tier
(docs.etherscan.io/etherscan-v2/api-endpoints/nametags), and scraping
etherscan.io directly is both blocked (403) and against its ToS. Instead
this uses a community-maintained mirror of Etherscan's public labels:
dawsbot/eth-labels (https://github.com/dawsbot/eth-labels, MIT licensed,
actively maintained as of 2026-07). Verified this mirror's "mev-bot"
count (3,590) matches the figure Etherscan itself reports, and that it
correctly carries the exact label a specific address
(0x4b1d532131fDF4a8e6bACc84dC309442966Eb3FF) shows on etherscan.io.

This is NOT a substitute for detector validation against the formal
definitions in Zhou et al. / Qin et al. (see detector_validation.md) --
it's a different, complementary signal: independent, third-party,
human/platform-curated confirmation that a specific address is a real,
recognized MEV bot, for whichever of our detections happen to hit an
already-labeled address. A miss doesn't mean a detection is wrong --
plenty of real MEV bots are never labeled, especially ones that rotate
addresses specifically to avoid being tracked (Qin et al. report 17.57%
of sandwich attacks already use different accounts for front/back-run
specifically for this kind of evasion). So this produces a LOWER BOUND
on how many of our detections are confirmed-real, not a full accuracy
measure.

The label snapshot is a static file (data/etherscan_mev_labels.json,
fetched 2026-07-30) rather than a live fetch on every run, since it's a
third-party dataset that changes over time -- re-fetch periodically from
https://raw.githubusercontent.com/dawsbot/eth-labels/v1/data/json/accounts.json
and re-filter to labels in {mev-bot, mev-builder, mev-relay,
mev-protection} if you want a fresher snapshot.

Usage:
    python -m simulations.cross_validate_labels
"""

import json
import sys
from pathlib import Path


def load_labels(path: Path) -> dict[str, dict]:
    with open(path) as f:
        entries = json.load(f)
    return {e["address"].lower(): e for e in entries}


def cross_validate(sandwiches: list[dict], labels: dict[str, dict]) -> dict:
    distinct_attackers = sorted(set(s["attacker_address"].lower() for s in sandwiches))
    matches = {addr: labels[addr] for addr in distinct_attackers if addr in labels}

    per_sandwich_matches = 0
    for s in sandwiches:
        if s["attacker_address"].lower() in matches:
            per_sandwich_matches += 1

    return {
        "distinct_attackers": len(distinct_attackers),
        "distinct_matched": len(matches),
        "matches": matches,
        "total_sandwiches": len(sandwiches),
        "sandwiches_with_labeled_attacker": per_sandwich_matches,
    }


def main():
    repo_root = Path(__file__).parent.parent
    data_path = repo_root / "data" / "mev_blocks.json"
    labels_path = repo_root / "data" / "etherscan_mev_labels.json"

    if not data_path.exists():
        print(f"{data_path} not found — run collect_sandwiches.py first")
        sys.exit(1)
    if not labels_path.exists():
        print(f"{labels_path} not found")
        sys.exit(1)

    with open(data_path) as f:
        sandwiches = json.load(f)
    labels = load_labels(labels_path)

    report = cross_validate(sandwiches, labels)

    print(f"Distinct attacker addresses: {report['distinct_attackers']}")
    print(f"Independently labeled by Etherscan (mev-bot/builder/relay/protection): "
          f"{report['distinct_matched']} "
          f"({report['distinct_matched'] / report['distinct_attackers']:.1%})")
    print(f"Sandwiches with a labeled attacker: "
          f"{report['sandwiches_with_labeled_attacker']}/{report['total_sandwiches']} "
          f"({report['sandwiches_with_labeled_attacker'] / report['total_sandwiches']:.1%})")
    print()
    print("Matched addresses:")
    for addr, info in report["matches"].items():
        print(f"  {addr}  [{info['label']}]  \"{info['nameTag']}\"  "
              f"https://etherscan.io/address/{addr}")


if __name__ == "__main__":
    main()
