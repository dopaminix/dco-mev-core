"""
calibration.py — Every empirical constant the simulator uses, and where it
came from.

`paper/simulation_design.md` §5 is the inventory; this is its executable form.
Rule: **no magic numbers anywhere else in `sim/`.** Every fitted quantity is
defined here with a comment naming the file or document section it was
measured from, so "where does this number come from?" is answerable without
leaving this module. That is the main defence against the standing objection
to any simulation result -- that its inputs were chosen to produce its outputs.

Empirical resampling, not parametric fitting
--------------------------------------------
Block shape is drawn by **resampling real blocks** rather than fitting a
distribution to them. `simulation_design.md` §5.3 Finding B is the reason: the
nonce-chain length distribution is heavy-tailed, and the tail is precisely
where the constrained topological sort departs most from a plain shuffle. The
longest chain in the 500-block sample is **488 transactions from one sender in
a 794-transaction block** -- 61% of that block, whose relative order DCO cannot
randomise at all. A Poisson or geometric fit would smooth that away and the
simulator would systematically overstate how much DCO can move.

Source data: `data/block_structure_sample.json`, 500 blocks drawn uniformly at
random (seed 0) from the full evaluation range 25638011-25693510 by
`simulations/collect_block_structure.py`.
"""

import json
from collections import Counter
from pathlib import Path

DATA = Path(__file__).parent.parent / "data"

# The committed artifact is the compact derived one: per-block nonce-chain
# lengths, which is all the sampler reads. The full 11 MB sample it is derived
# from is regenerable and gitignored, the same treatment this repo already
# gives `block_tx_metadata.json` and the scan checkpoints.
BLOCK_SHAPES = DATA / "block_shapes.json"


# ─── Consensus ───────────────────────────────────────────────────────────────

SECONDS_PER_SLOT = 12          # dco/policy/dco_reorder.py
K_DELAY_SLOTS = 4              # DCO's delay parameter, in slots

# threat_model.md §0: 14 missed slots over 5,499 intervals in the evaluation
# range, all singletons, no consecutive runs. The simulator reproduces the rate
# and the singleton property; consecutive runs are possible but were never
# observed, so they are not forced.
MISSED_SLOT_RATE = 0.0025


# ─── Block composition ───────────────────────────────────────────────────────
# Measured over the 500-block sample. Reference values, for assertions and for
# the paper; the sampler below uses the empirical blocks directly.

TXS_PER_BLOCK_MEAN = 301.7     # corpus-wide (both evaluation ranges)
TXS_PER_BLOCK_MEDIAN = 258
DISTINCT_SENDERS_PER_BLOCK_MEAN = 274.4
SHARE_TXS_IN_MULTI_TX_CHAIN = 0.1356

# ⚠️ simulation_design.md §5.3 Finding A. threat_model.md §3.1 quotes 236.1
# txs/block, measured over the 5,500-block backtest range -- which contributes
# only 13% of the 6,330 headline detections. The 50,000-block scan range, which
# contributes 87%, averages 309.0. Corpus-weighted n is ~300, so the economic
# corollary's break-even ratio is ~300, not ~235. The error is conservative in
# DCO's favour (larger n shrinks w/n), but the paper should carry the right
# number.
TXS_PER_BLOCK_BACKTEST_RANGE = 241.0
TXS_PER_BLOCK_SCAN_RANGE = 309.0


# ─── Pools and swap density ──────────────────────────────────────────────────

# mev_blocks.json + mev_blocks_50k.json, 6,330 detections: 3,324 v3 / 3,006 v2.
V3_POOL_SHARE = 0.525

# `simulations/measure_swap_density.py`, 40 blocks sampled from the evaluation
# range. These three reshaped the traffic model, and the third most of all.
#
# **Most block transactions are not swaps**, and the swaps that do occur are
# spread thinly: ~16 pools touched per block at ~1.27 swap events each, so the
# typical pool sees exactly ONE swap. Ordering cannot change the outcome of a
# pool touched once -- which is both why `measure_ordering_impact.py` simulates
# only multi-swap pools, and why a sandwich (three swaps, one pool, one block)
# is rare enough that just 10% of blocks carry one.
#
# A first version of the simulator put all traffic into 8 pools, giving ~35
# swaps per pool and a 40% revert rate. The bug was density, not mechanism.
SWAP_TX_SHARE = 0.053            # mean; median 0.049
POOLS_TOUCHED_PER_BLOCK = 15.8   # mean; median 14
SWAPS_PER_TOUCHED_POOL = 1.27    # mean; median 1.26

# The 5.3% above is the TOTAL swap share on chain, and arbitrage is part of it
# -- an arbitrage transaction emits a Swap event like any other. The simulator
# generates arbitrage separately, so the *honest* generator must target less or
# the total overshoots.
#
# Calibrated by sweep: honest 3.5% yields a measured total of **5.3%** and
# **1.26** swaps per touched pool, against the chain's 5.3% and 1.27. Both
# match, which is the check that matters -- swaps per pool is what decides
# whether reordering can affect an ordinary user at all.
HONEST_SWAP_SHARE = 0.035

# Arbitrage fires only when the price gap exceeds this. Set above the 30 bps
# pool fee because a round trip must clear the fee on both legs before it pays;
# this is why real pools sit near, not at, the reference price.
ARBITRAGE_THRESHOLD = 0.005

V2_FEE_NUM, V2_FEE_DEN = 3, 1000        # dco/detection/pool_state.py
V3_FEE_TIERS = (500, 3000, 10000)       # hundredths of a bip
V3_FEE_DEN = 1_000_000


# ─── Economics ───────────────────────────────────────────────────────────────

# metrics.md §6: phase-1 median attacker gas cost across frontrun + backrun.
# Per-leg, so half.
ATTACKER_GAS_PER_LEG_ETH = 0.0166 / 2
HONEST_GAS_ETH = 0.0166 / 2             # same order; swept, not load-bearing

# ⚠️ NO EMPIRICAL SOURCE EXISTS. Slippage tolerance lives in transaction
# calldata and no log carries it -- which is exactly why metrics.md §5.2 can
# only report a <=16.7% *upper bound* on ordinary-user reverts rather than a
# rate. simulation_design.md §5.2: this must be SWEPT and never fixed. These
# are the standard DEX-UI bands, provided as the sweep grid, NOT as a default.
SLIPPAGE_TOLERANCE_SWEEP = (0.001, 0.005, 0.01, 0.03)


# ─── Attacker population ─────────────────────────────────────────────────────

# mev_blocks*.json: 83 distinct attackers across 6,330 detections, top 5
# accounting for 67.3%. The adversary is a handful of persistent, well-
# capitalised bots -- not many independent small actors. simulation_design.md
# §5.1: this is why "the attacker adapts to DCO" is a near-certainty rather
# than a hypothetical.
DISTINCT_ATTACKERS = 83
TOP5_ATTACKER_SHARE = 0.673

# Share of sandwiches putting frontrun and backrun on ONE EOA. Re-measured
# directly from chain on 2026-08-09 (every leg's `tx.from`, 0 failures):
#
#   2026 800-set    85.19%  (n=797)   -- confirms threat_model.md §3.1.1's 85.2%
#   BPS-2 phases    91.82%  (n=428)
#
# **The two datasets genuinely differ, and that resolves an apparent
# contradiction.** DCO's constrained sort cannot place a backrun before its own
# frontrun when both share a sender, and among split-sender attacks it happens
# half the time, so
#
#   P(backrun ordered first) = (1 - same_eoa) / 2
#
# 85.2% predicts 7.40% inversion; `metrics.md` §5.1 reports 3.1%, measured on
# the BPS-2 phases. That looked inconsistent until the rate was measured on
# those phases too: 91.82% predicts 4.09%, against 3.3% observed in their
# slippage records (~1.2 SE). Each dataset is internally consistent; they are
# simply different populations, three years apart. **Neither figure is wrong --
# the paper must just name which dataset each comes from.**
SAME_EOA_BOTH_LEGS = 0.852          # 2026 corpus, the simulator's calibration
SAME_EOA_BOTH_LEGS_BPS2 = 0.918     # 2023 phases, where the 3.1% was measured
ADJACENT_NONCE_BOTH_LEGS = 0.849

# mev_blocks*.json: 5,551 of 55,500 blocks carry at least one detection;
# 4,989 carry exactly one.
SANDWICH_BLOCK_RATE = 5551 / 55500

# How large a frontrun is, relative to the victim it targets. Measured over all
# 6,330 detections where frontrun and victim trade the same direction (so the
# ratio is in one token and means something).
#
# Sampled log-uniformly between p10 and p90 rather than from the full empirical
# distribution: the raw mean is 175x against a median of 1.16, and the maximum
# is 146,610x, which is not a trading strategy but `detector_validation.md`
# Finding 8 -- the per-pool amounts of multi-hop or mis-paired detections.
# Clipping to the central 80% keeps the shape and drops the artifacts.
FRONTRUN_VICTIM_RATIO_P10 = 0.134
FRONTRUN_VICTIM_RATIO_MEDIAN = 1.164
FRONTRUN_VICTIM_RATIO_P90 = 29.429

# Qin et al.'s Heuristic 5 over the same detections: the backrun sells what the
# frontrun bought, median ratio 1.0000 to four decimals. So the simulated
# backrun sells exactly the frontrun's output, with no free parameter.
BACKRUN_SELLS_FRONTRUN_OUTPUT = True


# ─── Block shape sampler ─────────────────────────────────────────────────────

class BlockShapeSampler:
    """
    Draws a real block's sender/nonce shape.

    A "shape" is the multiset of nonce-chain lengths: how many senders sent one
    transaction, how many sent two, and so on, including the long tail. Drawing
    a whole real block preserves the *joint* structure -- a large block's chain
    lengths go with a large block -- which an independent draw of size and
    shape would destroy.
    """

    def __init__(self, blocks: list[dict] | None = None):
        if blocks is not None:
            # Raw block records, as the collector produces them. Used by tests
            # and by anyone re-deriving shapes from a fresh sample.
            self.shapes = [
                sorted(Counter(t["sender"] for t in b["txs"]).values(),
                       reverse=True)
                for b in blocks if b["txs"]
            ]
        else:
            if not BLOCK_SHAPES.exists():
                raise FileNotFoundError(
                    f"{BLOCK_SHAPES.name} not found -- run "
                    "`python -m simulations.collect_block_structure` first"
                )
            self.shapes = [
                list(s) for s in json.loads(BLOCK_SHAPES.read_text())["shapes"]
            ]

        if not self.shapes:
            raise ValueError("no non-empty blocks in the sample")

    def sample(self, rng) -> list[int]:
        """One block's nonce-chain lengths, longest first."""
        return list(rng.choice(self.shapes))

    def sample_capped(self, rng, max_txs: int) -> list[int]:
        """
        As `sample`, truncated to at most `max_txs` transactions.

        For experiments that need a bounded block without losing the shape --
        chains are taken longest-first, so the heavy tail survives truncation
        rather than being the first thing cut.
        """
        out, total = [], 0
        for length in self.sample(rng):
            if total + length > max_txs:
                continue
            out.append(length)
            total += length
        return out or [1]

    @property
    def mean_txs(self) -> float:
        return sum(sum(s) for s in self.shapes) / len(self.shapes)
