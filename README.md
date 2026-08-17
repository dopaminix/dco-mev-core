# DCO-MEV

**Delayed Consensus Ordering** — a sandwich-attack mitigation for Ethereum that
reorders each block by a key derived from RANDAO randomness that does not exist
yet when transactions are submitted, while preserving same-sender nonce order.

Two things make it worth a paper. The ordering key is derived from randomness
the protocol already produces, so the scheme adds **zero communication
overhead** and no new committee. And the nonce constraint that an account-based
chain forces on any reordering scheme turns out to be **free**: preserving it
costs nothing against the 1/6 survival probability a uniform permutation gives.

**Headline result: 83.39% of 5,799 real mainnet sandwiches are disrupted**,
against the 83.33% the uniformity lemma predicts (z = +0.12), across 55,500
blocks. Against an adversary that *adapts* to DCO, that falls to 53.1% and
leaves 68.7% of victims unprotected — a gap no historical dataset can show, and
the reason half this repository is a simulator.

---

## Start here

| you want to | read |
|---|---|
| know what is true and what is still open | [`TODO.md`](TODO.md) |
| understand the construction and its security | [`paper/threat_model.md`](paper/threat_model.md) |
| see the paper as it stands | [`paper/paper_outline.md`](paper/paper_outline.md) |
| judge the empirical work | [`paper/detector_validation.md`](paper/detector_validation.md) |
| judge the simulator | [`paper/simulation_design.md`](paper/simulation_design.md) |
| see how DCO compares to prior art | [`paper/defense_comparison.md`](paper/defense_comparison.md) |

`TODO.md` is the live list; [`TODO_closed.md`](TODO_closed.md) is a frozen
archive of the pre-simulator one, kept because most of its entries are the only
narrative account of how a given question was settled.

---

## The construction

```
order_key(tx) = LSB_128( H( tx_hash ‖ R ) )     R = RANDAO mix at slot s_N + k
```

Block `N`'s transactions are collected as usual but their **execution order is
not determined until slot `s_N + k`**, when `R` becomes known. Transactions are
then sorted by `order_key` under a topological constraint that preserves each
sender's nonce order. Deployed `k = 4`.

Three details carry most of the weight:

- **`H(tx_hash ‖ R)`, not `tx_hash ⊕ R`.** The XOR form is *not* a uniform
  permutation of the ordering space — it relabels a binary trie rather than
  reshuffling it, so for any three transactions only **4 of the 6 orderings are
  reachable**, and which two are impossible is fixed before `R` exists. An
  attacker re-signs its legs until the sandwich lands in a reachable ordering:
  survival 1/6 → 1/4, and `k` gives no protection at all because no knowledge
  of `R` is needed. Every aggregate test passes under the broken key, because
  averaged over hashes it gives exactly 1/6. Only a per-instance test finds it.
  See `paper/threat_model.md` §3.1.2.
- **The nonce constraint is free.** The orderings it forbids are exactly
  compensated by ones it creates (backrun immediately after frontrun, which can
  never be a sandwich), so survival is exactly 1/6 either way. `§3.1.1`.
- **`k` is monotone in security**, and the analysis originally said otherwise.
  Widening the window moves mass out of "R predictable, attack certain" into
  "attacker gets `2^k` re-rolls", which is strictly better at every finite `k`.
  Security saturates at `k = 2–3`, so the deployed `k = 4` is at or past it.

---

## Layout

```
dco/            the construction and the detector — used by the backtest
  detection/    sandwich detection, pool state, victim slippage, persistence
  policy/       dco_reorder.py: the ordering itself, slot resolution, missed slots
sim/            the simulator — a second, independent pillar
  chain.py      RANDAO as a live accumulator; propose-or-skip
  execution.py  CPMM execution with reverts, gas on failure, atomic groups
  policies/     baseline · dco · mevade · pi3 — one ordering rule each
  agents/       honest traffic, and the adversary ladder A1–A12
  transforms.py chunking, applied before ordering
  metrics.py    ground-truth measurement; nothing is inferred
simulations/    every experiment, one file each, all resumable
tests/          451 tests
paper/          the write-ups; each owns one question
data/           datasets and checkpoints
```

The simulator **reuses `dco/detection/pool_state.py`** rather than
reimplementing AMM arithmetic, so a disagreement between the two pillars cannot
be an artefact of two different pool models. That is part of the validation
argument, not a convenience.

---

## Reproducing the results

Requires an archive RPC endpoint in `.env` as `ALCHEMY_RPC_URL`.

```bash
pip install -r requirements.txt
python -m pytest tests/ -q                       # 451 tests, ~14 min

# Backtest
python -m simulations.replay_through_dco mev_blocks_corrected.json
python -m simulations.h2_retrofit --combined     # the headline, post-H2
python -m simulations.analyze_victim_sizes --post-h2
python -m simulations.measure_slippage bps2_phase1.json

# Simulator
python -m simulations.sim_validate_backtest      # the Phase 2 gate
python -m simulations.sim_coalition              # A11, the worst case
python -m simulations.sim_k_sweep                # A12, optimal k
python -m simulations.sim_defense_comparison     # DCO vs Π³ vs MEVade
python -m simulations.measure_chunking           # chunking, and its cap
```

Long jobs checkpoint per block and resume, because they are hours of RPC and a
rate-limited endpoint will interrupt them.

---

## What this project will not claim

Kept short and in one place, because each was arrived at by measuring
something that did not work.

- **Not elimination.** Alpos et al.'s Theorem 11 forecloses it for *any*
  uniformly random permutation, DCO included. Measured: DCO leaves such an
  attacker **≈ 28%** of its undefended value.
- **No attacker-profit figures from historical data.** Two independent methods
  agree on 90.6% of clean detections and 13–17% of the rest, with no ground
  truth to adjudicate. The evaluation reports disruption by *victim trade
  size*, which needs one Swap event and no attribution.
- **No block-gas reduction.** Only 3.1% of attacker backruns revert under DCO,
  precisely *because* nonce order is preserved — so any saving would come from
  ordinary users' trades failing, which is a cost dressed as a benefit.
- **No latency win over Π³.** Their `τ₁+τ₂+d` was never extracted, and we do
  not compare against a number we did not measure.
- **DCO does not beat Π³ with chunking.** It is stronger protection and the
  paper says so.

---

## Two pillars, and why

Every empirical number here measures **attacks as they were actually
executed**, by bots that had never heard of DCO. That is real chain state, real
randomness, no modelling assumptions — and a hard ceiling, because such a
dataset contains no adaptive attacker and never will.

So there is a simulator, calibrated against the backtest and required to
reproduce it before any of its own results are believed (eight validation
gates, `simulation_design.md` §6). The backtest is the external-validity
argument; the simulator is the internal-validity one.

The clearest case of the pair doing real work: the simulator's widest range
hung on how much of a victim's price impact survives four slots, which it
structurally cannot answer — and the backtest can, from pool prices before and
after 5,979 real attacks. The answer moved a headline **against** DCO.

---

## A note on the record

Findings that turned out wrong are marked and kept rather than deleted, with
the reasoning that produced them. Several of this project's better results came
from a measurement disagreeing with an earlier conclusion — the ordering-key
flaw, the profit-formula artefact, the chunking cap, the persistence result —
and a repository that hides its reversals makes those harder to find, not less
likely to happen.
