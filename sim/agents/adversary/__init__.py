"""
adversary — the ladder, from `paper/simulation_design.md` §2.

Every adversary implements one method:

    act(world, mempool, height) -> list[Tx]

and appends an `Attack` record for anything it launches. Ground truth lives in
those records: which transactions were the frontrun, victim and backrun, who
sent them, and what the attacker intended. **No ordering or execution code may
read them.** They exist so metrics need no attribution -- which is the whole
reason simulated profit is exact where the historical profit formula was not
(`paper/detector_validation.md` Finding 8: two methods disagreeing on 83-87%
of cases, with no ground truth available to adjudicate).

The ladder, in build order:

    A1  naive sandwicher   -> the control; must reproduce 1/6 survival
    A4  hash grinder       -> validation V7; null vs H(tx||R), 74.88% vs XOR
    A2  candidate flooder  -> measures w/n                        [Phase 3]
    A3  slippage engineer  -> measures Theorem 11's EV            [Phase 3]
    A5  RANDAO validator   -> measures the composed bound's slack [Phase 3]
    A11 coalition          -> the deliverable                     [Phase 3]
    A12 predictive grinder -> supplies the force k buys           [Phase 4]

A12 is the only rung that is not a strengthening of the attacker for its own
sake. It exists because the k-sweep needs both of §3.3's opposing effects
present in one harness, and the simulator carried only the one that makes k
look bad. See `predictive.py`.
"""

from sim.agents.adversary.base import Adversary, Attack
from sim.agents.adversary.grinder import HashGrindingSandwicher
from sim.agents.adversary.predictive import PredictiveGrinder
from sim.agents.adversary.sandwich import NaiveSandwicher

__all__ = ["Adversary", "Attack", "NaiveSandwicher", "HashGrindingSandwicher",
           "PredictiveGrinder"]
