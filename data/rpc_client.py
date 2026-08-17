"""
rpc_client.py — Single shared connection to an Ethereum node via Alchemy.

Every other module that needs chain data (get_logs, get_transaction, get_block, ...)
imports `w3` from here instead of constructing its own connection.
"""

import os
import random
import sys
import time

from dotenv import load_dotenv
from web3 import Web3

# load_dotenv() reads .env
load_dotenv()

ALCHEMY_RPC_URL = os.getenv("ALCHEMY_RPC_URL")
if not ALCHEMY_RPC_URL:
    print("ERROR: Set ALCHEMY_RPC_URL in .env (see .env.example)")
    sys.exit(1)

w3 = Web3(Web3.HTTPProvider(ALCHEMY_RPC_URL))

# Retry the initial reachability check rather than asserting on the first
# attempt. This runs at import, so a single transient failure used to kill
# the process outright -- which is the wrong failure mode for the long
# resumable scans in simulations/: restarting one after a suspend/resume
# races the network coming back up, and a job designed to be restarted
# should not die because it was restarted a few seconds too early.
# Transient failures during the run are handled separately, by the
# per-block backoff in collect_sandwiches/replay_through_dco.
CONNECT_ATTEMPTS = 8
CONNECT_BACKOFF = 1.5  # seconds, doubling with jitter; ~3 min total

for _attempt in range(CONNECT_ATTEMPTS):
    try:
        if w3.is_connected():
            break
    except Exception:
        pass
    if _attempt == CONNECT_ATTEMPTS - 1:
        print(f"ERROR: cannot reach the RPC endpoint after {CONNECT_ATTEMPTS} "
              f"attempts. Check connectivity and ALCHEMY_RPC_URL.", file=sys.stderr)
        sys.exit(1)
    _delay = CONNECT_BACKOFF * (2 ** _attempt) * (0.5 + random.random())
    print(f"RPC not reachable, retrying in {_delay:.0f}s "
          f"({_attempt + 1}/{CONNECT_ATTEMPTS})...", file=sys.stderr, flush=True)
    time.sleep(_delay)
