"""
transforms.py — Transaction-set transforms applied BEFORE ordering.

The policy layer's signature is `(txs, R) -> txs`: it permutes a set, it does
not change it. Chunking does change it -- Pi^3 splits each transaction into m
pieces and requires a majority to land favourably -- so it cannot be a policy,
and bolting it into one would make `sim/policies/` mean two different things.

So it lives here, as a separate stage. `World.run` applies the transform to the
transaction set and then hands the result to *both* the policy under evaluation
and the baseline counterfactual, so the comparison stays like-for-like: a
chunked run is compared against a chunked baseline, and the difference is
attributable to the ordering rather than to one side seeing more transactions.

Why chunking is here at all
---------------------------
`paper_outline.md` §9.2 currently offers a chunking-style extension as future
work, justified by Pi^3's empirical result and flagged as *our inference, not
their claim* (`related_work.md` §2b). `defense_comparison_design.md` §4.4 turns
that into a measurement, and this module is the machinery.

The hypothesis it exists to test, stated in advance so the result is a finding
either way:

    Chunking is *compatible* with nonce-safety -- the constrained topological
    sort keeps a sender's chunks in relative order while still spreading them
    through the block, which is all the majority criterion needs. The real cost
    is therefore not a security cost but **m x base gas on the user**, which
    Pi^3 never has to price because it is presented in a UTXO model.

If instead the nonce constraint correlates chunk positions enough to weaken the
majority criterion, that is the larger finding: chunking does not port to the
account model for free.

What the transform deliberately does not do
-------------------------------------------
It does not re-price. m chunks of size s/m do not move a CPMM by the same
amount as one chunk of size s -- the curvature is real and the difference is a
modelling limitation, not a rounding error. `tests/test_sim_transforms.py`
measures it rather than assuming it away, and if it is large the paper says so.
"""

from dataclasses import replace

from web3 import Web3

from sim.execution import Tx


def transform_identity(txs: list[Tx], m: int = 1) -> list[Tx]:
    """No-op. The default, and what every policy before Phase 4 ran under."""
    return list(txs)


def _chunk_hash(original: bytes, index: int) -> bytes:
    """
    A distinct, deterministic hash per chunk.

    Deterministic because the simulator's determinism property test
    (`simulation_design.md` §8) is non-negotiable, and derived from the original
    hash so that a chunk is traceable back to the transaction it came from
    without carrying a side table.
    """
    return Web3.keccak(original + index.to_bytes(4, "big"))


def chunk_keys(tx_hash: bytes, m: int = 1) -> list[str]:
    """
    The block keys a transaction's chunks carry after either chunk transform.

    Both transforms derive chunk hashes identically, and neither the sender nor
    the nonce enters `Tx.key()`, so this resolves a pre-transform transaction to
    its post-transform pieces for *any* chunking arm. At `m <= 1` it is the
    transaction's own key, so a caller can use it unconditionally.

    Lives here rather than in a measurement script because two consumers now
    need it -- `simulations/measure_chunking.py` for the ordering criterion and
    `sim/metrics.py` for chunked PnL -- and a second copy of the derivation is
    a second place for it to drift from the transform.
    """
    if m <= 1:
        return [tx_hash.hex()]
    return [_chunk_hash(tx_hash, i).hex() for i in range(m)]


def transform_chunk(txs: list[Tx], m: int = 1) -> list[Tx]:
    """
    Split every swap into `m` pieces from the same sender, in nonce order.

    Non-swaps are left alone. Splitting a transfer or an approval means
    nothing, and they are here to be the denominator of `w/n` (`Tx.is_swap`),
    not to be traded.

    Four details that decide whether the result is faithful:

    **Amounts.** Each chunk carries `amount_in // m`, with the remainder added
    to the last chunk, so the chunks sum to the original exactly. Token
    conservation is a property test and must not fail by a rounding unit.

    **Gas.** Each chunk pays the **full** per-transaction gas. This is not an
    oversight -- it is the measurement. In an account model m chunks are m
    transactions and cost m base fees, which is precisely the axis (B8) Pi^3
    never prices because a UTXO split is not m transactions.

    **Nonces.** A sender's chunks take consecutive nonces, and the sender's
    whole chain is renumbered so that later transactions do not collide with
    the chunks of earlier ones. Only the *order* of nonces is meaningful here
    (`execution.check_nonce_order` compares within a sender), so renumbering is
    safe; the absolute values were never load-bearing.

    **Dependencies.** `requires` is remapped chunk-for-chunk: chunk i of a
    backrun requires chunk i of the frontrun it was pointed at, preserving the
    pairing rather than making every chunk wait on the whole frontrun. Exclusive
    groups are suffixed per chunk index, so that among w flooded candidates
    exactly one chunk executes *at each chunk index* -- without the suffix, a
    single shared group would let only one chunk of one candidate through and
    chunking would fail for the wrong reason.

    **Atomicity.** All chunks of a transaction share an `atomic_group`, so
    `sim.execution.execute_block_atomic` executes all of them or none. This is
    Pi^3 §4.2, verbatim: *"The execution of transactions explained above
    guarantees atomicity: all chunks are executed or no chunk is executed."*

    Two things Pi^3 specifies that are deliberately NOT modelled here, both
    because their own text says they cannot change an outcome:

    * **`SwapChunks`** (their Algorithm 1, L28) restores `tx^1` -- the chunk
      carrying the transaction's *code* -- to the earliest position among that
      transaction's chunks after permutation. Our execution model has no
      code/transfer split: a chunk is a swap, and every chunk of a transaction
      is identical but for the integer remainder on the last one. Their own
      justification for the restriction is exactly this: *"this restriction in
      the permutation does not constitute any loss of generality since every
      chunk performs an identical transfer."* Implementing it here would be a
      no-op with a docstring, so it is a docstring.
    * **The two-stage transfer derivation**, where stage 1 executes the block
      serially to fix each transaction's transfer list and stage 2 aborts a
      chunk set whose code re-execution disagrees. That guards against
      state-dependent code producing different transfers on the second pass;
      our swaps are exact-input and carry no code, so the two stages cannot
      disagree.

    Both are recorded here rather than omitted silently, because a reviewer who
    knows Pi^3 will look for them.
    """
    if m <= 1:
        return list(txs)

    # Pass 1: how each original hash expands, so dependencies can be remapped.
    expansion: dict[bytes, list[bytes]] = {}
    for tx in txs:
        if tx.is_swap:
            expansion[tx.tx_hash] = [_chunk_hash(tx.tx_hash, i) for i in range(m)]

    def remap(dep: bytes | None, index: int) -> bytes | None:
        if dep is None or dep not in expansion:
            return dep
        return expansion[dep][index]

    # Pass 2: emit, tracking the next free nonce per sender so a sender's chain
    # stays strictly increasing across all of its (possibly chunked) entries.
    next_nonce: dict[str, int] = {}
    out: list[Tx] = []
    for tx in txs:
        base = next_nonce.setdefault(tx.sender, tx.nonce)

        if not tx.is_swap:
            out.append(replace(tx, nonce=base))
            next_nonce[tx.sender] = base + 1
            continue

        share, remainder = divmod(tx.amount_in, m)
        min_share, min_remainder = divmod(tx.min_amount_out, m)
        group = tx.tx_hash.hex()
        for i in range(m):
            out.append(replace(
                tx,
                tx_hash=expansion[tx.tx_hash][i],
                nonce=base + i,
                amount_in=share + (remainder if i == m - 1 else 0),
                min_amount_out=min_share + (min_remainder if i == m - 1 else 0),
                requires=remap(tx.requires, i),
                exclusive_group=(f"{tx.exclusive_group}#{i}"
                                 if tx.exclusive_group else ""),
                requires_group=(f"{tx.requires_group}#{i}"
                                if tx.requires_group else ""),
                atomic_group=group,
            ))
        next_nonce[tx.sender] = base + m

    return out


def transform_chunk_multi_eoa(txs: list[Tx], m: int = 1) -> list[Tx]:
    """
    Chunk into `m` pieces, each from a **distinct sender**. The escape hatch.

    `transform_chunk` splits a swap into m transactions from one sender, which
    in an account model means m *consecutive nonces*. DCO's constrained
    topological sort preserves a sender's relative order, so those chunks stay
    internally ordered instead of scattering, and chunking is capped at 95.6%
    against a free permutation's 100.0% (`defense_comparison.md` D4/D5). The
    residual is DCO's own headline property working against a defence built on
    top of it.

    `paper_outline.md` §9.2 names the way out and does not measure it: a user
    willing to **fund m distinct accounts** has no nonce relationship between
    its chunks, so the sort has nothing to preserve and they scatter freely.
    This transform is that user, and it exists to turn a named escape hatch
    into a number.

    Identical to `transform_chunk` in every other respect -- amounts, gas,
    dependency remapping, exclusive groups, atomicity -- so a comparison
    between the two isolates the nonce relationship and nothing else. That is
    Gate 4 from `defense_comparison_design.md` §5: one dimension per
    comparison.

    **What it does not price, and the paper must say so.** Funding m accounts
    is not free: it costs m-1 additional transfers *in an earlier block*, plus
    the key management, plus the loss of a single settlement address. None of
    that is charged here, because none of it happens inside the block being
    ordered. So the number this produces is an **upper bound on what the escape
    hatch buys**, and the honest framing is that DCO's cap is evaded by a user
    who pays a setup cost the simulator does not model -- not that the cap is
    illusory.

    Nonces are per new sender and start at the original transaction's nonce, so
    each chunk is the sole entry in its own chain. Only relative order within a
    sender is meaningful (`execution.check_nonce_order`), so the absolute value
    is free.
    """
    if m <= 1:
        return list(txs)

    expansion: dict[bytes, list[bytes]] = {}
    for tx in txs:
        if tx.is_swap:
            expansion[tx.tx_hash] = [_chunk_hash(tx.tx_hash, i) for i in range(m)]

    def remap(dep: bytes | None, index: int) -> bytes | None:
        if dep is None or dep not in expansion:
            return dep
        return expansion[dep][index]

    next_nonce: dict[str, int] = {}
    out: list[Tx] = []
    for tx in txs:
        base = next_nonce.setdefault(tx.sender, tx.nonce)

        if not tx.is_swap:
            out.append(replace(tx, nonce=base))
            next_nonce[tx.sender] = base + 1
            continue

        share, remainder = divmod(tx.amount_in, m)
        min_share, min_remainder = divmod(tx.min_amount_out, m)
        group = tx.tx_hash.hex()
        for i in range(m):
            out.append(replace(
                tx,
                tx_hash=expansion[tx.tx_hash][i],
                # The one line that differs from `transform_chunk`.
                sender=f"{tx.sender}#eoa{i}",
                nonce=base,
                amount_in=share + (remainder if i == m - 1 else 0),
                min_amount_out=min_share + (min_remainder if i == m - 1 else 0),
                requires=remap(tx.requires, i),
                exclusive_group=(f"{tx.exclusive_group}#{i}"
                                 if tx.exclusive_group else ""),
                requires_group=(f"{tx.requires_group}#{i}"
                                if tx.requires_group else ""),
                atomic_group=group,
            ))
        # The original sender keeps its own chain for any later transactions;
        # the chunks left it entirely, so only one slot is consumed.
        next_nonce[tx.sender] = base + 1

    return out


REGISTRY = {
    "identity": transform_identity,
    "chunk": transform_chunk,
    "chunk_multi_eoa": transform_chunk_multi_eoa,
}

__all__ = ["transform_identity", "transform_chunk", "transform_chunk_multi_eoa",
           "REGISTRY"]
