"""Reusable NumPy kernels: factorization, grouping and join pair generation."""

from __future__ import annotations

import numpy as np

from qengine.types import Column, DType


def factorize(col: Column) -> tuple:
    """Map values to dense integer codes in sorted value order.

    Returns (codes, n_distinct_non_null). NULLs get the code
    ``n_distinct_non_null`` so they sort after every value and form one group.
    """
    n = len(col)
    m = col.valid_mask()
    vals = col.values
    if col.dtype == DType.BOOL:
        vals = vals.astype(np.int8)
    codes = np.empty(n, dtype=np.int64)
    if m.all():
        u, inv = np.unique(vals, return_inverse=True)
        codes[:] = inv.reshape(-1)
        return codes, len(u)
    u, inv = np.unique(vals[m], return_inverse=True)
    codes[m] = inv.reshape(-1)
    codes[~m] = len(u)
    return codes, len(u)


def group_ids(cols: list, n: int) -> tuple:
    """Assign each row a dense group id from several key columns.

    Returns (gid, n_groups). Codes are combined pairwise and re-densified
    after each step so the composite key never overflows int64.
    """
    if not cols:
        return np.zeros(n, dtype=np.int64), 1
    gid, card = factorize(cols[0])
    card += 1
    for c in cols[1:]:
        codes, k = factorize(c)
        combined = gid * (k + 1) + codes
        u, inv = np.unique(combined, return_inverse=True)
        gid, card = inv.reshape(-1).astype(np.int64), len(u)
    if len(cols) == 1:
        u, inv = np.unique(gid, return_inverse=True)
        gid, card = inv.reshape(-1).astype(np.int64), len(u)
    return gid, card


def first_index_per_group(gid: np.ndarray, n_groups: int) -> np.ndarray:
    """Index of the first row of each group (groups are dense 0..n_groups-1)."""
    first = np.full(n_groups, -1, dtype=np.int64)
    idx = np.arange(len(gid), dtype=np.int64)[::-1]
    first[gid[::-1]] = idx  # later writes win, so iterating reversed keeps the first row
    return first


class JoinKeyEncoder:
    """Encodes multi-column join keys of the build side into int64 codes.

    For each key column the distinct build values are sorted; a value's code is
    its position in that sorted array (binary search). Probe values that do not
    occur on the build side, or are NULL, get code -1 and can never match.
    """

    def __init__(self, build_cols: list):
        self.uniques = []
        self.radix = []
        n = len(build_cols[0]) if build_cols else 0
        ok = np.ones(n, bool)
        for c in build_cols:
            ok &= c.valid_mask()
        for c in build_cols:
            u = np.unique(c.values[ok])
            self.uniques.append(u)
            self.radix.append(max(len(u), 1))
        self.build_codes = self.encode(build_cols)

    def encode(self, cols: list) -> np.ndarray:
        if not cols:
            return np.zeros(0, dtype=np.int64)
        n = len(cols[0])
        code = np.zeros(n, dtype=np.int64)
        bad = np.zeros(n, bool)
        for c, u, r in zip(cols, self.uniques, self.radix):
            if len(u) == 0:
                bad[:] = True
                continue
            pos = np.searchsorted(u, c.values)
            posc = np.minimum(pos, len(u) - 1)
            found = (pos < len(u)) & (u[posc] == c.values) & c.valid_mask()
            bad |= ~found
            code = code * r + posc
        code[bad] = -1
        return code


def join_pairs(build_codes: np.ndarray, probe_codes: np.ndarray) -> tuple:
    """All (probe_index, build_index) pairs with equal non-negative codes.

    The build codes are sorted once; for each probe row ``searchsorted`` finds
    the run [lo, hi) of matching build rows, and the runs are expanded with
    ``np.repeat`` so the whole probe batch is processed without a Python loop.
    """
    order = np.argsort(build_codes, kind="stable")
    sorted_codes = build_codes[order]
    lo = np.searchsorted(sorted_codes, probe_codes, side="left")
    hi = np.searchsorted(sorted_codes, probe_codes, side="right")
    counts = hi - lo
    counts[probe_codes < 0] = 0
    total = int(counts.sum())
    probe_idx = np.repeat(np.arange(len(probe_codes), dtype=np.int64), counts)
    starts = np.repeat(lo, counts)
    offsets = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    build_idx = order[starts + offsets]
    return probe_idx, build_idx
