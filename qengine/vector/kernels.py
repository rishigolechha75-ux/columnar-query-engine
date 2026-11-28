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
    if col.dictionary is not None:
        # Rank dictionary entries (deduplicating), then work on small integer ranks.
        _, entry_rank = np.unique(col.dictionary, return_inverse=True)
        vals = entry_rank.reshape(-1).astype(np.int64)[vals]
    elif col.dtype == DType.BOOL:
        vals = vals.astype(np.int8)
    if vals.dtype.kind in "iub" and n:
        return _factorize_small_int(vals, m)
    codes = np.empty(n, dtype=np.int64)
    if m.all():
        u, inv = np.unique(vals, return_inverse=True)
        codes[:] = inv.reshape(-1)
        return codes, len(u)
    u, inv = np.unique(vals[m], return_inverse=True)
    codes[m] = inv.reshape(-1)
    codes[~m] = len(u)
    return codes, len(u)


SMALL_RANGE = 1 << 22


def _factorize_small_int(vals: np.ndarray, m: np.ndarray) -> tuple:
    """O(n) factorization for integers spanning a modest range (no sort).

    A presence bitmap over [min, max] gives each distinct value its rank via a
    prefix sum. Falls back to sorting when the range is too wide.
    """
    n = len(vals)
    allvalid = bool(m.all())
    v = vals if allvalid else vals[m]
    codes = np.empty(n, dtype=np.int64)
    if len(v) == 0:
        codes[:] = 0
        return codes, 0
    lo, hi = int(v.min()), int(v.max())
    if hi - lo >= SMALL_RANGE or hi - lo > 8 * n + 1024:
        u, inv = np.unique(v, return_inverse=True)
        k = len(u)
        inv = inv.reshape(-1)
    else:
        off = (v - lo).astype(np.int64)
        present = np.bincount(off, minlength=hi - lo + 1) > 0
        rank = np.cumsum(present) - 1
        inv = rank[off]
        k = int(present.sum())
    if allvalid:
        codes[:] = inv
    else:
        codes[m] = inv
        codes[~m] = k
    return codes, k


def group_ids(cols: list, n: int) -> tuple:
    """Assign each row a dense group id from several key columns.

    Returns (gid, n_groups). Codes are combined pairwise and re-densified
    after each step so the composite key never overflows int64.
    """
    if not cols:
        return np.zeros(n, dtype=np.int64), 1
    ones = np.ones(n, bool)
    gid, k = factorize(cols[0])
    gid, card = _factorize_small_int(gid, ones)  # drop unused null slot
    for c in cols[1:]:
        codes, k = factorize(c)
        gid, card = _factorize_small_int(gid * (k + 1) + codes, ones)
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
            u = np.unique(c.plain_values[ok])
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
            src = c.dictionary if c.dictionary is not None else c.values
            pos = np.searchsorted(u, src)
            posc = np.minimum(pos, len(u) - 1)
            found = (pos < len(u)) & (u[posc] == src)
            if c.dictionary is not None:  # resolve per distinct string, then gather by code
                posc, found = posc[c.values], found[c.values]
            found = found & c.valid_mask()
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
