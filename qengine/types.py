"""Logical data types and the in-memory column representation.

A Column is a pair of NumPy arrays: ``values`` and an optional boolean
``valid`` mask (``None`` means every slot is valid). Null slots hold an
arbitrary placeholder in ``values`` (0, 0.0, False or "") so that vectorized
kernels never see Python ``None`` inside a numeric array.

Timestamps are stored as int64 microseconds since the Unix epoch.

VARCHAR columns may be dictionary-encoded: ``values`` then holds integer
codes and ``dictionary`` the distinct strings. Gathers, comparisons with a
constant, LIKE, IN and grouping work on the codes/dictionary, so per-row
Python string objects are only materialized when a kernel needs them
(``plain_values``).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Optional

import numpy as np


class DType(enum.Enum):
    """Logical SQL types supported by the engine."""

    INT = "BIGINT"
    FLOAT = "DOUBLE"
    BOOL = "BOOLEAN"
    STR = "VARCHAR"
    TS = "TIMESTAMP"
    NULL = "NULL"  # type of the bare NULL literal

    @property
    def is_numeric(self) -> bool:
        return self in (DType.INT, DType.FLOAT, DType.NULL)

    def numpy_dtype(self):
        return {
            DType.INT: np.int64,
            DType.FLOAT: np.float64,
            DType.BOOL: np.bool_,
            DType.STR: object,
            DType.TS: np.int64,
            DType.NULL: np.int64,
        }[self]

    def placeholder(self):
        return {DType.STR: "", DType.BOOL: False, DType.FLOAT: 0.0}.get(self, 0)


def common_numeric(a: DType, b: DType) -> DType:
    """Result type of arithmetic between two numeric types."""
    if a == DType.NULL:
        return b if b != DType.NULL else DType.INT
    if b == DType.NULL:
        return a
    if DType.FLOAT in (a, b):
        return DType.FLOAT
    return DType.INT


def comparable(a: DType, b: DType) -> bool:
    """Whether values of type a and b can be compared with =, <, etc."""
    if DType.NULL in (a, b):
        return True
    if a.is_numeric and b.is_numeric:
        return True
    return a == b


@dataclass
class Column:
    """A typed vector of values with an optional validity mask."""

    dtype: DType
    values: np.ndarray
    valid: Optional[np.ndarray] = None
    dictionary: Optional[np.ndarray] = None  # VARCHAR only: values are codes into this

    @property
    def plain_values(self) -> np.ndarray:
        """Values with any dictionary encoding resolved."""
        if self.dictionary is None:
            return self.values
        return self.dictionary[self.values]

    def decoded(self) -> "Column":
        if self.dictionary is None:
            return self
        return Column(self.dtype, self.plain_values, self.valid)

    def __len__(self) -> int:
        return len(self.values)

    @property
    def null_count(self) -> int:
        return 0 if self.valid is None else int((~self.valid).sum())

    def valid_mask(self) -> np.ndarray:
        """Return the validity mask, materialising an all-true array if needed."""
        if self.valid is None:
            return np.ones(len(self.values), dtype=bool)
        return self.valid

    def take(self, idx: np.ndarray) -> "Column":
        """Gather rows by integer index (or boolean mask)."""
        return Column(self.dtype, self.values[idx], None if self.valid is None else self.valid[idx],
                      self.dictionary)

    def to_pylist(self) -> list:
        """Convert to Python values, with None for nulls."""
        vals = self.plain_values.tolist()
        if self.valid is None:
            return vals
        return [v if ok else None for v, ok in zip(vals, self.valid.tolist())]

    @staticmethod
    def full(dtype: DType, value, n: int) -> "Column":
        """A column of n copies of a scalar (None gives an all-null column)."""
        if dtype == DType.STR:
            codes = np.zeros(n, dtype=np.int32)
            dictionary = np.array(["" if value is None else value], dtype=object)
            return Column(dtype, codes, None if value is not None else np.zeros(n, dtype=bool), dictionary)
        if value is None:
            ph = dtype.placeholder()
            return Column(dtype, np.full(n, ph, dtype=dtype.numpy_dtype()), np.zeros(n, dtype=bool))
        arr = np.empty(n, dtype=dtype.numpy_dtype())
        arr[:] = value
        return Column(dtype, arr, None)

    @staticmethod
    def from_pylist(dtype: DType, items: list) -> "Column":
        """Build a column from Python values (None means NULL)."""
        n = len(items)
        valid = np.array([x is not None for x in items], dtype=bool)
        ph = dtype.placeholder()
        arr = np.empty(n, dtype=dtype.numpy_dtype())
        for i, x in enumerate(items):
            arr[i] = ph if x is None else x
        return Column(dtype, arr, None if valid.all() else valid)

    @staticmethod
    def concat(dtype: DType, cols: list) -> "Column":
        """Concatenate several columns of the same type."""
        if not cols:
            return Column(dtype, np.empty(0, dtype=dtype.numpy_dtype()), None)
        if len(cols) == 1:
            return cols[0]
        valid = None
        if any(c.valid is not None for c in cols):
            valid = np.concatenate([c.valid_mask() for c in cols])
        if all(c.dictionary is not None for c in cols):
            first = cols[0].dictionary
            if all(c.dictionary is first for c in cols):
                return Column(dtype, np.concatenate([c.values for c in cols]), valid, first)
            dictionary, codes = unify_dictionaries(cols)
            return Column(dtype, np.concatenate(codes), valid, dictionary)
        values = np.concatenate([c.plain_values for c in cols])
        if all(c.valid is None for c in cols):
            return Column(dtype, values, None)
        return Column(dtype, values, np.concatenate([c.valid_mask() for c in cols]))


def dictionary_encode(values: np.ndarray) -> tuple:
    """Encode an object array of strings as (codes, sorted distinct strings)."""
    if len(values) == 0:
        return np.zeros(0, dtype=np.int32), np.array([], dtype=object)
    uniq, codes = np.unique(values, return_inverse=True)
    return codes.reshape(-1).astype(np.int32), uniq.astype(object)


def unify_dictionaries(cols: list) -> tuple:
    """Re-encode several dictionary columns against one deduplicated dictionary.

    Returns (dictionary, [codes per column]). Dictionaries are small relative
    to the data, so this costs O(sum of dictionary sizes) string work plus one
    integer gather per column.
    """
    dicts = [c.dictionary for c in cols]
    allv = np.concatenate(dicts) if dicts else np.array([], dtype=object)
    if len(allv) == 0:
        return np.array([""], dtype=object), [np.zeros(len(c.values), dtype=np.int32) for c in cols]
    uniq, inv = np.unique(allv, return_inverse=True)
    inv = inv.reshape(-1).astype(np.int32)
    out, off = [], 0
    for c, d in zip(cols, dicts):
        out.append(inv[off + c.values] if len(d) else np.zeros(len(c.values), dtype=np.int32))
        off += len(d)
    return uniq.astype(object), out


def and_valid(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Combine two validity masks (result valid only where both are)."""
    if a is None:
        return b
    if b is None:
        return a
    return a & b
