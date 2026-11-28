"""Logical data types and the in-memory column representation.

A Column is a pair of NumPy arrays: ``values`` and an optional boolean
``valid`` mask (``None`` means every slot is valid). Null slots hold an
arbitrary placeholder in ``values`` (0, 0.0, False or "") so that vectorized
kernels never see Python ``None`` inside a numeric array.

Timestamps are stored as int64 microseconds since the Unix epoch.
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
        return Column(self.dtype, self.values[idx], None if self.valid is None else self.valid[idx])

    def to_pylist(self) -> list:
        """Convert to Python values, with None for nulls."""
        vals = self.values.tolist()
        if self.valid is None:
            return vals
        return [v if ok else None for v, ok in zip(vals, self.valid.tolist())]

    @staticmethod
    def full(dtype: DType, value, n: int) -> "Column":
        """A column of n copies of a scalar (None gives an all-null column)."""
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
        values = np.concatenate([c.values for c in cols])
        if all(c.valid is None for c in cols):
            return Column(dtype, values, None)
        return Column(dtype, values, np.concatenate([c.valid_mask() for c in cols]))


def and_valid(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Combine two validity masks (result valid only where both are)."""
    if a is None:
        return b
    if b is None:
        return a
    return a & b
