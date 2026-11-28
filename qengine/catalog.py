"""Table storage: Parquet-backed tables and in-memory tables.

Both expose the same interface: a schema, a list of row groups each with
per-column zone-map statistics (min, max, null count), and ``read`` to load
selected columns of one row group as ``Column`` objects. The statistics let
the scan skip whole row groups that cannot satisfy a pushed-down predicate.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from qengine.types import Column, DType, dictionary_encode

EPOCH = dt.datetime(1970, 1, 1)


def ts_to_micros(v) -> int:
    """Convert a datetime / ISO string to int64 microseconds since the epoch."""
    if isinstance(v, str):
        v = dt.datetime.fromisoformat(v.strip())
    if isinstance(v, dt.datetime):
        if v.tzinfo is not None:
            v = v.astimezone(dt.timezone.utc).replace(tzinfo=None)
        delta = v - EPOCH
        return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
    if isinstance(v, dt.date):
        return ts_to_micros(dt.datetime(v.year, v.month, v.day))
    return int(v)


def micros_to_ts(v: int) -> dt.datetime:
    return EPOCH + dt.timedelta(microseconds=int(v))


@dataclass
class RowGroupMeta:
    num_rows: int
    # column name -> (min, max, null_count); min/max are None when unknown
    stats: dict = field(default_factory=dict)


class Table:
    """Abstract table."""

    name: str
    schema: dict  # column name -> DType (insertion ordered)
    row_groups: list

    @property
    def num_rows(self) -> int:
        return sum(rg.num_rows for rg in self.row_groups)

    def read(self, rg_index: int, columns: list) -> dict:
        raise NotImplementedError


def arrow_to_dtype(t: pa.DataType):
    if pa.types.is_integer(t):
        return DType.INT
    if pa.types.is_floating(t) or pa.types.is_decimal(t):
        return DType.FLOAT
    if pa.types.is_boolean(t):
        return DType.BOOL
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return DType.STR
    if pa.types.is_timestamp(t) or pa.types.is_date(t):
        return DType.TS
    return None


def arrow_to_column(arr, dtype: DType) -> Column:
    """Convert a pyarrow (Chunked)Array to a Column with a validity mask."""
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    if dtype == DType.STR:
        if not pa.types.is_dictionary(arr.type):
            arr = pc.dictionary_encode(arr)
        valid = None
        if arr.null_count:
            valid = np.asarray(arr.is_valid().to_numpy(zero_copy_only=False), dtype=bool)
        codes = pc.fill_null(arr.indices, 0).to_numpy(zero_copy_only=False).astype(np.int32)
        dictionary = arr.dictionary.to_numpy(zero_copy_only=False).astype(object)
        if len(dictionary) == 0:
            dictionary = np.array([""], dtype=object)
        return Column(dtype, codes, valid, dictionary)
    valid = None
    if arr.null_count:
        valid = np.asarray(arr.is_valid().to_numpy(zero_copy_only=False), dtype=bool)
    if dtype == DType.TS:
        if pa.types.is_date(arr.type):
            arr = arr.cast(pa.timestamp("us"))
        arr = arr.cast(pa.timestamp("us")).cast(pa.int64())
    elif dtype == DType.FLOAT:
        arr = arr.cast(pa.float64())
    elif dtype == DType.INT:
        arr = arr.cast(pa.int64())
    if arr.null_count:
        arr = pc.fill_null(arr, pa.scalar(dtype.placeholder(), type=arr.type))
    values = arr.to_numpy(zero_copy_only=False)
    if dtype == DType.STR:
        values = values.astype(object)
    else:
        values = np.ascontiguousarray(values, dtype=dtype.numpy_dtype())
    return Column(dtype, values, valid)


class ParquetTable(Table):
    """A table stored in one Parquet file; each Parquet row group is a batch."""

    def __init__(self, name: str, path: str):
        self.name = name
        self.path = path
        probe = pq.ParquetFile(path)
        arrow_schema = probe.schema_arrow
        str_cols = [f.name for f in arrow_schema if pa.types.is_string(f.type) or pa.types.is_large_string(f.type)]
        # read_dictionary keeps Parquet's dictionary pages as Arrow dictionaries (no string decode)
        self.file = pq.ParquetFile(path, read_dictionary=str_cols) if str_cols else probe
        self.schema = {}
        self._arrow_names = {}
        for f in arrow_schema:
            d = arrow_to_dtype(f.type)
            if d is None:
                continue
            self.schema[f.name.lower()] = d
            self._arrow_names[f.name.lower()] = f.name
        md = self.file.metadata
        self.row_groups = []
        name_to_idx = {md.schema.column(i).name: i for i in range(md.num_columns)}
        for g in range(md.num_row_groups):
            rg = md.row_group(g)
            stats = {}
            for col, d in self.schema.items():
                ci = name_to_idx.get(self._arrow_names[col])
                if ci is None:
                    continue
                st = rg.column(ci).statistics
                if st is None:
                    continue
                lo = hi = None
                if st.has_min_max:
                    lo, hi = st.min, st.max
                    if d == DType.TS:
                        lo, hi = ts_to_micros(lo), ts_to_micros(hi)
                    elif d == DType.FLOAT:
                        lo, hi = float(lo), float(hi)
                    if d == DType.FLOAT and (np.isnan(lo) or np.isnan(hi)):
                        lo = hi = None
                nulls = st.null_count if st.has_null_count else None
                stats[col] = (lo, hi, nulls)
            self.row_groups.append(RowGroupMeta(rg.num_rows, stats))

    def read(self, rg_index: int, columns: list) -> dict:
        names = [self._arrow_names[c] for c in columns]
        tbl = self.file.read_row_group(rg_index, columns=names)
        return {c: arrow_to_column(tbl.column(n), self.schema[c]) for c, n in zip(columns, names)}


class MemoryTable(Table):
    """An in-memory table split into fixed-size chunks with computed zone maps.

    ``data`` maps column name to (DType, list of Python values or None).
    Timestamps may be given as datetime objects or ISO strings.
    """

    def __init__(self, name: str, data: dict, chunk_size: int = 1024):
        self.name = name
        self.schema = {c.lower(): d for c, (d, _) in data.items()}
        cols = {}
        n = None
        for c, (d, items) in data.items():
            if d == DType.TS:
                items = [None if x is None else ts_to_micros(x) for x in items]
            cols[c.lower()] = Column.from_pylist(d, list(items))
            if n is None:
                n = len(items)
            elif n != len(items):
                raise ValueError("all columns must have the same length")
        n = n or 0
        self.chunks = []
        self.row_groups = []
        for start in range(0, max(n, 1), chunk_size):
            if n == 0:
                break
            idx = slice(start, min(start + chunk_size, n))
            chunk = {c: col.take(idx) for c, col in cols.items()}
            for c, col in chunk.items():
                if col.dtype == DType.STR:
                    codes, dictionary = dictionary_encode(col.values)
                    chunk[c] = Column(DType.STR, codes, col.valid, dictionary if len(dictionary) else
                                      np.array([""], dtype=object))
            stats = {}
            for c, col in chunk.items():
                vm = col.valid_mask()
                vals = col.plain_values[vm]
                if self.schema[c] == DType.FLOAT:
                    vals = vals[~np.isnan(vals.astype(float))]
                lo = hi = None
                if len(vals):
                    lo, hi = min(vals.tolist()), max(vals.tolist())
                stats[c] = (lo, hi, int((~vm).sum()))
            self.chunks.append(chunk)
            self.row_groups.append(RowGroupMeta(len(chunk[next(iter(chunk))]) if chunk else 0, stats))

    def read(self, rg_index: int, columns: list) -> dict:
        chunk = self.chunks[rg_index]
        return {c: chunk[c] for c in columns}

    @classmethod
    def from_rows(cls, name: str, schema: dict, rows: list, chunk_size: int = 1024):
        """Build from a list of row tuples, with schema {col: DType} in order."""
        names = list(schema)
        data = {c: (schema[c], [r[i] for r in rows]) for i, c in enumerate(names)}
        return cls(name, data, chunk_size)
