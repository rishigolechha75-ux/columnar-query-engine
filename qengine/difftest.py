"""Helpers for differential testing against DuckDB (used by tests and the fuzzer).

DuckDB is only a test/benchmark dependency; the engine itself never uses it.
"""

from __future__ import annotations

import datetime as dt
import decimal
import math

import pyarrow as pa

from qengine.catalog import MemoryTable, ParquetTable, Table
from qengine.types import DType

ARROW_TYPES = {DType.INT: pa.int64(), DType.FLOAT: pa.float64(), DType.BOOL: pa.bool_(),
               DType.STR: pa.string(), DType.TS: pa.timestamp("us")}


def table_to_arrow(t: Table) -> pa.Table:
    """Materialize any engine table as a pyarrow Table."""
    names = list(t.schema)
    cols = {c: [] for c in names}
    for i in range(len(t.row_groups)):
        raw = t.read(i, names)
        for c in names:
            cols[c] += raw[c].to_pylist()
    arrays = []
    for c in names:
        typ = ARROW_TYPES[t.schema[c]]
        vals = cols[c]
        if t.schema[c] == DType.TS:
            arrays.append(pa.array(vals, type=pa.int64()).cast(typ))
        else:
            arrays.append(pa.array(vals, type=typ))
    return pa.table(dict(zip(names, arrays)))


def register_in_duckdb(con, db) -> None:
    """Expose every table of a qengine Database to a DuckDB connection."""
    for name, t in db.tables.items():
        if isinstance(t, ParquetTable):
            con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{t.path}')")
        elif isinstance(t, MemoryTable):
            arrow = table_to_arrow(t)
            con.register(f"__arrow_{name}", arrow)
            con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM __arrow_{name}")


def _norm(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, dt.datetime):
        return v.replace(tzinfo=None)
    if isinstance(v, float) and math.isnan(v):
        return "NaN"
    return v


def _sort_key(row):
    out = []
    for v in row:
        if v is None:
            out.append((0, ""))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append((1, round(float(v), 6)))
        else:
            out.append((2, str(v)))
    return out


def _close(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) \
            and not isinstance(b, bool):
        if math.isinf(a) or math.isinf(b):
            return a == b
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    return a == b


def rows_equal(got: list, want: list, ordered: bool) -> tuple:
    """Compare result rows with float tolerance. Returns (ok, message)."""
    g = [tuple(_norm(v) for v in r) for r in got]
    w = [tuple(_norm(v) for v in r) for r in want]
    if len(g) != len(w):
        return False, f"row count {len(g)} != {len(w)}"
    if not ordered:
        g = sorted(g, key=_sort_key)
        w = sorted(w, key=_sort_key)
    for i, (a, b) in enumerate(zip(g, w)):
        if len(a) != len(b) or not all(_close(x, y) for x, y in zip(a, b)):
            return False, f"row {i}: {a} != {b}"
    return True, ""
