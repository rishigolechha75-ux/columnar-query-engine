"""Vectorized expression evaluation over NumPy arrays.

``evaluate(expr, batch)`` returns a Column. NULL handling follows SQL
three-valued logic: arithmetic and comparisons propagate NULL, AND/OR use
Kleene logic (FALSE AND NULL = FALSE, TRUE OR NULL = TRUE).
"""

from __future__ import annotations

import re

import numpy as np

from qengine.catalog import micros_to_ts
from qengine.expr import (Arith, CaseE, CastE, ColRef, Compare, Const, Expr, FuncE, InListE,
                          IsNullE, LikeE, Logic, Neg, Not)
from qengine.types import Column, DType, and_valid

US_PER_HOUR = 3_600_000_000
US_PER_DAY = 86_400_000_000


class ExecError(RuntimeError):
    """Runtime error during query execution (bad cast, oversized join, ...)."""


class Batch:
    """A set of equal-length columns keyed by column id."""

    __slots__ = ("n", "cols")

    def __init__(self, n: int, cols: dict):
        self.n = n
        self.cols = cols

    def take(self, idx) -> "Batch":
        cols = {k: c.take(idx) for k, c in self.cols.items()}
        n = int(idx.sum()) if getattr(idx, "dtype", None) == bool else len(idx)
        return Batch(n, cols)


def like_to_regex(pattern: str) -> re.Pattern:
    """Translate a SQL LIKE pattern (% and _) to a compiled regex."""
    out = []
    for ch in pattern:
        if ch == "%":
            out.append(".*")
        elif ch == "_":
            out.append(".")
        else:
            out.append(re.escape(ch))
    return re.compile("".join(out), re.DOTALL)


def round_half_away(y: np.ndarray) -> np.ndarray:
    """Round to nearest integer, ties away from zero (C's ``round``)."""
    t = np.trunc(y)
    frac = y - t
    return t + np.where(np.abs(frac) >= 0.5, np.sign(y), 0.0)


def _as(col: Column, dtype: DType) -> np.ndarray:
    if col.dictionary is not None:
        return col.plain_values
    if dtype == DType.FLOAT:
        return col.values.astype(np.float64, copy=False)
    if dtype == DType.INT:
        return col.values.astype(np.int64, copy=False)
    return col.values


def _bool_parts(col: Column):
    return col.values.astype(bool, copy=False), col.valid_mask()


def evaluate(e: Expr, b: Batch) -> Column:
    n = b.n
    if isinstance(e, ColRef):
        return b.cols[e.id]
    if isinstance(e, Const):
        return Column.full(e.dtype if e.dtype != DType.NULL else DType.INT, e.value, n)
    if isinstance(e, Arith):
        return _arith(e, evaluate(e.left, b), evaluate(e.right, b))
    if isinstance(e, Compare):
        l, r = evaluate(e.left, b), evaluate(e.right, b)
        op = e.op
        # Dictionary fast path: compare the constant against each distinct string once.
        if l.dictionary is not None and isinstance(e.right, Const) and e.right.value is not None:
            res = _cmp(op, l.dictionary, np.array([e.right.value] * len(l.dictionary), dtype=object))[l.values]
            return Column(DType.BOOL, res, l.valid)
        if r.dictionary is not None and isinstance(e.left, Const) and e.left.value is not None:
            res = _cmp(op, np.array([e.left.value] * len(r.dictionary), dtype=object), r.dictionary)[r.values]
            return Column(DType.BOOL, res, r.valid)
        lv, rv = l.plain_values, r.plain_values
        if l.dtype == DType.STR or r.dtype == DType.STR:
            lv, rv = lv.astype(object), rv.astype(object)
        return Column(DType.BOOL, _cmp(op, lv, rv), and_valid(l.valid, r.valid))
    if isinstance(e, Logic):
        parts = [_bool_parts(evaluate(a, b)) for a in e.args]
        if e.op == "AND":
            any_false = np.zeros(n, bool)
            all_true = np.ones(n, bool)
            for v, m in parts:
                any_false |= m & ~v
                all_true &= m & v
            return Column(DType.BOOL, all_true, any_false | all_true)
        any_true = np.zeros(n, bool)
        all_false = np.ones(n, bool)
        for v, m in parts:
            any_true |= m & v
            all_false &= m & ~v
        return Column(DType.BOOL, any_true, any_true | all_false)
    if isinstance(e, Not):
        c = evaluate(e.arg, b)
        return Column(DType.BOOL, ~c.values.astype(bool), c.valid)
    if isinstance(e, Neg):
        c = evaluate(e.arg, b)
        return Column(e.dtype, -_as(c, e.dtype), c.valid)
    if isinstance(e, IsNullE):
        c = evaluate(e.arg, b)
        m = c.valid_mask()
        return Column(DType.BOOL, m.copy() if e.negated else ~m, None)
    if isinstance(e, InListE):
        c = evaluate(e.arg, b)
        items = [i.value for i in e.items if i.value is not None]
        has_null = any(i.value is None for i in e.items)
        if items and c.dictionary is not None:
            hit = np.isin(c.dictionary, np.array(items, dtype=object))[c.values]
        elif items:
            vals = c.values.astype(object) if c.dtype == DType.STR else c.values
            hit = np.isin(vals, np.array(items, dtype=object if c.dtype == DType.STR else None))
        else:
            hit = np.zeros(n, bool)
        valid = c.valid_mask() & (hit | (not has_null))
        val = ~hit if e.negated else hit
        return Column(DType.BOOL, val, valid if not valid.all() else None)
    if isinstance(e, LikeE):
        c = evaluate(e.arg, b)
        rx = like_to_regex(e.pattern)
        src = c.dictionary if c.dictionary is not None else c.values
        hit = np.fromiter((rx.fullmatch(s) is not None for s in src), dtype=bool, count=len(src))
        if c.dictionary is not None:
            hit = hit[c.values]
        return Column(DType.BOOL, ~hit if e.negated else hit, c.valid)
    if isinstance(e, CaseE) and e.dtype == DType.STR:
        return _case_str(e, b)
    if isinstance(e, CaseE):
        out_t = e.dtype if e.dtype != DType.NULL else DType.INT
        values = np.full(n, out_t.placeholder(), dtype=out_t.numpy_dtype())
        valid = np.zeros(n, bool)
        remaining = np.ones(n, bool)
        for cond, val in e.whens:
            cv, cm = _bool_parts(evaluate(cond, b))
            take = remaining & cv & cm
            if take.any():
                v = evaluate(val, b)
                values[take] = _as(v, out_t)[take]
                valid[take] = v.valid_mask()[take]
            remaining &= ~take
        if e.default is not None and remaining.any():
            v = evaluate(e.default, b)
            values[remaining] = _as(v, out_t)[remaining]
            valid[remaining] = v.valid_mask()[remaining]
        return Column(out_t, values, None if valid.all() else valid)
    if isinstance(e, CastE):
        return cast_column(evaluate(e.arg, b), e.dtype)
    if isinstance(e, FuncE):
        return _func(e, [evaluate(a, b) for a in e.args], n)
    raise ExecError(f"cannot evaluate {type(e).__name__}")


def _cmp(op: str, lv, rv) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        if op == "=":
            res = lv == rv
        elif op == "<>":
            res = lv != rv
        elif op == "<":
            res = lv < rv
        elif op == "<=":
            res = lv <= rv
        elif op == ">":
            res = lv > rv
        else:
            res = lv >= rv
    return np.asarray(res, dtype=bool)


def _case_str(e: CaseE, b: Batch) -> Column:
    """CASE producing VARCHAR. Branch results are dictionary-unified so the
    output stays dictionary-encoded (cheap to group by)."""
    from qengine.types import unify_dictionaries

    n = b.n
    branches = [(evaluate(c, b), evaluate(v, b)) for c, v in e.whens]
    default = evaluate(e.default, b) if e.default is not None else Column.full(DType.STR, None, n)
    vals = [v for _, v in branches] + [default]
    if all(v.dictionary is not None for v in vals):
        dictionary, codes_list = unify_dictionaries(vals)
        out = np.zeros(n, dtype=np.int32)
    else:
        dictionary, codes_list = None, [v.plain_values for v in vals]
        out = np.full(n, "", dtype=object)
    valid = np.zeros(n, bool)
    remaining = np.ones(n, bool)
    for (cond, v), codes in zip(branches, codes_list):
        cv, cm = _bool_parts(cond)
        take = remaining & cv & cm
        out[take] = codes[take]
        valid[take] = v.valid_mask()[take]
        remaining &= ~take
    out[remaining] = codes_list[-1][remaining]
    valid[remaining] = default.valid_mask()[remaining]
    return Column(DType.STR, out, None if valid.all() else valid, dictionary)


def _arith(e: Arith, l: Column, r: Column) -> Column:
    valid = and_valid(l.valid, r.valid)
    op = e.op
    if op == "||":
        vals = np.array([a + c for a, c in zip(l.plain_values, r.plain_values)], dtype=object)
        return Column(DType.STR, vals, valid)
    work = DType.FLOAT if op == "/" else e.dtype
    a, c = _as(l, work), _as(r, work)
    with np.errstate(all="ignore"):
        if op == "+":
            res = a + c
        elif op == "-":
            res = a - c
        elif op == "*":
            res = a * c
        elif op == "/":
            res = a / c
        else:
            zero = c == 0
            safe = np.where(zero, 1, c)
            if op == "//":
                res = np.trunc(a / safe) if work == DType.FLOAT else _int_trunc_div(a, safe)
            else:
                res = np.fmod(a, safe)
            if zero.any():
                valid = (valid if valid is not None else np.ones(len(a), bool)) & ~zero
    return Column(e.dtype, res, valid)


def _int_trunc_div(a: np.ndarray, c: np.ndarray) -> np.ndarray:
    q = np.abs(a) // np.abs(c)
    return np.where((a < 0) ^ (c < 0), -q, q)


def cast_column(c: Column, t: DType) -> Column:
    """CAST semantics (DOUBLE->BIGINT rounds half to even, as DuckDB does)."""
    s = c.dtype
    if s == t:
        return c
    if s == DType.NULL:
        return Column.full(t, None, len(c))
    valid = c.valid
    c = c.decoded()
    if t == DType.FLOAT:
        if s == DType.STR:
            return Column(t, np.array([float(x) if ok else 0.0 for x, ok in zip(c.values, c.valid_mask())]), valid)
        return Column(t, c.values.astype(np.float64), valid)
    if t == DType.INT:
        if s == DType.FLOAT:
            finite = np.isfinite(c.values)
            vals = np.where(finite, np.rint(np.where(finite, c.values, 0.0)), 0).astype(np.int64)
            if not finite.all():
                valid = c.valid_mask() & finite
            return Column(t, vals, valid)
        if s == DType.STR:
            try:
                return Column(t, np.array([int(x) if ok else 0 for x, ok in zip(c.values, c.valid_mask())],
                                          dtype=np.int64), valid)
            except ValueError as exc:
                raise ExecError(f"could not cast to BIGINT: {exc}") from exc
        return Column(t, c.values.astype(np.int64), valid)
    if t == DType.BOOL:
        return Column(t, c.values.astype(bool) if s != DType.STR else
                      np.array([str(x).lower() in ("true", "t", "1") for x in c.values]), valid)
    if t == DType.STR:
        if s == DType.BOOL:
            vals = ["true" if x else "false" for x in c.values]
        elif s == DType.TS:
            vals = [str(micros_to_ts(x)) for x in c.values]
        else:
            vals = [str(x) for x in c.values.tolist()]
        return Column(t, np.array(vals, dtype=object), valid)
    if t == DType.TS and s == DType.STR:
        from qengine.catalog import ts_to_micros

        return Column(t, np.array([ts_to_micros(x) if ok else 0 for x, ok in zip(c.values, c.valid_mask())],
                                  dtype=np.int64), valid)
    raise ExecError(f"cannot cast {s.value} to {t.value}")


def _func(e: FuncE, args: list, n: int) -> Column:
    name = e.name
    if name == "abs":
        return Column(e.dtype, np.abs(_as(args[0], e.dtype)), args[0].valid)
    if name == "round":
        c = args[0]
        if e.dtype == DType.INT:
            return Column(DType.INT, _as(c, DType.INT), c.valid)
        digits = args[1].values[0] if len(args) > 1 else 0
        scale = 10.0 ** digits
        with np.errstate(all="ignore"):
            vals = round_half_away(c.values * scale) / scale
        return Column(DType.FLOAT, vals, c.valid)
    if name in ("hour", "day", "month", "year", "dayofweek"):
        c = args[0]
        us = c.values.astype(np.int64)
        if name == "hour":
            vals = (us // US_PER_HOUR) % 24
        elif name == "dayofweek":
            vals = (us // US_PER_DAY + 4) % 7  # 1970-01-01 was a Thursday; Sunday = 0
        else:
            d = us.astype("datetime64[us]").astype("datetime64[D]")
            if name == "year":
                vals = d.astype("datetime64[Y]").astype(np.int64) + 1970
            elif name == "month":
                vals = d.astype("datetime64[M]").astype(np.int64) % 12 + 1
            else:
                vals = (d - d.astype("datetime64[M]")).astype(np.int64) + 1
        return Column(DType.INT, vals.astype(np.int64), c.valid)
    if name == "coalesce":
        out_t = e.dtype if e.dtype != DType.NULL else DType.INT
        values = np.full(n, out_t.placeholder(), dtype=out_t.numpy_dtype())
        valid = np.zeros(n, bool)
        for a in args:
            m = a.valid_mask() & ~valid
            values[m] = _as(a, out_t)[m]
            valid |= m
        return Column(out_t, values, None if valid.all() else valid)
    if name in ("lower", "upper"):
        f = str.lower if name == "lower" else str.upper
        c = args[0]
        if c.dictionary is not None:
            return Column(DType.STR, c.values, c.valid, np.array([f(s) for s in c.dictionary], dtype=object))
        return Column(DType.STR, np.array([f(s) for s in c.values], dtype=object), c.valid)
    if name == "length":
        c = args[0]
        if c.dictionary is not None:
            lens = np.array([len(s) for s in c.dictionary], dtype=np.int64)
            return Column(DType.INT, lens[c.values], c.valid)
        return Column(DType.INT, np.array([len(s) for s in c.values], dtype=np.int64), c.valid)
    raise ExecError(f"unknown function {name}")


def mask_of(c: Column) -> np.ndarray:
    """Rows where a boolean column is TRUE (NULL counts as not TRUE)."""
    v = c.values.astype(bool, copy=False)
    return v if c.valid is None else (v & c.valid)
