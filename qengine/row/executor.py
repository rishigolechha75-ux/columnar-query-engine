"""Classic Volcano-style executor: every operator pulls one row at a time.

Rows are dicts ``{column_id: python_value}`` with ``None`` for NULL. It runs
the same optimized logical plan as the vectorized engine, so benchmark
differences isolate the execution model (per-row interpretation vs.
per-batch NumPy kernels). The join is a textbook in-memory hash join and the
aggregate a dict of accumulators. It also serves as an independent second
implementation of the expression semantics for differential tests.
"""

from __future__ import annotations

import math
from typing import Iterator

from qengine.catalog import micros_to_ts, ts_to_micros
from qengine.expr import (AggCall, Arith, CaseE, CastE, ColRef, Compare, Const, Expr, FuncE,
                          InListE, IsNullE, LikeE, Logic, Neg, Not)
from qengine.plan import Aggregate, Filter, Join, Limit, PlanNode, Project, Scan, Sort
from qengine.stats import ExecStats
from qengine.types import DType
from qengine.vector.eval import ExecError, like_to_regex
from qengine.zonemap import may_match

US_PER_HOUR = 3_600_000_000
US_PER_DAY = 86_400_000_000


def _round_half_away(x: float) -> float:
    t = math.trunc(x)
    frac = x - t
    return t + (math.copysign(1.0, x) if abs(frac) >= 0.5 else 0.0)


def _trunc_div(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _float_div(a: float, b: float) -> float:
    if b == 0:
        if a == 0 or math.isnan(a):
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)
    return a / b


class RowEvaluator:
    def __init__(self):
        self._regex = {}

    def eval(self, e: Expr, row: dict):
        if isinstance(e, ColRef):
            return row[e.id]
        if isinstance(e, Const):
            return e.value
        if isinstance(e, Arith):
            a, b = self.eval(e.left, row), self.eval(e.right, row)
            if a is None or b is None:
                return None
            op = e.op
            if op == "||":
                return a + b
            if op == "/":
                return _float_div(float(a), float(b))
            if e.dtype == DType.FLOAT:
                a, b = float(a), float(b)
            if op == "+":
                return a + b
            if op == "-":
                return a - b
            if op == "*":
                return a * b
            if b == 0:
                return None
            if op == "//":
                return float(math.trunc(a / b)) if e.dtype == DType.FLOAT else _trunc_div(a, b)
            return math.fmod(a, b) if e.dtype == DType.FLOAT else a - _trunc_div(a, b) * b
        if isinstance(e, Compare):
            a, b = self.eval(e.left, row), self.eval(e.right, row)
            if a is None or b is None:
                return None
            op = e.op
            if op == "=":
                return a == b
            if op == "<>":
                return a != b
            if op == "<":
                return a < b
            if op == "<=":
                return a <= b
            if op == ">":
                return a > b
            return a >= b
        if isinstance(e, Logic):
            saw_null = False
            if e.op == "AND":
                for x in e.args:
                    v = self.eval(x, row)
                    if v is False:
                        return False
                    saw_null |= v is None
                return None if saw_null else True
            for x in e.args:
                v = self.eval(x, row)
                if v is True:
                    return True
                saw_null |= v is None
            return None if saw_null else False
        if isinstance(e, Not):
            v = self.eval(e.arg, row)
            return None if v is None else not v
        if isinstance(e, Neg):
            v = self.eval(e.arg, row)
            return None if v is None else -v
        if isinstance(e, IsNullE):
            v = self.eval(e.arg, row)
            return (v is not None) if e.negated else (v is None)
        if isinstance(e, InListE):
            v = self.eval(e.arg, row)
            if v is None:
                return None
            vals = [i.value for i in e.items]
            if v in [x for x in vals if x is not None]:
                return not e.negated
            if any(x is None for x in vals):
                return None
            return e.negated
        if isinstance(e, LikeE):
            v = self.eval(e.arg, row)
            if v is None:
                return None
            rx = self._regex.get(e.pattern)
            if rx is None:
                rx = self._regex[e.pattern] = like_to_regex(e.pattern)
            hit = rx.fullmatch(v) is not None
            return not hit if e.negated else hit
        if isinstance(e, CaseE):
            for c, v in e.whens:
                if self.eval(c, row) is True:
                    return self.eval(v, row)
            return self.eval(e.default, row) if e.default is not None else None
        if isinstance(e, CastE):
            return self._cast(self.eval(e.arg, row), e.arg.dtype, e.dtype)
        if isinstance(e, FuncE):
            return self._func(e, [self.eval(a, row) for a in e.args])
        raise ExecError(f"cannot evaluate {type(e).__name__}")

    def _cast(self, v, s: DType, t: DType):
        if v is None:
            return None
        if t == DType.FLOAT:
            return float(v)
        if t == DType.INT:
            if s == DType.FLOAT:
                return int(round(v)) if math.isfinite(v) else None  # half to even
            return int(v)
        if t == DType.BOOL:
            return str(v).lower() in ("true", "t", "1") if s == DType.STR else bool(v)
        if t == DType.STR:
            if s == DType.BOOL:
                return "true" if v else "false"
            if s == DType.TS:
                return str(micros_to_ts(v))
            return str(v)
        if t == DType.TS:
            return ts_to_micros(v)
        raise ExecError(f"cannot cast {s.value} to {t.value}")

    def _func(self, e: FuncE, args: list):
        name = e.name
        if name == "coalesce":
            for a in args:
                if a is not None:
                    return float(a) if e.dtype == DType.FLOAT else a
            return None
        v = args[0]
        if v is None:
            return None
        if name == "abs":
            return abs(v)
        if name == "round":
            if e.dtype == DType.INT:
                return v
            scale = 10.0 ** (args[1] if len(args) > 1 else 0)
            return _round_half_away(v * scale) / scale
        if name == "hour":
            return (v // US_PER_HOUR) % 24
        if name == "dayofweek":
            return (v // US_PER_DAY + 4) % 7
        if name in ("day", "month", "year"):
            d = micros_to_ts(v)
            return {"day": d.day, "month": d.month, "year": d.year}[name]
        if name == "lower":
            return v.lower()
        if name == "upper":
            return v.upper()
        if name == "length":
            return len(v)
        raise ExecError(f"unknown function {name}")


class _Acc:
    """Accumulator for one aggregate in one group."""

    __slots__ = ("a", "count", "total", "best", "seen")

    def __init__(self, a: AggCall):
        self.a = a
        self.count = 0
        self.total = 0 if a.dtype == DType.INT else 0.0
        self.best = None
        self.seen = set() if a.distinct else None

    def add(self, v):
        if v is None:
            return
        if self.seen is not None:
            if v in self.seen:
                return
            self.seen.add(v)
        self.count += 1
        name = self.a.name
        if name in ("sum", "avg"):
            self.total += v
        elif name == "min":
            if self.best is None or _lt(v, self.best):
                self.best = v
        elif name == "max":
            if self.best is None or _lt(self.best, v):
                self.best = v

    def result(self):
        name = self.a.name
        if name == "count":
            return self.count
        if self.count == 0:
            return None
        if name == "sum":
            return self.total
        if name == "avg":
            return self.total / self.count
        return self.best


def _lt(a, b) -> bool:
    """Ordering with NaN treated as the largest value (matches the vector engine)."""
    a_nan = isinstance(a, float) and math.isnan(a)
    b_nan = isinstance(b, float) and math.isnan(b)
    if a_nan or b_nan:
        return b_nan and not a_nan
    return a < b


class _SortKey:
    """Wraps a row's ORDER BY values to implement SQL ordering with NULLS FIRST/LAST."""

    __slots__ = ("vals", "spec")

    def __init__(self, vals, spec):
        self.vals = vals
        self.spec = spec

    def __lt__(self, other):
        for a, b, (desc, nulls_first) in zip(self.vals, other.vals, self.spec):
            if a is None or b is None:
                if a is None and b is None:
                    continue
                return (a is None) == nulls_first
            if a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
                continue
            return _lt(b, a) if desc else _lt(a, b)
        return False


class RowExecutor:
    def __init__(self, stats: ExecStats):
        self.stats = stats
        self.ev = RowEvaluator()

    def run(self, node: PlanNode) -> Iterator[dict]:
        if isinstance(node, Scan):
            yield from self._scan(node)
        elif isinstance(node, Filter):
            for r in self.run(node.child):
                if self.ev.eval(node.predicate, r) is True:
                    yield r
        elif isinstance(node, Project):
            for r in self.run(node.child):
                yield {cid: self.ev.eval(e, r) for cid, e in node.exprs}
        elif isinstance(node, Join):
            yield from self._join(node)
        elif isinstance(node, Aggregate):
            yield from self._aggregate(node)
        elif isinstance(node, Sort):
            rows = list(self.run(node.child))
            spec = [(k.desc, k.nulls_first) for k in node.keys]
            rows.sort(key=lambda r: _SortKey([self.ev.eval(k.expr, r) for k in node.keys], spec))
            yield from rows
        elif isinstance(node, Limit):
            skip, left = node.offset, node.limit
            if left == 0:
                return
            for r in self.run(node.child):
                if skip:
                    skip -= 1
                    continue
                yield r
                if left is not None:
                    left -= 1
                    if left == 0:
                        return
        else:
            raise ExecError(f"unknown plan node {type(node).__name__}")

    def _scan(self, node: Scan):
        names = list(node.columns.values())
        ids = list(node.columns.keys())
        id_to_col = dict(node.columns)
        for i, rg in enumerate(node.table.row_groups):
            self.stats.row_groups_total += 1
            if node.filters and not all(may_match(f, rg, id_to_col) for f in node.filters):
                self.stats.row_groups_skipped += 1
                continue
            raw = node.table.read(i, names)
            self.stats.rows_scanned += rg.num_rows
            lists = [raw[c].to_pylist() for c in names]
            for vals in zip(*lists) if lists else ([()] * rg.num_rows):
                row = dict(zip(ids, vals))
                if all(self.ev.eval(f, row) is True for f in node.filters):
                    self.stats.rows_after_scan_filter += 1
                    yield row

    def _join(self, node: Join):
        right_ids = [cid for cid, _ in node.right.schema()]
        table: dict = {}
        for r in self.run(node.right):
            self.stats.join_build_rows += 1
            key = tuple(self.ev.eval(k, r) for k in node.right_keys)
            if any(k is None for k in key):
                continue
            table.setdefault(key, []).append(r)
        nulls = {cid: None for cid in right_ids}
        for l in self.run(node.left):
            self.stats.join_probe_rows += 1
            key = tuple(self.ev.eval(k, l) for k in node.left_keys)
            matched = False
            if not any(k is None for k in key):
                for r in table.get(key, ()):
                    out = {**l, **r}
                    if node.residual is None or self.ev.eval(node.residual, out) is True:
                        matched = True
                        yield out
            if node.kind == "LEFT" and not matched:
                yield {**l, **nulls}

    def _aggregate(self, node: Aggregate):
        groups: dict = {}
        for r in self.run(node.child):
            key = tuple(self.ev.eval(e, r) for _, e in node.groups)
            accs = groups.get(key)
            if accs is None:
                accs = groups[key] = [_Acc(a) for _, a in node.aggs]
            for acc, (_, a) in zip(accs, node.aggs):
                acc.add(1 if a.arg is None else self.ev.eval(a.arg, r))
        if not node.groups and not groups:
            groups[()] = [_Acc(a) for _, a in node.aggs]
        for key, accs in groups.items():
            out = {cid: v for (cid, _), v in zip(node.groups, key)}
            out.update({cid: acc.result() for (cid, _), acc in zip(node.aggs, accs)})
            yield out
