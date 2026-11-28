"""Binder and logical planner: ``ast.Select`` -> ``LogicalPlan``.

Binding resolves names against the FROM-clause scope, assigns every produced
column a unique id, type-checks expressions and inserts implicit casts. The
planner then stacks operators in SQL's logical evaluation order:

    FROM/JOIN -> WHERE -> GROUP BY/aggregates -> HAVING -> SELECT
    -> DISTINCT -> ORDER BY -> LIMIT/OFFSET
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from qengine import ast
from qengine.catalog import Table, ts_to_micros
from qengine.expr import (AggCall, Arith, CaseE, CastE, ColRef, Compare, Const, Expr, FuncE,
                          InListE, IsNullE, LikeE, Logic, Neg, Not, columns_used, conjuncts,
                          make_and, transform, walk)
from qengine.plan import (Aggregate, Filter, Join, Limit, LogicalPlan, PlanNode, Project, Scan,
                          Sort, SortKey)
from qengine.types import DType, common_numeric, comparable


class BindError(ValueError):
    """Semantic error: unknown column, type mismatch, bad aggregate use, etc."""


TYPE_MAP = {
    "INT": DType.INT, "INTEGER": DType.INT, "BIGINT": DType.INT,
    "DOUBLE": DType.FLOAT, "FLOAT": DType.FLOAT, "REAL": DType.FLOAT,
    "VARCHAR": DType.STR, "TEXT": DType.STR, "STRING": DType.STR,
    "BOOLEAN": DType.BOOL, "BOOL": DType.BOOL, "TIMESTAMP": DType.TS,
}
AGG_FUNCS = {"count", "sum", "avg", "min", "max"}
# name -> (allowed arg count(s), result type rule)
SCALAR_FUNCS = {"abs", "round", "hour", "day", "month", "year", "dayofweek", "coalesce",
                "lower", "upper", "length"}


@dataclass
class ScopeEntry:
    alias: str
    name: str
    id: str
    dtype: DType


class Scope:
    def __init__(self, entries: list):
        self.entries = entries

    def resolve(self, name: str, table) -> ScopeEntry:
        hits = [e for e in self.entries if e.name == name and (table is None or e.alias == table)]
        if not hits:
            if table is not None and not any(e.alias == table for e in self.entries):
                raise BindError(f"unknown table or alias {table!r}")
            q = f"{table}.{name}" if table else name
            raise BindError(f"unknown column {q!r}")
        if len(hits) > 1:
            raise BindError(f"column reference {name!r} is ambiguous")
        return hits[0]


def _coerce_ts(a: Expr, b: Expr):
    """Turn a string constant compared against a timestamp into a timestamp constant."""
    if a.dtype == DType.TS and isinstance(b, Const) and b.dtype == DType.STR:
        try:
            b = Const(ts_to_micros(b.value), DType.TS)
        except ValueError as exc:
            raise BindError(f"invalid timestamp literal {b.value!r}") from exc
    return b


class Planner:
    def __init__(self, tables: dict):
        self.tables = tables
        self._ids = itertools.count()

    def fresh(self) -> str:
        return f"#{next(self._ids)}"

    # ------------------------------------------------------------------
    # expression binding
    # ------------------------------------------------------------------
    def bind(self, node: ast.Node, scope: Scope, allow_agg: bool) -> Expr:
        b = lambda n: self.bind(n, scope, allow_agg)  # noqa: E731
        if isinstance(node, ast.Lit):
            if node.kind == "int":
                return Const(node.value, DType.INT)
            if node.kind == "float":
                return Const(node.value, DType.FLOAT)
            if node.kind == "str":
                return Const(node.value, DType.STR)
            if node.kind == "bool":
                return Const(node.value, DType.BOOL)
            if node.kind == "ts":
                try:
                    return Const(ts_to_micros(node.value), DType.TS)
                except ValueError as exc:
                    raise BindError(f"invalid timestamp literal {node.value!r}") from exc
            return Const(None, DType.NULL)
        if isinstance(node, ast.Ident):
            e = scope.resolve(node.name, node.table)
            return ColRef(e.id, e.dtype, f"{e.alias}.{e.name}")
        if isinstance(node, ast.Star):
            raise BindError("'*' is only allowed in the SELECT list or COUNT(*)")
        if isinstance(node, ast.Unary):
            arg = b(node.arg)
            if node.op == "NOT":
                self._need_bool(arg, "NOT")
                return Not(arg)
            if not arg.dtype.is_numeric:
                raise BindError(f"cannot negate {arg.dtype.value}")
            return Neg(arg, DType.INT if arg.dtype == DType.NULL else arg.dtype)
        if isinstance(node, ast.Binary):
            return self._bind_binary(node, b)
        if isinstance(node, ast.IsNull):
            return IsNullE(b(node.arg), node.negated)
        if isinstance(node, ast.Between):
            arg = b(node.arg)
            lo, hi = b(node.low), b(node.high)
            e = Logic("AND", (self._compare(">=", arg, lo), self._compare("<=", arg, hi)))
            return Not(e) if node.negated else e
        if isinstance(node, ast.InList):
            arg = b(node.arg)
            items = []
            for it in node.items:
                c = b(it)
                if not isinstance(c, Const):
                    raise BindError("IN list items must be constants")
                c = _coerce_ts(arg, c)
                if not comparable(arg.dtype, c.dtype):
                    raise BindError(f"cannot compare {arg.dtype.value} with {c.dtype.value} in IN list")
                items.append(c)
            return InListE(arg, tuple(items), node.negated)
        if isinstance(node, ast.Like):
            arg = b(node.arg)
            pat = b(node.pattern)
            if arg.dtype not in (DType.STR, DType.NULL):
                raise BindError("LIKE needs a VARCHAR operand")
            if not (isinstance(pat, Const) and pat.dtype == DType.STR):
                raise BindError("LIKE pattern must be a string constant")
            return LikeE(arg, pat.value, node.negated)
        if isinstance(node, ast.Case):
            whens = []
            for c, v in node.whens:
                cond = b(c)
                self._need_bool(cond, "CASE WHEN")
                whens.append((cond, b(v)))
            default = b(node.default) if node.default is not None else None
            values = [v for _, v in whens] + ([default] if default is not None else [])
            out = self._common_type([v.dtype for v in values], "CASE")
            whens = [(c, self._cast_to(v, out)) for c, v in whens]
            default = self._cast_to(default, out) if default is not None else None
            return CaseE(tuple(whens), default, out)
        if isinstance(node, ast.Cast):
            arg = b(node.arg)
            target = TYPE_MAP[node.type_name]
            if arg.dtype == target:
                return arg
            if target == DType.TS and arg.dtype not in (DType.STR, DType.NULL):
                raise BindError(f"cannot cast {arg.dtype.value} to TIMESTAMP")
            if isinstance(arg, Const) and target == DType.TS:
                return _coerce_ts(Const(0, DType.TS), arg) if arg.value is not None else Const(None, DType.TS)
            return CastE(arg, target)
        if isinstance(node, ast.Func):
            return self._bind_func(node, scope, allow_agg)
        raise BindError(f"unsupported expression {node!r}")

    def _need_bool(self, e: Expr, ctx: str):
        if e.dtype not in (DType.BOOL, DType.NULL):
            raise BindError(f"{ctx} needs a BOOLEAN, got {e.dtype.value}")

    def _common_type(self, types: list, ctx: str) -> DType:
        real = [t for t in types if t != DType.NULL]
        if not real:
            return DType.NULL
        if all(t.is_numeric for t in real):
            out = real[0]
            for t in real[1:]:
                out = common_numeric(out, t)
            return out
        if any(t != real[0] for t in real):
            raise BindError(f"{ctx} branches have incompatible types {[t.value for t in real]}")
        return real[0]

    def _cast_to(self, e: Expr, t: DType) -> Expr:
        if e.dtype == t or t == DType.NULL:
            return e
        if isinstance(e, Const) and e.value is None:
            return Const(None, t)
        return CastE(e, t)

    def _compare(self, op: str, l: Expr, r: Expr) -> Expr:
        r = _coerce_ts(l, r)
        l = _coerce_ts(r, l)
        if not comparable(l.dtype, r.dtype):
            raise BindError(f"cannot compare {l.dtype.value} with {r.dtype.value}")
        return Compare(op, l, r)

    def _bind_binary(self, node: ast.Binary, b) -> Expr:
        op = node.op
        l, r = b(node.left), b(node.right)
        if op in ("AND", "OR"):
            self._need_bool(l, op)
            self._need_bool(r, op)
            args = []
            for x in (l, r):
                args += list(x.args) if isinstance(x, Logic) and x.op == op else [x]
            return Logic(op, tuple(args))
        if op in ("=", "<>", "<", "<=", ">", ">="):
            return self._compare(op, l, r)
        if op == "||":
            return Arith("||", self._cast_to(l, DType.STR), self._cast_to(r, DType.STR), DType.STR)
        if not (l.dtype.is_numeric and r.dtype.is_numeric):
            raise BindError(f"operator {op} needs numeric operands, got {l.dtype.value} and {r.dtype.value}")
        if op == "/":
            return Arith("/", l, r, DType.FLOAT)
        return Arith(op, l, r, common_numeric(l.dtype, r.dtype))

    def _bind_func(self, node: ast.Func, scope: Scope, allow_agg: bool) -> Expr:
        name = node.name
        if name in AGG_FUNCS:
            if not allow_agg:
                raise BindError(f"aggregate {name}() is not allowed here")
            if node.star:
                if name != "count":
                    raise BindError(f"{name}(*) is not valid")
                return AggCall("count", None, False, DType.INT)
            if len(node.args) != 1:
                raise BindError(f"{name}() takes exactly one argument")
            arg = self.bind(node.args[0], scope, allow_agg=False)
            if name == "count":
                return AggCall("count", arg, node.distinct, DType.INT)
            if name in ("sum", "avg") and not arg.dtype.is_numeric:
                raise BindError(f"{name}() needs a numeric argument")
            if name == "avg":
                out = DType.FLOAT
            elif name == "sum":
                out = DType.INT if arg.dtype in (DType.INT, DType.NULL, DType.BOOL) else DType.FLOAT
            else:
                out = arg.dtype
            return AggCall(name, arg, node.distinct, out)
        if node.star or node.distinct:
            raise BindError(f"{name}() does not accept * or DISTINCT")
        if name not in SCALAR_FUNCS:
            raise BindError(f"unknown function {name}()")
        args = tuple(self.bind(a, scope, allow_agg) for a in node.args)
        n = len(args)

        def need(k):
            if n not in k:
                raise BindError(f"{name}() takes {' or '.join(map(str, k))} argument(s)")

        if name == "abs":
            need((1,))
            if not args[0].dtype.is_numeric:
                raise BindError("abs() needs a numeric argument")
            return FuncE(name, args, args[0].dtype if args[0].dtype != DType.NULL else DType.INT)
        if name == "round":
            need((1, 2))
            if not args[0].dtype.is_numeric:
                raise BindError("round() needs a numeric argument")
            if n == 2 and not (isinstance(args[1], Const) and args[1].dtype == DType.INT):
                raise BindError("round() precision must be an integer constant")
            return FuncE(name, args, DType.FLOAT if args[0].dtype == DType.FLOAT else DType.INT)
        if name in ("hour", "day", "month", "year", "dayofweek"):
            need((1,))
            if args[0].dtype not in (DType.TS, DType.NULL):
                raise BindError(f"{name}() needs a TIMESTAMP argument")
            return FuncE(name, args, DType.INT)
        if name == "coalesce":
            if n < 1:
                raise BindError("coalesce() needs at least one argument")
            out = self._common_type([a.dtype for a in args], "coalesce")
            return FuncE(name, tuple(self._cast_to(a, out) for a in args), out)
        if name in ("lower", "upper", "length"):
            need((1,))
            if args[0].dtype not in (DType.STR, DType.NULL):
                raise BindError(f"{name}() needs a VARCHAR argument")
            return FuncE(name, args, DType.INT if name == "length" else DType.STR)
        raise BindError(f"unknown function {name}()")  # pragma: no cover

    # ------------------------------------------------------------------
    # FROM clause
    # ------------------------------------------------------------------
    def _scan(self, tref: ast.TableRef) -> tuple:
        table: Table = self.tables.get(tref.name)
        if table is None:
            raise BindError(f"unknown table {tref.name!r}")
        cols = {f"{tref.alias}.{c}": c for c in table.schema}
        entries = [ScopeEntry(tref.alias, c, f"{tref.alias}.{c}", d) for c, d in table.schema.items()]
        return Scan(table, tref.alias, cols), entries

    def _plan_from(self, sel: ast.Select) -> tuple:
        node, entries = self._scan(sel.from_table)
        aliases = {sel.from_table.alias}
        for j in sel.joins:
            if j.table.alias in aliases:
                raise BindError(f"duplicate table alias {j.table.alias!r}")
            aliases.add(j.table.alias)
            right, rentries = self._scan(j.table)
            left_ids = {e.id for e in entries}
            right_ids = {e.id for e in rentries}
            entries = entries + rentries
            cond = None
            if j.on is not None:
                cond = self.bind(j.on, Scope(entries), allow_agg=False)
                self._need_bool(cond, "JOIN ... ON")
            node = build_join(node, right, j.kind, cond, left_ids, right_ids)
        return node, entries

    # ------------------------------------------------------------------
    # SELECT
    # ------------------------------------------------------------------
    def plan(self, sel: ast.Select) -> LogicalPlan:
        node, entries = self._plan_from(sel)
        scope = Scope(entries)
        if sel.where is not None:
            pred = self.bind(sel.where, scope, allow_agg=False)
            self._need_bool(pred, "WHERE")
            node = Filter(node, pred)

        # Expand stars and bind SELECT items.
        items: list = []  # (expr, name)
        aliases: dict = {}
        for it in sel.items:
            if isinstance(it.expr, ast.Star):
                ents = [e for e in entries if it.expr.table is None or e.alias == it.expr.table]
                if not ents:
                    raise BindError(f"unknown table or alias {it.expr.table!r}")
                for e in ents:
                    items.append((ColRef(e.id, e.dtype, f"{e.alias}.{e.name}"), e.name))
                continue
            e = self.bind(it.expr, scope, allow_agg=True)
            name = it.alias or (e.name.split(".")[-1] if isinstance(e, ColRef) else _display(it.expr))
            items.append((e, name))
            if it.alias:
                aliases[it.alias] = e

        having = None
        if sel.having is not None:
            having = self.bind(sel.having, scope, allow_agg=True)
            self._need_bool(having, "HAVING")

        # ORDER BY: ordinals and select aliases refer to output columns.
        order_raw: list = []  # (kind, payload, desc, nulls_first)
        for o in sel.order_by:
            nf = bool(o.nulls_first) if o.nulls_first is not None else False
            if isinstance(o.expr, ast.Lit) and o.expr.kind == "int":
                k = o.expr.value
                if not 1 <= k <= len(items):
                    raise BindError(f"ORDER BY position {k} is out of range")
                order_raw.append(("pos", k - 1, o.desc, nf))
            elif isinstance(o.expr, ast.Ident) and o.expr.table is None and o.expr.name in aliases:
                idx = [n for _, n in items].index(o.expr.name)
                order_raw.append(("pos", idx, o.desc, nf))
            else:
                order_raw.append(("expr", self.bind(o.expr, scope, allow_agg=True), o.desc, nf))

        has_agg = bool(sel.group_by) or any(
            isinstance(n, AggCall)
            for e in [e for e, _ in items] + ([having] if having else [])
            + [p for k, p, _, _ in order_raw if k == "expr"]
            for n in walk(e)
        )

        if has_agg:
            groups = []
            for g in sel.group_by:
                if isinstance(g, ast.Lit) and g.kind == "int":
                    if not 1 <= g.value <= len(items):
                        raise BindError(f"GROUP BY position {g.value} is out of range")
                    ge = items[g.value - 1][0]
                elif isinstance(g, ast.Ident) and g.table is None and g.name in aliases and not any(
                        e.name == g.name for e in entries):
                    ge = aliases[g.name]
                else:
                    ge = self.bind(g, scope, allow_agg=False)
                if any(isinstance(n, AggCall) for n in walk(ge)):
                    raise BindError("aggregates are not allowed in GROUP BY")
                if ge not in [x for _, x in groups]:
                    groups.append((self.fresh(), ge))
            group_map = {e: cid for cid, e in groups}
            aggs: list = []

            def lift(e: Expr) -> Expr:
                def fn(n):
                    if n in group_map:
                        return ColRef(group_map[n], n.dtype, str(n))
                    if isinstance(n, AggCall):
                        if n.arg is not None and any(isinstance(x, AggCall) for x in walk(n.arg)):
                            raise BindError("nested aggregates are not allowed")
                        for cid, a in aggs:
                            if a == n:
                                return ColRef(cid, n.dtype, str(n))
                        cid = self.fresh()
                        aggs.append((cid, n))
                        return ColRef(cid, n.dtype, str(n))
                    if isinstance(n, ColRef):
                        raise BindError(f"column {n.name!r} must appear in GROUP BY or be used in an aggregate")
                    return None
                return transform(e, fn)

            items = [(lift(e), n) for e, n in items]
            having = lift(having) if having is not None else None
            order_raw = [(k, lift(p) if k == "expr" else p, d, nf) for k, p, d, nf in order_raw]
            node = Aggregate(node, tuple(groups), tuple(aggs))
            if having is not None:
                node = Filter(node, having)
        elif having is not None:
            raise BindError("HAVING requires GROUP BY or an aggregate")

        # Projection (+ hidden sort keys).
        proj = [(self.fresh(), e) for e, _ in items]
        out_ids = [cid for cid, _ in proj]
        names = [n for _, n in items]
        sort_keys = []
        hidden = []
        for kind, payload, desc, nf in order_raw:
            if kind == "pos":
                cid = out_ids[payload]
                sort_keys.append(SortKey(ColRef(cid, proj[payload][1].dtype), desc, nf))
                continue
            match = [cid for cid, e in proj if e == payload]
            if match:
                sort_keys.append(SortKey(ColRef(match[0], payload.dtype), desc, nf))
            else:
                if sel.distinct:
                    raise BindError("with SELECT DISTINCT, ORDER BY expressions must appear in the select list")
                cid = self.fresh()
                hidden.append((cid, payload))
                sort_keys.append(SortKey(ColRef(cid, payload.dtype), desc, nf))
        node = Project(node, tuple(proj + hidden))

        if sel.distinct:
            groups = tuple((self.fresh(), ColRef(cid, e.dtype)) for cid, e in proj)
            remap = {cid: g for (cid, _), (g, _) in zip(proj, groups)}
            node = Aggregate(node, groups, ())
            out_ids = [remap[c] for c in out_ids]
            sort_keys = [SortKey(ColRef(remap[k.expr.id], k.expr.dtype), k.desc, k.nulls_first)
                         for k in sort_keys]
        if sort_keys:
            node = Sort(node, tuple(sort_keys))
        if sel.limit is not None or sel.offset:
            node = Limit(node, sel.limit, sel.offset)
        if hidden:
            schema = dict(node.schema())
            node = Project(node, tuple((cid, ColRef(cid, schema[cid])) for cid in out_ids))
        return LogicalPlan(node, out_ids, names)


def build_join(left: PlanNode, right: PlanNode, kind: str, cond, left_ids: set, right_ids: set) -> Join:
    """Split an ON condition into equi-join keys and a residual predicate."""
    lk, rk, rest = [], [], []
    for c in conjuncts(cond):
        if isinstance(c, Compare) and c.op == "=":
            a, b = columns_used(c.left), columns_used(c.right)
            if a and b and a <= left_ids and b <= right_ids:
                lk.append(c.left)
                rk.append(c.right)
                continue
            if a and b and a <= right_ids and b <= left_ids:
                lk.append(c.right)
                rk.append(c.left)
                continue
        rest.append(c)
    for i, (l, r) in enumerate(zip(lk, rk)):
        if l.dtype != r.dtype:
            if l.dtype.is_numeric and r.dtype.is_numeric:
                lk[i], rk[i] = CastE(l, DType.FLOAT) if l.dtype != DType.FLOAT else l, \
                    CastE(r, DType.FLOAT) if r.dtype != DType.FLOAT else r
    if kind == "CROSS" and lk:
        kind = "INNER"
    if kind == "INNER" and not lk:
        kind = "CROSS"
    return Join(left, right, kind, tuple(lk), tuple(rk), make_and(rest))


def _display(node: ast.Node) -> str:
    if isinstance(node, ast.Func):
        if node.star:
            return f"{node.name}(*)"
        return f"{node.name}({', '.join(_display(a) for a in node.args)})"
    if isinstance(node, ast.Ident):
        return node.name
    if isinstance(node, ast.Lit):
        return repr(node.value)
    return node.__class__.__name__.lower()
