"""Rule-based logical optimizer.

Rules, applied in order:

1. Constant folding and boolean simplification.
2. Predicate pushdown: WHERE/HAVING/ON conjuncts move as close to the scans
   as SQL semantics allow; cross-table equalities in WHERE become join keys;
   predicates that reach a Scan become scan filters, which also drive
   zone-map row-group skipping.
3. Join build-side selection: for inner joins the side with the smaller
   estimated cardinality becomes the build (hash/sort) side.
4. Projection pruning: every operator keeps only columns needed above it,
   so the scan reads only the Parquet columns the query touches.

Each rule appends a human-readable note that EXPLAIN prints.
"""

from __future__ import annotations

from dataclasses import replace

from qengine.expr import (Arith, CastE, ColRef, Compare, Const, Expr, IsNullE, InListE, Logic, Neg,
                          Not, columns_used, conjuncts, make_and, transform)
from qengine.plan import (Aggregate, Filter, Join, Limit, LogicalPlan, PlanNode, Project, Scan,
                          Sort)
from qengine.types import DType
from qengine.vector.eval import Batch, evaluate
from qengine.zonemap import may_match

FOLDABLE = (Arith, Compare, Logic, Not, Neg, CastE)


# ----------------------------------------------------------------------
# 1. constant folding
# ----------------------------------------------------------------------
def fold(e: Expr) -> Expr:
    """Evaluate constant sub-expressions and simplify AND/OR with constants."""
    kids = e.children()
    if kids:
        new = tuple(fold(k) for k in kids)
        if new != kids:
            e = e.with_children(new)
    if isinstance(e, Logic):
        args = []
        for a in e.args:
            if isinstance(a, Const) and a.value is not None:
                if e.op == "AND" and a.value is False:
                    return Const(False, DType.BOOL)
                if e.op == "OR" and a.value is True:
                    return Const(True, DType.BOOL)
                continue  # TRUE in AND / FALSE in OR is neutral
            args.append(a)
        if not args:
            return Const(e.op == "AND", DType.BOOL)
        if len(args) == 1:
            return args[0]
        e = Logic(e.op, tuple(args))
    if isinstance(e, FOLDABLE) and e.children() and all(isinstance(k, Const) for k in e.children()):
        try:
            col = evaluate(e, Batch(1, {}))
        except Exception:  # leave runtime errors to execution time
            return e
        val = col.to_pylist()[0]
        if isinstance(val, float) and col.dtype == DType.INT:
            val = int(val)
        return Const(val, e.dtype)
    return e


def fold_plan(node: PlanNode) -> PlanNode:
    node = node.with_children(tuple(fold_plan(k) for k in node.children()))
    if isinstance(node, Filter):
        p = fold(node.predicate)
        if isinstance(p, Const) and p.value is True:
            return node.child
        return replace(node, predicate=p)
    if isinstance(node, Project):
        return replace(node, exprs=tuple((cid, fold(e)) for cid, e in node.exprs))
    if isinstance(node, Join):
        res = fold(node.residual) if node.residual is not None else None
        if isinstance(res, Const) and res.value is True:
            res = None
        return replace(node, residual=res)
    return node


# ----------------------------------------------------------------------
# 2. predicate pushdown
# ----------------------------------------------------------------------
def output_ids(node: PlanNode) -> set:
    return {cid for cid, _ in node.schema()}


def _wrap(node: PlanNode, preds: list) -> PlanNode:
    p = make_and(preds)
    return Filter(node, p) if p is not None else node


def push_down(node: PlanNode, preds: list, notes: list) -> PlanNode:
    if isinstance(node, Filter):
        return push_down(node.child, preds + conjuncts(node.predicate), notes)

    if isinstance(node, Scan):
        mine = [p for p in preds if columns_used(p) <= set(node.columns)]
        rest = [p for p in preds if p not in mine]
        if mine:
            notes.append(f"pushed {len(mine)} predicate(s) into scan of {node.table.name} AS {node.alias}")
        return _wrap(replace(node, filters=tuple(node.filters) + tuple(mine)), rest)

    if isinstance(node, Join):
        lids, rids = output_ids(node.left), output_ids(node.right)
        to_left, to_right, stay = [], [], []
        lk, rk = list(node.left_keys), list(node.right_keys)
        kind = node.kind
        residual = conjuncts(node.residual)
        if kind in ("INNER", "CROSS"):
            pool = preds + residual
            residual = []
            for p in pool:
                cols = columns_used(p)
                if cols <= lids:
                    to_left.append(p)
                elif cols <= rids:
                    to_right.append(p)
                elif isinstance(p, Compare) and p.op == "=" and _splits(p, lids, rids):
                    a, b = (p.left, p.right) if columns_used(p.left) <= lids else (p.right, p.left)
                    if a.dtype != b.dtype and a.dtype.is_numeric and b.dtype.is_numeric:
                        a = a if a.dtype == DType.FLOAT else CastE(a, DType.FLOAT)
                        b = b if b.dtype == DType.FLOAT else CastE(b, DType.FLOAT)
                    lk.append(a)
                    rk.append(b)
                    if kind == "CROSS":
                        notes.append(f"turned cross join into equi-join on {a} = {b}")
                    kind = "INNER"
                else:
                    residual.append(p)
        else:  # LEFT: WHERE preds on the left side may move down; ON preds on the right side may move down
            keep_res = []
            for p in residual:
                if columns_used(p) <= rids:
                    to_right.append(p)
                else:
                    keep_res.append(p)
            residual = keep_res
            for p in preds:
                if columns_used(p) <= lids:
                    to_left.append(p)
                else:
                    stay.append(p)
        left = push_down(node.left, to_left, notes)
        right = push_down(node.right, to_right, notes)
        new = Join(left, right, kind, tuple(lk), tuple(rk), make_and(residual))
        return _wrap(new, stay)

    if isinstance(node, Aggregate):
        gmap = {cid: e for cid, e in node.groups}
        down, stay = [], []
        for p in preds:
            if node.groups and columns_used(p) <= set(gmap):
                down.append(transform(p, lambda n: gmap.get(n.id) if isinstance(n, ColRef) else None))
            else:
                stay.append(p)
        if down:
            notes.append(f"pushed {len(down)} HAVING predicate(s) on group keys below the aggregate")
        return _wrap(replace(node, child=push_down(node.child, down, notes)), stay)

    # Project, Sort, Limit: barriers for predicates coming from above.
    kids = tuple(push_down(k, [], notes) for k in node.children())
    return _wrap(node.with_children(kids), preds)


def _splits(p: Compare, lids: set, rids: set) -> bool:
    a, b = columns_used(p.left), columns_used(p.right)
    return bool(a) and bool(b) and ((a <= lids and b <= rids) or (a <= rids and b <= lids))


# ----------------------------------------------------------------------
# 3. cardinality estimates and join side selection
# ----------------------------------------------------------------------
def _selectivity(p: Expr) -> float:
    if isinstance(p, Compare):
        return 0.1 if p.op == "=" else (0.9 if p.op == "<>" else 0.33)
    if isinstance(p, InListE):
        return min(1.0, 0.1 * len(p.items)) if not p.negated else 0.9
    if isinstance(p, IsNullE):
        return 0.9 if p.negated else 0.1
    if isinstance(p, Logic):
        parts = [_selectivity(a) for a in p.args]
        if p.op == "AND":
            out = 1.0
            for s in parts:
                out *= s
            return out
        return min(1.0, sum(parts))
    return 0.5


def estimate(node: PlanNode) -> float:
    """Crude cardinality estimate; scans use zone maps to discount skipped row groups."""
    if isinstance(node, Scan):
        id_to_col = dict(node.columns)
        rows = sum(rg.num_rows for rg in node.table.row_groups
                   if all(may_match(f, rg, id_to_col) for f in node.filters))
        sel = 1.0
        for f in node.filters:
            sel *= _selectivity(f)
        node.est_rows = rows * sel
        return node.est_rows
    if isinstance(node, Filter):
        return estimate(node.child) * _selectivity(node.predicate)
    if isinstance(node, Join):
        l, r = estimate(node.left), estimate(node.right)
        if node.kind == "CROSS":
            return l * r
        return max(l, r) if node.kind == "INNER" else l
    if isinstance(node, Aggregate):
        c = estimate(node.child)
        return 1.0 if not node.groups else max(1.0, c * 0.1)
    if isinstance(node, Limit):
        c = estimate(node.child)
        return c if node.limit is None else min(c, node.limit)
    kids = node.children()
    return estimate(kids[0]) if kids else 1.0


def choose_build_sides(node: PlanNode, notes: list) -> PlanNode:
    node = node.with_children(tuple(choose_build_sides(k, notes) for k in node.children()))
    if isinstance(node, Join) and node.kind == "INNER":
        l, r = estimate(node.left), estimate(node.right)
        if l < r:
            notes.append(f"swapped join inputs so the smaller side (est {l:,.0f} rows) is the build side "
                         f"(probe est {r:,.0f})")
            return Join(node.right, node.left, "INNER", node.right_keys, node.left_keys, node.residual)
    return node


# ----------------------------------------------------------------------
# 4. projection pruning
# ----------------------------------------------------------------------
def prune(node: PlanNode, required: set, notes: list) -> PlanNode:
    if isinstance(node, Scan):
        need = set(required)
        for f in node.filters:
            need |= columns_used(f)
        cols = {cid: c for cid, c in node.columns.items() if cid in need}
        if len(cols) < len(node.columns):
            notes.append(f"scan of {node.table.name} AS {node.alias} reads {len(cols)} of "
                         f"{len(node.table.schema)} columns")
        return replace(node, columns=cols)
    if isinstance(node, Project):
        exprs = tuple((cid, e) for cid, e in node.exprs if cid in required)
        need = set()
        for _, e in exprs:
            need |= columns_used(e)
        return replace(node, child=prune(node.child, need, notes), exprs=exprs)
    if isinstance(node, Filter):
        return replace(node, child=prune(node.child, required | columns_used(node.predicate), notes))
    if isinstance(node, Join):
        need = set(required)
        for k in node.left_keys + node.right_keys:
            need |= columns_used(k)
        if node.residual is not None:
            need |= columns_used(node.residual)
        lids, rids = output_ids(node.left), output_ids(node.right)
        return replace(node, left=prune(node.left, need & lids, notes),
                       right=prune(node.right, need & rids, notes))
    if isinstance(node, Aggregate):
        aggs = tuple((cid, a) for cid, a in node.aggs if cid in required)
        need = set()
        for _, e in node.groups:
            need |= columns_used(e)
        for _, a in aggs:
            need |= columns_used(a)
        return replace(node, child=prune(node.child, need, notes), aggs=aggs)
    if isinstance(node, Sort):
        need = set(required)
        for k in node.keys:
            need |= columns_used(k.expr)
        return replace(node, child=prune(node.child, need, notes))
    if isinstance(node, Limit):
        return replace(node, child=prune(node.child, required, notes))
    return node


def optimize(plan: LogicalPlan) -> LogicalPlan:
    notes: list = []
    root = fold_plan(plan.root)
    root = push_down(root, [], notes)
    root = fold_plan(root)
    root = choose_build_sides(root, notes)
    root = prune(root, set(plan.output_ids), notes)
    estimate(root)
    return LogicalPlan(root, plan.output_ids, plan.output_names, notes)
