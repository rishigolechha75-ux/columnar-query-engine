"""Zone-map (min/max statistics) pruning for scans.

``may_match`` returns False only when a row group provably contains no row
for which the predicate is TRUE; any predicate shape it does not understand
is treated as "may match", so pruning is always safe.
"""

from __future__ import annotations

from qengine.catalog import RowGroupMeta
from qengine.expr import ColRef, Compare, Const, Expr, InListE, IsNullE, Logic

FLIP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "=", "<>": "<>"}


def may_match(pred: Expr, rg: RowGroupMeta, id_to_col: dict) -> bool:
    if isinstance(pred, Logic):
        results = (may_match(a, rg, id_to_col) for a in pred.args)
        return all(results) if pred.op == "AND" else any(results)
    if isinstance(pred, Const):
        return bool(pred.value) if pred.value is not None else False
    if isinstance(pred, IsNullE) and isinstance(pred.arg, ColRef):
        st = rg.stats.get(id_to_col.get(pred.arg.id))
        if st is None or st[2] is None:
            return True
        nulls = st[2]
        return nulls < rg.num_rows if pred.negated else nulls > 0
    if isinstance(pred, InListE) and isinstance(pred.arg, ColRef) and not pred.negated:
        st = rg.stats.get(id_to_col.get(pred.arg.id))
        if st is None:
            return True
        lo, hi, nulls = st
        if lo is None:
            return not (nulls is not None and nulls == rg.num_rows)
        vals = [c.value for c in pred.items if c.value is not None]
        try:
            return any(lo <= v <= hi for v in vals)
        except TypeError:
            return True
    if isinstance(pred, Compare):
        col, const, op = None, None, pred.op
        if isinstance(pred.left, ColRef) and isinstance(pred.right, Const):
            col, const = pred.left, pred.right
        elif isinstance(pred.right, ColRef) and isinstance(pred.left, Const):
            col, const, op = pred.right, pred.left, FLIP[pred.op]
        if col is None:
            return True
        if const.value is None:
            return False  # comparison with NULL is never TRUE
        st = rg.stats.get(id_to_col.get(col.id))
        if st is None:
            return True
        lo, hi, nulls = st
        if lo is None:
            return not (nulls is not None and nulls == rg.num_rows)
        v = const.value
        try:
            if op == "=":
                return lo <= v <= hi
            if op == "<>":
                return not (lo == hi == v)
            if op == "<":
                return lo < v
            if op == "<=":
                return lo <= v
            if op == ">":
                return hi > v
            if op == ">=":
                return hi >= v
        except TypeError:
            return True
    return True
