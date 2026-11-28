"""Logical plan operators and EXPLAIN rendering.

Every operator exposes ``schema()``: an ordered list of (column_id, DType)
pairs describing the batches it produces.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

from qengine.catalog import Table
from qengine.expr import AggCall, Expr
from qengine.types import DType


class PlanNode:
    def children(self) -> tuple:
        return ()

    def with_children(self, kids: tuple) -> "PlanNode":
        return self

    def schema(self) -> list:
        raise NotImplementedError

    def label(self) -> str:
        raise NotImplementedError


@dataclass
class Scan(PlanNode):
    table: Table
    alias: str
    columns: dict  # column id -> table column name (ordered)
    filters: tuple = ()  # predicates evaluated inside the scan (and used for zone maps)
    est_rows: Optional[float] = None

    def schema(self):
        return [(cid, self.table.schema[c]) for cid, c in self.columns.items()]

    def label(self):
        cols = ", ".join(self.columns.values())
        s = f"Scan {self.table.name} AS {self.alias} [{cols}]"
        if self.filters:
            s += " filters=[" + " AND ".join(str(f) for f in self.filters) + "]"
        return s


@dataclass
class Filter(PlanNode):
    child: PlanNode
    predicate: Expr

    def children(self):
        return (self.child,)

    def with_children(self, kids):
        return replace(self, child=kids[0])

    def schema(self):
        return self.child.schema()

    def label(self):
        return f"Filter {self.predicate}"


@dataclass
class Project(PlanNode):
    child: PlanNode
    exprs: tuple  # tuple of (id, Expr)

    def children(self):
        return (self.child,)

    def with_children(self, kids):
        return replace(self, child=kids[0])

    def schema(self):
        return [(cid, e.dtype) for cid, e in self.exprs]

    def label(self):
        return "Project " + ", ".join(f"{cid}={e}" for cid, e in self.exprs)


@dataclass
class Join(PlanNode):
    """Equi-join. The right child is the build side, the left child is probed.

    ``kind`` is INNER, LEFT or CROSS. ``residual`` is a non-equi part of the
    ON condition evaluated on candidate pairs.
    """

    left: PlanNode
    right: PlanNode
    kind: str
    left_keys: tuple = ()
    right_keys: tuple = ()
    residual: Optional[Expr] = None

    def children(self):
        return (self.left, self.right)

    def with_children(self, kids):
        return replace(self, left=kids[0], right=kids[1])

    def schema(self):
        return self.left.schema() + self.right.schema()

    def label(self):
        keys = ", ".join(f"{l} = {r}" for l, r in zip(self.left_keys, self.right_keys))
        s = f"{self.kind.title()}Join on [{keys}]"
        if self.residual is not None:
            s += f" residual={self.residual}"
        return s + " (build=right)"


@dataclass
class Aggregate(PlanNode):
    child: PlanNode
    groups: tuple  # tuple of (id, Expr)
    aggs: tuple  # tuple of (id, AggCall)

    def children(self):
        return (self.child,)

    def with_children(self, kids):
        return replace(self, child=kids[0])

    def schema(self):
        return [(cid, e.dtype) for cid, e in self.groups] + [(cid, a.dtype) for cid, a in self.aggs]

    def label(self):
        g = ", ".join(f"{cid}={e}" for cid, e in self.groups)
        a = ", ".join(f"{cid}={e}" for cid, e in self.aggs)
        return f"Aggregate groups=[{g}] aggs=[{a}]"


@dataclass
class SortKey:
    expr: Expr
    desc: bool
    nulls_first: bool


@dataclass
class Sort(PlanNode):
    child: PlanNode
    keys: tuple  # tuple of SortKey

    def children(self):
        return (self.child,)

    def with_children(self, kids):
        return replace(self, child=kids[0])

    def schema(self):
        return self.child.schema()

    def label(self):
        parts = [f"{k.expr} {'DESC' if k.desc else 'ASC'}{' NULLS FIRST' if k.nulls_first else ''}"
                 for k in self.keys]
        return "Sort " + ", ".join(parts)


@dataclass
class Limit(PlanNode):
    child: PlanNode
    limit: Optional[int]
    offset: int = 0

    def children(self):
        return (self.child,)

    def with_children(self, kids):
        return replace(self, child=kids[0])

    def schema(self):
        return self.child.schema()

    def label(self):
        return f"Limit {self.limit} offset {self.offset}"


@dataclass
class LogicalPlan:
    root: PlanNode
    output_ids: list
    output_names: list
    notes: list = field(default_factory=list)  # optimizer decisions for EXPLAIN


def explain(node: PlanNode, indent: int = 0) -> str:
    """Render a plan tree as indented text."""
    pad = "  " * indent
    est = getattr(node, "est_rows", None)
    line = pad + node.label() + (f"  (est_rows={est:,.0f})" if est is not None else "")
    lines = [line]
    for k in node.children():
        lines.append(explain(k, indent + 1))
    return "\n".join(lines)
