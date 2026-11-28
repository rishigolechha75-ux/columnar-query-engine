"""Bound (typed) expressions.

After binding, every column reference is a ``ColRef`` that points at a unique
column id (for example ``"t.fare_amount"`` or ``"#3"``). Plan nodes pass
batches around as ``{column_id: Column}`` dictionaries, so optimizer rewrites
can move expressions between operators without renumbering column positions.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Optional

from qengine.types import DType


class Expr:
    dtype: DType

    def children(self) -> tuple:
        return ()

    def with_children(self, kids: tuple) -> "Expr":
        return self


@dataclass(frozen=True)
class ColRef(Expr):
    id: str
    dtype: DType
    name: str = ""

    def __str__(self):
        return self.name or self.id


@dataclass(frozen=True)
class Const(Expr):
    value: object
    dtype: DType

    def __str__(self):
        if self.value is None:
            return "NULL"
        if self.dtype == DType.STR:
            return "'" + str(self.value).replace("'", "''") + "'"
        if self.dtype == DType.TS:
            from qengine.catalog import micros_to_ts

            return f"TIMESTAMP '{micros_to_ts(self.value)}'"
        return repr(self.value)


@dataclass(frozen=True)
class Arith(Expr):
    op: str  # + - * / // % ||
    left: Expr
    right: Expr
    dtype: DType

    def children(self):
        return (self.left, self.right)

    def with_children(self, kids):
        return replace(self, left=kids[0], right=kids[1])

    def __str__(self):
        return f"({self.left} {self.op} {self.right})"


@dataclass(frozen=True)
class Compare(Expr):
    op: str  # = <> < <= > >=
    left: Expr
    right: Expr
    dtype: DType = DType.BOOL

    def children(self):
        return (self.left, self.right)

    def with_children(self, kids):
        return replace(self, left=kids[0], right=kids[1])

    def __str__(self):
        return f"({self.left} {self.op} {self.right})"


@dataclass(frozen=True)
class Logic(Expr):
    op: str  # AND / OR
    args: tuple
    dtype: DType = DType.BOOL

    def children(self):
        return self.args

    def with_children(self, kids):
        return replace(self, args=tuple(kids))

    def __str__(self):
        return "(" + f" {self.op} ".join(str(a) for a in self.args) + ")"


@dataclass(frozen=True)
class Not(Expr):
    arg: Expr
    dtype: DType = DType.BOOL

    def children(self):
        return (self.arg,)

    def with_children(self, kids):
        return replace(self, arg=kids[0])

    def __str__(self):
        return f"NOT {self.arg}"


@dataclass(frozen=True)
class Neg(Expr):
    arg: Expr
    dtype: DType

    def children(self):
        return (self.arg,)

    def with_children(self, kids):
        return replace(self, arg=kids[0])

    def __str__(self):
        return f"-{self.arg}"


@dataclass(frozen=True)
class IsNullE(Expr):
    arg: Expr
    negated: bool
    dtype: DType = DType.BOOL

    def children(self):
        return (self.arg,)

    def with_children(self, kids):
        return replace(self, arg=kids[0])

    def __str__(self):
        return f"{self.arg} IS {'NOT ' if self.negated else ''}NULL"


@dataclass(frozen=True)
class InListE(Expr):
    arg: Expr
    items: tuple  # tuple of Const
    negated: bool
    dtype: DType = DType.BOOL

    def children(self):
        return (self.arg,)

    def with_children(self, kids):
        return replace(self, arg=kids[0])

    def __str__(self):
        inner = ", ".join(str(i) for i in self.items)
        return f"{self.arg} {'NOT ' if self.negated else ''}IN ({inner})"


@dataclass(frozen=True)
class LikeE(Expr):
    arg: Expr
    pattern: str
    negated: bool
    dtype: DType = DType.BOOL

    def children(self):
        return (self.arg,)

    def with_children(self, kids):
        return replace(self, arg=kids[0])

    def __str__(self):
        return f"{self.arg} {'NOT ' if self.negated else ''}LIKE '{self.pattern}'"


@dataclass(frozen=True)
class CaseE(Expr):
    whens: tuple  # tuple of (cond, value)
    default: Optional[Expr]
    dtype: DType

    def children(self):
        kids = []
        for c, v in self.whens:
            kids += [c, v]
        if self.default is not None:
            kids.append(self.default)
        return tuple(kids)

    def with_children(self, kids):
        n = len(self.whens)
        whens = tuple((kids[2 * i], kids[2 * i + 1]) for i in range(n))
        default = kids[2 * n] if self.default is not None else None
        return replace(self, whens=whens, default=default)

    def __str__(self):
        body = " ".join(f"WHEN {c} THEN {v}" for c, v in self.whens)
        tail = f" ELSE {self.default}" if self.default is not None else ""
        return f"CASE {body}{tail} END"


@dataclass(frozen=True)
class CastE(Expr):
    arg: Expr
    dtype: DType

    def children(self):
        return (self.arg,)

    def with_children(self, kids):
        return replace(self, arg=kids[0])

    def __str__(self):
        return f"CAST({self.arg} AS {self.dtype.value})"


@dataclass(frozen=True)
class FuncE(Expr):
    name: str
    args: tuple
    dtype: DType

    def children(self):
        return self.args

    def with_children(self, kids):
        return replace(self, args=tuple(kids))

    def __str__(self):
        return f"{self.name}({', '.join(str(a) for a in self.args)})"


@dataclass(frozen=True)
class AggCall(Expr):
    """An aggregate call; only valid inside an Aggregate plan node."""

    name: str  # count, sum, avg, min, max
    arg: Optional[Expr]  # None for COUNT(*)
    distinct: bool
    dtype: DType

    def children(self):
        return () if self.arg is None else (self.arg,)

    def with_children(self, kids):
        return replace(self, arg=kids[0]) if kids else self

    def __str__(self):
        if self.arg is None:
            return f"{self.name}(*)"
        return f"{self.name}({'DISTINCT ' if self.distinct else ''}{self.arg})"


def transform(e: Expr, fn: Callable[[Expr], Optional[Expr]]) -> Expr:
    """Top-down rewrite: if fn returns a replacement, use it; else recurse."""
    r = fn(e)
    if r is not None:
        return r
    kids = e.children()
    if not kids:
        return e
    new = tuple(transform(k, fn) for k in kids)
    return e.with_children(new) if new != kids else e


def walk(e: Expr):
    """Yield every node of an expression tree (pre-order)."""
    yield e
    for k in e.children():
        yield from walk(k)


def columns_used(e: Expr) -> set:
    """The set of column ids an expression reads."""
    return {n.id for n in walk(e) if isinstance(n, ColRef)}


def conjuncts(e: Optional[Expr]) -> list:
    """Split a predicate on top-level ANDs."""
    if e is None:
        return []
    if isinstance(e, Logic) and e.op == "AND":
        out = []
        for a in e.args:
            out += conjuncts(a)
        return out
    return [e]


def make_and(preds: list) -> Optional[Expr]:
    """Inverse of ``conjuncts``."""
    preds = [p for p in preds if p is not None]
    if not preds:
        return None
    if len(preds) == 1:
        return preds[0]
    return Logic("AND", tuple(preds))
