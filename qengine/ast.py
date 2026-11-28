"""Unbound syntax tree produced by the parser.

All nodes are frozen dataclasses so that structurally equal subtrees compare
equal and hash identically, which the planner uses to match GROUP BY
expressions inside SELECT items.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


class Node:
    pass


@dataclass(frozen=True)
class Lit(Node):
    value: object  # int, float, str, bool, None
    kind: str  # "int", "float", "str", "bool", "null", "ts"


@dataclass(frozen=True)
class Ident(Node):
    name: str
    table: Optional[str] = None


@dataclass(frozen=True)
class Star(Node):
    table: Optional[str] = None


@dataclass(frozen=True)
class Unary(Node):
    op: str  # "-", "NOT"
    arg: Node


@dataclass(frozen=True)
class Binary(Node):
    op: str  # + - * / // % || = <> < <= > >= AND OR
    left: Node
    right: Node


@dataclass(frozen=True)
class IsNull(Node):
    arg: Node
    negated: bool


@dataclass(frozen=True)
class Between(Node):
    arg: Node
    low: Node
    high: Node
    negated: bool


@dataclass(frozen=True)
class InList(Node):
    arg: Node
    items: tuple
    negated: bool


@dataclass(frozen=True)
class Like(Node):
    arg: Node
    pattern: Node
    negated: bool


@dataclass(frozen=True)
class Case(Node):
    whens: tuple  # tuple of (cond, result)
    default: Optional[Node]


@dataclass(frozen=True)
class Cast(Node):
    arg: Node
    type_name: str


@dataclass(frozen=True)
class Func(Node):
    name: str
    args: tuple
    distinct: bool = False
    star: bool = False  # COUNT(*)


@dataclass(frozen=True)
class SelectItem:
    expr: Node
    alias: Optional[str]


@dataclass(frozen=True)
class TableRef:
    name: str
    alias: str


@dataclass(frozen=True)
class JoinClause:
    kind: str  # "INNER", "LEFT", "CROSS"
    table: TableRef
    on: Optional[Node]


@dataclass(frozen=True)
class OrderItem:
    expr: Node
    desc: bool
    nulls_first: Optional[bool]


@dataclass(frozen=True)
class Select:
    items: tuple
    distinct: bool
    from_table: TableRef
    joins: tuple
    where: Optional[Node]
    group_by: tuple
    having: Optional[Node]
    order_by: tuple
    limit: Optional[int]
    offset: int
