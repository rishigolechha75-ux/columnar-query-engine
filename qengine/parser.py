"""Recursive-descent parser: tokens -> ``ast.Select``.

Operator precedence, lowest to highest:
OR, AND, NOT, comparison / IS / IN / BETWEEN / LIKE, + - ||, * / // %, unary minus.
"""

from __future__ import annotations

from typing import Optional

from qengine import ast
from qengine.lexer import SQLSyntaxError, Token, tokenize

COMPARISON_OPS = {"=", "<>", "!=", "<", "<=", ">", ">="}
TYPE_NAMES = {"INT", "INTEGER", "BIGINT", "DOUBLE", "FLOAT", "REAL", "VARCHAR", "TEXT",
              "STRING", "BOOLEAN", "BOOL", "TIMESTAMP"}


class Parser:
    def __init__(self, sql: str):
        self.toks = tokenize(sql)
        self.i = 0

    # -- token helpers -------------------------------------------------
    def peek(self, k: int = 0) -> Token:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def advance(self) -> Token:
        t = self.toks[self.i]
        self.i += 1
        return t

    def at_kw(self, *kws: str) -> bool:
        t = self.peek()
        return t.kind == "KW" and t.value in kws

    def at_sym(self, *syms: str) -> bool:
        t = self.peek()
        return t.kind == "SYM" and t.value in syms

    def accept_kw(self, kw: str) -> bool:
        if self.at_kw(kw):
            self.i += 1
            return True
        return False

    def accept_sym(self, s: str) -> bool:
        if self.at_sym(s):
            self.i += 1
            return True
        return False

    def expect_kw(self, kw: str) -> None:
        if not self.accept_kw(kw):
            self.error(f"expected {kw}")

    def expect_sym(self, s: str) -> None:
        if not self.accept_sym(s):
            self.error(f"expected '{s}'")

    def expect_ident(self) -> str:
        t = self.peek()
        if t.kind != "IDENT":
            self.error("expected identifier")
        self.i += 1
        return t.value

    def error(self, msg: str):
        t = self.peek()
        got = t.value or "end of input"
        raise SQLSyntaxError(f"{msg}, got {got!r}", t.pos)

    # -- statements -----------------------------------------------------
    def parse_statement(self) -> tuple[bool, ast.Select]:
        """Parse ``[EXPLAIN] SELECT ...``; returns (is_explain, select)."""
        explain = self.accept_kw("EXPLAIN")
        sel = self.parse_select()
        self.accept_sym(";")
        if self.peek().kind != "EOF":
            self.error("unexpected trailing input")
        return explain, sel

    def parse_select(self) -> ast.Select:
        self.expect_kw("SELECT")
        distinct = self.accept_kw("DISTINCT")
        items = [self.parse_select_item()]
        while self.accept_sym(","):
            items.append(self.parse_select_item())
        self.expect_kw("FROM")
        first = self.parse_table_ref()
        joins = []
        while True:
            if self.accept_sym(","):
                joins.append(ast.JoinClause("CROSS", self.parse_table_ref(), None))
                continue
            kind = None
            if self.at_kw("JOIN"):
                kind = "INNER"
            elif self.at_kw("INNER"):
                self.advance()
                kind = "INNER"
            elif self.at_kw("LEFT"):
                self.advance()
                self.accept_kw("OUTER")
                kind = "LEFT"
            if kind is None:
                break
            self.expect_kw("JOIN")
            tref = self.parse_table_ref()
            self.expect_kw("ON")
            joins.append(ast.JoinClause(kind, tref, self.parse_expr()))
        where = self.parse_expr() if self.accept_kw("WHERE") else None
        group_by: list = []
        if self.accept_kw("GROUP"):
            self.expect_kw("BY")
            group_by.append(self.parse_expr())
            while self.accept_sym(","):
                group_by.append(self.parse_expr())
        having = self.parse_expr() if self.accept_kw("HAVING") else None
        order_by: list = []
        if self.accept_kw("ORDER"):
            self.expect_kw("BY")
            order_by.append(self.parse_order_item())
            while self.accept_sym(","):
                order_by.append(self.parse_order_item())
        limit, offset = None, 0
        if self.accept_kw("LIMIT"):
            limit = self.parse_nonneg_int()
        if self.accept_kw("OFFSET"):
            offset = self.parse_nonneg_int()
        return ast.Select(tuple(items), distinct, first, tuple(joins), where, tuple(group_by),
                          having, tuple(order_by), limit, offset)

    def parse_nonneg_int(self) -> int:
        t = self.peek()
        if t.kind != "INT":
            self.error("expected a non-negative integer")
        self.i += 1
        return int(t.value)

    def parse_select_item(self) -> ast.SelectItem:
        if self.accept_sym("*"):
            return ast.SelectItem(ast.Star(), None)
        if self.peek().kind == "IDENT" and self.peek(1).value == "." and self.peek(2).value == "*":
            table = self.advance().value
            self.i += 2
            return ast.SelectItem(ast.Star(table), None)
        expr = self.parse_expr()
        alias = None
        if self.accept_kw("AS"):
            alias = self.expect_ident()
        elif self.peek().kind == "IDENT":
            alias = self.advance().value
        return ast.SelectItem(expr, alias)

    def parse_table_ref(self) -> ast.TableRef:
        name = self.expect_ident()
        alias = name
        if self.accept_kw("AS"):
            alias = self.expect_ident()
        elif self.peek().kind == "IDENT":
            alias = self.advance().value
        return ast.TableRef(name, alias)

    def parse_order_item(self) -> ast.OrderItem:
        expr = self.parse_expr()
        desc = False
        if self.accept_kw("DESC"):
            desc = True
        else:
            self.accept_kw("ASC")
        nulls_first: Optional[bool] = None
        if self.accept_kw("NULLS"):
            if self.accept_kw("FIRST"):
                nulls_first = True
            else:
                self.expect_kw("LAST")
                nulls_first = False
        return ast.OrderItem(expr, desc, nulls_first)

    # -- expressions ----------------------------------------------------
    def parse_expr(self) -> ast.Node:
        return self.parse_or()

    def parse_or(self) -> ast.Node:
        left = self.parse_and()
        while self.accept_kw("OR"):
            left = ast.Binary("OR", left, self.parse_and())
        return left

    def parse_and(self) -> ast.Node:
        left = self.parse_not()
        while self.accept_kw("AND"):
            left = ast.Binary("AND", left, self.parse_not())
        return left

    def parse_not(self) -> ast.Node:
        if self.accept_kw("NOT"):
            return ast.Unary("NOT", self.parse_not())
        return self.parse_comparison()

    def parse_comparison(self) -> ast.Node:
        left = self.parse_additive()
        while True:
            t = self.peek()
            if t.kind == "SYM" and t.value in COMPARISON_OPS:
                self.advance()
                op = "<>" if t.value == "!=" else t.value
                left = ast.Binary(op, left, self.parse_additive())
                continue
            if self.accept_kw("IS"):
                neg = self.accept_kw("NOT")
                self.expect_kw("NULL")
                left = ast.IsNull(left, neg)
                continue
            neg = False
            if self.at_kw("NOT") and self.peek(1).kind == "KW" and self.peek(1).value in ("IN", "BETWEEN", "LIKE"):
                self.advance()
                neg = True
            if self.accept_kw("BETWEEN"):
                low = self.parse_additive()
                self.expect_kw("AND")
                high = self.parse_additive()
                left = ast.Between(left, low, high, neg)
                continue
            if self.accept_kw("IN"):
                self.expect_sym("(")
                items = [self.parse_expr()]
                while self.accept_sym(","):
                    items.append(self.parse_expr())
                self.expect_sym(")")
                left = ast.InList(left, tuple(items), neg)
                continue
            if self.accept_kw("LIKE"):
                left = ast.Like(left, self.parse_additive(), neg)
                continue
            return left

    def parse_additive(self) -> ast.Node:
        left = self.parse_multiplicative()
        while self.at_sym("+", "-", "||"):
            op = self.advance().value
            left = ast.Binary(op, left, self.parse_multiplicative())
        return left

    def parse_multiplicative(self) -> ast.Node:
        left = self.parse_unary()
        while self.at_sym("*", "/", "//", "%"):
            op = self.advance().value
            left = ast.Binary(op, left, self.parse_unary())
        return left

    def parse_unary(self) -> ast.Node:
        if self.accept_sym("-"):
            arg = self.parse_unary()
            if isinstance(arg, ast.Lit) and arg.kind in ("int", "float"):
                return ast.Lit(-arg.value, arg.kind)
            return ast.Unary("-", arg)
        if self.accept_sym("+"):
            return self.parse_unary()
        return self.parse_primary()

    def parse_primary(self) -> ast.Node:
        t = self.peek()
        if t.kind == "INT":
            self.advance()
            return ast.Lit(int(t.value), "int")
        if t.kind == "FLOAT":
            self.advance()
            return ast.Lit(float(t.value), "float")
        if t.kind == "STR":
            self.advance()
            return ast.Lit(t.value, "str")
        if self.accept_kw("NULL"):
            return ast.Lit(None, "null")
        if self.accept_kw("TRUE"):
            return ast.Lit(True, "bool")
        if self.accept_kw("FALSE"):
            return ast.Lit(False, "bool")
        if self.at_kw("TIMESTAMP") and self.peek(1).kind == "STR":
            self.advance()
            return ast.Lit(self.advance().value, "ts")
        if self.accept_kw("CAST"):
            self.expect_sym("(")
            arg = self.parse_expr()
            self.expect_kw("AS")
            tt = self.advance()
            if tt.value.upper() not in TYPE_NAMES:
                raise SQLSyntaxError(f"unknown type {tt.value!r}", tt.pos)
            self.expect_sym(")")
            return ast.Cast(arg, tt.value.upper())
        if self.accept_kw("CASE"):
            return self.parse_case()
        if self.accept_sym("("):
            e = self.parse_expr()
            self.expect_sym(")")
            return e
        if t.kind == "IDENT":
            self.advance()
            if self.accept_sym("("):
                return self.parse_call(t.value)
            if self.accept_sym("."):
                return ast.Ident(self.expect_ident(), t.value)
            return ast.Ident(t.value)
        self.error("expected an expression")

    def parse_case(self) -> ast.Node:
        operand = None
        if not self.at_kw("WHEN"):
            operand = self.parse_expr()
        whens = []
        while self.accept_kw("WHEN"):
            cond = self.parse_expr()
            if operand is not None:
                cond = ast.Binary("=", operand, cond)
            self.expect_kw("THEN")
            whens.append((cond, self.parse_expr()))
        if not whens:
            self.error("CASE needs at least one WHEN")
        default = self.parse_expr() if self.accept_kw("ELSE") else None
        self.expect_kw("END")
        return ast.Case(tuple(whens), default)

    def parse_call(self, name: str) -> ast.Node:
        if self.accept_sym("*"):
            self.expect_sym(")")
            return ast.Func(name, (), star=True)
        distinct = self.accept_kw("DISTINCT")
        args = []
        if not self.at_sym(")"):
            args.append(self.parse_expr())
            while self.accept_sym(","):
                args.append(self.parse_expr())
        self.expect_sym(")")
        return ast.Func(name, tuple(args), distinct=distinct)


def parse(sql: str) -> tuple[bool, ast.Select]:
    """Parse a SQL statement. Returns (is_explain, select_ast)."""
    return Parser(sql).parse_statement()
