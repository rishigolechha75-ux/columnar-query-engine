import pytest

from qengine import ast
from qengine.lexer import SQLSyntaxError, tokenize
from qengine.parser import parse


def sel(sql):
    explain, s = parse(sql)
    assert not explain
    return s


def test_tokenize_basic():
    kinds = [(t.kind, t.value) for t in tokenize("SELECT a, 1.5e3 FROM t WHERE b <> 'it''s'")]
    assert ("KW", "SELECT") in kinds
    assert ("FLOAT", "1.5e3") in kinds
    assert ("SYM", "<>") in kinds
    assert ("STR", "it's") in kinds
    assert kinds[-1][0] == "EOF"


def test_identifiers_are_lowercased_unless_quoted():
    toks = tokenize('select Foo, "Bar" from T')
    assert toks[1].value == "foo"
    assert toks[3].value == "Bar"


def test_comment_is_skipped():
    s = sel("select a -- trailing comment\nfrom t")
    assert s.items[0].expr == ast.Ident("a")


def test_precedence_mul_over_add_and_and_over_or():
    s = sel("select 1 + 2 * 3 from t where a or b and c")
    e = s.items[0].expr
    assert e == ast.Binary("+", ast.Lit(1, "int"), ast.Binary("*", ast.Lit(2, "int"), ast.Lit(3, "int")))
    assert s.where.op == "OR"
    assert s.where.right.op == "AND"


def test_negative_literal_folded():
    assert sel("select -5 from t").items[0].expr == ast.Lit(-5, "int")


def test_full_clause_set():
    s = sel("""
        select distinct z.borough as b, count(*) n, sum(t.fare) from trips t
        join zones z on t.pu = z.id left join zones d on t.do = d.id
        where t.fare between 1 and 10 and t.x not in (1, 2) and t.s like 'a%' and t.y is not null
        group by z.borough having count(*) > 5 order by n desc nulls first, 1 limit 10 offset 2
    """)
    assert s.distinct
    assert [j.kind for j in s.joins] == ["INNER", "LEFT"]
    assert s.joins[0].table == ast.TableRef("zones", "z")
    assert s.items[1].alias == "n" and s.items[1].expr == ast.Func("count", (), star=True)
    assert s.order_by[0].desc and s.order_by[0].nulls_first is True
    assert s.limit == 10 and s.offset == 2


def test_case_with_operand_desugars_to_equality():
    s = sel("select case x when 1 then 'a' else 'b' end from t")
    case = s.items[0].expr
    assert case.whens[0][0] == ast.Binary("=", ast.Ident("x"), ast.Lit(1, "int"))
    assert case.default == ast.Lit("b", "str")


def test_cast_and_timestamp_literal():
    s = sel("select cast(a as double) from t where ts >= timestamp '2024-01-01'")
    assert s.items[0].expr == ast.Cast(ast.Ident("a"), "DOUBLE")
    assert s.where.right == ast.Lit("2024-01-01", "ts")


def test_count_distinct_and_qualified_star():
    s = sel("select t.*, count(distinct x) from t")
    assert s.items[0].expr == ast.Star("t")
    assert s.items[1].expr.distinct


def test_comma_join_is_cross():
    s = sel("select * from a, b where a.x = b.y")
    assert s.joins[0].kind == "CROSS"


def test_explain_prefix():
    explain, _ = parse("EXPLAIN select a from t")
    assert explain


@pytest.mark.parametrize("bad", [
    "select from t",
    "select a t",
    "select a from t where",
    "select a from t limit -1",
    "select 'abc from t",
    "select a from t extra junk",
    "select a from t join u",
    "select case end from t",
    "select cast(a as blob) from t",
    "select a ? b from t",
])
def test_syntax_errors(bad):
    with pytest.raises(SQLSyntaxError):
        parse(bad)
