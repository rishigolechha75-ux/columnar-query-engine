import pytest

from conftest import make_db
from qengine.cli import main
from qengine.lexer import SQLSyntaxError
from qengine.planner import BindError


@pytest.mark.parametrize("sql, msg", [
    ("select nope from t", "unknown column"),
    ("select a from missing", "unknown table"),
    ("select z.a from t", "unknown table or alias"),
    ("select k from t join u on t.s = u.k join u on u.k = t.s", "duplicate table alias"),
    ("select id, count(*) from t", "must appear in GROUP BY"),
    ("select a from t group by s", "must appear in GROUP BY"),
    ("select sum(count(a)) from t", "not allowed"),
    ("select a from t where sum(a) > 1", "not allowed"),
    ("select a from t having a > 1", "HAVING requires"),
    ("select s + 1 from t", "numeric"),
    ("select a from t where s = 1", "cannot compare"),
    ("select a from t where a", "BOOLEAN"),
    ("select sum(s) from t", "numeric"),
    ("select foo(a) from t", "unknown function"),
    ("select a from t order by 9", "out of range"),
    ("select distinct s from t order by a", "DISTINCT"),
    ("select a from t where a in (a, 1)", "constants"),
    ("select s from t where s like s", "pattern"),
    ("select hour(a) from t", "TIMESTAMP"),
    ("select a from t where ts > 'not a date'", "invalid timestamp"),
    ("select case when a > 1 then 'x' else 1 end from t", "incompatible"),
])
def test_bind_errors(sql, msg):
    db = make_db()
    with pytest.raises(BindError, match=msg):
        db.sql(sql)


def test_ambiguous_column():
    db = make_db()
    with pytest.raises(BindError, match="ambiguous"):
        db.sql("select id from t x join t y on x.id = y.id")


def test_syntax_error_has_position():
    db = make_db()
    with pytest.raises(SQLSyntaxError) as ei:
        db.sql("select a from t where (a > 1")
    assert ei.value.pos >= 0


def test_unknown_engine():
    with pytest.raises(ValueError):
        make_db().sql("select 1 from t", engine="gpu")


def test_cli_query_and_explain(tmp_path, capsys):
    import pyarrow as pa
    import pyarrow.parquet as pq

    p = tmp_path / "w"
    p.mkdir()
    pq.write_table(pa.table({"x": [1, 2, 3], "y": ["a", "b", "a"]}), p / "demo.parquet")
    assert main(["--warehouse", str(p), "query", "select y, sum(x) from demo group by y order by y"]) == 0
    out = capsys.readouterr().out
    assert "a" in out and "4" in out and "(2 rows)" in out
    assert main(["--warehouse", str(p), "explain", "select x from demo where x > 1"]) == 0
    assert "Scan demo" in capsys.readouterr().out
    assert main(["--warehouse", str(p), "tables"]) == 0
    assert "demo (3 rows" in capsys.readouterr().out
    assert main(["--warehouse", str(p), "query", "select nope from demo"]) == 1
    assert main(["--warehouse", str(p), "--engine", "row", "query", "select count(*) from demo"]) == 0
