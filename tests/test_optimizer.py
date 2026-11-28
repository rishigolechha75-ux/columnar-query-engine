import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import make_db
from qengine import Database
from qengine.difftest import register_in_duckdb, rows_equal
from qengine.expr import Compare, Const, Logic
from qengine.optimizer import fold
from qengine.plan import Filter, Join, Scan
from qengine.types import DType


def nodes(node, kind):
    out = [node] if isinstance(node, kind) else []
    for k in node.children():
        out += nodes(k, kind)
    return out


def test_constant_folding():
    e = Compare(">", Const(3, DType.INT), Const(1, DType.INT))
    assert fold(e) == Const(True, DType.BOOL)
    x = Compare("=", Const(1, DType.INT), Const(None, DType.NULL))
    assert fold(Logic("AND", (Const(False, DType.BOOL), x))) == Const(False, DType.BOOL)
    assert fold(Logic("OR", (Const(True, DType.BOOL), x))) == Const(True, DType.BOOL)


def test_where_true_filter_removed():
    db = make_db()
    _, lp = db.plan("select id from t where 1 = 1")
    assert not nodes(lp.root, Filter)


def test_predicates_pushed_into_scans_and_cross_join_becomes_equi_join():
    db = make_db()
    _, lp = db.plan("select t.id from t, u where t.s = u.k and t.a > 1 and u.v < 40")
    joins = nodes(lp.root, Join)
    assert len(joins) == 1 and joins[0].kind == "INNER" and len(joins[0].left_keys) == 1
    scans = {s.alias: s for s in nodes(lp.root, Scan)}
    assert len(scans["t"].filters) == 1 and len(scans["u"].filters) == 1
    assert not nodes(lp.root, Filter)


def test_left_join_where_on_right_side_is_not_pushed():
    db = make_db()
    _, lp = db.plan("select t.id from t left join u on t.s = u.k where u.v is null")
    assert nodes(lp.root, Filter), "predicate on the null-extended side must stay above the join"
    scans = {s.alias: s for s in nodes(lp.root, Scan)}
    assert not scans["u"].filters


def test_left_join_on_clause_right_predicate_pushed_into_build_side():
    db = make_db()
    _, lp = db.plan("select t.id from t left join u on t.s = u.k and u.v > 15")
    scans = {s.alias: s for s in nodes(lp.root, Scan)}
    assert len(scans["u"].filters) == 1


def test_having_on_group_key_pushed_below_aggregate():
    db = make_db()
    _, lp = db.plan("select s, count(*) from t group by s having s = 'x'")
    scans = nodes(lp.root, Scan)
    assert len(scans[0].filters) == 1
    assert db.sql("select s, count(*) from t group by s having s = 'x'").rows() == [("x", 3)]


def test_projection_pruning_reads_only_needed_columns():
    db = make_db()
    _, lp = db.plan("select sum(a) from t where s = 'x'")
    scan = nodes(lp.root, Scan)[0]
    assert set(scan.columns.values()) == {"a", "s"}
    _, lp = db.plan("select count(*) from t")
    assert nodes(lp.root, Scan)[0].columns == {}


def test_build_side_is_the_smaller_input():
    db = make_db()
    _, lp = db.plan("select t.id from u join t on t.s = u.k")
    j = nodes(lp.root, Join)[0]
    assert isinstance(j.right, Scan) and j.right.alias == "u"


def test_explain_mentions_optimizer_notes():
    db = make_db()
    text = db.explain("select t.id from t, u where t.s = u.k")
    assert "turned cross join into equi-join" in text
    assert "Scan" in text and "InnerJoin" in text


@pytest.fixture(scope="module")
def sorted_parquet(tmp_path_factory):
    """A Parquet file with 10 row groups of 100 rows, sorted on k."""
    path = tmp_path_factory.mktemp("pq") / "nums.parquet"
    n = 1000
    tbl = pa.table({
        "k": pa.array(range(n), type=pa.int64()),
        "grp": pa.array([f"g{i % 7}" for i in range(n)]),
        "x": pa.array([None if i % 13 == 0 else i * 0.5 for i in range(n)], type=pa.float64()),
    })
    pq.write_table(tbl, path, row_group_size=100)
    return str(path)


def test_parquet_zone_maps_skip_row_groups(sorted_parquet):
    db = Database()
    t = db.register_parquet("nums", sorted_parquet)
    assert len(t.row_groups) == 10 and t.num_rows == 1000
    res = db.sql("select count(*), sum(x) from nums where k >= 250 and k < 420")
    assert res.stats.row_groups_total == 10
    assert res.stats.row_groups_skipped == 7  # only groups [200,300),[300,400),[400,500) are read
    assert res.stats.rows_scanned == 300
    con = duckdb.connect()
    register_in_duckdb(con, db)
    want = con.execute("select count(*), sum(x) from nums where k >= 250 and k < 420").fetchall()
    assert rows_equal(res.rows(), want, True)[0]


def test_zone_maps_disabled_without_optimizer(sorted_parquet):
    db = Database()
    db.register_parquet("nums", sorted_parquet)
    res = db.sql("select count(*) from nums where k = 5", optimize_plan=False)
    assert res.stats.row_groups_skipped == 0 and res.stats.rows_scanned == 1000
    assert res.rows() == [(1,)]


def test_zone_map_in_list_and_null_comparison(sorted_parquet):
    db = Database()
    db.register_parquet("nums", sorted_parquet)
    res = db.sql("select count(*) from nums where k in (5, 950)")
    assert res.rows() == [(2,)] and res.stats.row_groups_skipped == 8
    res = db.sql("select count(*) from nums where k = null")
    assert res.rows() == [(0,)] and res.stats.row_groups_skipped == 10


def test_parquet_group_by_matches_duckdb(sorted_parquet):
    db = Database()
    db.register_parquet("nums", sorted_parquet)
    con = duckdb.connect()
    register_in_duckdb(con, db)
    for sql in ["select grp, count(*), count(x), avg(x), min(k), max(k) from nums group by grp",
                "select grp, sum(k) from nums where x is null group by grp order by grp"]:
        for eng in ("vector", "row"):
            ok, msg = rows_equal(db.sql(sql, engine=eng).rows(), con.execute(sql).fetchall(),
                                 "order by" in sql)
            assert ok, msg


def test_optimized_and_unoptimized_scan_stats_differ(sorted_parquet):
    db = Database()
    db.register_parquet("nums", sorted_parquet)
    q = "select sum(x) from nums where k < 100"
    a = db.sql(q)
    b = db.sql(q, optimize_plan=False)
    assert a.rows() == b.rows()
    assert a.stats.rows_scanned < b.stats.rows_scanned


def test_zone_map_boundary_values_are_not_skipped(sorted_parquet):
    """A literal equal to a row group's max (or min) must keep that row group."""
    db = Database()
    db.register_parquet("nums", sorted_parquet)
    res = db.sql("select count(*) from nums where k >= 299")
    assert res.rows() == [(701,)] and res.stats.row_groups_skipped == 2
    res = db.sql("select count(*) from nums where k <= 300")
    assert res.rows() == [(301,)] and res.stats.row_groups_skipped == 6
    res = db.sql("select count(*) from nums where 199 < k")
    assert res.rows() == [(800,)] and res.stats.row_groups_skipped == 2
