"""SQL semantics, each query checked against DuckDB on both executors,
with and without the optimizer."""

import pytest

from conftest import check_against_duckdb

QUERIES = [
    # projection, arithmetic, NULL propagation
    "select id, a + 1, a * 2 - 3, f / 2, a / 2, -a from t",
    "select id, a // 3, a % 3 from t where a <> 0",
    "select id, a / 0, f / 0.0 from t where a is not null and a <> 0",
    "select id, s || '!' from t",
    # three-valued logic
    "select id from t where a > 1 and f > 0",
    "select id from t where a > 1 or f > 0",
    "select id from t where not (a > 1)",
    "select id, (a > 1) and b, (a > 1) or b, not b from t",
    "select id from t where a in (1, 2, 7)",
    "select id from t where a not in (1, 2)",
    "select id from t where a not in (1, null)",
    "select id from t where a in (1, null)",
    "select id from t where a between 0 and 4",
    "select id from t where a not between 0 and 4",
    "select id from t where s like 'x%' or s like '_b_'",
    "select id from t where s not like '%y%'",
    "select id from t where s is null",
    "select id from t where f is not null and b",
    # CASE / COALESCE / CAST / functions
    "select id, case when a > 2 then 'big' when a > 0 then 'small' else 'other' end from t",
    "select id, case s when 'x' then 1 when 'y' then 2 end from t",
    "select id, coalesce(a, -1), coalesce(f, a, 0) from t",
    "select id, cast(f as bigint), cast(a as double), cast(a as varchar) from t",
    "select id, abs(a), round(f), round(f, 1) from t",
    "select id, hour(ts), dayofweek(ts), day(ts), month(ts), year(ts) from t",
    "select id, lower(s), upper(s), length(s) from t",
    "select id from t where ts >= timestamp '2024-01-01 07:00:00' and ts < '2024-01-01 13:00'",
    # aggregation
    "select count(*), count(a), sum(a), avg(a), min(a), max(a), sum(f), min(s), max(s) from t",
    "select s, count(*), sum(a), avg(f) from t group by s",
    "select b, s, count(*) from t group by b, s",
    "select count(distinct s), count(distinct a), sum(distinct a) from t",
    "select s, count(*) from t group by s having count(*) > 1",
    "select s, sum(a) from t group by s having s is not null and sum(a) > 2",
    "select a % 2 as parity, count(*) from t where a is not null group by parity",
    "select hour(ts) as h, count(*) from t group by 1",
    "select count(*), sum(a), min(s) from t where false",
    "select count(*), max(e) from empty",
    "select g, count(*) from empty group by g",
    "select sum(a) + 1, count(*) * 2 from t",
    "select min(ts), max(ts) from t",
    "select distinct s from t",
    "select distinct a % 2, s from t",
    # joins
    "select t.id, u.v from t join u on t.s = u.k",
    "select t.id, u.v from t left join u on t.s = u.k",
    "select t.id, u.v from t left join u on t.s = u.k and u.v > 15",
    "select t.id, u.v from t left join u on t.s = u.k where u.v is null",
    "select t.id, u.v from t, u where t.s = u.k and t.a > 1",
    "select t.id, u.v from t join u on t.s = u.k and t.a < u.n",
    "select t.id, u.v from t join u on t.a = u.n",
    "select t.id, u.v from t join u on t.f = u.n",
    "select u.k, count(*), sum(t.a) from t join u on t.s = u.k group by u.k",
    "select x.id, y.id from t x join t y on x.s = y.s and x.id < y.id",
    "select t.id, u.k from t join u on t.a = u.n left join u u2 on u2.k = t.s",
    "select count(*) from t, u",
    "select * from u",
    "select u.*, t.id from u join t on t.a = u.n",
]

ORDERED = [
    "select id, a from t order by a, id",
    "select id, a from t order by a desc, id",
    "select id, s from t order by s nulls first, id",
    "select id, f from t order by f desc nulls first, id",
    "select id, a from t order by a, id limit 3",
    "select id, a from t order by a, id limit 4 offset 3",
    "select id, a from t order by a, id limit 100 offset 11",
    "select id from t order by id limit 0",
    "select s, count(*) as n from t group by s order by n desc, s",
    "select id, a * -1 as neg from t order by neg, id",
    "select id from t order by f * 2, id",
    "select s, sum(a) from t group by s order by sum(a) desc nulls last, s",
    "select distinct s from t order by s desc",
    "select id, b from t order by b, id",
    "select id, ts from t order by ts desc, id",
]


@pytest.mark.parametrize("sql", QUERIES)
def test_query_matches_duckdb(db, duck, sql):
    check_against_duckdb(db, duck, sql)


@pytest.mark.parametrize("sql", ORDERED)
def test_ordered_query_matches_duckdb(db, duck, sql):
    check_against_duckdb(db, duck, sql, ordered=True)


def test_limit_without_order_returns_n_rows(db):
    assert db.sql("select id from t limit 5").num_rows == 5
    assert db.sql("select id from t limit 5 offset 10").num_rows == 2
