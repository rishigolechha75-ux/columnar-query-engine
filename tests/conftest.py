import datetime as dt
import random

import duckdb
import pytest

from qengine import Database
from qengine.difftest import register_in_duckdb, rows_equal
from qengine.types import DType as D


def make_db(chunk_size=4):
    """Small tables with NULLs, duplicates, strings and timestamps."""
    db = Database()
    db.register_memory("t", {
        "id": (D.INT, list(range(1, 13))),
        "a": (D.INT, [1, 2, None, 4, 5, 2, -3, 0, None, 7, 2, 10]),
        "f": (D.FLOAT, [1.5, None, 2.5, 3.0, -1.0, 0.5, 2.25, None, 0.0, -2.5, 1e6, 3.5]),
        "s": (D.STR, ["x", "y", "x", None, "z", "y", "abc", "", "x", None, "yy", "z"]),
        "b": (D.BOOL, [True, False, None, True, True, False, None, False, True, True, False, None]),
        "ts": (D.TS, [dt.datetime(2024, 1, 1, h, 30) if h is not None else None
                      for h in [0, 5, 13, None, 23, 7, 7, 12, 1, 2, 3, None]]),
    }, chunk_size=chunk_size)
    db.register_memory("u", {
        "k": (D.STR, ["x", "y", "w", "x", None]),
        "v": (D.INT, [10, 20, 30, 40, 50]),
        "n": (D.INT, [1, 2, 3, None, 5]),
    }, chunk_size=2)
    db.register_memory("empty", {"e": (D.INT, []), "g": (D.STR, [])})
    return db


@pytest.fixture(scope="session")
def db():
    return make_db()


@pytest.fixture(scope="session")
def duck(db):
    con = duckdb.connect()
    register_in_duckdb(con, db)
    return con


def check_against_duckdb(db, duck, sql, ordered=None, engines=("vector", "row")):
    """Run sql on both qengine executors and DuckDB; assert identical results."""
    if ordered is None:
        ordered = "order by" in sql.lower()
    want = duck.execute(sql).fetchall()
    for eng in engines:
        got = db.sql(sql, engine=eng).rows()
        ok, msg = rows_equal(got, want, ordered)
        assert ok, f"[{eng}] {sql}\n{msg}\n got={got}\nwant={want}"
        got_unopt = db.sql(sql, engine=eng, optimize_plan=False).rows()
        ok, msg = rows_equal(got_unopt, want, ordered)
        assert ok, f"[{eng}, unoptimized] {sql}\n{msg}"
