"""Differential fuzzing against DuckDB (a quick slice; bench/fuzz.py runs more)."""

import duckdb
import pytest

from qengine.difftest import register_in_duckdb
from qengine.fuzz import build_fuzz_db, run_fuzz


@pytest.fixture(scope="module")
def fuzz_env():
    db = build_fuzz_db()
    con = duckdb.connect()
    register_in_duckdb(con, db)
    return db, con


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_queries_match_duckdb(fuzz_env, seed):
    db, con = fuzz_env
    rep = run_fuzz(80, seed, db, con)
    assert rep.compared >= 60
    assert sum(rep.mismatches.values()) == 0, rep.failures[:3]
