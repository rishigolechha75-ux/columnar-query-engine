"""Random SQL query generator for differential testing against DuckDB.

The generator produces well-typed queries over a fixed synthetic schema with
plenty of NULLs, duplicates and multi-chunk tables: projections, filters,
joins (inner/left), GROUP BY with HAVING, DISTINCT, ORDER BY + LIMIT. Each
query is run on qengine (both executors, optimizer on and off) and on DuckDB
and the results are compared as multisets (or sequences, with ORDER BY).
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass, field

from qengine.difftest import rows_equal
from qengine.engine import Database
from qengine.types import DType as D

NUM_T = ["t.id", "t.a", "t.f", "t.c"]
NUM_U = ["u.v", "u.n", "u.w"]
STR_T = ["t.s"]
STR_U = ["u.k"]


def build_fuzz_db(seed: int = 7, n_t: int = 400, n_u: int = 60) -> Database:
    """Deterministic synthetic tables sized to span several chunks."""
    rng = random.Random(seed)

    def maybe(v, p=0.15):
        return None if rng.random() < p else v

    words = ["x", "y", "z", "ab", "abc", "", "yy", "q_r", "zz%"]
    t0 = dt.datetime(2024, 1, 1)
    db = Database()
    db.register_memory("t", {
        "id": (D.INT, list(range(n_t))),
        "a": (D.INT, [maybe(rng.randint(-20, 20)) for _ in range(n_t)]),
        "c": (D.INT, [maybe(rng.randint(0, 5)) for _ in range(n_t)]),
        "f": (D.FLOAT, [maybe(round(rng.uniform(-50, 50), rng.choice([0, 1, 2]))) for _ in range(n_t)]),
        "s": (D.STR, [maybe(rng.choice(words)) for _ in range(n_t)]),
        "b": (D.BOOL, [maybe(rng.random() < 0.5) for _ in range(n_t)]),
        "ts": (D.TS, [maybe(t0 + dt.timedelta(minutes=rng.randint(0, 60 * 24 * 10))) for _ in range(n_t)]),
    }, chunk_size=64)
    db.register_memory("u", {
        "k": (D.STR, [maybe(rng.choice(words), 0.1) for _ in range(n_u)]),
        "v": (D.INT, [rng.randint(0, 100) for _ in range(n_u)]),
        "n": (D.INT, [maybe(rng.randint(-20, 20), 0.1) for _ in range(n_u)]),
        "w": (D.FLOAT, [maybe(round(rng.uniform(0, 10), 1)) for _ in range(n_u)]),
    }, chunk_size=16)
    return db


def column_domains(db: Database) -> dict:
    """Distinct non-null values per numeric column, keyed like "t.a".

    Literals drawn from real data hit boundary cases (a literal equal to a
    chunk's min or max) that uniformly random literals almost never produce.
    """
    out = {}
    for alias in ("t", "u"):
        t = db.tables[alias]
        for c, d in t.schema.items():
            if d not in (D.INT, D.FLOAT):
                continue
            vals = set()
            for i in range(len(t.row_groups)):
                vals.update(v for v in t.read(i, [c])[c].to_pylist() if v is not None)
            out[f"{alias}.{c}"] = sorted(vals)
    return out


class QueryGen:
    def __init__(self, rng: random.Random, domains: dict = None):
        self.r = rng
        self.num_cols = NUM_T
        self.str_cols = STR_T
        self.domains = domains or {}

    def lit_for(self, expr: str) -> str:
        """A literal for comparing against expr; half the time a real value of that column."""
        dom = self.domains.get(expr)
        if dom and self.r.random() < 0.5:
            v = self.r.choice(dom)
            return repr(v) if isinstance(v, float) else str(v)
        return self.num_lit()

    # -- leaves ----------------------------------------------------------
    def int_lit(self):
        return str(self.r.randint(-10, 30))

    def num_lit(self):
        return self.int_lit() if self.r.random() < 0.7 else f"{self.r.uniform(-20, 20):.2f}"

    def str_lit(self):
        return "'" + self.r.choice(["x", "y", "z", "ab", "abc", "", "yy", "w"]) + "'"

    # -- expressions -----------------------------------------------------
    def num(self, depth=0) -> str:
        r = self.r.random()
        if depth >= 2 or r < 0.45:
            return self.r.choice(self.num_cols) if self.r.random() < 0.8 else self.num_lit()
        if r < 0.70:
            return f"({self.num(depth + 1)} {self.r.choice(['+', '-', '*'])} {self.num(depth + 1)})"
        if r < 0.76:
            return f"abs({self.num(depth + 1)})"
        if r < 0.82:
            return f"coalesce({self.num(depth + 1)}, {self.num_lit()})"
        if r < 0.88:
            return f"(case when {self.pred(depth + 1)} then {self.num(depth + 1)} else {self.num(depth + 1)} end)"
        if r < 0.94:
            col = self.r.choice([c for c in self.num_cols if c in ("t.id", "t.a", "t.c", "u.v", "u.n")])
            return f"({col} {self.r.choice(['//', '%'])} {self.r.choice(['3', '-4', '7'])})"
        return f"({self.num(depth + 1)} / {self.r.choice(['2', '4.0', '-8'])})"

    def pred(self, depth=0) -> str:
        r = self.r.random()
        if depth >= 2 or r < 0.55:
            k = self.r.random()
            if k < 0.40:
                lhs = self.num(depth + 1)
                return f"{lhs} {self.r.choice(['=', '<>', '<', '<=', '>', '>='])} {self.lit_for(lhs)}"
            if k < 0.50:
                return f"{self.r.choice(self.str_cols)} {self.r.choice(['=', '<>', '<', '>='])} {self.str_lit()}"
            if k < 0.60:
                col = self.r.choice(self.num_cols + self.str_cols)
                return f"{col} is {'not ' if self.r.random() < 0.5 else ''}null"
            if k < 0.70:
                items = ", ".join(self.int_lit() for _ in range(self.r.randint(1, 4)))
                if self.r.random() < 0.15:
                    items += ", null"
                return f"{self.r.choice(self.num_cols)} {'not ' if self.r.random() < 0.3 else ''}in ({items})"
            if k < 0.80:
                lo = self.r.randint(-20, 10)
                return f"{self.r.choice(self.num_cols)} {'not ' if self.r.random() < 0.3 else ''}between {lo} and {lo + self.r.randint(0, 25)}"
            if k < 0.88:
                pat = self.r.choice(["x%", "%b%", "_", "a_c", "%", "y%y", "zz%"])
                return f"{self.r.choice(self.str_cols)} {'not ' if self.r.random() < 0.3 else ''}like '{pat}'"
            if k < 0.94:
                return "t.b" if self.r.random() < 0.5 else "not t.b"
            day = self.r.randint(1, 10)
            return f"t.ts {self.r.choice(['<', '>='])} timestamp '2024-01-{day:02d} 12:00:00'"
        if r < 0.70:
            return f"not ({self.pred(depth + 1)})"
        return f"({self.pred(depth + 1)} {self.r.choice(['and', 'or'])} {self.pred(depth + 1)})"

    def agg(self) -> str:
        k = self.r.random()
        if k < 0.15:
            return "count(*)"
        if k < 0.25:
            return f"count(distinct {self.r.choice(self.num_cols + self.str_cols)})"
        if k < 0.35:
            return f"{self.r.choice(['min', 'max'])}({self.r.choice(self.str_cols)})"
        fn = self.r.choice(["count", "sum", "avg", "min", "max"])
        return f"{fn}({self.num(1)})"

    # -- whole queries ---------------------------------------------------
    def query(self) -> str:
        join = ""
        self.num_cols, self.str_cols = list(NUM_T), list(STR_T)
        if self.r.random() < 0.4:
            kind = self.r.choice(["join", "left join"])
            cond = self.r.choice(["t.s = u.k", "t.a = u.n", "t.c = u.n and t.s = u.k"])
            if self.r.random() < 0.2:
                cond += f" and u.v > {self.r.randint(0, 80)}"
            join = f" {kind} u on {cond}"
            self.num_cols += NUM_U
            self.str_cols += STR_U
        where = f" where {self.pred()}" if self.r.random() < 0.8 else ""
        shape = self.r.random()
        if shape < 0.35:
            cols = [self.num() if self.r.random() < 0.8 else self.r.choice(self.str_cols)
                    for _ in range(self.r.randint(1, 3))]
            distinct = "distinct " if self.r.random() < 0.15 else ""
            sql = f"select {distinct}{', '.join(cols)} from t{join}{where}"
            if self.r.random() < 0.4:
                order = ", ".join(f"{i + 1}{self.r.choice(['', ' desc'])}" for i in range(len(cols)))
                sql += f" order by {order}"
                if not distinct:
                    sql += f" limit {self.r.randint(0, 30)}"
            return sql
        if shape < 0.85:
            groups = [self.r.choice(self.str_cols + self.num_cols + ["t.b", "t.c % 2"])
                      for _ in range(self.r.randint(1, 2))]
            groups = list(dict.fromkeys(groups))
            aggs = [self.agg() for _ in range(self.r.randint(1, 3))]
            sql = f"select {', '.join(groups + aggs)} from t{join}{where} group by {', '.join(groups)}"
            if self.r.random() < 0.3:
                sql += f" having count(*) > {self.r.randint(0, 4)}"
            if self.r.random() < 0.3:
                n = len(groups) + len(aggs)
                sql += " order by " + ", ".join(str(i + 1) for i in range(n)) + f" limit {self.r.randint(1, 20)}"
            return sql
        aggs = [self.agg() for _ in range(self.r.randint(1, 4))]
        return f"select {', '.join(aggs)} from t{join}{where}"


@dataclass
class FuzzReport:
    queries: int = 0
    skipped_reference_error: int = 0
    compared: int = 0
    mismatches: dict = field(default_factory=dict)  # config -> count
    failures: list = field(default_factory=list)  # first few failing (config, sql, msg)


CONFIGS = [("vector", True), ("vector", False), ("row", True), ("row", False)]


def run_fuzz(n_queries: int, seed: int, db: Database, duck, configs=CONFIGS, max_failures: int = 20) -> FuzzReport:
    gen = QueryGen(random.Random(seed), column_domains(db))
    rep = FuzzReport(mismatches={f"{e}{'' if o else '-noopt'}": 0 for e, o in configs})
    for _ in range(n_queries):
        sql = gen.query()
        rep.queries += 1
        try:
            want = duck.execute(sql).fetchall()
        except Exception:
            rep.skipped_reference_error += 1
            continue
        rep.compared += 1
        ordered = " order by " in sql
        for eng, opt in configs:
            key = f"{eng}{'' if opt else '-noopt'}"
            try:
                got = db.sql(sql, engine=eng, optimize_plan=opt).rows()
                ok, msg = rows_equal(got, want, ordered)
            except Exception as exc:  # engine crash counts as a mismatch
                ok, msg = False, f"{type(exc).__name__}: {exc}"
            if not ok:
                rep.mismatches[key] += 1
                if len(rep.failures) < max_failures:
                    rep.failures.append({"config": key, "sql": sql, "error": msg})
    return rep
