"""Command-line interface.

    python -m qengine.cli query "SELECT ..."          # run against data/warehouse
    python -m qengine.cli explain "SELECT ..."
    python -m qengine.cli repl
    python -m qengine.cli query --table t=path.parquet "SELECT count(*) FROM t"
"""

from __future__ import annotations

import argparse
import os
import sys

from qengine.engine import Database
from qengine.lexer import SQLSyntaxError
from qengine.planner import BindError
from qengine.vector.eval import ExecError

DEFAULT_WAREHOUSE = os.path.join("data", "warehouse")


def open_database(table_args: list, warehouse: str) -> Database:
    db = Database()
    if os.path.isdir(warehouse):
        for f in sorted(os.listdir(warehouse)):
            if f.endswith(".parquet"):
                db.register_parquet(f[: -len(".parquet")], os.path.join(warehouse, f))
    for spec in table_args or []:
        name, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--table expects name=path, got {spec!r}")
        db.register_parquet(name, path)
    return db


def run_one(db: Database, sql: str, engine: str, optimize_plan: bool, show_stats: bool) -> None:
    res = db.sql(sql, engine=engine, optimize_plan=optimize_plan)
    if res.plan_text:
        print(res.plan_text)
        return
    print(res.format())
    if show_stats:
        s = res.stats
        print(f"time {res.timings['total'] * 1000:.1f} ms | rows scanned {s.rows_scanned:,} | "
              f"row groups skipped {s.row_groups_skipped}/{s.row_groups_total}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="qengine", description="Vectorized columnar SQL engine")
    ap.add_argument("--warehouse", default=DEFAULT_WAREHOUSE, help="directory of .parquet tables")
    ap.add_argument("--table", action="append", help="register a table: name=path.parquet")
    ap.add_argument("--engine", choices=["vector", "row"], default="vector")
    ap.add_argument("--no-optimize", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("query")
    q.add_argument("sql")
    e = sub.add_parser("explain")
    e.add_argument("sql")
    sub.add_parser("tables")
    sub.add_parser("repl")
    args = ap.parse_args(argv)
    db = open_database(args.table, args.warehouse)
    opt = not args.no_optimize
    try:
        if args.cmd == "query":
            run_one(db, args.sql, args.engine, opt, True)
        elif args.cmd == "explain":
            print(db.explain(args.sql, opt))
        elif args.cmd == "tables":
            for name, t in db.tables.items():
                cols = ", ".join(f"{c} {d.value}" for c, d in t.schema.items())
                print(f"{name} ({t.num_rows:,} rows, {len(t.row_groups)} row groups): {cols}")
        else:
            print("qengine REPL. End statements with ';'. Ctrl-D to quit.")
            buf = []
            while True:
                try:
                    line = input("sql> " if not buf else "...> ")
                except EOFError:
                    print()
                    return 0
                buf.append(line)
                if line.rstrip().endswith(";"):
                    try:
                        run_one(db, "\n".join(buf), args.engine, opt, True)
                    except (SQLSyntaxError, BindError, ExecError) as exc:
                        print(f"error: {exc}")
                    buf = []
    except (SQLSyntaxError, BindError, ExecError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
