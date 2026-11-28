"""Public entry point: register tables, run SQL, get results."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from qengine.catalog import MemoryTable, ParquetTable, Table, micros_to_ts
from qengine.optimizer import optimize
from qengine.parser import parse
from qengine.plan import LogicalPlan, explain
from qengine.planner import Planner
from qengine.row.executor import RowExecutor
from qengine.stats import ExecStats
from qengine.types import Column, DType
from qengine.vector.executor import collect


@dataclass
class Result:
    names: list
    dtypes: list
    columns: list  # list of Column
    stats: ExecStats = field(default_factory=ExecStats)
    timings: dict = field(default_factory=dict)  # seconds per phase
    plan_text: str = ""

    @property
    def num_rows(self) -> int:
        return len(self.columns[0]) if self.columns else 0

    def rows(self) -> list:
        """Rows as tuples of Python values (timestamps as datetime)."""
        cols = []
        for c, dt in zip(self.columns, self.dtypes):
            vals = c.to_pylist()
            if dt == DType.TS:
                vals = [None if v is None else micros_to_ts(v) for v in vals]
            cols.append(vals)
        return list(zip(*cols)) if cols else []

    def format(self, max_rows: int = 40) -> str:
        """Render as an aligned text table."""
        rows = self.rows()
        shown = rows[:max_rows]

        def fmt(v):
            if v is None:
                return "NULL"
            if isinstance(v, float):
                return f"{v:.6g}" if abs(v) >= 1e6 or (v != 0 and abs(v) < 1e-3) else f"{v:,.4f}".rstrip("0").rstrip(".")
            return str(v)

        table = [list(self.names)] + [[fmt(v) for v in r] for r in shown]
        widths = [max(len(r[i]) for r in table) for i in range(len(self.names))]
        lines = [" | ".join(h.ljust(w) for h, w in zip(table[0], widths)),
                 "-+-".join("-" * w for w in widths)]
        lines += [" | ".join(v.rjust(w) for v, w in zip(r, widths)) for r in table[1:]]
        if len(rows) > max_rows:
            lines.append(f"... {len(rows) - max_rows} more rows")
        lines.append(f"({len(rows)} row{'s' if len(rows) != 1 else ''})")
        return "\n".join(lines)


class Database:
    """A catalog of named tables plus the query pipeline."""

    def __init__(self):
        self.tables: dict = {}

    def register(self, table: Table) -> None:
        self.tables[table.name.lower()] = table

    def register_parquet(self, name: str, path: str) -> Table:
        t = ParquetTable(name.lower(), path)
        self.register(t)
        return t

    def register_memory(self, name: str, data: dict, chunk_size: int = 1024) -> Table:
        t = MemoryTable(name.lower(), data, chunk_size)
        self.register(t)
        return t

    def plan(self, sql: str, optimize_plan: bool = True) -> tuple:
        """Parse, bind and (optionally) optimize. Returns (is_explain, LogicalPlan)."""
        is_explain, sel = parse(sql)
        lp = Planner(self.tables).plan(sel)
        if optimize_plan:
            lp = optimize(lp)
        return is_explain, lp

    def explain(self, sql: str, optimize_plan: bool = True) -> str:
        _, lp = self.plan(sql, optimize_plan)
        return render_explain(lp)

    def sql(self, sql: str, engine: str = "vector", optimize_plan: bool = True) -> Result:
        """Run a query. ``engine`` is "vector" (default) or "row" (baseline)."""
        t0 = time.perf_counter()
        is_explain, lp = self.plan(sql, optimize_plan)
        t1 = time.perf_counter()
        if is_explain:
            text = render_explain(lp)
            col = Column(DType.STR, __import__("numpy").array(text.split("\n"), dtype=object))
            return Result(["plan"], [DType.STR], [col], plan_text=text)
        stats = ExecStats()
        if engine == "vector":
            batch = collect(lp.root, stats)
            schema = dict(lp.root.schema())
            cols = [batch.cols[cid] for cid in lp.output_ids]
            dtypes = [schema[cid] if schema[cid] != DType.NULL else DType.INT for cid in lp.output_ids]
        elif engine == "row":
            schema = dict(lp.root.schema())
            rows = list(RowExecutor(stats).run(lp.root))
            dtypes = [schema[cid] if schema[cid] != DType.NULL else DType.INT for cid in lp.output_ids]
            cols = [Column.from_pylist(dt, [r[cid] for r in rows]) for cid, dt in zip(lp.output_ids, dtypes)]
        else:
            raise ValueError(f"unknown engine {engine!r}")
        t2 = time.perf_counter()
        return Result(lp.output_names, dtypes, cols, stats,
                      {"plan": t1 - t0, "execute": t2 - t1, "total": t2 - t0})


def render_explain(lp: LogicalPlan) -> str:
    text = explain(lp.root)
    if lp.notes:
        text += "\n\nOptimizer:\n" + "\n".join(f"  - {n}" for n in lp.notes)
    return text
