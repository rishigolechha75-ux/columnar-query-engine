"""Benchmark qengine on the NYC taxi warehouse and save reports/benchmark.json + charts.

Configurations (all single process):
  vector        qengine vectorized engine, optimizer on
  vector_noopt  qengine vectorized engine, optimizer off (no pushdown, pruning, zone maps)
  duckdb_1t     DuckDB with threads=1 (reference industrial engine)
  duckdb_mt     DuckDB with default threads
  row / vector  on a 250k-row sample: tuple-at-a-time vs vectorized execution

Every qengine result is compared with DuckDB's; a mismatch is recorded, not hidden.

Run:  python bench/prepare_data.py && python bench/run_benchmarks.py
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time

import duckdb
import numpy as np
import pyarrow

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from queries import NEEDS_OPTIMIZER, QUERIES  # noqa: E402

from qengine.engine import Database  # noqa: E402
from qengine.difftest import rows_equal  # noqa: E402
from qengine.plan import Scan  # noqa: E402

WH = os.path.join("data", "warehouse")
REPORTS = "reports"


def timed(fn, runs: int, warmup: int = 1) -> dict:
    for _ in range(warmup):
        fn()
    ts = []
    out = None
    for _ in range(runs):
        t = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t)
    return {"median_ms": round(statistics.median(ts) * 1000, 2), "min_ms": round(min(ts) * 1000, 2),
            "runs": runs, "last": out}


def scans(node):
    out = [node] if isinstance(node, Scan) else []
    for k in node.children():
        out += scans(k)
    return out


def open_db(sample: bool) -> Database:
    db = Database()
    db.register_parquet("trips", os.path.join(WH, "trips_sample.parquet" if sample else "trips.parquet"))
    db.register_parquet("zones", os.path.join(WH, "zones.parquet"))
    return db


def duck_con(db: Database, threads):
    con = duckdb.connect()
    if threads:
        con.execute(f"SET threads={threads}")
    for name, t in db.tables.items():
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{t.path}')")
    return con


def main() -> None:
    os.makedirs(REPORTS, exist_ok=True)
    runs = int(os.environ.get("BENCH_RUNS", "5"))
    db = open_db(sample=False)
    d1, dmt = duck_con(db, 1), duck_con(db, None)
    trips = db.tables["trips"]
    report = {
        "dataset": {
            "source": "NYC TLC Yellow Taxi Trip Records, Jan-Mar 2024 (NYC Open Data)",
            "trips_rows": trips.num_rows, "trips_row_groups": len(trips.row_groups),
            "trips_columns": len(trips.schema), "zones_rows": db.tables["zones"].num_rows,
        },
        "machine": {"platform": platform.platform(), "machine": platform.machine(),
                    "cpu_count": os.cpu_count(), "python": platform.python_version(),
                    "numpy": np.__version__, "pyarrow": pyarrow.__version__, "duckdb": duckdb.__version__},
        "runs_per_config": runs,
        "queries": {},
    }
    for name, sql in QUERIES.items():
        print(f"[full] {name}", flush=True)
        want = d1.execute(sql).fetchall()
        ordered = "order by" in sql.lower()
        entry = {"sql": " ".join(sql.split())}
        _, lp = db.plan(sql)
        entry["columns_read"] = {s.alias: len(s.columns) for s in scans(lp.root)}
        r = timed(lambda: db.sql(sql), runs)
        res = r.pop("last")
        entry["vector"] = {**r, "rows_scanned": res.stats.rows_scanned,
                           "row_groups_skipped": res.stats.row_groups_skipped,
                           "row_groups_total": res.stats.row_groups_total,
                           "matches_duckdb": rows_equal(res.rows(), want, ordered)[0]}
        if name in NEEDS_OPTIMIZER:
            entry["vector_noopt"] = {"skipped": "unoptimized plan is a 2.5-billion-pair cross join"}
        else:
            r = timed(lambda: db.sql(sql, optimize_plan=False), max(1, runs // 2 + 1), warmup=0)
            res = r.pop("last")
            entry["vector_noopt"] = {**r, "rows_scanned": res.stats.rows_scanned,
                                     "row_groups_skipped": res.stats.row_groups_skipped,
                                     "matches_duckdb": rows_equal(res.rows(), want, ordered)[0]}
        for key, con in (("duckdb_1t", d1), ("duckdb_mt", dmt)):
            r = timed(lambda: con.execute(sql).fetchall(), runs)
            r.pop("last")
            entry[key] = r
        report["queries"][name] = entry

    # Row engine vs vector engine on the sample.
    sdb = open_db(sample=True)
    sd = duck_con(sdb, 1)
    report["sample"] = {"trips_rows": sdb.tables["trips"].num_rows, "queries": {}}
    for name, sql in QUERIES.items():
        print(f"[sample] {name}", flush=True)
        want = sd.execute(sql).fetchall()
        ordered = "order by" in sql.lower()
        rv = timed(lambda: sdb.sql(sql), runs)
        vres = rv.pop("last")
        rr = timed(lambda: sdb.sql(sql, engine="row"), 1, warmup=0)
        rres = rr.pop("last")
        report["sample"]["queries"][name] = {
            "vector": {**rv, "matches_duckdb": rows_equal(vres.rows(), want, ordered)[0]},
            "row": {**rr, "matches_duckdb": rows_equal(rres.rows(), want, ordered)[0]},
            "speedup": round(rr["median_ms"] / rv["median_ms"], 1),
        }

    q = report["queries"]
    report["summary"] = {
        "all_results_match_duckdb": all(e["vector"]["matches_duckdb"] for e in q.values())
        and all(e["vector_noopt"].get("matches_duckdb", True) for e in q.values())
        and all(e["row"]["matches_duckdb"] and e["vector"]["matches_duckdb"]
                for e in report["sample"]["queries"].values()),
        "vector_total_ms": round(sum(e["vector"]["median_ms"] for e in q.values()), 1),
        "duckdb_1t_total_ms": round(sum(e["duckdb_1t"]["median_ms"] for e in q.values()), 1),
        "duckdb_mt_total_ms": round(sum(e["duckdb_mt"]["median_ms"] for e in q.values()), 1),
        "optimizer_speedup_geomean": round(float(np.exp(np.mean([
            np.log(e["vector_noopt"]["median_ms"] / e["vector"]["median_ms"])
            for e in q.values() if "median_ms" in e["vector_noopt"]]))), 2),
        "vector_vs_row_speedup_geomean": round(float(np.exp(np.mean([
            np.log(e["speedup"]) for e in report["sample"]["queries"].values()]))), 1),
        "slowdown_vs_duckdb_1t_geomean": round(float(np.exp(np.mean([
            np.log(e["vector"]["median_ms"] / e["duckdb_1t"]["median_ms"]) for e in q.values()]))), 1),
    }
    with open(os.path.join(REPORTS, "benchmark.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report["summary"], indent=2))
    make_charts(report)


def make_charts(report: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, aqua = "#2a78d6", "#eb6834", "#1baf7a"
    ink, ink2, surface, grid = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": grid, "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink2, "text.color": ink})

    q = report["queries"]
    names = list(q)
    short = [n.split("_")[0] for n in names]
    series = [("qengine, optimizer off", "vector_noopt", orange),
              ("qengine, optimizer on", "vector", blue),
              ("DuckDB, 1 thread", "duckdb_1t", aqua)]
    fig, ax = plt.subplots(figsize=(10, 4.6), facecolor=surface)
    ax.set_facecolor(surface)
    w = 0.26
    x = np.arange(len(names))
    for i, (label, key, color) in enumerate(series):
        vals = [q[n][key].get("median_ms", np.nan) for n in names]
        ax.bar(x + (i - 1) * w, vals, w - 0.03, color=color, label=label, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(top=ax.get_ylim()[1] * 6)
    ax.set_xticks(x, short)
    ax.set_ylabel("median latency (ms, log scale)")
    ax.set_title(f"Query latency on {report['dataset']['trips_rows']:,} NYC taxi trips",
                 loc="left", fontsize=12, color=ink)
    ax.grid(axis="y", color=grid, zorder=0, linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.0))
    ax.text(x[-1] - w, 1.2 * q[names[-1]]["vector"]["median_ms"], "no-opt\nskipped", ha="center",
            va="bottom", fontsize=8, color=ink2)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS, "latency.png"), dpi=150)
    plt.close(fig)

    s = report["sample"]["queries"]
    fig, ax = plt.subplots(figsize=(10, 3.8), facecolor=surface)
    ax.set_facecolor(surface)
    sp = [s[n]["speedup"] for n in names]
    ax.bar(x, sp, 0.6, color=blue, zorder=3)
    for xi, v in zip(x, sp):
        ax.text(xi, v * 1.05, f"{v:g}x", ha="center", va="bottom", fontsize=8, color=ink2)
    ax.set_yscale("log")
    ticks = [t for t in (5, 10, 20, 50, 100, 200, 500, 1000) if min(sp) / 2 <= t <= max(sp) * 2]
    ax.set_yticks(ticks, [f"{t}x" for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(min(sp) / 1.6, max(sp) * 1.6)
    ax.set_xticks(x, short)
    ax.set_ylabel("row time / vector time (log)")
    ax.set_title(f"Vectorized vs tuple-at-a-time execution ({report['sample']['trips_rows']:,}-row sample)",
                 loc="left", fontsize=12, color=ink)
    ax.grid(axis="y", color=grid, zorder=0, linewidth=0.8)
    for sname in ("top", "right"):
        ax.spines[sname].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS, "vector_vs_row.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    if "--charts-only" in sys.argv:
        with open(os.path.join(REPORTS, "benchmark.json")) as f:
            make_charts(json.load(f))
    else:
        main()
