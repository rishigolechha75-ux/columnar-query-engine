# columnar-query-engine

A vectorized, columnar SQL query engine written from scratch in Python and NumPy. It parses SQL, binds and type-checks it, optimizes the logical plan (predicate pushdown, join build-side selection, column pruning, Parquet zone-map skipping) and executes it batch-at-a-time over Parquet row groups. Results are checked against DuckDB with hand-written tests, a random-query differential fuzzer, and mutation testing of the fuzzer itself.

It is benchmarked on 9,554,757 real NYC taxi trips (Jan-Mar 2024) against three baselines: its own unoptimized plans, a tuple-at-a-time (Volcano) executor running the same plans, and DuckDB.

## Key results

All numbers below come from `reports/benchmark.json` and `reports/fuzz.json` (Apple M5, 10 cores; qengine is single-threaded; median of 5 runs, 3 for unoptimized plans).

| Metric | Result |
|---|---|
| Results identical to DuckDB | all 11 benchmark queries, every configuration |
| Optimizer on vs off (geometric mean speedup, 10 queries) | 3.61x |
| Vectorized vs tuple-at-a-time executor (geomean, 11 queries, 250k-row sample) | 36.9x |
| Slowdown vs DuckDB, 1 thread (geomean) | 3.6x |
| Total time for 11 queries: qengine / DuckDB 1 thread / DuckDB 10 threads | 2,072.8 ms / 614.0 ms / 136.3 ms |
| Differential fuzzing: random queries, 4 configs each | 2,000 compared, 0 mismatches |
| Mutation testing: injected engine bugs detected by the fuzzer | 10 / 10 |

Per-query latency on the full dataset (ms, median):

| Query | qengine | qengine, optimizer off | DuckDB 1 thread | DuckDB 10 threads | Rows scanned | Row groups skipped | Columns read |
|---|---:|---:|---:|---:|---:|---:|---|
| Q1 count(*) | 16.13 | 204.94 | 1.25 | 1.21 | 9,554,757 | 0/73 | 0 of 19 |
| Q2 group by payment type | 250.75 | 411.61 | 82.93 | 16.37 | 9,554,757 | 0/73 | 3 |
| Q3 one-week time range | 91.58 | 293.57 | 9.16 | 3.89 | 917,504 | 66/73 | 3 |
| Q4 join zones, group by borough | 366.49 | 638.70 | 80.03 | 16.25 | 9,555,022 | 0/74 | 2 + 2 |
| Q5 long trips, top 10 zones | 60.20 | 670.86 | 30.94 | 10.45 | 9,555,022 | 0/74 | 2 + 2 |
| Q6 trips by hour | 213.56 | 359.24 | 115.49 | 20.70 | 9,554,757 | 0/73 | 2 |
| Q7 CASE tip buckets | 300.19 | 841.46 | 118.47 | 24.07 | 9,554,757 | 0/73 | 3 |
| Q8 two joins, borough pairs | 574.88 | 952.18 | 83.48 | 18.45 | 9,555,287 | 0/75 | 2 + 2 + 2 |
| Q9 selective filter | 70.01 | 228.81 | 38.45 | 9.72 | 9,554,757 | 0/73 | 4 |
| Q10 first week, daily, HAVING | 18.68 | 209.02 | 7.57 | 3.66 | 655,360 | 68/73 | 2 |
| Q11 comma join (WHERE equality) | 110.33 | not run (*) | 46.27 | 11.50 | 9,555,022 | 0/74 | 2 + 2 |

(*) Without the optimizer, `FROM trips t, zones z WHERE t.x = z.y` is a cross join with 2.5 billion candidate pairs; the engine refuses it. The optimizer turns the WHERE equality into a join key.

![Query latency](reports/latency.png)

Vectorized vs tuple-at-a-time execution of the same optimized plan (250,000-row uniform sample, ms):

| Query | Row engine | Vector engine | Speedup |
|---|---:|---:|---:|
| Q1 | 107.94 | 0.54 | 199.9x |
| Q2 | 191.52 | 6.68 | 28.7x |
| Q3 | 30.06 | 2.13 | 14.1x |
| Q4 | 258.22 | 10.53 | 24.5x |
| Q5 | 129.80 | 2.34 | 55.5x |
| Q6 | 236.88 | 6.78 | 34.9x |
| Q7 | 301.90 | 8.89 | 34.0x |
| Q8 | 351.70 | 16.04 | 21.9x |
| Q9 | 124.77 | 2.64 | 47.3x |
| Q10 | 29.61 | 0.86 | 34.4x |
| Q11 | 136.60 | 3.69 | 37.0x |

![Vector vs row](reports/vector_vs_row.png)

Reading the results honestly:

- **DuckDB is faster**, 3.6x on geometric mean even when limited to one thread, and much more with all cores. It is a C++ engine with its own Parquet reader, a real hash table, morsel-driven parallelism and late materialization. The point of the comparison is to bound how far a NumPy design gets, not to claim parity.
- **The optimizer's biggest wins are I/O**: Q3 and Q10 read 7 and 5 of 73 row groups thanks to zone maps on the time-sorted file, and column pruning means most queries decode 2-4 of 19 columns. Q2/Q6 gain least because they must read every row of the columns they use.
- **Q1's 199.9x** is a special case: `count(*)` reads no columns, so the vector engine only sums row-group sizes while the row engine still iterates 250,000 empty rows. The other ten queries (14.1x to 55.5x) are the representative range.

Correctness testing (`reports/fuzz.json`): 2,000 random queries (joins, LEFT JOIN, GROUP BY, HAVING, DISTINCT, ORDER BY + LIMIT, CASE, IN/BETWEEN/LIKE, NULL-heavy data) each ran on 4 configurations (vector/row x optimizer on/off) with 0 mismatches against DuckDB. To check the fuzzer is strong enough, 10 realistic bugs were injected one at a time; each was caught by at least one of 500 queries:

| Injected bug | Queries that exposed it (of 500) |
|---|---:|
| JOIN matches NULL keys | 117 |
| NULLs sort first by default | 91 |
| LEFT JOIN drops unmatched rows | 53 |
| COUNT(DISTINCT x) counts NULL | 40 |
| SUM over an all-NULL group returns 0 | 28 |
| WHERE on the right side pushed below a LEFT JOIN | 21 |
| integer `//` floors instead of truncating | 12 |
| `FALSE AND NULL` / `NULL AND TRUE` handled as two-valued | 10 |
| `x NOT IN (1, NULL)` ignores the NULL | 4 |
| zone map `>=` off by one | 1 |

The zone-map mutant is barely caught (1 of 500), so a deterministic boundary test also covers it (`tests/test_optimizer.py::test_zone_map_boundary_values_are_not_skipped`).

## Architecture

```mermaid
flowchart LR
    SQL[SQL text] --> L[lexer.py] --> P[parser.py<br/>AST]
    P --> B[planner.py<br/>bind + type-check<br/>logical plan]
    B --> O[optimizer.py<br/>fold, pushdown,<br/>build side, pruning]
    O --> V[vector/executor.py<br/>NumPy batches]
    O --> R[row/executor.py<br/>tuple-at-a-time]
    C[(catalog.py<br/>Parquet row groups<br/>+ zone maps)] --> V
    C --> R
    V --> Res[Result]
    R --> Res
```

```
Sort #3 DESC
  Project #2=z.borough, #3=count(*)
    Aggregate groups=[#0=z.borough] aggs=[#1=count(*)]
      InnerJoin on [t.pulocationid = z.locationid] (build=right)
        Scan trips AS t [tpep_pickup_datetime, trip_distance, pulocationid]
             filters=[(t.tpep_pickup_datetime >= TIMESTAMP '2024-03-01 00:00:00') AND (t.trip_distance > 5)]
        Scan zones AS z [locationid, borough]

Optimizer:
  - turned cross join into equi-join on t.pulocationid = z.locationid
  - pushed 2 predicate(s) into scan of trips AS t
  - scan of trips AS t reads 3 of 19 columns
  - scan of zones AS z reads 2 of 4 columns
```
(`EXPLAIN` output for a comma join with a WHERE clause, lightly wrapped.)

## How it works

- **Parsing**: a hand-written lexer and recursive-descent parser with standard precedence (OR < AND < NOT < comparison < additive < multiplicative < unary).
- **Binding**: names are resolved against the FROM scope, every produced column gets a unique id (`t.fare_amount`, `#3`), types are inferred, and implicit casts are inserted (int/float join keys, string literals compared with timestamps). Batches are dictionaries keyed by column id, so the optimizer can move predicates without renumbering columns.
- **Optimizer** (rule-based): constant folding and boolean simplification; predicate pushdown through inner joins, the preserved side of LEFT joins, and below aggregates for HAVING on group keys; WHERE equalities become join keys; the smaller estimated input becomes the join build side; every operator keeps only the columns needed above it.
- **Storage**: Parquet row groups are the unit of I/O. Per-row-group min/max/null-count statistics let the scan skip groups that cannot satisfy a pushed predicate. VARCHAR columns stay dictionary-encoded from Parquet, so string comparisons, LIKE, IN, joins and GROUP BY operate on integer codes and run once per distinct string rather than once per row.
- **Vectorized execution**: generators yield one batch per row group. NULLs are a validity bitmap beside each value array; AND/OR implement SQL's three-valued logic. Joins sort the build keys once and probe a whole batch with `searchsorted` + `repeat`. Aggregation densifies group keys into integer ids (an O(n) bitmap prefix sum for small integer ranges) and uses `bincount`, `add.at` and one `lexsort` for MIN/MAX.
- **Row executor**: a textbook Volcano engine (dict-per-row, hash-table join, dict-of-accumulators aggregate) over the same plans. It is the speed baseline and a second, independent implementation of the semantics.

## Supported SQL

`SELECT [DISTINCT] ... FROM t [AS a] [, u | [INNER|LEFT] JOIN u ON ...] [WHERE] [GROUP BY expr|alias|ordinal] [HAVING] [ORDER BY ... ASC|DESC NULLS FIRST|LAST] [LIMIT n] [OFFSET m]`, `EXPLAIN`, arithmetic (`+ - * / // %`, `||`), comparisons, `AND/OR/NOT`, `IS [NOT] NULL`, `[NOT] IN`, `[NOT] BETWEEN`, `[NOT] LIKE`, `CASE`, `CAST`, `COUNT/SUM/AVG/MIN/MAX` (with `DISTINCT`), `abs, round, coalesce, lower, upper, length, hour, day, month, year, dayofweek`, `TIMESTAMP '...'` literals. Semantics follow DuckDB where SQL leaves a choice (NULLS LAST by default, `/` is float division, `//` truncates, DOUBLE to BIGINT casts round half to even).

## Tech stack

Python 3.12, NumPy, PyArrow (Parquet I/O only). Tests and benchmarks: pytest, DuckDB (reference only, never used by the engine), matplotlib. GitHub Actions CI with a Docker build.

## Setup and usage

```bash
python3 -m venv .venv && source .venv/bin/activate
```
```bash
pip install -r requirements-dev.txt
```
```bash
python bench/prepare_data.py
```
```bash
python -m qengine.cli tables
```
```bash
python -m qengine.cli query "select payment_type, count(*), avg(fare_amount) from trips group by 1 order by 1"
```
```bash
python -m qengine.cli explain "select z.borough, count(*) from trips t join zones z on t.pulocationid = z.locationid group by 1"
```
```bash
python -m qengine.cli repl
```

Example session:

```
$ python -m qengine.cli query "select z.borough, count(*) as trips, round(avg(t.tip_amount), 2) as avg_tip
    from trips t join zones z on t.pulocationid = z.locationid
    where t.tpep_pickup_datetime >= timestamp '2024-03-01' group by z.borough order by trips desc"
borough       | trips   | avg_tip
--------------+---------+--------
    Manhattan | 3199017 |    2.72
       Queens |  314444 |     8.3
     Brooklyn |   43939 |    1.21
      Unknown |   11567 |    3.64
        Bronx |   11082 |    0.25
          N/A |    2081 |    6.85
          EWR |     372 |   11.28
Staten Island |     105 |    3.08
(8 rows)
time 178.5 ms | rows scanned 3,656,782 | row groups skipped 45/74
```

Python API:

```python
from qengine import Database
db = Database()
db.register_parquet("trips", "data/warehouse/trips.parquet")
res = db.sql("select count(*) from trips where trip_distance > 20")
print(res.rows(), res.stats.row_groups_skipped)
```

Tests, fuzzing and benchmarks:

```bash
python -m pytest -q
```
```bash
python bench/fuzz_report.py
```
```bash
python bench/run_benchmarks.py
```

The data preparation downloads about 160 MB; the benchmark takes under a minute on an M-series laptop. Docker: `docker build -t qengine .` then `docker run --rm -v "$PWD/data:/app/data" qengine query "select count(*) from trips"`.

## Project structure

```
qengine/
  lexer.py, parser.py, ast.py   SQL text -> syntax tree
  planner.py, expr.py, plan.py  binding, typed expressions, logical operators, EXPLAIN
  optimizer.py, zonemap.py      rewrite rules, cardinality estimates, row-group pruning
  catalog.py, types.py          Parquet / in-memory tables, Column with validity + dictionary
  vector/eval.py                vectorized expressions (three-valued logic, casts, functions)
  vector/kernels.py             factorize, group ids, join key encoding, join pair expansion
  vector/executor.py            batch operators: scan, filter, project, join, aggregate, sort, limit
  row/executor.py               tuple-at-a-time baseline
  engine.py, cli.py             Database API, CLI and REPL
  fuzz.py, difftest.py          random query generator, DuckDB comparison helpers
bench/                          data preparation, benchmark, fuzz + mutation report
tests/                          parser, semantics vs DuckDB, optimizer, kernels, errors, fuzz
reports/                        benchmark.json, fuzz.json, charts
```

## Data

NYC Taxi & Limousine Commission, [TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), yellow taxi trips January-March 2024 and the taxi zone lookup table. Published as NYC Open Data, free to use ([terms](https://opendata.cityofnewyork.us/overview/#termsofuse)). `bench/prepare_data.py` downloads it at run time; nothing is committed. 21 of 9,554,778 raw rows have pickup times outside the quarter and are dropped; the rest are sorted by pickup time and written with 131,072-row row groups.

## Limitations

- Single-threaded; no parallel scans or partitioned aggregation.
- Pipeline breakers (aggregate, sort, join build side) hold their whole input in memory; there is no spilling.
- No subqueries, CTEs, window functions, UNION, RIGHT/FULL joins, or DATE/INTERVAL/DECIMAL types (decimals are read as DOUBLE).
- Integer arithmetic wraps on overflow instead of raising; NaN join keys never match (DuckDB treats NaN = NaN).
- Cardinality estimation uses fixed selectivities plus zone maps; there are no histograms, so join ordering is left to the order written in the query (only the build side of each join is chosen).
- Zone maps only help on columns correlated with the file's sort order (pickup time here).
- Single-file Parquet tables; no partitioned datasets or predicate pushdown into the Parquet reader's page index.

## License

MIT, see [LICENSE](LICENSE).
