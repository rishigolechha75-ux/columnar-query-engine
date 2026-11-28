# Walkthrough: how this query engine works

This document is a study guide. Read it top to bottom once, then use the file tour while reading the code. Every number quoted here is from `reports/benchmark.json` or `reports/fuzz.json`.

## 1. The problem and why it matters

Analytical databases (DuckDB, ClickHouse, Snowflake, BigQuery, Spark SQL, Polars) all solve the same problem: answer SQL questions over large tables quickly. Under the product names they share a small set of ideas:

1. **Columnar storage.** Store each column contiguously so a query touching 3 of 19 columns reads about 3/19 of the data.
2. **Vectorized execution.** Process thousands of values per operator call instead of one row at a time, so interpreter overhead is paid per batch and the CPU runs tight loops.
3. **A query optimizer.** Rewrite the plan before running it: filter early, read only needed columns, skip blocks using statistics, put the small table on the build side of a join.
4. **Correctness under NULLs.** SQL's three-valued logic is where most engine bugs live.

This project implements each of those from scratch, small enough to read in an afternoon, and measures each one: optimizer on vs off (3.61x geomean), vectorized vs tuple-at-a-time (36.9x geomean), and distance to a production engine (3.6x slower than single-threaded DuckDB).

## 2. Architecture and data flow

```
"SELECT ..."  ->  lexer.tokenize      list[Token]
              ->  parser.parse        ast.Select           (syntax only, no names resolved)
              ->  Planner.plan        LogicalPlan          (names bound, types checked, operators stacked)
              ->  optimizer.optimize  LogicalPlan          (rewritten, with notes for EXPLAIN)
              ->  vector.executor     Iterator[Batch]      (or row.executor: Iterator[dict])
              ->  Result              names, types, Columns, ExecStats, timings
```

The logical plan is a tree of operators: `Scan`, `Filter`, `Project`, `Join`, `Aggregate`, `Sort`, `Limit`. The planner stacks them in SQL's logical order of evaluation, which is not the written order:

```
FROM / JOIN  ->  WHERE  ->  GROUP BY + aggregates  ->  HAVING  ->  SELECT  ->  DISTINCT  ->  ORDER BY  ->  LIMIT
```

That is why `WHERE` cannot reference a `SELECT` alias but `ORDER BY` can.

A key representation choice: every column flowing through the plan has a **unique id** (`t.fare_amount` for a scanned column, `#3` for a computed one), and a batch is a `dict[id -> Column]`. Expressions reference ids, not positions, so when the optimizer moves a predicate from above a join into a scan, nothing needs renumbering. Apache DataFusion uses qualified column names for the same reason.

A `Column` is `values` (NumPy array) + `valid` (boolean mask, or `None` when nothing is NULL) + optional `dictionary` (for strings). NULL slots hold a placeholder (0, "", False) so NumPy kernels never see Python `None`.

## 3. File-by-file tour

**`qengine/lexer.py`**: turns text into tokens. Keywords are upper-cased, identifiers lower-cased unless "double-quoted", `''` escapes a quote inside a string, `--` starts a comment. Errors carry the character offset.

**`qengine/ast.py`**: frozen dataclasses for the syntax tree. "Frozen" makes nodes hashable and comparable by structure, which the planner uses to recognise that `hour(ts)` in `SELECT` is the same expression as `hour(ts)` in `GROUP BY`.

**`qengine/parser.py`**: recursive descent. One method per precedence level (`parse_or` calls `parse_and` calls `parse_not` ...), so precedence falls out of the call structure. `CASE x WHEN 1` is desugared into `CASE WHEN x = 1`; `-5` is folded into a literal.

**`qengine/types.py`**: `DType` (BIGINT, DOUBLE, BOOLEAN, VARCHAR, TIMESTAMP as int64 microseconds) and `Column`. `Column.concat` and `unify_dictionaries` merge dictionary-encoded columns whose dictionaries differ (every Parquet row group has its own dictionary).

**`qengine/expr.py`**: typed, bound expressions (`ColRef`, `Const`, `Arith`, `Compare`, `Logic`, `CaseE`, `AggCall`, ...). Helpers: `transform` (rewrite a tree), `columns_used`, `conjuncts` (split `a AND b AND c` into a list) and `make_and`.

**`qengine/planner.py`**: the binder. It resolves names (with "ambiguous column" and "unknown column" errors), type-checks (`'abc' + 1` fails, a timestamp compared with a string literal parses the literal), and handles aggregation: it collects every distinct aggregate call, replaces it with a reference to the Aggregate operator's output, and replaces GROUP BY expressions the same way. Any column left over after that is the classic error "must appear in GROUP BY". `build_join` splits an ON clause into equi-join keys (`left_expr = right_expr`) and a residual predicate.

**`qengine/plan.py`**: operator dataclasses, each with `schema()` and `label()`, plus `explain()`.

**`qengine/optimizer.py`**: four rules, described in section 4.

**`qengine/zonemap.py`**: `may_match(predicate, row_group_stats)` answers "could any row in this row group make the predicate TRUE?" It must never answer No wrongly, so any shape it does not understand returns True.

**`qengine/catalog.py`**: `ParquetTable` reads row-group statistics from the Parquet footer and reads VARCHAR columns with `read_dictionary`, so strings arrive as integer codes plus a dictionary instead of millions of Python string objects. `MemoryTable` (for tests) splits data into chunks and computes the same statistics.

**`qengine/vector/eval.py`**: evaluates an expression over a batch. Look at the `Logic` branch: AND is TRUE where every input is valid and true, FALSE where any input is valid and false, NULL otherwise. The dictionary fast paths are in `Compare`, `InListE`, `LikeE`, `lower/upper/length` and `_case_str`: they compute the answer once per distinct string and gather it by code.

**`qengine/vector/kernels.py`**: the core algorithms.
- `factorize`: value -> dense integer code in sorted order, NULL gets the last code. For integers in a small range it uses a presence bitmap and prefix sum (O(n), no sort); otherwise `np.unique`.
- `group_ids`: combines several factorized key columns into one group id per row, re-densifying after each column so the composite never overflows.
- `JoinKeyEncoder` + `join_pairs`: the join. Build keys are encoded as positions in their sorted distinct values; the probe side is encoded with binary search (unknown or NULL keys get -1). `join_pairs` sorts build codes once, finds each probe row's run `[lo, hi)` with `searchsorted`, and expands all runs with `np.repeat`, so a 131,072-row probe batch is joined with no Python loop.

**`qengine/vector/executor.py`**: each operator is a generator. Scan yields one batch per row group (after zone-map checks and scan filters). Filter and Project stream. Join collects its right (build) side, then streams the left. Aggregate and Sort consume their entire input. Limit stops pulling once it has enough rows, so `LIMIT 5` without ORDER BY reads one row group.

**`qengine/row/executor.py`**: the baseline: rows are dicts, the join is a Python dict hash table, the aggregate a dict of accumulators. It shares only the plan and the zone-map logic with the vector engine, so it doubles as an independent re-implementation of the semantics.

**`qengine/engine.py`, `qengine/cli.py`**: the `Database` facade (`register_parquet`, `sql`, `explain`) and the CLI/REPL.

**`qengine/fuzz.py`, `qengine/difftest.py`**: random query generation and DuckDB comparison (multiset comparison with float tolerance unless the query has ORDER BY).

**`bench/`**: `prepare_data.py` (download and sort the taxi data), `queries.py`, `run_benchmarks.py`, `fuzz_report.py` (fuzz + mutation testing).

## 4. Key design decisions and trade-offs

**Vectorized (batch) execution over NumPy, rather than tuple-at-a-time or code generation.** Three execution models exist: Volcano (one row per `next()` call; simple, slow in an interpreter), vectorized (MonetDB/X100, DuckDB, ClickHouse: a batch per call), and compiled (HyPer, Umbra: generate machine code per query). In Python, vectorization is the only option that removes per-row interpreter overhead, because NumPy kernels are compiled C loops. The measured payoff is 14.1x-55.5x over the Volcano executor on the same plans (Q1's 199.9x is an artifact: `count(*)` reads no columns). Cost: some operations become awkward without loops, for example LEFT JOIN null-extension and MIN/MAX per group (done with a single `lexsort`).

**Batch = Parquet row group (131,072 rows).** Real engines use ~1-2k-row vectors to stay in CPU cache. Here bigger batches amortize Python overhead per operator call, which dominates. Trade-off: more memory per batch, worse cache locality.

**Sort-based join probe instead of a hash table.** A true vectorized hash table needs either a C extension or many NumPy passes for collision handling. Sorting the (usually small) build side once and using `searchsorted` gives O((n + m) log m), handles duplicate keys with `repeat`, and is all NumPy. Downside: for a huge build side the log factor and the sort matter; DuckDB's linear-probing hash join wins there. The row engine uses a real Python dict hash join, so both styles exist in the repo.

**Dictionary-encoded strings.** Before this was added, Q4 took 3.0 s and Q8 6.0 s, because every join output and group key was a 9.5-million-element array of Python strings and `np.unique` on objects sorts with Python comparisons. Keeping strings as int32 codes + a small dictionary brought them to 366.49 ms and 574.88 ms in the final report (the 3.0 s and 6.0 s before-numbers were measured during development and are not in the reports). This is the same idea as Arrow dictionary arrays and Parquet dictionary pages. Cost: every kernel must handle two representations; `plain_values` is the escape hatch for kernels that do not have a fast path.

**Rule-based optimizer, not cost-based.** Pushdown and pruning are always beneficial, so rules suffice. The one cost decision, which join input is the build side, uses crude estimates (fixed selectivities discounted by zone maps). A cost-based optimizer (System R style, or Cascades as in SQL Server/CockroachDB) would also choose join order; that needs histograms or sketches, deliberately left out.

**Where pushdown is legal (and where it is not).** For an inner join a WHERE predicate on one side can move to that side. For `a LEFT JOIN b`, a WHERE predicate on `b` must stay above the join, because it also filters the NULL-extended rows (`WHERE b.v IS NULL` is the classic anti-join idiom). An ON-clause predicate on `b` *can* move into `b`'s scan. The fuzzer verifies this: the mutant that pushes WHERE below the LEFT JOIN was caught by 21 of 500 queries.

**Zone maps need sorted data.** The data preparation sorts trips by pickup time, so time-range queries skip 66 of 73 (Q3) and 68 of 73 (Q10) row groups. A filter on `fare_amount` skips nothing, because every row group spans almost the full fare range. This is why warehouses cluster or sort tables on commonly filtered columns (Snowflake clustering keys, Delta Lake Z-ordering).

**DuckDB-compatible semantics where SQL leaves room.** NULLS LAST by default, `/` returns DOUBLE, `//` truncates toward zero, DOUBLE to BIGINT casts round half to even while `round()` rounds half away from zero. These were found by running DuckDB, not assumed: an early version rounded casts half away from zero and the semantics tests caught it on `CAST(2.5 AS BIGINT)` (DuckDB gives 2).

## 5. How the evaluation works and how to read it

**Benchmark (`bench/run_benchmarks.py`).** Eleven queries over 9,554,757 trips cover the main operator mixes: full scans, selective filters, time ranges, one and two joins, CASE, HAVING, top-k. Each runs in five configurations; qengine results are compared with DuckDB on every run (`matches_duckdb`). Times are medians of 5 runs after one warm-up (3 for unoptimized runs), so the Parquet file is in the OS page cache. Treat these as warm-cache CPU numbers, not cold-disk I/O numbers.

How to read the table:
- `rows_scanned` and `row_groups_skipped` show the I/O effect of zone maps. Q3: 917,504 rows scanned instead of 9,554,757.
- `columns_read` shows projection pruning. `count(*)` reads 0 columns: the answer comes from row-group metadata row counts.
- Optimizer off vs on isolates the optimizer. Geomean 3.61x. Q5 gains most (670.86 -> 60.20 ms): the filter `trip_distance > 10` is applied inside the scan before the join, so far fewer rows are joined, and only 2 columns are decoded.
- DuckDB columns are a reference point; qengine is 3.6x slower than single-threaded DuckDB on geomean and about 15x slower than DuckDB using all 10 cores (2,072.8 ms vs 136.3 ms total).

**Differential fuzzing (`qengine/fuzz.py`).** Random queries over NULL-heavy synthetic tables split into many small chunks (so batch boundaries and zone maps are exercised), with literals drawn half the time from real column values. 2,000 queries x 4 configurations, 0 mismatches.

**Mutation testing (`bench/fuzz_report.py`).** A fuzzer that never fails proves nothing unless it *can* fail. Ten realistic bugs are injected one at a time into a copy of the package; each must be caught by at least one of 500 queries. All 10 were caught. The first version of the generator used purely random literals and missed the zone-map off-by-one mutant entirely (a literal must equal a row group's max exactly to expose it); drawing literals from actual data fixed that, but it is still caught by only 1 of 500 queries, so it also has a deterministic unit test. That is the general lesson: random testing finds broad classes of bugs, and boundary bugs need targeted tests.

**Tests (`pytest`, 144 tests).** Parser (precedence, errors), 71 semantics tests (70 queries plus a LIMIT check) compared with DuckDB on both executors with and without the optimizer, optimizer plan-shape tests (where did each predicate end up?), Parquet zone-map tests including boundaries, kernel unit tests, 25 error-handling and CLI tests, and a short fuzz run.

## 6. Likely interview questions

1. **Why is columnar storage faster for analytics?** Queries touch few columns of many rows. Columnar layout reads only those columns, compresses better (similar values together: dictionary, RLE), and feeds vectorized loops. Row stores win for point lookups and updates of whole rows (OLTP).

2. **Vectorized vs Volcano vs compiled execution?** Volcano calls `next()` per row, so per-row overhead (virtual calls, interpretation) dominates. Vectorized calls operators per batch and runs tight loops over arrays. Compiled engines fuse a pipeline into one generated loop and keep values in registers. Here vectorized was 14.1x-55.5x faster than Volcano on the same plan.

3. **How is NULL handled without slowing kernels down?** A separate validity bitmap. Arithmetic runs on all slots (NULL slots hold a placeholder) and the output mask is `left.valid & right.valid`. AND/OR combine masks by Kleene rules. Filters keep only rows that are valid AND true.

4. **What does `x NOT IN (1, NULL)` return and why?** Never TRUE. For x = 1 it is FALSE; for any other x, `x <> NULL` is NULL, so the AND is NULL. The fuzzer has a mutant for exactly this.

5. **Explain predicate pushdown and where it is illegal.** Move filters toward the scans to cut rows early. Illegal: pushing a WHERE predicate on the null-supplying side of an outer join below the join, or pushing a HAVING predicate on an aggregate value below the aggregate. HAVING on a group key *can* go below the aggregate.

6. **What are zone maps and when do they fail?** Per-block min/max/null-count. A block is skipped if the predicate cannot be true for any value in [min, max]. They fail when data is not clustered on the filtered column: every block spans the whole range.

7. **How does your join work, and why not a hash table?** The build side's keys are encoded to integers and sorted once; each probe batch is binary-searched and matching runs expanded with `np.repeat`. In NumPy this beats a hand-built hash table. For large builds a real hash join is O(n + m) and would win.

8. **Why put the smaller table on the build side?** The build side is materialized and indexed in memory; the probe side streams. Building on 265 zones instead of 9.5M trips saves memory and time. The optimizer swaps inner-join inputs based on estimated cardinality.

9. **How is GROUP BY implemented without a hash table?** Factorize each key column into dense codes, combine them into one group id per row, then aggregate with `np.bincount` (COUNT, float SUM), `np.add.at` (exact integer SUM), and one `lexsort` by (group, value) for MIN/MAX.

10. **What is dictionary encoding and what did it buy?** Store distinct strings once and per-row integer codes. Comparisons, LIKE and IN run once per distinct string; joins and GROUP BY work on integers. It cut Q4 from about 3.0 s to under 0.4 s in this engine.

11. **How do you know the engine is correct?** Three layers: hand-written semantic tests against DuckDB, differential fuzzing (2,000 random queries x 4 configurations, 0 mismatches), and mutation testing showing the fuzzer catches 10/10 injected bug types. The row executor is a second independent implementation.

12. **Why is DuckDB still 3.6x faster on one thread?** C++ kernels with no Python dispatch, a real hash join and hash aggregate, cache-sized vectors, late materialization, a Parquet reader that evaluates filters during decoding, and no intermediate copies between operators.

13. **How would you add parallelism?** Morsel-driven parallelism: worker threads each take row groups from a shared queue and run the pipeline up to the next breaker; aggregation does thread-local partial aggregates then merges; joins build a shared (or partitioned) hash table. NumPy releases the GIL in many kernels, but Python-level dispatch would still contend, so processes or a native extension would be needed.

14. **What happens if the data does not fit in memory?** Here the build side, aggregate input and sort input are fully materialized. Production engines spill: grace hash join partitions both sides to disk by key hash, external merge sort writes sorted runs, aggregation spills partitions.

15. **How would you make the optimizer choose join order?** Collect statistics (row counts, distinct counts or HyperLogLog sketches, histograms), estimate join sizes, and search orders with dynamic programming over subsets (System R / DPccp) or a Cascades-style memo.

## 7. Concepts to study further

- Boncz, Zukowski, Nes. *MonetDB/X100: Hyper-Pipelining Query Execution* (CIDR 2005), the origin of vectorized execution: https://www.cidrdb.org/cidr2005/papers/P19.pdf
- Graefe. *Volcano: An Extensible and Parallel Query Evaluation System* (1994), the iterator model: https://doi.org/10.1109/69.273032
- Neumann. *Efficiently Compiling Efficient Query Plans for Modern Hardware* (VLDB 2011), compiled execution: https://www.vldb.org/pvldb/vol4/p539-neumann.pdf
- Kersten et al. *Everything You Always Wanted to Know About Compiled and Vectorized Queries But Were Afraid to Ask* (VLDB 2018): https://www.vldb.org/pvldb/vol11/p2209-kersten.pdf
- Leis et al. *Morsel-Driven Parallelism* (SIGMOD 2014): https://db.in.tum.de/~leis/papers/morsels.pdf
- Abadi et al. *The Design and Implementation of Modern Column-Oriented Database Systems* (Foundations and Trends, 2013): https://stratos.seas.harvard.edu/files/stratos/files/columnstoresfntdbs.pdf
- Selinger et al. *Access Path Selection in a Relational Database Management System* (SIGMOD 1979), cost-based optimization
- Rigger and Su. *Testing Database Engines via Pivoted Query Synthesis* (OSDI 2020) and the SQLancer project, for fuzzing databases: https://www.usenix.org/conference/osdi20/presentation/rigger
- Apache Parquet format (row groups, column chunks, statistics, dictionary pages): https://parquet.apache.org/docs/file-format/
- Raasveldt and Mühleisen. *DuckDB: an Embeddable Analytical Database* (SIGMOD 2019): https://mytherin.github.io/papers/2019-duckdbdemo.pdf
- CMU 15-445/645 Database Systems lectures on query execution and optimization: https://15445.courses.cs.cmu.edu/
