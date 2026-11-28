"""Differential fuzzing + mutation testing report -> reports/fuzz.json.

1. Fuzz: N random queries, each run on 4 qengine configurations
   (vector/row x optimizer on/off) and compared with DuckDB.
2. Mutation testing: copy the package, inject one realistic bug at a time,
   and count how many fuzz queries expose it. A mutant is "killed" when at
   least one query disagrees with DuckDB. This measures whether the fuzzer is
   strong enough to catch the classes of bug a query engine typically has.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MUTANTS = [
    ("kleene_and_drops_null", "qengine/vector/eval.py",
     "return Column(DType.BOOL, all_true, any_false | all_true)",
     "return Column(DType.BOOL, all_true, None)"),
    ("not_in_ignores_null_item", "qengine/vector/eval.py",
     "valid = c.valid_mask() & (hit | (not has_null))", "valid = c.valid_mask()"),
    ("nulls_sort_first_by_default", "qengine/vector/executor.py",
     "        if nulls_first:\n", "        if not nulls_first:\n"),
    ("left_join_drops_unmatched", "qengine/vector/executor.py",
     'if node.kind == "LEFT":', "if False:"),
    ("sum_of_empty_group_is_zero", "qengine/vector/executor.py",
     "valid = None if not empty.any() else ~empty", "valid = None"),
    ("count_distinct_counts_null", "qengine/vector/executor.py",
     "        m = m & keep", "        m = keep"),
    ("zone_map_ge_off_by_one", "qengine/zonemap.py",
     "return hi >= v", "return hi > v"),
    ("pushdown_where_below_left_join", "qengine/optimizer.py",
     "                if columns_used(p) <= lids:\n                    to_left.append(p)\n                else:\n                    stay.append(p)",
     "                if columns_used(p) <= lids:\n                    to_left.append(p)\n                elif columns_used(p) <= rids:\n                    to_right.append(p)\n                else:\n                    stay.append(p)"),
    ("int_division_floors", "qengine/vector/eval.py",
     "return np.where((a < 0) ^ (c < 0), -q, q)", "return a // c"),
    ("join_null_keys_match", "qengine/vector/kernels.py",
     "found = found & c.valid_mask()", "found = found"),
]

CHILD = r"""
import json, sys, duckdb
from qengine.difftest import register_in_duckdb
from qengine.fuzz import build_fuzz_db, run_fuzz
db = build_fuzz_db(); con = duckdb.connect(); register_in_duckdb(con, db)
rep = run_fuzz(int(sys.argv[1]), int(sys.argv[2]), db, con, configs=[("vector", True)], max_failures=1)
print(json.dumps({"compared": rep.compared, "detected": rep.mismatches["vector"],
                  "example": rep.failures[0]["sql"] if rep.failures else None}))
"""


def main() -> None:
    import duckdb

    from qengine.difftest import register_in_duckdb
    from qengine.fuzz import build_fuzz_db, run_fuzz

    n = int(os.environ.get("FUZZ_QUERIES", "2000"))
    n_mut = int(os.environ.get("MUTANT_QUERIES", "500"))
    seed = 20261128
    db = build_fuzz_db()
    con = duckdb.connect()
    register_in_duckdb(con, db)
    t = time.perf_counter()
    rep = run_fuzz(n, seed, db, con)
    elapsed = time.perf_counter() - t
    out = {
        "fuzz": {"seed": seed, "queries": rep.queries, "compared": rep.compared,
                 "skipped_reference_error": rep.skipped_reference_error,
                 "configs": list(rep.mismatches), "mismatches": rep.mismatches,
                 "failures": rep.failures, "seconds": round(elapsed, 1)},
        "mutation": {"queries_per_mutant": n_mut, "seed": seed + 1, "mutants": []},
    }
    print(json.dumps(out["fuzz"]["mismatches"]))
    for name, path, old, new in MUTANTS:
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(os.path.join(ROOT, "qengine"), os.path.join(tmp, "qengine"))
            target = os.path.join(tmp, path)
            src = open(target).read()
            if src.count(old) != 1:
                raise SystemExit(f"mutant {name}: pattern found {src.count(old)} times")
            open(target, "w").write(src.replace(old, new))
            res = subprocess.run([sys.executable, "-c", CHILD, str(n_mut), str(seed + 1)], cwd=tmp,
                                 capture_output=True, text=True, env={**os.environ, "PYTHONPATH": tmp})
            if res.returncode != 0:
                info = {"compared": 0, "detected": None, "example": res.stderr[-300:]}
            else:
                info = json.loads(res.stdout.strip().splitlines()[-1])
        info["name"] = name
        info["killed"] = bool(info["detected"])
        out["mutation"]["mutants"].append(info)
        print(name, info["detected"], "/", info["compared"])
    muts = out["mutation"]["mutants"]
    out["mutation"]["killed"] = sum(m["killed"] for m in muts)
    out["mutation"]["total"] = len(muts)
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", "fuzz.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
