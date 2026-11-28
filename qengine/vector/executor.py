"""Vectorized pull-based executor.

Each operator is a Python generator yielding ``Batch`` objects (one Parquet
row group or memory chunk at a time). Filter and Project are streaming;
Join materializes only its build (right) side; Aggregate and Sort are
pipeline breakers that consume their whole input. Per-row work happens in
NumPy kernels, so Python overhead is paid once per batch, not once per row.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

from qengine.expr import AggCall
from qengine.plan import Aggregate, Filter, Join, Limit, PlanNode, Project, Scan, Sort
from qengine.stats import ExecStats
from qengine.types import Column, DType
from qengine.vector.eval import Batch, ExecError, evaluate, mask_of
from qengine.vector.kernels import (JoinKeyEncoder, factorize, first_index_per_group, group_ids,
                                    join_pairs)
from qengine.zonemap import may_match

MAX_JOIN_PAIRS = 50_000_000


def execute(node: PlanNode, stats: ExecStats) -> Iterator[Batch]:
    if isinstance(node, Scan):
        return _scan(node, stats)
    if isinstance(node, Filter):
        return _filter(node, stats)
    if isinstance(node, Project):
        return _project(node, stats)
    if isinstance(node, Join):
        return _join(node, stats)
    if isinstance(node, Aggregate):
        return _aggregate(node, stats)
    if isinstance(node, Sort):
        return _sort(node, stats)
    if isinstance(node, Limit):
        return _limit(node, stats)
    raise ExecError(f"unknown plan node {type(node).__name__}")


def collect(node: PlanNode, stats: ExecStats) -> Batch:
    """Run a subtree to completion and concatenate its batches."""
    schema = node.schema()
    batches = list(execute(node, stats))
    n = sum(b.n for b in batches)
    cols = {cid: Column.concat(dt, [b.cols[cid] for b in batches]) for cid, dt in schema}
    return Batch(n, cols)


def _scan(node: Scan, stats: ExecStats):
    table = node.table
    names = list(node.columns.values())
    ids = list(node.columns.keys())
    id_to_col = dict(node.columns)
    for i, rg in enumerate(table.row_groups):
        stats.row_groups_total += 1
        if node.filters and not all(may_match(f, rg, id_to_col) for f in node.filters):
            stats.row_groups_skipped += 1
            continue
        raw = table.read(i, names)
        stats.rows_scanned += rg.num_rows
        b = Batch(rg.num_rows, {cid: raw[c] for cid, c in zip(ids, names)})
        for f in node.filters:
            m = mask_of(evaluate(f, b))
            if not m.all():
                b = b.take(m)
            if b.n == 0:
                break
        stats.rows_after_scan_filter += b.n
        if b.n:
            yield b


def _filter(node: Filter, stats: ExecStats):
    for b in execute(node.child, stats):
        m = mask_of(evaluate(node.predicate, b))
        if m.all():
            yield b
        elif m.any():
            yield b.take(m)


def _project(node: Project, stats: ExecStats):
    for b in execute(node.child, stats):
        yield Batch(b.n, {cid: evaluate(e, b) for cid, e in node.exprs})


def _null_cols(schema: list, n: int) -> dict:
    return {cid: Column.full(dt if dt != DType.NULL else DType.INT, None, n) for cid, dt in schema}


def _join(node: Join, stats: ExecStats):
    build = collect(node.right, stats)
    stats.join_build_rows += build.n
    right_schema = node.right.schema()
    if node.left_keys:
        enc = JoinKeyEncoder([evaluate(k, build) for k in node.right_keys])
        build_codes = enc.build_codes
    else:
        enc = None
        build_codes = np.zeros(build.n, dtype=np.int64)
    for b in execute(node.left, stats):
        stats.join_probe_rows += b.n
        if enc is not None:
            probe_codes = enc.encode([evaluate(k, b) for k in node.left_keys])
        else:
            probe_codes = np.zeros(b.n, dtype=np.int64)
            if b.n * build.n > MAX_JOIN_PAIRS:
                raise ExecError("cross join too large; add an equality join condition")
        pi, bi = join_pairs(build_codes, probe_codes)
        if len(pi) > MAX_JOIN_PAIRS:
            raise ExecError("join produced too many rows")
        cols = {cid: c.take(pi) for cid, c in b.cols.items()}
        cols.update({cid: c.take(bi) for cid, c in build.cols.items()})
        out = Batch(len(pi), cols)
        if node.residual is not None and out.n:
            keep = mask_of(evaluate(node.residual, out))
            out = out.take(keep)
            pi = pi[keep]
        if node.kind == "LEFT":
            matched = np.zeros(b.n, bool)
            matched[pi] = True
            miss = np.flatnonzero(~matched)
            if len(miss):
                ext = {cid: c.take(miss) for cid, c in b.cols.items()}
                ext.update(_null_cols(right_schema, len(miss)))
                out = Batch(out.n + len(miss), {cid: Column.concat(out.cols[cid].dtype if out.n else ext[cid].dtype,
                                                                   [out.cols[cid], ext[cid]])
                                                for cid in out.cols})
        if out.n:
            yield out


def _segment_minmax(vals: Column, gid: np.ndarray, n_groups: int, want_max: bool):
    """Per-group min/max via a single lexsort on (group, value-rank)."""
    m = vals.valid_mask()
    g = gid[m]
    v = vals.values[m]
    out_valid = np.zeros(n_groups, bool)
    out = np.full(n_groups, vals.dtype.placeholder(), dtype=vals.dtype.numpy_dtype())
    if len(g) == 0:
        return out, out_valid
    rank, _ = factorize(Column(vals.dtype, v))
    order = np.lexsort((rank, g))
    gs = g[order]
    if want_max:
        last = np.flatnonzero(np.r_[gs[1:] != gs[:-1], True])
        pick = order[last]
    else:
        first = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
        pick = order[first]
    out[g[pick]] = v[pick]
    out_valid[g[pick]] = True
    return out, out_valid


def compute_agg(a: AggCall, arg: Column, gid: np.ndarray, n_groups: int) -> Column:
    """Evaluate one aggregate for every group."""
    if a.arg is None:  # COUNT(*)
        return Column(DType.INT, np.bincount(gid, minlength=n_groups).astype(np.int64))
    m = arg.valid_mask()
    if a.distinct:
        codes, k = factorize(arg)
        pair = gid * (k + 1) + codes
        _, first = np.unique(pair, return_index=True)
        keep = np.zeros(len(gid), bool)
        keep[first] = True
        m = m & keep
    g = gid[m]
    cnt = np.bincount(g, minlength=n_groups).astype(np.int64)
    if a.name == "count":
        return Column(DType.INT, cnt)
    empty = cnt == 0
    valid = None if not empty.any() else ~empty
    if a.name in ("sum", "avg"):
        if a.name == "sum" and a.dtype == DType.INT:
            acc = np.zeros(n_groups, dtype=np.int64)
            np.add.at(acc, g, arg.values[m].astype(np.int64))
            return Column(DType.INT, acc, valid)
        s = np.bincount(g, weights=arg.values[m].astype(np.float64), minlength=n_groups)
        if a.name == "sum":
            return Column(DType.FLOAT, s, valid)
        with np.errstate(all="ignore"):
            return Column(DType.FLOAT, np.where(empty, 0.0, s / np.maximum(cnt, 1)), valid)
    vals, ok = _segment_minmax(Column(arg.dtype, arg.values, m), gid, n_groups, a.name == "max")
    return Column(arg.dtype, vals, None if ok.all() else ok)


def _aggregate(node: Aggregate, stats: ExecStats):
    key_parts = {cid: [] for cid, _ in node.groups}
    arg_parts = {cid: [] for cid, _ in node.aggs}
    n = 0
    for b in execute(node.child, stats):
        n += b.n
        for cid, e in node.groups:
            key_parts[cid].append(evaluate(e, b))
        for cid, a in node.aggs:
            if a.arg is not None:
                arg_parts[cid].append(evaluate(a.arg, b))
    keys = [Column.concat(e.dtype if e.dtype != DType.NULL else DType.INT, key_parts[cid])
            for cid, e in node.groups]
    if node.groups and n == 0:
        return
    gid, n_groups = group_ids(keys, n)
    out = {}
    if node.groups:
        first = first_index_per_group(gid, n_groups)
        for (cid, _), k in zip(node.groups, keys):
            out[cid] = k.take(first)
    for cid, a in node.aggs:
        arg = None
        if a.arg is not None:
            arg = Column.concat(a.arg.dtype if a.arg.dtype != DType.NULL else DType.INT, arg_parts[cid])
        out[cid] = compute_agg(a, arg, gid, n_groups)
    yield Batch(n_groups, out)


def sort_order(keys: list, n: int) -> np.ndarray:
    """Row order for ORDER BY keys = [(Column, desc, nulls_first)], stable."""
    lex = []
    for col, desc, nulls_first in keys:
        codes, k = factorize(col)
        valid = col.valid_mask()
        if desc:
            codes = np.where(valid, k - 1 - codes, codes)
        if nulls_first:
            codes = np.where(valid, codes, -1)
        lex.append(codes)
    if not lex:
        return np.arange(n)
    return np.lexsort(lex[::-1])


def _sort(node: Sort, stats: ExecStats):
    b = collect(node.child, stats)
    if b.n == 0:
        return
    order = sort_order([(evaluate(k.expr, b), k.desc, k.nulls_first) for k in node.keys], b.n)
    yield b.take(order)


def _limit(node: Limit, stats: ExecStats):
    skip = node.offset
    left = node.limit
    if left == 0:
        return
    for b in execute(node.child, stats):
        if skip:
            if b.n <= skip:
                skip -= b.n
                continue
            b = b.take(np.arange(skip, b.n))
            skip = 0
        if left is not None:
            if b.n >= left:
                yield b.take(np.arange(left))
                return
            left -= b.n
        yield b
