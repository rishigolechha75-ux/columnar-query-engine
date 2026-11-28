"""Execution counters shared by both executors."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class ExecStats:
    row_groups_total: int = 0
    row_groups_skipped: int = 0
    rows_scanned: int = 0
    rows_after_scan_filter: int = 0
    join_build_rows: int = 0
    join_probe_rows: int = 0

    def as_dict(self) -> dict:
        return asdict(self)
