"""
Data step (deterministic, no model). Stands in for a slow Snowflake warehouse.

- Aggregation is pushed into SQL; only the columns a query names come back.
- Every result is cached as Parquet, keyed by sha256 of the normalized SQL.
- A group's connection can read only that group's table.
"""
import hashlib
import logging
import os
import re
import time
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow.parquet  # noqa: F401  imported here so its load time isn't counted as query time

from registry import CACHE_DIR, DB_PATH, Group

log = logging.getLogger("warehouse")

# Optional fake round-trip delay for an uncached query, to mimic a remote warehouse. 0 = off (real DuckDB time).
SIM_LATENCY_S = float(os.getenv("SIM_WAREHOUSE_LATENCY_S", "0"))


def normalize_sql(sql: str) -> str:
    """Strip comments and collapse whitespace, so formatting changes don't miss the cache."""
    sql = re.sub(r"--[^\n]*", " ", sql)
    return re.sub(r"\s+", " ", sql).strip().rstrip(";")


def cache_key(sql: str) -> str:
    return hashlib.sha256(normalize_sql(sql).encode("utf-8")).hexdigest()


class Warehouse:
    def __init__(self, group: Group, db_path: Path = DB_PATH, cache_dir: Path = CACHE_DIR):
        self.group = group
        self.db_path = db_path
        self.cache_dir = cache_dir / group.name
        self.last_timings: list[dict] = []

    def _connect(self):
        # read_only, and no file/HTTP access, so read_parquet('...') etc. can't get around the table check.
        return duckdb.connect(str(self.db_path), read_only=True,
                              config={"enable_external_access": False, "lock_configuration": True})

    def _check_tables(self, con, sql: str):
        try:
            tables = {t.split(".")[-1] for t in con.get_table_names(sql)}
        except duckdb.Error as e:  # fail closed: if we can't tell what it reads, it doesn't run
            raise PermissionError(f"could not verify which tables this query reads: {e}") from e
        foreign = tables - {self.group.table}
        if foreign:
            raise PermissionError(f"group {self.group.name!r} may not read {sorted(foreign)}")

    def query(self, name: str, sql: str, use_cache: bool = True) -> Path:
        """Run sql (or reuse its cached extract). Returns the Parquet path; data stays out of graph state."""
        key = cache_key(sql)
        path = self.cache_dir / f"{key}.parquet"
        t0 = time.perf_counter()
        if use_cache and path.exists():
            rows = pd.read_parquet(path).shape[0]  # read so the timing is honest about the cached path
            hit = True
        else:
            with self._connect() as con:
                self._check_tables(con, sql)
                df = con.execute(sql).df()
            if SIM_LATENCY_S:
                time.sleep(SIM_LATENCY_S)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False)
            rows, hit = len(df), False
        ms = (time.perf_counter() - t0) * 1000
        log.info("%-18s %-5s %7.1f ms  rows=%-6d key=%s", name, "HIT" if hit else "MISS", ms, rows, key[:12])
        self.last_timings.append({"query": name, "cache": "hit" if hit else "miss", "ms": round(ms, 1), "rows": rows})
        return path

    def run_base(self, use_cache: bool = True) -> dict[str, str]:
        return {n: str(self.query(n, self.group.render(sql), use_cache)) for n, sql in self.group.base.items()}

    def run_drilldown(self, template: str, lot: str, use_cache: bool = True) -> str:
        if template not in self.group.drilldown:
            raise KeyError(f"template {template!r} is not registered for group {self.group.name!r}")
        sql = self.group.render(self.group.drilldown[template]["sql"], lot=lot)
        return str(self.query(f"{template}[{lot}]", sql, use_cache))
