"""Parquet extract cache keyed by sha256 of the normalized query."""
from registry import load_group
from warehouse import Warehouse, cache_key, normalize_sql


def test_normalization_ignores_whitespace_and_comments():
    a = "SELECT lot,\n   temp_c  FROM t -- comment\n WHERE lot = 'LOT_A';"
    b = "SELECT lot, temp_c FROM t WHERE lot = 'LOT_A'"
    assert normalize_sql(a) == b
    assert cache_key(a) == cache_key(b)


def test_different_query_different_key():
    assert cache_key("SELECT 1 FROM t WHERE lot = 'LOT_A'") != cache_key("SELECT 1 FROM t WHERE lot = 'LOT_B'")


def test_second_run_hits_cache(small_db, cpu_group, tmp_path):
    wh = Warehouse(cpu_group, small_db[0], tmp_path)
    first = wh.run_base()
    second = wh.run_base()
    assert first == second
    assert [t["cache"] for t in wh.last_timings] == ["miss", "miss", "hit", "hit"]


def test_no_cache_flag_requeries(small_db, cpu_group, tmp_path):
    wh = Warehouse(cpu_group, small_db[0], tmp_path)
    wh.run_base()
    wh.run_base(use_cache=False)
    assert [t["cache"] for t in wh.last_timings] == ["miss", "miss", "miss", "miss"]


def test_groups_never_share_cache_entries(small_db, tmp_path):
    cpu = Warehouse(load_group("cpu_npi"), small_db[0], tmp_path).run_base()
    gpu = Warehouse(load_group("gpu"), small_db[0], tmp_path).run_base()
    assert set(cpu.values()).isdisjoint(gpu.values())
