"""Synthetic data, SQL pushdown, group isolation."""
import pandas as pd
import pytest

from registry import load_group
from warehouse import Warehouse


def test_seeded_shift_and_outliers_present(small_db):
    _, cpu = small_db
    med = cpu[cpu.temp_c == 25].groupby("lot").vmin_mv.median()
    assert 12 < med["LOT_D"] - med[["LOT_A", "LOT_B"]].mean() < 18
    assert set(cpu.temp_c) == {-40, 25, 105}
    assert set(cpu.columns) >= {"product", "lot", "wafer", "die_id", "test_date", "temp_c",
                                "vmin_mv", "fmax_mhz", "pass_fail"}


def test_summary_is_aggregated_in_sql(small_db, cpu_group, tmp_path):
    db, cpu = small_db
    wh = Warehouse(cpu_group, db, tmp_path)
    df = pd.read_parquet(wh.query("s", cpu_group.render(cpu_group.base["lot_temp_summary"])))
    assert len(df) == 4 * 3                        # one row per lot x temp, not per die
    row = df[(df.lot == "LOT_A") & (df.temp_c == 25)].iloc[0]
    raw = cpu[(cpu.lot == "LOT_A") & (cpu.temp_c == 25)].vmin_mv
    assert row.vmin_median_mv == pytest.approx(raw.median())
    assert row.vmin_p95_mv == pytest.approx(raw.quantile(0.95))


def test_die_extract_has_only_needed_columns(small_db, cpu_group, tmp_path):
    wh = Warehouse(cpu_group, small_db[0], tmp_path)
    df = pd.read_parquet(wh.run_base()["die_vmin"])
    assert list(df.columns) == ["lot", "temp_c", "die_id", "vmin_mv"]


def test_group_cannot_read_another_groups_table(small_db, gpu_group, tmp_path):
    wh = Warehouse(gpu_group, small_db[0], tmp_path)
    with pytest.raises(PermissionError):
        wh.query("sneaky", "SELECT count(*) FROM syn_cpu_npi_char", use_cache=False)
    with pytest.raises(PermissionError):
        wh.query("join", "SELECT * FROM syn_gpu_char g JOIN syn_cpu_npi_char c ON g.lot = c.lot", use_cache=False)
    with pytest.raises(PermissionError):
        wh.query("cte", "WITH x AS (SELECT * FROM syn_cpu_npi_char) SELECT * FROM x", use_cache=False)


def test_file_reads_blocked(small_db, gpu_group, tmp_path):
    wh = Warehouse(gpu_group, small_db[0], tmp_path)
    with pytest.raises(Exception):
        wh.query("file", f"SELECT * FROM read_csv('{small_db[0]}')", use_cache=False)


def test_templates_use_own_table_and_reject_bad_lot():
    g = load_group("gpu")
    assert "syn_gpu_char" in g.render(g.drilldown["wafer_breakdown"]["sql"], lot="GLOT_B")
    with pytest.raises(ValueError):
        g.render(g.drilldown["wafer_breakdown"]["sql"], lot="X'; DROP TABLE t; --")


def test_drilldown_must_be_registered(small_db, cpu_group, tmp_path):
    wh = Warehouse(cpu_group, small_db[0], tmp_path)
    with pytest.raises(KeyError):
        wh.run_drilldown("select_star", "LOT_D")


def test_unknown_group():
    with pytest.raises(KeyError):
        load_group("fpga")
