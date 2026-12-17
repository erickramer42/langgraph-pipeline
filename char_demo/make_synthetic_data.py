"""
Builds data/SYNTHETIC_char_warehouse.duckdb. ALL DATA IS SYNTHETIC (random numbers, fixed seed).
It stands in for a Snowflake test-data warehouse: one table per group.

cpu_npi: 6 lots x 8 wafers x 350 dies x 3 temps = 50,400 rows.
  - LOT_D has every die's Vmin shifted by +15 mV (the issue the pipeline should find).
  - 36 outlier dies spread over the lots, Vmin +60..+120 mV at every temp.
gpu, server: smaller tables with no seeded shift, so they should come out clean.

Usage: python make_synthetic_data.py
"""
import shutil

import duckdb
import numpy as np
import pandas as pd

from registry import CACHE_DIR, DB_PATH

SEED = 20261216
TEMPS = [-40, 25, 105]
VMIN_TEMP_OFFSET = {-40: 35.0, 25: 0.0, 105: 12.0}   # cold needs the most voltage
FMAX_TEMP_OFFSET = {-40: 60.0, 25: 0.0, 105: -180.0}  # hot is slowest


def make_table(rng, product, lots, wafers, dies_per_wafer, shift_lot=None, shift_mv=0.0,
               n_outliers=0, vmin_base=720.0, fmax_base=3200.0, vmin_spec=800.0, fmax_spec=2850.0):
    rows = []
    die_ids = [(lot, w, d) for lot in lots for w in range(1, wafers + 1) for d in range(dies_per_wafer)]
    n = len(die_ids)
    die_vmin = rng.normal(vmin_base, 8.0, n)       # die-to-die process variation
    die_fmax = rng.normal(fmax_base, 40.0, n)
    lot_arr = np.array([x[0] for x in die_ids])
    die_vmin += np.where(lot_arr == shift_lot, shift_mv, 0.0)
    outlier_idx = rng.choice(n, size=n_outliers, replace=False)
    die_vmin[outlier_idx] += rng.uniform(60, 120, n_outliers)

    for t in TEMPS:
        vmin = die_vmin + VMIN_TEMP_OFFSET[t] + rng.normal(0, 2.0, n)   # measurement noise
        fmax = die_fmax + FMAX_TEMP_OFFSET[t] - 0.8 * (die_vmin - vmin_base) + rng.normal(0, 10.0, n)
        ok = (vmin < vmin_spec + VMIN_TEMP_OFFSET[t]) & (fmax > fmax_spec + FMAX_TEMP_OFFSET[t])
        rows.append(pd.DataFrame({
            "product": product,
            "lot": lot_arr,
            "wafer": [x[1] for x in die_ids],
            "die_id": [f"{lot}-W{w:02d}-D{d:04d}" for lot, w, d in die_ids],
            "test_date": pd.Timestamp("2026-11-02") + pd.to_timedelta(TEMPS.index(t), unit="D"),
            "temp_c": t,
            "vmin_mv": vmin.round(1),
            "fmax_mhz": fmax.round(1),
            "pass_fail": np.where(ok, "PASS", "FAIL"),
        }))
    return pd.concat(rows, ignore_index=True)


def main():
    rng = np.random.default_rng(SEED)
    tables = {
        "syn_cpu_npi_char": make_table(rng, "SYN-CPU-A", ["LOT_A", "LOT_B", "LOT_C", "LOT_D", "LOT_E", "LOT_F"],
                                       8, 350, shift_lot="LOT_D", shift_mv=15.0, n_outliers=36),
        "syn_gpu_char": make_table(rng, "SYN-GPU-B", ["GLOT_A", "GLOT_B", "GLOT_C"], 6, 250,
                                   n_outliers=8, vmin_base=690.0, fmax_base=2400.0, vmin_spec=770.0, fmax_spec=2100.0),
        "syn_server_char": make_table(rng, "SYN-SRV-C", ["SLOT_A", "SLOT_B", "SLOT_C"], 6, 250,
                                      n_outliers=5, vmin_base=740.0, fmax_base=2900.0, vmin_spec=820.0, fmax_spec=2600.0),
    }
    DB_PATH.parent.mkdir(exist_ok=True)
    DB_PATH.unlink(missing_ok=True)
    shutil.rmtree(CACHE_DIR, ignore_errors=True)  # old extracts would no longer match the data
    con = duckdb.connect(str(DB_PATH))
    for name, df in tables.items():
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM df")
        print(f"{name}: {len(df):,} rows")
    con.close()
    print(f"wrote {DB_PATH} (SYNTHETIC) and cleared {CACHE_DIR}")


if __name__ == "__main__":
    main()
