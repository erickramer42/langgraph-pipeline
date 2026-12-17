"""A small SYNTHETIC warehouse in a temp dir, so tests never touch the demo DB or call a model."""
import duckdb
import numpy as np
import pytest

from make_synthetic_data import make_table
from registry import load_group


@pytest.fixture(scope="session")
def small_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("wh") / "SYNTHETIC_test.duckdb"
    rng = np.random.default_rng(7)
    cpu = make_table(rng, "SYN-CPU-A", ["LOT_A", "LOT_B", "LOT_C", "LOT_D"], 4, 120,
                     shift_lot="LOT_D", shift_mv=15.0, n_outliers=12)
    gpu = make_table(rng, "SYN-GPU-B", ["GLOT_A", "GLOT_B"], 2, 100)
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE syn_cpu_npi_char AS SELECT * FROM cpu")
    con.execute("CREATE TABLE syn_gpu_char AS SELECT * FROM gpu")
    con.close()
    return path, cpu


@pytest.fixture
def cpu_group():
    return load_group("cpu_npi")


@pytest.fixture
def gpu_group():
    return load_group("gpu")
