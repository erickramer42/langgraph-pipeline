"""Analysis step: percentiles, MAD outliers, Mann-Whitney + Holm."""
import numpy as np
import pytest

from analysis import analyze, holm, robust_z
from warehouse import Warehouse


def test_holm_matches_hand_computation():
    # sorted p: 0.01, 0.02, 0.04 -> 3*0.01=0.03, max(0.03, 2*0.02)=0.04, max(0.04, 1*0.04)=0.04
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])  # capped at 1


def test_robust_z_flags_planted_outlier():
    x = np.array([10.0, 10.2, 9.8, 10.1, 9.9, 10.0, 30.0])
    z = robust_z(x)
    assert abs(z[-1]) > 3.5
    assert (abs(z[:-1]) < 3.5).all()


def test_robust_z_constant_input():
    assert (robust_z(np.ones(5)) == 0).all()


@pytest.fixture
def result(small_db, cpu_group, tmp_path):
    wh = Warehouse(cpu_group, small_db[0], tmp_path)
    return analyze(cpu_group, wh.run_base(), [])


def test_shifted_lot_is_flagged_at_every_temp(result):
    flagged = {(f["lot"], f["temp_c"]) for f in result["flagged_shifts"]}
    assert flagged == {("LOT_D", -40), ("LOT_D", 25), ("LOT_D", 105)}
    assert 12 < result["stats"]["LOT_D@25C.median_shift_mv"] < 18


def test_unshifted_lot_not_flagged(result):
    assert abs(result["stats"]["LOT_C@25C.median_shift_mv"]) < 2
    assert result["stats"]["LOT_C@25C.mwu_p_holm"] > 0.01


def test_reference_lots_are_not_tested(result):
    assert "LOT_A@25C.median_shift_mv" not in result["stats"]


def test_outliers_found(result):
    assert result["stats"]["all_lots.outlier_dies_total"] >= 10  # 12 planted, some may sit inside the tail


def test_percentiles_match_raw_data(small_db, result):
    _, cpu = small_db
    raw = cpu[(cpu.lot == "LOT_B") & (cpu.temp_c == -40)].vmin_mv
    assert result["stats"]["LOT_B@-40C.vmin_p5_mv"] == pytest.approx(raw.quantile(0.05), abs=0.05)
