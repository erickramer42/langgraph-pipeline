"""Validator: every number traced to a computed stat, next_action consistent with the stats."""
import pytest

from validator import validate

ANALYSIS = {
    "stats": {"LOT_D@25C.median_shift_mv": 14.8, "LOT_D@25C.mwu_p_holm": 0.0,
              "LOT_C@25C.median_shift_mv": -0.2, "all_lots.outlier_dies_total": 46,
              "config.max_outlier_dies": 20},
    "flagged_shifts": [{"lot": "LOT_D", "temp_c": 25, "median_shift_mv": 14.8, "p_holm": 0.0}],
    "outliers_flagged": True,
    "lots": ["LOT_A", "LOT_B", "LOT_C", "LOT_D"],
}
CLEAN = {"stats": {"GLOT_B@25C.median_shift_mv": 0.7}, "flagged_shifts": [], "outliers_flagged": False,
         "lots": ["GLOT_A", "GLOT_B"]}


def good(**kw):
    base = {"finding": "LOT_D Vmin is up 14.8 mV at 25C versus reference.",
            "evidence": [{"stat": "LOT_D@25C.median_shift_mv", "value": 14.8}],
            "next_action": "distribute", "requested_query": None}
    return {**base, **kw}


def test_good_output_passes(cpu_group):
    assert validate(good(), ANALYSIS, cpu_group, []) == []


def test_value_within_tolerance_passes(cpu_group):
    out = good(evidence=[{"stat": "LOT_D@25C.median_shift_mv", "value": 15.0}], finding="LOT_D is up 15 mV.")
    assert validate(out, ANALYSIS, cpu_group, []) == []


def test_wrong_value_fails(cpu_group):
    errs = validate(good(evidence=[{"stat": "LOT_D@25C.median_shift_mv", "value": 16.0}]), ANALYSIS, cpu_group, [])
    assert any("computed value is 14.8" in e for e in errs)


def test_unknown_stat_fails(cpu_group):
    errs = validate(good(evidence=[{"stat": "LOT_D@25C.mean_shift_mv", "value": 14.8}]), ANALYSIS, cpu_group, [])
    assert any("does not exist" in e for e in errs)


def test_invented_number_in_finding_fails(cpu_group):
    errs = validate(good(finding="LOT_D is up 14.8 mV, roughly 2% of nominal."), ANALYSIS, cpu_group, [])
    assert any("mentions 2" in e for e in errs)


def test_temperature_and_threshold_numbers_allowed(cpu_group):
    out = good(finding="At 25C LOT_D is up 14.8 mV; 46 outlier dies, over the limit of 20.")
    assert validate(out, ANALYSIS, cpu_group, []) == []


def test_no_issue_with_significant_shift_fails(cpu_group):
    errs = validate(good(finding="No significant shift in any lot."), ANALYSIS, cpu_group, [])
    assert any("no issue" in e for e in errs)


def test_flagged_lot_must_be_cited(cpu_group):
    out = good(evidence=[{"stat": "all_lots.outlier_dies_total", "value": 46}], finding="46 outlier dies.")
    assert any("LOT_D is not cited" in e for e in validate(out, ANALYSIS, cpu_group, []))


def test_need_more_data_requires_valid_query(cpu_group):
    errs = validate(good(next_action="need_more_data"), ANALYSIS, cpu_group, [])
    assert "need_more_data requires requested_query" in errs
    q = {"template": "raw_sql", "lot": "LOT_Z"}
    errs = validate(good(next_action="need_more_data", requested_query=q), ANALYSIS, cpu_group, [])
    assert any("not registered" in e for e in errs) and any("does not exist" in e for e in errs)


def test_repeat_drilldown_fails(cpu_group):
    q = {"template": "wafer_breakdown", "lot": "LOT_D"}
    errs = validate(good(next_action="need_more_data", requested_query=q), ANALYSIS, cpu_group, [q])
    assert any("already fetched" in e for e in errs)


def test_need_more_data_with_nothing_flagged_fails(gpu_group):
    out = {"finding": "GLOT_B is within 0.7 mV of reference.",
           "evidence": [{"stat": "GLOT_B@25C.median_shift_mv", "value": 0.7}],
           "next_action": "need_more_data", "requested_query": {"template": "wafer_breakdown", "lot": "GLOT_B"}}
    assert any("nothing to drill into" in e for e in validate(out, CLEAN, gpu_group, []))


def test_clean_group_distribute_passes(gpu_group):
    out = {"finding": "No significant shift; GLOT_B is within 0.7 mV of reference.",
           "evidence": [{"stat": "GLOT_B@25C.median_shift_mv", "value": 0.7}],
           "next_action": "distribute", "requested_query": None}
    assert validate(out, CLEAN, gpu_group, []) == []
