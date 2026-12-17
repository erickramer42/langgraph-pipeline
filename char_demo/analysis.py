"""
Analysis step (deterministic, no model). Every number the model will see is computed here.

Output is a flat {stat_name: value} dict plus a few flags. Stat names look like
  LOT_D@-40C.vmin_median_mv      LOT_D@-40C.median_shift_mv      LOT_D@-40C.mwu_p_holm
so the model can cite a stat by name and the validator can look it up.
"""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, median_abs_deviation

from registry import Group


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the original order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])  # keep adjusted p-values monotone
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()


def robust_z(x: np.ndarray) -> np.ndarray:
    """Iglewicz-Hoaglin modified z-score: 0.6745 * (x - median) / MAD."""
    mad = median_abs_deviation(x)
    if mad == 0:
        return np.zeros_like(x, dtype=float)
    return 0.6745 * (x - np.median(x)) / mad


def key(lot: str, temp: int, stat: str) -> str:
    return f"{lot}@{temp}C.{stat}"


def analyze(group: Group, extracts: dict[str, str], drilldowns: list[dict]) -> dict:
    summary = pd.read_parquet(extracts["lot_temp_summary"])
    dies = pd.read_parquet(extracts["die_vmin"])
    stats: dict[str, float] = {}

    # 1. Per lot/temp distribution stats: already aggregated in SQL, just reshaped here.
    for r in summary.itertuples():
        stats[key(r.lot, r.temp_c, "n_dies")] = int(r.n_dies)
        stats[key(r.lot, r.temp_c, "vmin_median_mv")] = round(float(r.vmin_median_mv), 1)
        stats[key(r.lot, r.temp_c, "vmin_p5_mv")] = round(float(r.vmin_p5_mv), 1)
        stats[key(r.lot, r.temp_c, "vmin_p95_mv")] = round(float(r.vmin_p95_mv), 1)
        stats[key(r.lot, r.temp_c, "pass_rate_pct")] = round(100 * float(r.pass_rate), 2)

    # 2. Outlier dies by robust z within each lot/temp.
    dies["rz"] = dies.groupby(["lot", "temp_c"])["vmin_mv"].transform(lambda s: robust_z(s.to_numpy()))
    out = dies[dies["rz"].abs() > group.robust_z]
    for (lot, temp), g in out.groupby(["lot", "temp_c"]):
        stats[key(lot, temp, "outlier_dies")] = int(len(g))
    n_outlier_dies = int(out["die_id"].nunique())
    stats["all_lots.outlier_dies_total"] = n_outlier_dies

    # 3. Each non-reference lot vs pooled reference lots, per temp. Mann-Whitney U, Holm across all tests.
    lots = sorted(dies["lot"].unique())
    candidates = [lot for lot in lots if lot not in group.reference_lots]
    tests = []
    for temp in group.temps_c:
        at_t = dies[dies["temp_c"] == temp]
        ref = at_t.loc[at_t["lot"].isin(group.reference_lots), "vmin_mv"].to_numpy()
        for lot in candidates:
            x = at_t.loc[at_t["lot"] == lot, "vmin_mv"].to_numpy()
            p = mannwhitneyu(x, ref, alternative="two-sided").pvalue
            tests.append({"lot": lot, "temp_c": temp, "p": float(p),
                          "shift": round(float(np.median(x) - np.median(ref)), 1)})
    for t, p_adj in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = float(f"{p_adj:.3g}")
        stats[key(t["lot"], t["temp_c"], "median_shift_mv")] = t["shift"]
        stats[key(t["lot"], t["temp_c"], "mwu_p_holm")] = t["p_holm"]

    flagged = [
        {"lot": t["lot"], "temp_c": t["temp_c"], "median_shift_mv": t["shift"], "p_holm": t["p_holm"]}
        for t in tests if t["p_holm"] < group.alpha and abs(t["shift"]) >= group.shift_threshold_mv
    ]

    # 4. Drill-down extracts the model asked for on earlier loops.
    for d in drilldowns:
        df = pd.read_parquet(d["path"])
        if d["template"] == "wafer_breakdown":
            for r in df.itertuples():
                stats[key(f"{d['lot']}.wafer{r.wafer}", r.temp_c, "vmin_median_mv")] = round(float(r.vmin_median_mv), 1)
        elif d["template"] == "fmax_by_temp":
            piv = df.pivot(index="temp_c", columns="grp", values="fmax_median_mhz")
            for temp, r in piv.iterrows():
                stats[key(d["lot"], temp, "fmax_median_mhz")] = round(float(r["lot"]), 1)
                stats[key("reference", temp, "fmax_median_mhz")] = round(float(r["reference"]), 1)
                stats[key(d["lot"], temp, "fmax_shift_mhz")] = round(float(r["lot"] - r["reference"]), 1)

    # 5. The thresholds the model is told about are stats too, so it may cite them.
    stats["config.alpha"] = group.alpha
    stats["config.shift_threshold_mv"] = group.shift_threshold_mv
    stats["config.max_outlier_dies"] = group.max_outlier_dies

    return {
        "stats": stats,
        "flagged_shifts": flagged,
        "outliers_flagged": n_outlier_dies > group.max_outlier_dies,
        "lots": lots,
        "reference_lots": list(group.reference_lots),
    }
