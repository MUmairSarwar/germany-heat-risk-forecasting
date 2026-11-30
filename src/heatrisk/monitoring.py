"""Retrospective monitoring of saved predictions; never an official heat warning."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd

from heatrisk.modeling import _conformal_radius

NUMERIC = [
    "observed_tmax_c", "predicted_tmax_c", "lower_80_c", "upper_80_c",
    "observed_hot_day", "hot_day_probability", "predicted_hot_day",
]


def validate_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    missing = {"target_date", *NUMERIC} - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"Nonempty prediction table required; missing columns: {sorted(missing)}")
    data = frame.copy()
    dates = pd.to_datetime(data["target_date"], errors="raise")
    if dates.isna().any() or dates.duplicated().any() or dates.dt.tz is not None:
        raise ValueError("Unique timezone-naive target dates required")
    if not dates.equals(dates.dt.normalize()):
        raise ValueError("Target dates must be calendar dates")
    data["target_date"] = dates
    values = data[NUMERIC].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("All prediction and observation values must be finite")
    data[NUMERIC] = values
    if not data["hot_day_probability"].between(0, 1).all():
        raise ValueError("Probability must be between zero and one")
    if not data["observed_hot_day"].isin([0, 1]).all() or not data["predicted_hot_day"].isin([0, 1]).all():
        raise ValueError("Hot-day labels must be binary")
    if not (data["observed_hot_day"] == (data["observed_tmax_c"] >= 30)).all():
        raise ValueError("Observed hot-day labels must use the 30 C threshold")
    if not ((data["lower_80_c"] <= data["predicted_tmax_c"]) &
            (data["predicted_tmax_c"] <= data["upper_80_c"])).all():
        raise ValueError("Interval bounds must contain the point prediction")
    return data.sort_values("target_date").reset_index(drop=True)


def replay(frame: pd.DataFrame, *, window_days: int = 90, min_history: int = 30,
           label_delay_days: int = 1) -> pd.DataFrame:
    """Recalibrate using labels strictly before issuance, with explicit reporting delay.

    For target D, issue at end of D-1; a label for D-2 with delay=1 is available.
    This is an exploratory replay, not a newly untouched holdout.
    """
    for name, value in [("window_days", window_days), ("min_history", min_history),
                        ("label_delay_days", label_delay_days)]:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if min_history > window_days or min_history < 4:
        raise ValueError("min_history must be between 4 and window_days")
    data = validate_predictions(frame)
    errors = (data["observed_tmax_c"] - data["predicted_tmax_c"]).abs()
    records = []
    for row in data.itertuples():
        issue_date = row.target_date - pd.Timedelta(days=1)
        cutoff = issue_date - pd.Timedelta(days=label_delay_days)
        start = cutoff - pd.Timedelta(days=window_days - 1)
        known = data["target_date"].between(start, cutoff)
        history = errors[known]
        sufficient = len(history) >= min_history
        radius = _conformal_radius(history.to_numpy(), .8) if sufficient else np.nan
        records.append({
            "issue_date": issue_date, "label_cutoff": cutoff,
            "history_days": len(history),
            "history_last_date": data.loc[known, "target_date"].max(),
            "history_mae_c": float(history.mean()) if len(history) else np.nan,
            "adaptive_lower_c": row.predicted_tmax_c - radius,
            "adaptive_upper_c": row.predicted_tmax_c + radius,
            "adaptive_radius_c": radius,
        })
    result = pd.concat([data, pd.DataFrame(records)], axis=1)
    result["absolute_error_c"] = errors
    result["fixed_covered"] = result["observed_tmax_c"].between(
        result["lower_80_c"], result["upper_80_c"])
    result["adaptive_covered"] = result["observed_tmax_c"].between(
        result["adaptive_lower_c"], result["adaptive_upper_c"]).astype(float)
    result.loc[result["adaptive_radius_c"].isna(), "adaptive_covered"] = np.nan
    # These use issued predictions only, never today's observed label.
    result["planning_review"] = np.where(
        result["predicted_hot_day"] == 1, "high_probability",
        np.where(result["upper_80_c"] >= 30, "interval_crosses_30C", "no_trigger"))
    return result


def summarize(frame: pd.DataFrame, *, as_of: str, window_days: int = 90,
              min_history: int = 30, label_delay_days: int = 1) -> tuple[dict, pd.DataFrame]:
    data = replay(frame, window_days=window_days, min_history=min_history,
                  label_delay_days=label_delay_days)
    now = pd.Timestamp(as_of)
    if pd.isna(now) or now.tz is not None or now != now.normalize():
        raise ValueError("as_of must be a timezone-naive calendar date")
    latest = data["target_date"].max()
    if now < latest:
        raise ValueError("as_of precedes the last evaluated target; future labels are not allowed")
    usable = data["adaptive_radius_c"].notna()
    hot = data["observed_hot_day"] == 1
    warned = data["predicted_hot_day"] == 1
    recent = data["target_date"] > latest - pd.Timedelta(days=30)
    reference = ((data["target_date"] <= latest - pd.Timedelta(days=30)) &
                 (data["target_date"] > latest - pd.Timedelta(days=120)))
    recent_mae = float(data.loc[recent, "absolute_error_c"].mean())
    reference_mae = float(data.loc[reference, "absolute_error_c"].mean()) if reference.any() else None
    enough = int(recent.sum()) >= 20 and int(reference.sum()) >= 60
    alerts = []
    age = (now - latest).days
    if age > 2:
        alerts.append("STALE_EVALUATION_DATA")
    recent_coverage = float(data.loc[recent, "fixed_covered"].mean())
    if recent.sum() >= 20 and recent_coverage < .70:
        alerts.append("RECENT_INTERVAL_UNDERCOVERAGE")
    if enough and reference_mae > 0 and recent_mae > 1.25 * reference_mae:
        alerts.append("ERROR_INCREASE_REVIEW")
    matched = data.loc[usable]
    summary = {
        "scope": "exploratory replay of archived forecasts; not live warnings or a fresh holdout",
        "as_of": str(now.date()), "first_target": str(data.target_date.min().date()),
        "last_target": str(latest.date()), "evaluation_age_days": age,
        "rows": len(data), "missing_calendar_dates": int(
            len(pd.date_range(data.target_date.min(), latest)) - len(data)),
        "mae_c": float(data.absolute_error_c.mean()),
        "fixed_coverage": float(data.fixed_covered.mean()),
        "matched_days": int(usable.sum()),
        "fixed_matched_coverage": float(matched.fixed_covered.mean()) if len(matched) else None,
        "adaptive_matched_coverage": float(matched.adaptive_covered.mean()) if len(matched) else None,
        "fixed_matched_width_c": float((matched.upper_80_c - matched.lower_80_c).mean()) if len(matched) else None,
        "adaptive_matched_width_c": float(2 * matched.adaptive_radius_c.mean()) if len(matched) else None,
        "hot_days": int(hot.sum()), "true_positives": int((hot & warned).sum()),
        "false_positives": int((~hot & warned).sum()), "false_negatives": int((hot & ~warned).sum()),
        "brier": float(((data.hot_day_probability - data.observed_hot_day) ** 2).mean()),
        "recent_days": int(recent.sum()), "recent_mae_c": recent_mae,
        "reference_days": int(reference.sum()), "reference_mae_c": reference_mae,
        "recent_fixed_coverage": recent_coverage, "drift_comparison_sufficient": enough,
        "alerts": alerts,
        "settings": {"window_days": window_days, "min_history": min_history,
                     "label_delay_days": label_delay_days, "nominal_coverage": .8},
    }
    return summary, data


def run(input_path: Path, output_dir: Path, as_of: str) -> dict:
    summary, data = summarize(pd.read_csv(input_path), as_of=as_of)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary["input_sha256"] = hashlib.sha256(input_path.read_bytes()).hexdigest()
    summary["versions"] = {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scikit-learn"]}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    data.to_csv(output_dir / "replay.csv", index=False)
    monthly = data.assign(month=data.target_date.dt.strftime("%Y-%m")).groupby("month").agg(
        days=("target_date", "size"), mae_c=("absolute_error_c", "mean"),
        fixed_coverage=("fixed_covered", "mean"), adaptive_coverage=("adaptive_covered", "mean"),
        adaptive_days=("adaptive_covered", "count"))
    monthly.to_csv(output_dir / "monthly.csv")
    bins = pd.cut(data.hot_day_probability, np.linspace(0, 1, 11), include_lowest=True)
    reliability = data.groupby(bins, observed=True).agg(
        days=("observed_hot_day", "size"), mean_probability=("hot_day_probability", "mean"),
        observed_frequency=("observed_hot_day", "mean"))
    reliability.index = reliability.index.astype(str)
    reliability.to_csv(output_dir / "reliability.csv")
    # Transparent asymmetric cost scenarios, not prices of harm or proven savings.
    scenarios = []
    for miss_cost in [1, 5, 10]:
        for threshold in [.25, .5, .615, .75]:
            flagged = data.hot_day_probability >= threshold
            misses = int(((data.observed_hot_day == 1) & ~flagged).sum())
            false = int(((data.observed_hot_day == 0) & flagged).sum())
            scenarios.append(dict(miss_weight=miss_cost, threshold=threshold,
                                  false_alarms=false, missed_days=misses,
                                  illustrative_loss=false + miss_cost * misses))
    pd.DataFrame(scenarios).to_csv(output_dir / "decision_scenarios.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["svg.hashsalt"] = "heat-risk-monitor"
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
    axes[0].plot(monthly.index, monthly.fixed_coverage, "o-", label="Archived fixed interval")
    axes[0].plot(monthly.index, monthly.adaptive_coverage, "o-", label="Prior-label replay")
    axes[0].axhline(.8, color="black", linestyle="--", label="Nominal 80%")
    axes[0].set(ylabel="Monthly empirical coverage", ylim=(0, 1.05),
                title="Historical monitoring: coverage varies by month")
    axes[0].tick_params(axis="x", rotation=60)
    axes[0].legend(fontsize=8)
    axes[1].plot(reliability.mean_probability, reliability.observed_frequency, "o-")
    axes[1].plot([0, 1], [0, 1], "--", color="grey")
    axes[1].set(xlabel="Mean predicted probability in bin", ylabel="Observed hot-day fraction",
                title="Archived classifier reliability (no probability recalibration)",
                xlim=(0, 1), ylim=(0, 1))
    fig.savefig(output_dir / "monitoring.svg", metadata={"Date": None})
    fig.savefig(output_dir / "monitoring.png", dpi=110)
    plt.close(fig)
    report = ["# Heat-risk operational review", "",
              "Archived forecast replay, not a live warning service.", "",
              "| Measure | Result |", "|---|---:|"]
    for key in ["rows", "missing_calendar_dates", "mae_c", "fixed_coverage",
                "matched_days", "fixed_matched_coverage", "adaptive_matched_coverage",
                "fixed_matched_width_c", "adaptive_matched_width_c",
                "true_positives", "false_positives", "false_negatives"]:
        report.append(f"| {key} | {summary[key]} |")
    report += ["", "Monitoring flags: " + ", ".join(summary["alerts"]), "",
               "The replay uses only labels available before issuance under a one-day reporting delay. "
               "It does not retrain the point model or restore an untouched test set. "
               "Monthly fixed and adaptive plots have different warm-up denominators; use matched aggregate "
               "coverage for the direct comparison. Calendar gaps are reported rather than hidden.",
               "", "Decision scenarios assign arbitrary relative weights to missed days and false alarms. "
               "They are exploratory, not operational thresholds selected on fresh data. "
               "Error increases can reflect seasonality or missing observations; they do not prove model drift. "
               "Data age describes the evaluated archive, not real-time DWD availability."]
    (output_dir / "executive_report.md").write_text("\n".join(report) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/holdout_predictions.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/monitoring"))
    parser.add_argument("--as-of", required=True, help="Explicit calendar date for freshness checks")
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output_dir, args.as_of), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
