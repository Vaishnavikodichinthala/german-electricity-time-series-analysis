from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artefacts" / "results"
CHARTS = ROOT / "artefacts" / "charts"
CURATED = ROOT / "datasets" / "curated"


def check_exists(paths: list[Path]) -> list[dict[str, object]]:
    return [{"check": f"exists::{p.relative_to(ROOT)}", "passed": p.exists(), "detail": ""} for p in paths]


def check_sarima_147() -> dict[str, object]:
    p = RESULTS / "sarima_stage1_grid.csv"
    if not p.exists():
        return {"check": "sarima_147_attempts", "passed": False, "detail": "missing file"}
    df = pd.read_csv(p)
    return {"check": "sarima_147_attempts", "passed": len(df) == 147, "detail": f"rows={len(df)}"}


def check_forecast_alignment() -> list[dict[str, object]]:
    out = []
    for name in ["sarima_predictions.csv", "sarimax_predictions.csv"]:
        p = RESULTS / name
        if not p.exists():
            out.append({"check": f"alignment::{name}", "passed": False, "detail": "missing"})
            continue
        df = pd.read_csv(p, parse_dates=["timestamp"])
        cond = df["timestamp"].is_monotonic_increasing
        out.append({"check": f"alignment::{name}", "passed": bool(cond), "detail": "timestamps sorted"})
        ci = (df["lower_80"] <= df["upper_80"]).all() and (df["lower_95"] <= df["upper_95"]).all()
        out.append({"check": f"interval_order::{name}", "passed": bool(ci), "detail": "bounds ordered"})
    return out


def check_no_absolute_paths() -> dict[str, object]:
    pattern = re.compile(r"(/home/|[A-Za-z]:\\\\)")
    bad = []
    for file in ROOT.rglob("*.py"):
        if file.name == "validate_submission.py":
            continue
        txt = file.read_text(encoding="utf-8", errors="ignore")
        if pattern.search(txt):
            bad.append(str(file.relative_to(ROOT)))
    return {"check": "no_absolute_local_paths", "passed": len(bad) == 0, "detail": ",".join(bad[:5])}


def check_nonzero_metrics() -> list[dict[str, object]]:
    checks = []
    metric_files = [
        "baseline_scores.csv",
        "sarima_scores.csv",
        "sarimax_scores.csv",
        "regression_scores.csv",
        "weekly_model_scoreboard.csv",
        "lstm_hourly_scores.csv",
        "hourly_lstm_evaluation.csv",
    ]
    for f in metric_files:
        p = RESULTS / f
        if not p.exists():
            checks.append({"check": f"metrics_file::{f}", "passed": False, "detail": "missing"})
            continue
        df = pd.read_csv(p)
        metric_cols = [c for c in df.columns if c in {"RMSE", "MAE", "MAPE", "sMAPE", "MASE"}]
        ok = all((df[c].fillna(0) != 0).any() for c in metric_cols)
        checks.append({"check": f"metrics_nonzero::{f}", "passed": bool(ok), "detail": f"cols={metric_cols}"})
    return checks


def check_lstm_quality() -> list[dict[str, object]]:
    checks: list[dict[str, object]] = []

    trials_path = RESULTS / "lstm_configuration_trials.csv"
    pred_path = RESULTS / "lstm_hourly_predictions.csv"
    eval_path = RESULTS / "hourly_lstm_evaluation.csv"
    debug_path = RESULTS / "lstm_debug_summary.csv"

    if not trials_path.exists():
        return [{"check": "lstm_quality::trials_file", "passed": False, "detail": "missing"}]

    trials = pd.read_csv(trials_path)
    trained = trials[trials["trial_status"] == "trained_genuine"]
    checks.append(
        {
            "check": "lstm_quality::two_genuine_configs",
            "passed": len(trained) == 2,
            "detail": f"trained_genuine={len(trained)}",
        }
    )
    if len(trained):
        checks.append(
            {
                "check": "lstm_quality::epochs_gt_1",
                "passed": bool((trained["epochs_ran"] > 1).all()),
                "detail": f"epochs={trained['epochs_ran'].tolist()}",
            }
        )

    if pred_path.exists() and eval_path.exists():
        pred = pd.read_csv(pred_path, parse_dates=["timestamp"])
        ev = pd.read_csv(eval_path)
        bias = float((pred["actual"] - pred["forecast"]).mean())
        pred_std = float(pred["forecast"].std(ddof=1))
        actual_std = float(pred["actual"].std(ddof=1))
        checks.append(
            {
                "check": "lstm_quality::prediction_variance_not_flat",
                "passed": pred_std >= 0.10 * actual_std,
                "detail": f"pred_std={pred_std:.3f},actual_std={actual_std:.3f}",
            }
        )
        checks.append(
            {
                "check": "lstm_quality::mean_bias_within_20pct",
                "passed": abs(bias) <= 0.20 * abs(float(pred["actual"].mean())),
                "detail": f"bias={bias:.3f}",
            }
        )
        checks.append(
            {
                "check": "lstm_quality::alignment_flag",
                "passed": bool(ev.get("timestamp_alignment_ok", pd.Series([False])).iloc[0]),
                "detail": "timestamp_alignment_ok in hourly_lstm_evaluation",
            }
        )
    else:
        checks.append({"check": "lstm_quality::prediction_eval_files", "passed": False, "detail": "missing"})

    checks.append(
        {
            "check": "lstm_quality::debug_summary_exists",
            "passed": debug_path.exists(),
            "detail": "lstm_debug_summary.csv",
        }
    )
    return checks


def check_weekly_hourly_separation() -> dict[str, object]:
    p = RESULTS / "weekly_model_scoreboard.csv"
    if not p.exists():
        return {"check": "weekly_hourly_separation", "passed": False, "detail": "weekly scoreboard missing"}
    df = pd.read_csv(p)
    bad = df["model"].str.contains("LSTM", case=False, na=False).any()
    return {"check": "weekly_hourly_separation", "passed": not bad, "detail": "no LSTM rows in weekly scoreboard"}


def check_recursive_flag() -> dict[str, object]:
    p = RESULTS / "regression_predictions.csv"
    if not p.exists():
        return {"check": "recursive_no_future_actual_load", "passed": False, "detail": "missing regression predictions"}
    df = pd.read_csv(p)
    ok = (df["uses_future_actual_load"] == False).all()
    return {"check": "recursive_no_future_actual_load", "passed": bool(ok), "detail": "flag enforced"}


def check_readme_commands() -> dict[str, object]:
    p = ROOT / "README.md"
    if not p.exists():
        return {"check": "readme_commands", "passed": False, "detail": "missing README"}
    txt = p.read_text(encoding="utf-8")
    cmds = [
        "python execute.py inspect",
        "python execute.py prepare",
        "python execute.py explore",
        "python execute.py baselines",
        "python execute.py sarima-search",
        "python execute.py sarima",
        "python execute.py sarimax",
        "python execute.py regressors",
        "python execute.py lstm",
        "python execute.py compare",
        "python execute.py all",
    ]
    ok = all(c in txt for c in cmds)
    return {"check": "readme_commands", "passed": ok, "detail": "all required commands listed"}


def check_pytest() -> dict[str, object]:
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, text=True, capture_output=True)
    passed = proc.returncode == 0
    detail = (proc.stdout + "\n" + proc.stderr)[-600:]
    return {"check": "pytest_passes", "passed": passed, "detail": detail}


def main() -> None:
    required_source = [
        ROOT / "datasets" / "source" / "time_series_60min_singleindex.csv",
        ROOT / "datasets" / "source" / "berlin_temperature_daily.csv",
    ]
    required_curated = [
        CURATED / "hourly_germany_load.csv",
        CURATED / "daily_germany_load.csv",
        CURATED / "weekly_germany_load.csv",
        CURATED / "weekly_berlin_weather.csv",
        CURATED / "weekly_modelling_frame.csv",
        CURATED / "weekly_regression_features.csv",
    ]
    required_results = [
        RESULTS / "source_data_audit.csv",
        RESULTS / "stationarity_summary.csv",
        RESULTS / "temporal_split_summary.csv",
        RESULTS / "baseline_scores.csv",
        RESULTS / "sarima_stage1_grid.csv",
        RESULTS / "sarima_stage2_grid.csv",
        RESULTS / "sarima_selected_specification.csv",
        RESULTS / "sarima_scores.csv",
        RESULTS / "sarimax_scores.csv",
        RESULTS / "regression_scores.csv",
        RESULTS / "weekly_model_scoreboard.csv",
        RESULTS / "lstm_hourly_scores.csv",
        RESULTS / "hourly_lstm_evaluation.csv",
        RESULTS / "lstm_debug_summary.csv",
        RESULTS / "sarima_residual_extremes.csv",
    ]
    required_charts = [
        CHARTS / "load_overview_three_scales.png",
        CHARTS / "hourly_calendar_profiles.png",
        CHARTS / "weekly_seasonal_boxplot.png",
        CHARTS / "weather_load_relationships.png",
        CHARTS / "weekly_stl_components.png",
        CHARTS / "weekly_rolling_variability.png",
        CHARTS / "original_series_acf_pacf.png",
        CHARTS / "differenced_series_acf_pacf.png",
        CHARTS / "baseline_forecast_panel.png",
        CHARTS / "sarima_test_forecast.png",
        CHARTS / "sarima_residual_diagnostics.png",
        CHARTS / "sarima_interval_widths.png",
        CHARTS / "sarimax_test_forecast.png",
        CHARTS / "regression_forecast_comparison.png",
        CHARTS / "hist_gradient_boosting_permutation_importance.png",
        CHARTS / "extra_trees_permutation_importance.png",
        CHARTS / "weekly_rmse_ranking.png",
        CHARTS / "weekly_mae_ranking.png",
        CHARTS / "weekly_forecasts_overlaid.png",
        CHARTS / "lstm_loss_curves.png",
        CHARTS / "lstm_test_week.png",
        CHARTS / "lstm_test_month.png",
        CHARTS / "lstm_recursive_week_demo.png",
        CHARTS / "lstm_error_distribution.png",
    ]

    checks = []
    checks.extend(check_exists(required_source))
    checks.extend(check_exists(required_curated))
    checks.extend(check_exists(required_results))
    checks.extend(check_exists(required_charts))
    checks.append(check_sarima_147())
    checks.extend(check_forecast_alignment())
    checks.append(check_no_absolute_paths())
    checks.extend(check_nonzero_metrics())
    checks.append(check_weekly_hourly_separation())
    checks.append(check_recursive_flag())
    checks.extend(check_lstm_quality())
    checks.append(check_readme_commands())
    checks.append(check_pytest())

    out = pd.DataFrame(checks)
    out.to_csv(RESULTS / "submission_validation.csv", index=False)

    failed = out[~out["passed"]]
    print(out)
    if len(failed):
        print("Validation failed checks:")
        print(failed[["check", "detail"]])


if __name__ == "__main__":
    main()
