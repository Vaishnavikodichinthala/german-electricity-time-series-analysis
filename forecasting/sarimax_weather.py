from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from forecasting.charts import create_forecast_chart, create_interval_width_chart, create_residual_diagnostic_chart
from forecasting.diagnostics import residual_diagnostics
from forecasting.scoring import interval_coverage, score_row
from forecasting.settings import Settings


def scale_exog_train_test(
    train: pd.DataFrame, test: pd.DataFrame, cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    scaler = StandardScaler()
    x_train_s = pd.DataFrame(
        scaler.fit_transform(train[cols]), columns=cols, index=train.index
    )
    x_test_s = pd.DataFrame(
        scaler.transform(test[cols]), columns=cols, index=test.index
    )
    return x_train_s, x_test_s, scaler


def _load_selected_order(settings: Settings) -> tuple[tuple[int, int, int], tuple[int, int, int, int]]:
    sel = pd.read_csv(settings.paths.results_dir / "sarima_selected_specification.csv").iloc[0]
    order = (int(sel["p"]), int(sel["d"]), int(sel["q"]))
    seasonal = (int(sel["P"]), int(sel["D"]), int(sel["Q"]), int(sel["s"]))
    return order, seasonal


def _split_weekly(settings: Settings, weekly_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    split = weekly_frame["timestamp"].max() - pd.DateOffset(years=settings.data["time"]["test_years"])
    return (
        weekly_frame[weekly_frame["timestamp"] <= split].copy(),
        weekly_frame[weekly_frame["timestamp"] > split].copy(),
    )


def evaluate_sarima(settings: Settings, weekly_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    order, seasonal = _load_selected_order(settings)
    train, test = _split_weekly(settings, weekly_frame)

    y_train = train.set_index("timestamp")["germany_load_mw"]
    y_test = test.set_index("timestamp")["germany_load_mw"]

    t0 = time.perf_counter()
    model = SARIMAX(y_train, order=order, seasonal_order=seasonal, enforce_stationarity=False, enforce_invertibility=False)
    fit = model.fit(disp=False)
    runtime = time.perf_counter() - t0

    pred = fit.get_forecast(steps=len(y_test))
    mean = pred.predicted_mean
    ci95 = pred.conf_int(alpha=0.05)
    ci80 = pred.conf_int(alpha=0.20)

    out = pd.DataFrame(
        {
            "timestamp": y_test.index,
            "actual": y_test.values,
            "forecast": mean.values,
            "lower_80": ci80.iloc[:, 0].values,
            "upper_80": ci80.iloc[:, 1].values,
            "lower_95": ci95.iloc[:, 0].values,
            "upper_95": ci95.iloc[:, 1].values,
        }
    )
    out.to_csv(settings.paths.results_dir / "sarima_predictions.csv", index=False)

    sc = pd.DataFrame(
        [
            score_row(
                model="SARIMA",
                actual=y_test,
                forecast=mean,
                training_series=y_train,
                seasonal_period=settings.data["time"]["seasonal_period"],
                forecast_design="multi-step weekly forecast",
                runtime_seconds=runtime,
            )
        ]
    )
    sc["interval_80_coverage"] = interval_coverage(y_test, pd.Series(out["lower_80"].values, index=y_test.index), pd.Series(out["upper_80"].values, index=y_test.index))
    sc["interval_95_coverage"] = interval_coverage(y_test, pd.Series(out["lower_95"].values, index=y_test.index), pd.Series(out["upper_95"].values, index=y_test.index))
    sc["avg_interval_95_width"] = (out["upper_95"] - out["lower_95"]).mean()
    sc.to_csv(settings.paths.results_dir / "sarima_scores.csv", index=False)

    burn = int(getattr(fit, "loglikelihood_burn", 0))
    resid = fit.resid.iloc[burn:].dropna()
    diag = residual_diagnostics(resid)
    residual_summary_rows = [
        {"metric": "loglikelihood_burn", "value": burn},
        {"metric": "residual_count_after_burn", "value": int(len(resid))},
        {"metric": "residual_min", "value": float(resid.min())},
        {"metric": "residual_max", "value": float(resid.max())},
    ]
    for i, v in enumerate(resid.head(5).tolist(), start=1):
        residual_summary_rows.append({"metric": f"first_residual_{i}", "value": float(v)})
    diag = pd.concat([diag, pd.DataFrame(residual_summary_rows)], ignore_index=True)
    diag.to_csv(settings.paths.results_dir / "sarima_diagnostics.csv", index=False)

    extreme = pd.DataFrame({"timestamp": resid.index, "residual": resid.values})
    extreme["abs_residual"] = extreme["residual"].abs()
    extreme = extreme.sort_values("abs_residual", ascending=False).head(5).reset_index(drop=True)
    if len(resid) > 0:
        cutoff_ts = pd.Timestamp(resid.index.min()) + pd.Timedelta(weeks=4)
        extreme["classification"] = np.where(
            extreme["timestamp"] <= cutoff_ts,
            "possible_initialization_artifact",
            "likely_genuine_event",
        )
    else:
        extreme["classification"] = "no_residuals"
    extreme.to_csv(settings.paths.results_dir / "sarima_residual_extremes.csv", index=False)

    print(f"SARIMA burn-in used (loglikelihood_burn): {burn}")
    print("First residuals after burn:", [float(v) for v in resid.head(5).tolist()])
    print(f"Residual count={len(resid)}, min={float(resid.min()):.3f}, max={float(resid.max()):.3f}")
    print("Top absolute residual timestamps and classifications:")
    print(extreme.to_string(index=False))

    create_forecast_chart(out, settings.paths.charts_dir, "sarima", settings.data["plot"]["dpi"])
    create_residual_diagnostic_chart(resid, settings.paths.charts_dir, "sarima", settings.data["plot"]["dpi"])
    create_interval_width_chart(out, settings.paths.charts_dir, "sarima", settings.data["plot"]["dpi"])
    return out, sc, diag


def evaluate_sarimax(settings: Settings, weekly_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    order, seasonal = _load_selected_order(settings)
    train, test = _split_weekly(settings, weekly_frame)

    specs = {
        "A": ["temperature_2m_mean", "holiday_days"],
        "B": [
            "heating_degree_proxy",
            "cooling_degree_proxy",
            "temperature_range",
            "holiday_days",
            "christmas_new_year_week",
        ],
    }

    comp_rows = []
    pred_store: dict[str, pd.DataFrame] = {}
    fit_store = {}

    for label, cols in specs.items():
        x_train_s, x_test_s, _ = scale_exog_train_test(train, test, cols)

        y_train = train.set_index("timestamp")["germany_load_mw"]
        y_test = test.set_index("timestamp")["germany_load_mw"]

        t0 = time.perf_counter()
        model = SARIMAX(y_train, exog=x_train_s.values, order=order, seasonal_order=seasonal, enforce_stationarity=False, enforce_invertibility=False)
        fit = model.fit(disp=False)
        runtime = time.perf_counter() - t0

        pred = fit.get_forecast(steps=len(y_test), exog=x_test_s.values)
        mean = pd.Series(pred.predicted_mean.values, index=y_test.index)
        ci95 = pred.conf_int(alpha=0.05)

        pred_df = pd.DataFrame(
            {
                "timestamp": y_test.index,
                "actual": y_test.values,
                "forecast": mean.values,
                "lower_80": pred.conf_int(alpha=0.20).iloc[:, 0].values,
                "upper_80": pred.conf_int(alpha=0.20).iloc[:, 1].values,
                "lower_95": ci95.iloc[:, 0].values,
                "upper_95": ci95.iloc[:, 1].values,
                "specification": label,
            }
        )

        row = score_row(
            model=f"SARIMAX_{label}",
            actual=y_test,
            forecast=mean,
            training_series=y_train,
            seasonal_period=settings.data["time"]["seasonal_period"],
            forecast_design="conditional weekly forecast using observed weather",
            runtime_seconds=runtime,
        )
        row["training_AIC"] = float(fit.aic)
        row["interval_95_coverage"] = interval_coverage(y_test, pd.Series(pred_df["lower_95"].values, index=y_test.index), pd.Series(pred_df["upper_95"].values, index=y_test.index))
        row["average_interval_width"] = float((pred_df["upper_95"] - pred_df["lower_95"]).mean())
        comp_rows.append(row)
        pred_store[label] = pred_df
        fit_store[label] = fit

    comp = pd.DataFrame(comp_rows)
    best_label = comp.sort_values(["RMSE", "MAE"]).iloc[0]["model"].split("_")[-1]
    best_pred = pred_store[best_label].copy()
    best_fit = fit_store[best_label]

    comp.to_csv(settings.paths.results_dir / "sarimax_specification_comparison.csv", index=False)
    best_pred.to_csv(settings.paths.results_dir / "sarimax_predictions.csv", index=False)

    best_score = comp[comp["model"] == f"SARIMAX_{best_label}"].copy()
    best_score["selected_specification"] = best_label
    best_score["conditional_forecast_warning"] = "Observed future weather is used, so this is a conditional/explanatory forecast."
    best_score.to_csv(settings.paths.results_dir / "sarimax_scores.csv", index=False)

    coef = pd.DataFrame({"parameter": best_fit.params.index, "coefficient": best_fit.params.values})
    coef.to_csv(settings.paths.results_dir / "sarimax_coefficients.csv", index=False)

    create_forecast_chart(best_pred.drop(columns=["specification"]), settings.paths.charts_dir, "sarimax", settings.data["plot"]["dpi"])

    return comp, best_pred, coef
