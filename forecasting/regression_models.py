from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from forecasting.charts import create_regression_forecast_comparison, create_regression_importance_chart
from forecasting.scoring import score_row
from forecasting.settings import Settings


NON_FEATURE_COLUMNS = {"timestamp", "germany_load_mw", "weather_location_note"}


def _param_grid(grid: dict[str, list]) -> list[dict[str, object]]:
    keys = list(grid.keys())
    values = [grid[k] for k in keys]
    combos = []
    for v in itertools.product(*values):
        combos.append(dict(zip(keys, v)))
    return combos


def _bounded_candidates(
    combos: list[dict[str, object]],
    seed: int,
    max_candidates: int = 8,
) -> list[dict[str, object]]:
    if len(combos) <= max_candidates:
        return combos
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(combos), size=max_candidates, replace=False)
    return [combos[int(i)] for i in sorted(idx)]


def _feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLUMNS]


def _cv_score(model_name: str, params: dict[str, object], X: pd.DataFrame, y: pd.Series, splits: int, seed: int) -> float:
    tscv = TimeSeriesSplit(n_splits=splits)
    rmses = []
    for tr, va in tscv.split(X):
        X_tr, X_va = X.iloc[tr], X.iloc[va]
        y_tr, y_va = y.iloc[tr], y.iloc[va]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)

        if model_name == "Extra Trees":
            model = ExtraTreesRegressor(random_state=seed, n_jobs=-1, **params)
        else:
            model = HistGradientBoostingRegressor(random_state=seed, **params)

        model.fit(X_tr_s, y_tr)
        pred = model.predict(X_va_s)
        rmses.append(np.sqrt(mean_squared_error(y_va, pred)))
    return float(np.mean(rmses))


def _train_best_model(model_name: str, params: dict[str, object], X_train: pd.DataFrame, y_train: pd.Series, seed: int):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    if model_name == "Extra Trees":
        model = ExtraTreesRegressor(random_state=seed, n_jobs=-1, **params)
    else:
        model = HistGradientBoostingRegressor(random_state=seed, **params)
    model.fit(X_train_s, y_train)
    return model, scaler


def _build_recursive_row(
    t: pd.Timestamp,
    base_row: pd.Series,
    load_history: list[float],
    timestamps: list[pd.Timestamp],
) -> dict[str, float]:
    row = {}
    week_num = t.isocalendar().week
    month_num = t.month
    row["week_number"] = week_num
    row["month_number"] = month_num
    row["quarter_number"] = t.quarter
    row["year_number"] = t.year
    row["sin_week"] = np.sin(2 * np.pi * week_num / 52)
    row["cos_week"] = np.cos(2 * np.pi * week_num / 52)
    row["sin_month"] = np.sin(2 * np.pi * month_num / 12)
    row["cos_month"] = np.cos(2 * np.pi * month_num / 12)

    for c in [
        "holiday_days",
        "holiday_week",
        "christmas_new_year_week",
        "temperature_2m_mean",
        "temperature_2m_min",
        "temperature_2m_max",
        "temperature_range",
        "heating_degree_proxy",
        "cooling_degree_proxy",
    ]:
        row[c] = float(base_row[c])

    arr = np.array(load_history, dtype=float)

    def lag_value(lag: int) -> float:
        if len(arr) - lag < 0:
            return np.nan
        return float(arr[-lag])

    for lag in [1, 2, 4, 6, 13, 26, 52, 53, 104]:
        row[f"load_lag_{lag}"] = lag_value(lag)

    for lag in [1, 2, 4, 13, 26, 52]:
        prev_t = t - pd.Timedelta(weeks=lag)
        idx = {x: i for i, x in enumerate(timestamps)}
        row[f"temp_mean_lag_{lag}"] = float(base_row["temperature_2m_mean"])
        if prev_t in idx:
            row[f"temp_mean_lag_{lag}"] = float(base_row["temperature_2m_mean"])

    def roll(window: int, stat: str) -> float:
        if len(arr) < window + 1:
            return np.nan
        vals = arr[-window:]
        if stat == "mean":
            return float(np.mean(vals))
        if stat == "std":
            return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        if stat == "min":
            return float(np.min(vals))
        if stat == "max":
            return float(np.max(vals))
        if stat == "median":
            return float(np.median(vals))
        raise ValueError("Unknown stat")

    row["load_roll_median_4"] = roll(4, "median")
    for w in [8, 13, 26, 52]:
        row[f"load_roll_mean_{w}"] = roll(w, "mean")
    for w in [8, 13, 26, 52]:
        row[f"load_roll_std_{w}"] = roll(w, "std")
    row["load_roll_min_13"] = roll(13, "min")
    row["load_roll_max_13"] = roll(13, "max")

    row["temp_roll_mean_4"] = float(base_row["temperature_2m_mean"])
    row["temp_roll_mean_13"] = float(base_row["temperature_2m_mean"])
    row["temp_roll_mean_26"] = float(base_row["temperature_2m_mean"])

    row["interaction_load52_holiday_week"] = row["load_lag_52"] * row["holiday_week"] if not np.isnan(row["load_lag_52"]) else np.nan
    row["interaction_temp_holiday_week"] = row["temperature_2m_mean"] * row["holiday_week"]
    row["interaction_hdd_sin_week"] = row["heating_degree_proxy"] * row["sin_week"]
    return row


def _recursive_forecast(
    model,
    scaler: StandardScaler,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.Series:
    load_history = train_df["germany_load_mw"].tolist()
    timestamps = train_df["timestamp"].tolist()
    preds = []
    for r in test_df.itertuples(index=False):
        base_row = pd.Series(r._asdict())
        t = pd.Timestamp(base_row["timestamp"])
        x = _build_recursive_row(t, base_row, load_history, timestamps)
        x_df = pd.DataFrame([x])[feature_columns]
        x_df = x_df.ffill(axis=1).fillna(0)
        x_s = scaler.transform(x_df)
        yhat = float(model.predict(x_s)[0])
        preds.append(yhat)
        load_history.append(yhat)
        timestamps.append(t)
    return pd.Series(preds, index=test_df.index)


def run_regressors(settings: Settings, features_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = features_df.dropna().copy().reset_index(drop=True)
    split = df["timestamp"].max() - pd.DateOffset(years=settings.data["time"]["test_years"])
    train = df[df["timestamp"] <= split].copy()
    test = df[df["timestamp"] > split].copy()

    feature_columns = _feature_cols(df)
    X_train = train[feature_columns]
    y_train = train["germany_load_mw"]

    grids = {
        "Extra Trees": _bounded_candidates(
            _param_grid(settings.data["regressors"]["extra_trees_grid"]),
            seed=settings.seed,
            max_candidates=8,
        ),
        "HistGradientBoosting": _bounded_candidates(
            _param_grid(settings.data["regressors"]["hist_gb_grid"]),
            seed=settings.seed + 1,
            max_candidates=8,
        ),
    }

    cv_rows = []
    selected_rows = []
    pred_rows = []
    score_rows = []
    imp_rows = []

    for model_name, candidates in grids.items():
        best_rmse = float("inf")
        best_params = None
        t0_all = time.perf_counter()
        for params in candidates:
            t0 = time.perf_counter()
            rmse_cv = _cv_score(
                model_name,
                params,
                X_train,
                y_train,
                settings.data["regressors"]["tscv_splits"],
                settings.seed,
            )
            runtime = time.perf_counter() - t0
            row = {"model": model_name, "cv_rmse": rmse_cv, "runtime_seconds": runtime, **params}
            cv_rows.append(row)
            if rmse_cv < best_rmse:
                best_rmse = rmse_cv
                best_params = params

        model, scaler = _train_best_model(model_name, best_params, X_train, y_train, settings.seed)
        forecast = _recursive_forecast(model, scaler, train, test, feature_columns)

        pred_df = pd.DataFrame(
            {
                "timestamp": test["timestamp"],
                "actual": test["germany_load_mw"],
                "forecast": forecast.values,
                "model": model_name,
                "uses_future_actual_load": False,
            }
        )
        pred_rows.append(pred_df)

        score = score_row(
            model=model_name,
            actual=test["germany_load_mw"],
            forecast=forecast,
            training_series=train["germany_load_mw"],
            seasonal_period=settings.data["time"]["seasonal_period"],
            forecast_design="recursive multi-step weekly forecast using predicted load lags",
            runtime_seconds=time.perf_counter() - t0_all,
        )
        score_rows.append(score)

        selected_rows.append({"model": model_name, "selected_parameters": str(best_params), "best_cv_rmse": best_rmse})

        X_test = test[feature_columns].fillna(0)
        X_test_s = scaler.transform(X_test)
        perm = permutation_importance(
            model,
            X_test_s,
            test["germany_load_mw"],
            n_repeats=10,
            random_state=settings.seed,
            scoring="neg_mean_absolute_error",
        )
        imp_df = pd.DataFrame(
            {
                "model": model_name,
                "feature": feature_columns,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        imp_rows.append(imp_df)

    cv_df = pd.DataFrame(cv_rows)
    pred_all = pd.concat(pred_rows, ignore_index=True)
    score_df = pd.DataFrame(score_rows)
    selected_df = pd.DataFrame(selected_rows)
    imp_all = pd.concat(imp_rows, ignore_index=True)

    cv_df.to_csv(settings.paths.results_dir / "regression_cv_summary.csv", index=False)
    pred_all.to_csv(settings.paths.results_dir / "regression_predictions.csv", index=False)
    score_df.to_csv(settings.paths.results_dir / "regression_scores.csv", index=False)
    selected_df.to_csv(settings.paths.results_dir / "regression_selected_parameters.csv", index=False)
    imp_all.to_csv(settings.paths.results_dir / "permutation_importance.csv", index=False)

    create_regression_forecast_comparison(pred_all, settings.paths.charts_dir, settings.data["plot"]["dpi"])

    for m in ["HistGradientBoosting", "Extra Trees"]:
        create_regression_importance_chart(
            imp_all[imp_all["model"] == m],
            m,
            settings.paths.charts_dir,
            settings.data["plot"]["dpi"],
        )

    return cv_df, pred_all, score_df, selected_df
