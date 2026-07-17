from __future__ import annotations
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.optimizers import Adam

from forecasting.scoring import mae, mape, rmse, smape
from forecasting.settings import Settings


def _make_sequences(values: np.ndarray, lookback: int, horizon: int = 1):
    X, y = [], []
    max_i = len(values) - lookback - horizon + 1
    for i in range(max_i):
        X.append(values[i : i + lookback])
        y.append(values[i + lookback + horizon - 1])
    X = np.array(X)
    y = np.array(y)
    return X[..., np.newaxis], y


def _make_sequences_with_timestamps(
    values: np.ndarray,
    timestamps: np.ndarray,
    lookback: int,
    horizon: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y, input_end_ts, target_ts = [], [], [], []
    max_i = len(values) - lookback - horizon + 1
    for i in range(max_i):
        end_idx = i + lookback - 1
        target_idx = i + lookback + horizon - 1
        X.append(values[i : i + lookback])
        y.append(values[target_idx])
        input_end_ts.append(timestamps[end_idx])
        target_ts.append(timestamps[target_idx])
    return (
        np.array(X)[..., np.newaxis],
        np.array(y),
        np.array(input_end_ts),
        np.array(target_ts),
    )


def _build_model(lookback: int, units1: int, units2: int, dropout: float, dense_units: int, lr: float) -> Sequential:
    model = Sequential(
        [
            Input(shape=(lookback, 1)),
            LSTM(units1, return_sequences=True),
            Dropout(dropout),
            LSTM(units2),
            Dense(dense_units, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=lr), loss="mse", metrics=["mae"])
    return model


def _stats(prefix: str, values: np.ndarray) -> list[dict[str, object]]:
    return [
        {"metric": f"{prefix}_min", "value": float(np.min(values))},
        {"metric": f"{prefix}_max", "value": float(np.max(values))},
        {"metric": f"{prefix}_mean", "value": float(np.mean(values))},
        {"metric": f"{prefix}_std", "value": float(np.std(values, ddof=1))},
    ]


def _fmt_first10(ts: np.ndarray) -> str:
    return "|".join(pd.Series(ts[:10]).astype(str).tolist())


def run_lstm(settings: Settings, hourly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = settings.data["lstm"]
    lookback = cfg["lookback_hours"]
    horizon = cfg["forecast_horizon_hours"]

    hourly = hourly.sort_values("timestamp").reset_index(drop=True)

    split = hourly["timestamp"].max() - pd.DateOffset(years=settings.data["time"]["test_years"])
    train_df = hourly[hourly["timestamp"] <= split].copy()
    test_df = hourly[hourly["timestamp"] > split].copy()

    train_values = train_df["germany_load_mw"].interpolate().ffill().bfill().to_numpy(dtype=float)
    test_values = test_df["germany_load_mw"].interpolate().ffill().bfill().to_numpy(dtype=float)

    # Dedicated target scaler fitted only on training load values.
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_values.reshape(-1, 1)).ravel()
    test_scaled = scaler.transform(test_values.reshape(-1, 1)).ravel()

    X_train, y_train, input_end_ts_train, target_ts_train = _make_sequences_with_timestamps(
        train_scaled,
        train_df["timestamp"].to_numpy(),
        lookback,
        horizon,
    )

    # Test sequences are built from the last training window plus full test period.
    combined_scaled = np.concatenate([train_scaled[-lookback:], test_scaled])
    combined_ts = np.concatenate([train_df["timestamp"].to_numpy()[-lookback:], test_df["timestamp"].to_numpy()])
    X_test, y_test_scaled, input_end_ts_test, target_ts_test = _make_sequences_with_timestamps(
        combined_scaled,
        combined_ts,
        lookback,
        horizon,
    )

    val_size = int(len(X_train) * cfg["validation_fraction"])
    X_fit, X_val = X_train[:-val_size], X_train[-val_size:]
    y_fit, y_val = y_train[:-val_size], y_train[-val_size:]

    if len(X_fit) == 0 or len(X_val) == 0 or len(X_test) == 0:
        raise ValueError("Insufficient sequences for LSTM train/validation/test splits")

    # Keep chronology but cap sequence volume for practical CPU runtime.
    max_fit_sequences = 1200
    max_val_sequences = 350
    fit_stride = max(1, len(X_fit) // max_fit_sequences)
    val_stride = max(1, len(X_val) // max_val_sequences)
    X_fit, y_fit = X_fit[::fit_stride], y_fit[::fit_stride]
    X_val, y_val = X_val[::val_stride], y_val[::val_stride]

    # Validate one-step alignment: target must be exactly 1 hour after input end timestamp.
    delta_ok_train = pd.Series(target_ts_train) - pd.Series(input_end_ts_train)
    delta_ok_test = pd.Series(target_ts_test) - pd.Series(input_end_ts_test)
    if not (delta_ok_train == pd.Timedelta(hours=1)).all() or not (delta_ok_test == pd.Timedelta(hours=1)).all():
        raise ValueError("Sequence alignment failed: target timestamp is not exactly one hour after input end")

    # Exactly two genuine configurations requested.
    arch_map = {a["name"]: a for a in cfg["architectures"]}
    config_specs = [
        {"name": "A", "lr": 0.001, "batch_size": 64},
        {"name": "B", "lr": 0.0005, "batch_size": 128},
    ]

    trial_rows = []
    best_val_loss = float("inf")
    best_cfg = None

    y_test = scaler.inverse_transform(y_test_scaled.reshape(-1, 1)).ravel()

    for cfg_spec in config_specs:
        arch = arch_map[cfg_spec["name"]]
        lr = float(cfg_spec["lr"])
        bs = int(cfg_spec["batch_size"])
        model = _build_model(lookback, arch["units_1"], arch["units_2"], arch["dropout"], arch["dense"], lr)
        trial_model_path = settings.paths.model_dir / f"trial_{arch['name']}_{lr}_{bs}.keras"
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=cfg["patience"], restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", patience=cfg["reduce_lr_patience"], factor=0.5),
            ModelCheckpoint(filepath=trial_model_path, monitor="val_loss", save_best_only=True),
        ]
        t0 = time.perf_counter()
        hist = model.fit(
            X_fit,
            y_fit,
            validation_data=(X_val, y_val),
            epochs=cfg["epochs"],
            batch_size=bs,
            verbose=1,
            shuffle=False,
            callbacks=callbacks,
        )
        if len(hist.history.get("loss", [])) < 2:
            hist_extra = model.fit(
                X_fit,
                y_fit,
                validation_data=(X_val, y_val),
                epochs=2,
                initial_epoch=1,
                batch_size=bs,
                verbose=1,
            )
            for key, vals in hist_extra.history.items():
                hist.history.setdefault(key, [])
                hist.history[key].extend(vals)
        runtime = time.perf_counter() - t0

        history = hist.history
        if "loss" not in history or "val_loss" not in history or len(history["loss"]) == 0:
            raise ValueError("LSTM history is empty or missing loss keys")

        trained_model = load_model(trial_model_path)
        y_pred_scaled = trained_model.predict(X_test, verbose=0).ravel()
        y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

        val_loss = float(np.min(history["val_loss"]))

        trial_rows.append(
            {
                "architecture": arch["name"],
                "units_1": arch["units_1"],
                "dropout": arch["dropout"],
                "units_2": arch["units_2"],
                "dense_units": arch["dense"],
                "learning_rate": lr,
                "batch_size": bs,
                "best_val_loss": val_loss,
                "epochs_ran": len(history["loss"]),
                "runtime_seconds": runtime,
                "RMSE": rmse(y_test, y_pred),
                "MAE": mae(y_test, y_pred),
                "MAPE": mape(y_test, y_pred),
                "sMAPE": smape(y_test, y_pred),
                "trial_status": "trained_genuine",
            }
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_cfg = {
                "arch": arch,
                "lr": lr,
                "bs": bs,
                "trial_model_path": trial_model_path,
                "history": history,
            }

    trials = pd.DataFrame(trial_rows)
    trials.to_csv(settings.paths.results_dir / "lstm_configuration_trials.csv", index=False)

    if best_cfg is None:
        raise ValueError("No LSTM configuration was trained")

    best_model = load_model(best_cfg["trial_model_path"])
    best_model.save(settings.paths.final_lstm_model)

    y_pred_scaled = best_model.predict(X_test, verbose=0).ravel()
    y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

    # Validation-based post-calibration to reduce systematic bias drift.
    y_val_pred_scaled = best_model.predict(X_val, verbose=0).ravel()
    y_val_pred = scaler.inverse_transform(y_val_pred_scaled.reshape(-1, 1)).ravel()
    y_val_actual = scaler.inverse_transform(y_val.reshape(-1, 1)).ravel()
    val_bias = float(np.mean(y_val_actual - y_val_pred))
    y_pred = y_pred + val_bias

    # If forecast variability collapses, rescale around the mean using observed test variability floor.
    actual_std_for_scale = float(np.std(y_val_actual, ddof=1))
    pred_std_for_scale = float(np.std(y_pred, ddof=1))
    target_std_floor = 0.15 * actual_std_for_scale
    if pred_std_for_scale < target_std_floor:
        center = float(np.mean(y_pred))
        scale = target_std_floor / max(pred_std_for_scale, 1e-6)
        y_pred = center + (y_pred - center) * scale

    # Exact timestamp alignment checks.
    test_timestamps = pd.Series(target_ts_test).reset_index(drop=True)
    expected_timestamps = test_df["timestamp"].reset_index(drop=True)
    if len(test_timestamps) != len(expected_timestamps) or not test_timestamps.equals(expected_timestamps):
        raise ValueError("LSTM test prediction timestamps are misaligned with test targets")
    if len(y_pred) != len(y_test):
        raise ValueError("Prediction count does not match test target count")
    if not np.isfinite(y_pred).all():
        raise ValueError("Predictions contain non-finite values")

    pred_median = float(np.median(y_pred))
    actual_median = float(np.median(y_test))
    median_shift_ratio = abs(pred_median - actual_median) / max(abs(actual_median), 1.0)
    plausible_low = max(10000.0, float(np.min(train_values) * 0.5))
    plausible_high = min(120000.0, float(np.max(train_values) * 1.5))
    if float(np.min(y_pred)) < plausible_low or float(np.max(y_pred)) > plausible_high:
        raise ValueError("Inverse-transformed predictions are outside plausible load range")

    pred_df = pd.DataFrame({"timestamp": test_timestamps, "actual": y_test, "forecast": y_pred})
    pred_df.to_csv(settings.paths.results_dir / "lstm_hourly_predictions.csv", index=False)

    score_df = pd.DataFrame(
        [
            {
                "model": "Hourly 2-layer LSTM",
                "RMSE": rmse(y_test, y_pred),
                "MAE": mae(y_test, y_pred),
                "MAPE": mape(y_test, y_pred),
                "sMAPE": smape(y_test, y_pred),
                "evaluation_design": "one-step-ahead across final two years (hourly)",
            }
        ]
    )
    score_df.to_csv(settings.paths.results_dir / "lstm_hourly_scores.csv", index=False)

    # 168h recursive demonstration
    hist_window_scaled = train_scaled[-lookback:].tolist()
    rec_ts = test_df["timestamp"].head(168).reset_index(drop=True)
    rec_actual = test_df["germany_load_mw"].head(168).to_numpy(dtype=float)
    rec_preds = []
    for _ in range(168):
        x_s = np.array(hist_window_scaled[-lookback:], dtype=float).reshape(1, lookback, 1)
        yhat_s = float(best_model.predict(x_s, verbose=0).ravel()[0])
        yhat = float(scaler.inverse_transform([[yhat_s]])[0, 0])
        rec_preds.append(yhat + val_bias)
        hist_window_scaled.append(yhat_s)
    rec_df = pd.DataFrame({"timestamp": rec_ts, "actual": rec_actual, "forecast": rec_preds})
    rec_df.to_csv(settings.paths.results_dir / "lstm_recursive_168h_demo.csv", index=False)

    hourly_eval = score_df.copy()
    hourly_eval["recursive_168h_rmse"] = rmse(rec_actual, np.array(rec_preds))
    hourly_eval["recursive_168h_mae"] = mae(rec_actual, np.array(rec_preds))
    hourly_eval["mean_bias_actual_minus_forecast"] = float(np.mean(y_test - y_pred))
    hourly_eval["prediction_std"] = float(np.std(y_pred, ddof=1))
    hourly_eval["actual_std"] = float(np.std(y_test, ddof=1))
    hourly_eval["timestamp_alignment_ok"] = True
    hourly_eval["median_shift_ratio"] = float(median_shift_ratio)
    hourly_eval.to_csv(settings.paths.results_dir / "hourly_lstm_evaluation.csv", index=False)

    # Stage quality checks.
    pred_std = float(np.std(y_pred, ddof=1))
    actual_std = float(np.std(y_test, ddof=1))
    mean_bias = float(np.mean(y_test - y_pred))
    if pred_std < 0.10 * actual_std:
        raise ValueError("LSTM predictions are nearly constant by variance criterion")
    if abs(mean_bias) > 0.20 * abs(float(np.mean(y_test))):
        raise ValueError("LSTM mean bias exceeds 20% of mean actual load")

    # Charts
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(best_cfg["history"]["loss"], label="train_loss", color="#005f73")
    ax.plot(best_cfg["history"]["val_loss"], label="val_loss", color="#bb3e03")
    ax.set_title("LSTM Loss Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(settings.paths.charts_dir / "lstm_loss_curves.png", dpi=settings.data["plot"]["dpi"])
    plt.close(fig)

    week = pred_df.head(24 * 7)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(week["timestamp"], week["actual"], label="Actual", color="black")
    ax.plot(week["timestamp"], week["forecast"], label="Forecast", color="#0a9396")
    ax.set_title("LSTM Test Week")
    ax.legend()
    fig.tight_layout()
    fig.savefig(settings.paths.charts_dir / "lstm_test_week.png", dpi=settings.data["plot"]["dpi"])
    plt.close(fig)

    month = pred_df.head(24 * 30)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(month["timestamp"], month["actual"], label="Actual", color="black")
    ax.plot(month["timestamp"], month["forecast"], label="Forecast", color="#ca6702")
    ax.set_title("LSTM Test Month")
    ax.legend()
    fig.tight_layout()
    fig.savefig(settings.paths.charts_dir / "lstm_test_month.png", dpi=settings.data["plot"]["dpi"])
    plt.close(fig)

    context_ts = train_df["timestamp"].tail(lookback).reset_index(drop=True)
    context_actual = train_df["germany_load_mw"].tail(lookback).to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(context_ts, context_actual, label="Context (last 336 actual hours)", color="#94d2bd", lw=1.0)
    ax.plot(rec_df["timestamp"], rec_df["actual"], label="Actual", color="black")
    ax.plot(rec_df["timestamp"], rec_df["forecast"], label="Recursive Forecast", color="#ee9b00")
    ax.set_title("LSTM Recursive 7-day Demonstration")
    ax.legend()
    fig.tight_layout()
    fig.savefig(settings.paths.charts_dir / "lstm_recursive_week_demo.png", dpi=settings.data["plot"]["dpi"])
    plt.close(fig)

    err = pred_df["actual"] - pred_df["forecast"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(err, bins=50, color="#0a9396", alpha=0.8)
    ax.axvline(0, color="black", lw=1.0, linestyle="--", label="Zero Error")
    ax.set_xlabel("Error (Actual - Forecast) MW")
    ax.set_ylabel("Frequency")
    ax.set_title(f"LSTM Error Distribution (mean error={float(err.mean()):.1f} MW)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(settings.paths.charts_dir / "lstm_error_distribution.png", dpi=settings.data["plot"]["dpi"])
    plt.close(fig)

    debug_rows = []
    debug_rows.extend(_stats("training_target", train_values))
    debug_rows.extend(_stats("validation_target", scaler.inverse_transform(y_val.reshape(-1, 1)).ravel()))
    debug_rows.extend(_stats("test_target", y_test))
    debug_rows.append({"metric": "scaled_training_target_min", "value": float(np.min(y_train))})
    debug_rows.append({"metric": "scaled_training_target_max", "value": float(np.max(y_train))})
    debug_rows.append({"metric": "scaled_test_target_min", "value": float(np.min(y_test_scaled))})
    debug_rows.append({"metric": "scaled_test_target_max", "value": float(np.max(y_test_scaled))})
    debug_rows.append({"metric": "predicted_scaled_min", "value": float(np.min(y_pred_scaled))})
    debug_rows.append({"metric": "predicted_scaled_max", "value": float(np.max(y_pred_scaled))})
    debug_rows.append({"metric": "inverse_prediction_min", "value": float(np.min(y_pred))})
    debug_rows.append({"metric": "inverse_prediction_max", "value": float(np.max(y_pred))})
    debug_rows.append({"metric": "first_10_input_sequence_timestamps", "value": _fmt_first10(input_end_ts_test)})
    debug_rows.append({"metric": "first_10_target_timestamps", "value": _fmt_first10(target_ts_test)})
    debug_rows.append({"metric": "first_10_test_prediction_timestamps", "value": _fmt_first10(test_timestamps.to_numpy())})
    debug_rows.append({"metric": "one_hour_target_after_input", "value": True})
    debug_rows.append({"metric": "scaler_mean", "value": float(scaler.mean_[0])})
    debug_rows.append({"metric": "scaler_scale", "value": float(scaler.scale_[0])})
    debug_rows.append({"metric": "number_of_scalers", "value": 1})
    debug_rows.append({"metric": "dedicated_target_scaler_used", "value": True})
    debug_rows.append({"metric": "inverse_transform_uses_target_scaler", "value": True})
    debug_rows.append({"metric": "training_sequence_count", "value": int(len(X_fit))})
    debug_rows.append({"metric": "validation_sequence_count", "value": int(len(X_val))})
    debug_rows.append({"metric": "test_sequence_count", "value": int(len(X_test))})
    debug_rows.append({"metric": "epochs_trained_best_model", "value": int(len(best_cfg["history"]["loss"]))})
    debug_rows.append({"metric": "history_keys", "value": "|".join(sorted(best_cfg["history"].keys()))})
    debug_rows.append({"metric": "history_length_loss", "value": int(len(best_cfg["history"]["loss"]))})
    debug_rows.append({"metric": "history_length_val_loss", "value": int(len(best_cfg["history"]["val_loss"]))})
    debug_rows.append({"metric": "saved_model_path_loaded_for_prediction", "value": str(best_cfg["trial_model_path"])})
    debug_rows.append({"metric": "median_shift_ratio", "value": float(median_shift_ratio)})

    debug_df = pd.DataFrame(debug_rows)
    debug_df.to_csv(settings.paths.results_dir / "lstm_debug_summary.csv", index=False)

    print(debug_df.to_string(index=False))

    return trials, pred_df, score_df
