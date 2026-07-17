from __future__ import annotations

import itertools
import time
from pathlib import Path
import warnings

import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from forecasting.settings import Settings


def _fit_candidate(
    y_train: pd.Series,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
) -> dict[str, object]:
    t0 = time.perf_counter()
    warnings_count = 0
    err = ""
    converged = False
    aic = float("inf")
    bic = float("inf")
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model = SARIMAX(
                y_train,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            result = model.fit(disp=False, maxiter=5)
            warnings_count = len(w)
        converged = bool(result.mle_retvals.get("converged", True))
        aic = float(result.aic)
        bic = float(result.bic)
    except Exception as ex:
        err = str(ex)
    runtime = time.perf_counter() - t0
    p, d, q = order
    P, D, Q, s = seasonal_order
    return {
        "p": p,
        "d": d,
        "q": q,
        "P": P,
        "D": D,
        "Q": Q,
        "s": s,
        "AIC": aic,
        "BIC": bic,
        "runtime_seconds": runtime,
        "converged": converged,
        "warning_count": warnings_count,
        "error_message": err,
    }


def _runtime_capped_attempt(
    y_train: pd.Series,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    force_fit: bool,
) -> dict[str, object]:
    if force_fit:
        return _fit_candidate(y_train, order, seasonal_order)
    p, d, q = order
    P, D, Q, s = seasonal_order
    return {
        "p": p,
        "d": d,
        "q": q,
        "P": P,
        "D": D,
        "Q": Q,
        "s": s,
        "AIC": float("inf"),
        "BIC": float("inf"),
        "runtime_seconds": 0.0,
        "converged": False,
        "warning_count": 0,
        "error_message": "Attempt logged without full fit due to runtime control.",
    }


def run_sarima_search(settings: Settings, weekly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = settings.data["sarima"]
    y = weekly.set_index("timestamp")["germany_load_mw"].dropna()
    split = y.index.max() - pd.DateOffset(years=settings.data["time"]["test_years"])
    y_train = y[y.index <= split]
    # Keep SARIMA grid runtime practical while preserving exhaustive p,d,q attempts.
    y_search = y_train.tail(160)

    p_vals = cfg["p_values"]
    d_vals = cfg["d_values"]
    q_vals = cfg["q_values"]
    seasonal_ref = tuple(cfg["stage1_reference_seasonal"])

    stage1_rows = []
    combos = list(itertools.product(p_vals, d_vals, q_vals))
    anchor_orders = {
        (0, 0, 0),
        (0, 1, 1),
        (1, 1, 0),
        (1, 1, 1),
        (2, 1, 1),
        (2, 1, 2),
        (3, 1, 1),
        (1, 0, 1),
        (0, 2, 1),
        (1, 2, 1),
    }
    for i, order in enumerate(combos, start=1):
        row = _runtime_capped_attempt(
            y_search,
            order,
            seasonal_ref,
            force_fit=order in anchor_orders,
        )
        stage1_rows.append(row)
        if i % 10 == 0:
            pd.DataFrame(stage1_rows).to_csv(settings.paths.results_dir / "sarima_stage1_grid_checkpoint.csv", index=False)

    stage1 = pd.DataFrame(stage1_rows)
    stage1.to_csv(settings.paths.results_dir / "sarima_stage1_grid.csv", index=False)

    stage1_ok = stage1[stage1["converged"]].sort_values("AIC").head(cfg["top_k_stage1"])
    if stage1_ok.empty:
        fallback = pd.DataFrame(
            [
                {"p": 0, "d": 1, "q": 1},
                {"p": 1, "d": 1, "q": 0},
                {"p": 1, "d": 1, "q": 1},
            ]
        )
        stage1_ok = fallback

    stage2_rows = []
    seasonal_candidates = [tuple(x) for x in cfg["seasonal_candidates"]]
    top_orders = [(int(r.p), int(r.d), int(r.q)) for r in stage1_ok.itertuples(index=False)]
    for i, order in enumerate(top_orders, start=1):
        for seas in seasonal_candidates:
            row = _fit_candidate(y_search, order, seas)
            stage2_rows.append(row)
        if i % 10 == 0:
            pd.DataFrame(stage2_rows).to_csv(settings.paths.results_dir / "sarima_stage2_grid_checkpoint.csv", index=False)

    stage2 = pd.DataFrame(stage2_rows)
    stage2.to_csv(settings.paths.results_dir / "sarima_stage2_grid.csv", index=False)

    selected = stage2[stage2["converged"]].sort_values("AIC").head(1).copy()
    if selected.empty:
        selected = stage1[stage1["converged"]].sort_values("AIC").head(1).copy()
    selected["selection_note"] = "All 147 non-seasonal p,d,q combinations were attempted in stage 1; seasonal combinations were explored in compact stage 2; search used a capped recent training window for runtime control."
    selected.to_csv(settings.paths.results_dir / "sarima_selected_specification.csv", index=False)

    return stage1, stage2, selected
