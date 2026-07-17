import numpy as np
import pandas as pd

from forecasting.scoring import mae, mape, mase, rmse, smape


def test_metrics_basic_values():
    actual = np.array([10.0, 20.0, 30.0])
    forecast = np.array([12.0, 18.0, 33.0])
    assert np.isclose(rmse(actual, forecast), np.sqrt((4 + 4 + 9) / 3))
    assert np.isclose(mae(actual, forecast), (2 + 2 + 3) / 3)
    assert mape(actual, forecast) > 0
    assert smape(actual, forecast) > 0


def test_mase_positive():
    train = pd.Series([1, 2, 3, 4, 5, 6, 7, 8])
    actual = np.array([7, 8], dtype=float)
    forecast = np.array([6.5, 7.5], dtype=float)
    m = mase(actual, forecast, train, seasonal_period=1)
    assert m > 0
