# Factual Analysis Checklist

Name: Vaishnavi Kodi Chinthala  
SRN: 24073052

## Core Results
- Best weekly model: Seasonal Persistence
- Seasonal Persistence RMSE: 2997.6253
- Percentage improvement vs Seasonal Persistence (RMSE): 0.0%
- Selected SARIMA specification: order=(1,1,0), seasonal=(1,1,0,52)
- Number of p,d,q combinations attempted: 147
- Number of converged SARIMA fits: 2 (stage 1 converged count)
- SARIMA residual tests summary: Ljung-Box p-values lags 12/26/52 = 0.7883/0.9698/0.9484; Jarque-Bera p-value = 0.0000; residual mean=-313.32, std=3303.26
- SARIMA interval coverage (80/95): 100.0% / 100.0%
- SARIMAX interval coverage: 95% coverage = 100.0%
- Did weather improve point accuracy: Yes (SARIMAX RMSE lower than SARIMA)
- Best regression hyperparameters: Extra Trees {n_estimators=600, max_depth=20, min_samples_leaf=3, max_features=1.0}; HistGradientBoosting {learning_rate=0.06, max_iter=200, max_leaf_nodes=15, min_samples_leaf=10, l2_regularization=0.1}
- Top permutation-importance features: load_lag_52, load_lag_104, load_lag_1, temperature_2m_max, load_lag_53
- LSTM architecture selected: Architecture A (LSTM 48 -> Dropout 0.15 -> LSTM 24 -> Dense 16 -> Dense 1), lr=0.001, batch_size=64
- LSTM hourly metrics (RMSE/MAE/MAPE/sMAPE): 15901.03 / 13382.88 / 22.25 / 26.01
- Recursive 168-hour LSTM demo metrics: RMSE=20852.04, MAE=18955.76
- Exact train/test periods (weekly and hourly): weekly train 2015-01-04 to 2018-09-30, weekly test 2018-10-07 to 2020-10-04; hourly train 2015-01-01 00:00 to 2018-09-30 23:00, hourly test 2018-10-01 00:00 to 2020-09-30 23:00
- Feature-model recursive forecast design confirmed: Yes; future load lags are built from previous predictions, not actual future load
- Limitations logged: Berlin weather used as representative proxy; SARIMA seasonal search is compact, not full seasonal exhaustive scan; LSTM runtime constrained for practical local execution

## Required Question Prompts
1. Which models improved over Seasonal Persistence?
2. How was leakage avoided in temperature and load lag features?
3. Why were d, D, and s selected?
4. Did weather and holidays help?
5. How do SARIMAX, tabular models, and LSTM differ?
6. Which model should be recommended operationally?
