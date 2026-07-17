# German Electricity Demand Forecasting Study

Name: Vaishnavi Kodi Chinthala  
SRN: 24073052

## Study Aim
This repository contains an end-to-end forecasting workflow for German electricity demand using statistical, feature-based machine-learning, and deep-learning methods. The objective is to compare forecasting designs under strict chronological evaluation and leakage controls.

## Data Sources
- Hourly electricity data: ENTSO-E derived multivariate file with German load field
- Daily weather data: Open-Meteo Berlin daily series (representative location proxy)

## Directory Structure
- `datasets/source/`: raw source files (symlinked to local raw data)
- `datasets/curated/`: prepared hourly/daily/weekly modelling tables
- `forecasting/`: pipeline modules
- `validation/`: pytest suite
- `artefacts/charts/`: generated figures
- `artefacts/results/`: generated result tables
- `artefacts/logs/`: run logs/checkpoints
- `trained_models/`: fitted model files
- `supporting_notes/analysis_checklist.md`: factual report-preparation checklist
- `tools/validate_submission.py`: final submission integrity checks

## Setup
1. Create or activate a Python 3.12 environment.
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Ensure raw files are available:
   - `datasets/source/time_series_60min_singleindex.csv`
   - `datasets/source/berlin_temperature_daily.csv`

## Raw Data Placement
This project uses symbolic links in `datasets/source/` to avoid duplicating large files. If symlinks are unavailable, place raw files directly in `datasets/source/` with the exact filenames above.

## Stage Commands
- `python execute.py inspect`
- `python execute.py prepare`
- `python execute.py explore`
- `python execute.py baselines`
- `python execute.py sarima-search`
- `python execute.py sarima`
- `python execute.py sarimax`
- `python execute.py regressors`
- `python execute.py lstm`
- `python execute.py compare`
- `python execute.py all`

## Full Command
- `python execute.py all`

## Outputs
- Source audit: `artefacts/results/source_data_audit.csv`
- Curated datasets: `datasets/curated/*.csv`
- Weekly model outputs: baselines, SARIMA, SARIMAX, regressors in `artefacts/results/`
- LSTM outputs: hourly predictions and evaluation in `artefacts/results/`
- Figures: all visual diagnostics in `artefacts/charts/`

## Forecast Designs
- Baselines: direct multi-step weekly forecasts
- SARIMA: univariate weekly multi-step forecast
- SARIMAX: conditional weekly forecast using observed future weather and holidays
- Regressors: recursive weekly multi-step forecast using predicted load values for future lag updates
- LSTM: one-step-ahead hourly evaluation over the final two years and a separate 168-hour recursive demonstration

## Leakage Controls
- Strict chronological split using final two years as test period
- No random train/test split
- Exogenous scaling fit on training data only
- Recursive feature forecasts never use actual future load values for lag creation
- LSTM scaler fit only on hourly training period

## Conditional-Weather Warning
SARIMAX and weather-conditioned feature evaluation use observed future weather in the test period. Interpret these as conditional/explanatory forecasts rather than fully operational weather-unknown forecasts.

## Recursive Feature-Model Explanation
Feature-based forecasts are generated recursively from the training endpoint. For each new week, lag and rolling load features are updated with earlier predictions, not with hidden actual test load values.

## LSTM One-Step vs Recursive Demo
- Primary hourly metrics: one-step-ahead forecasting on the full final two-year period.
- Secondary demonstration: 168-hour recursive roll-forward where predictions are fed back as future inputs.

## Limitations
- Berlin weather is a representative proxy for Germany-wide demand conditions.
- SARIMA stage uses a compact seasonal strategy in stage 2 after exhaustive non-seasonal scanning.
- Deep-learning runtime can vary by local CPU/GPU availability.

## Reproducibility
- Random seed fixed at 73 in Python, NumPy, scikit-learn estimators, and TensorFlow.
- Configurable values are centralized in `parameters.yml`.

## GitHub Submission Instructions
1. Confirm all stages and validations complete successfully.
2. Run:
   - `pytest -q`
   - `python execute.py compare`
   - `python tools/validate_submission.py`
3. Commit code and generated artefacts required by the assignment.
4. Push to repository named `vaishnavi-germany-energy-forecasting`.
5. Create the final archive from the project root:
   - `zip -r vaishnavi_germany_energy_forecasting_submission.zip vaishnavi_germany_energy_forecasting`
