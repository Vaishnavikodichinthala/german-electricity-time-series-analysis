from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import holidays
import numpy as np
import pandas as pd

from forecasting.settings import Settings


@dataclass
class SourceInspection:
    dataset: str
    rows: int
    columns: int
    start_timestamp: str
    end_timestamp: str
    duplicate_timestamps: int
    missing_target_values: int
    selected_target_column: str
    notes: str


def detect_german_load_column(columns: list[str]) -> str:
    candidates = [
        "DE_load_actual_entsoe_transparency",
        "DE_load_actual_entsoe_power_statistics",
        "germany_load_mw",
    ]
    lower_map = {c.lower(): c for c in columns}
    for c in candidates:
        if c in columns:
            return c
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    dynamic = [
        c
        for c in columns
        if ("de_" in c.lower() or "germany" in c.lower()) and "load" in c.lower() and "actual" in c.lower()
    ]
    if not dynamic:
        raise ValueError("Could not detect German load column in source data")
    return dynamic[0]


def detect_open_meteo_header_row(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        lines = f.readlines()
    for i, line in enumerate(lines[:25]):
        if "time" in line.lower() and "temperature_2m_mean" in line.lower():
            return i
    raise ValueError("Open-Meteo header row not detected")


def _clean_weather_columns(columns: list[str]) -> list[str]:
    out = []
    for c in columns:
        x = c.strip().lower().replace(" (°c)", "")
        out.append(x)
    return out


def load_open_meteo_daily(path: Path) -> tuple[pd.DataFrame, int]:
    header_line = detect_open_meteo_header_row(path)
    # Use skiprows rather than header index because pandas ignores blank lines by default.
    weather_df = pd.read_csv(path, skiprows=header_line, header=0)
    weather_df.columns = _clean_weather_columns(weather_df.columns.tolist())
    return weather_df, header_line


def inspect_sources(settings: Settings) -> pd.DataFrame:
    load_df = pd.read_csv(settings.paths.source_load_csv)
    load_column = detect_german_load_column(load_df.columns.tolist())
    load_df["utc_timestamp"] = pd.to_datetime(load_df["utc_timestamp"], utc=True, errors="coerce")

    weather_df, weather_header = load_open_meteo_daily(settings.paths.source_weather_csv)
    weather_df["time"] = pd.to_datetime(weather_df["time"], utc=True, errors="coerce")

    rows = [
        SourceInspection(
            dataset="electricity_hourly",
            rows=len(load_df),
            columns=load_df.shape[1],
            start_timestamp=str(load_df["utc_timestamp"].min()),
            end_timestamp=str(load_df["utc_timestamp"].max()),
            duplicate_timestamps=int(load_df["utc_timestamp"].duplicated().sum()),
            missing_target_values=int(load_df[load_column].isna().sum()),
            selected_target_column=load_column,
            notes="Timezone kept in UTC; target renamed to germany_load_mw during curation.",
        ),
        SourceInspection(
            dataset="berlin_daily_weather",
            rows=len(weather_df),
            columns=weather_df.shape[1],
            start_timestamp=str(weather_df["time"].min()),
            end_timestamp=str(weather_df["time"].max()),
            duplicate_timestamps=int(weather_df["time"].duplicated().sum()),
            missing_target_values=int(weather_df["temperature_2m_mean"].isna().sum()) if "temperature_2m_mean" in weather_df.columns else -1,
            selected_target_column="temperature_2m_mean",
            notes=f"Detected Open-Meteo header row index: {weather_header}.",
        ),
    ]

    out = pd.DataFrame([r.__dict__ for r in rows])
    out.to_csv(settings.paths.results_dir / "source_data_audit.csv", index=False)
    return out


def _holiday_frame(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    de_holidays = holidays.country_holidays("DE", years=range(start.year, end.year + 1))
    days = pd.date_range(start=start.normalize(), end=end.normalize(), freq="D", tz="UTC")
    ddf = pd.DataFrame({"date": days})
    ddf["is_holiday"] = ddf["date"].dt.date.astype(object).isin(de_holidays)
    weekly = (
        ddf.assign(week_end=ddf["date"].dt.to_period("W-SUN").dt.end_time.dt.tz_localize("UTC"))
        .groupby("week_end", as_index=False)["is_holiday"]
        .sum()
        .rename(columns={"week_end": "timestamp", "is_holiday": "holiday_days"})
    )
    weekly["holiday_week"] = (weekly["holiday_days"] > 0).astype(int)
    weekly["christmas_new_year_week"] = weekly["timestamp"].dt.month.isin([12, 1]).astype(int)
    return weekly


def prepare_curated_data(settings: Settings) -> dict[str, Any]:
    cfg = settings.data
    start = pd.Timestamp(cfg["dates"]["start"], tz="UTC")
    end_month = cfg["dates"]["end_month"]

    load_raw = pd.read_csv(settings.paths.source_load_csv)
    target_col = detect_german_load_column(load_raw.columns.tolist())

    load = load_raw[["utc_timestamp", target_col]].copy()
    load["utc_timestamp"] = pd.to_datetime(load["utc_timestamp"], utc=True, errors="coerce")
    load = load.rename(columns={target_col: "germany_load_mw", "utc_timestamp": "timestamp"})
    load = load.dropna(subset=["timestamp"]).sort_values("timestamp")

    last_valid_oct = load.loc[
        (load["timestamp"].dt.strftime("%Y-%m") <= end_month) & load["germany_load_mw"].notna(),
        "timestamp",
    ].max()
    if pd.isna(last_valid_oct):
        raise ValueError("No valid load observation found up to requested end month")

    load = load[(load["timestamp"] >= start) & (load["timestamp"] <= last_valid_oct)]

    duplicates_before = int(load["timestamp"].duplicated().sum())
    load = load.drop_duplicates(subset=["timestamp"], keep="first")

    full_index = pd.date_range(load["timestamp"].min(), load["timestamp"].max(), freq="H", tz="UTC")
    load = load.set_index("timestamp").reindex(full_index)
    load.index.name = "timestamp"

    missing_mask = load["germany_load_mw"].isna()
    grp = (missing_mask != missing_mask.shift()).cumsum()
    gap_lengths = (
        load.assign(is_missing=missing_mask, grp=grp)
        .groupby(["grp", "is_missing"])
        .size()
        .reset_index(name="gap_length")
    )
    missing_gaps = gap_lengths[gap_lengths["is_missing"]]
    short_lengths = missing_gaps.loc[missing_gaps["gap_length"] <= 3, "grp"].tolist()
    short_gap_mask = load.assign(grp=grp)["grp"].isin(short_lengths) & missing_mask
    load.loc[short_gap_mask, "germany_load_mw"] = load["germany_load_mw"].interpolate(limit=3, limit_direction="both")[short_gap_mask]

    hourly = load.reset_index()
    hourly.to_csv(settings.paths.curated_dir / "hourly_germany_load.csv", index=False)

    daily = hourly.set_index("timestamp").resample("D")["germany_load_mw"].mean().reset_index()
    daily.to_csv(settings.paths.curated_dir / "daily_germany_load.csv", index=False)

    weekly = hourly.set_index("timestamp").resample("W-SUN")["germany_load_mw"].mean().reset_index()
    weekly.to_csv(settings.paths.curated_dir / "weekly_germany_load.csv", index=False)

    weather, _ = load_open_meteo_daily(settings.paths.source_weather_csv)
    weather = weather.rename(columns={"time": "timestamp"})
    weather["timestamp"] = pd.to_datetime(weather["timestamp"], utc=True, errors="coerce")
    weather = weather.dropna(subset=["timestamp"])

    weather = weather[(weather["timestamp"] >= start) & (weather["timestamp"] <= last_valid_oct)]
    weather = weather[["timestamp", "temperature_2m_mean", "temperature_2m_min", "temperature_2m_max"]].copy()
    weather["temperature_range"] = weather["temperature_2m_max"] - weather["temperature_2m_min"]
    weather["heating_degree_proxy"] = np.maximum(cfg["weather"]["hdd_base_c"] - weather["temperature_2m_mean"], 0)
    weather["cooling_degree_proxy"] = np.maximum(weather["temperature_2m_mean"] - cfg["weather"]["cdd_base_c"], 0)

    weekly_weather = weather.set_index("timestamp").resample("W-SUN").mean().reset_index()
    weekly_weather.to_csv(settings.paths.curated_dir / "weekly_berlin_weather.csv", index=False)

    weekly_frame = weekly.merge(weekly_weather, on="timestamp", how="left")
    holiday_w = _holiday_frame(weekly_frame["timestamp"].min(), weekly_frame["timestamp"].max())
    weekly_frame = weekly_frame.merge(holiday_w, on="timestamp", how="left")
    weekly_frame["holiday_days"] = weekly_frame["holiday_days"].fillna(0)
    weekly_frame[["holiday_week", "christmas_new_year_week"]] = weekly_frame[["holiday_week", "christmas_new_year_week"]].fillna(0)
    weekly_frame["weather_location_note"] = "Berlin weather is used as a representative location proxy."
    weekly_frame.to_csv(settings.paths.curated_dir / "weekly_modelling_frame.csv", index=False)

    gap_out = missing_gaps.copy()
    gap_out.to_csv(settings.paths.results_dir / "hourly_missing_gap_lengths.csv", index=False)

    summary = {
        "duplicates_removed": duplicates_before,
        "long_gaps_left_missing": int((missing_gaps["gap_length"] > 3).sum()),
        "final_timestamp": str(last_valid_oct),
    }
    pd.DataFrame([summary]).to_csv(settings.paths.results_dir / "preparation_summary.csv", index=False)

    return summary
