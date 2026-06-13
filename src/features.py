from __future__ import annotations

import pandas as pd


def add_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["x_Timestamp"] = pd.to_datetime(out["x_Timestamp"], errors="raise")
    out["date"] = out["x_Timestamp"].dt.floor("D").dt.date
    out["hour"] = out["x_Timestamp"].dt.hour.astype("int16")
    out["month"] = out["x_Timestamp"].dt.to_period("M").astype(str)
    return out


def compute_daily_features(
    df_post_outage: pd.DataFrame,
    *,
    eps: float,
    points_per_day: int,
    daily_valid_fraction_min: float,
) -> pd.DataFrame:
    """
    Compute daily aggregates from 3-minute data.

    Expects columns:
    - meter, x_Timestamp, date, hour, month
    - t_kWh, z_Avg Current (Amp), y_Freq (Hz), z_Avg Voltage (Volt)
    - invalid_for_modeling (bool): True rows excluded from feature aggregation and valid_fraction
    """
    df = df_post_outage.copy()

    valid_mask = ~df["invalid_for_modeling"]
    df_valid = df.loc[valid_mask].copy()

    # Basic daily energy + stats
    g = df_valid.groupby(["meter", "date", "month"], sort=False)
    daily = g.agg(
        kwh_day=("t_kWh", "sum"),
        peak_kwh_3min=("t_kWh", "max"),
        kwh_std=("t_kWh", "std"),
        current_max=("z_Avg Current (Amp)", "max"),
        current_std=("z_Avg Current (Amp)", "std"),
        freq_soft_out_count=("y_Freq (Hz)", lambda s: int(((s < 49) | (s > 51)).sum())),
        valid_points=("t_kWh", "size"),
    ).reset_index()

    # Valid fraction
    daily["valid_fraction"] = daily["valid_points"] / float(points_per_day)

    # Time-of-day sums (evening, night, daytime)
    evening_mask = df_valid["hour"].between(18, 23, inclusive="both")
    night_mask = df_valid["hour"].between(0, 5, inclusive="both")
    daytime_mask = df_valid["hour"].between(9, 17, inclusive="both")

    def _sum_by_mask(mask: pd.Series, name: str) -> pd.DataFrame:
        gg = df_valid.loc[mask].groupby(["meter", "date", "month"], sort=False)["t_kWh"].sum()
        return gg.rename(name).reset_index()

    kwh_evening = _sum_by_mask(evening_mask, "kwh_evening")
    kwh_night = _sum_by_mask(night_mask, "kwh_night")
    kwh_daytime = _sum_by_mask(daytime_mask, "kwh_daytime")

    daily = daily.merge(kwh_evening, on=["meter", "date", "month"], how="left")
    daily = daily.merge(kwh_night, on=["meter", "date", "month"], how="left")
    daily = daily.merge(kwh_daytime, on=["meter", "date", "month"], how="left")

    daily[["kwh_evening", "kwh_night", "kwh_daytime"]] = daily[
        ["kwh_evening", "kwh_night", "kwh_daytime"]
    ].fillna(0.0)

    daily["evening_ratio"] = daily["kwh_evening"] / (daily["kwh_day"] + eps)
    daily["night_day_ratio"] = (daily["kwh_night"] + eps) / (daily["kwh_daytime"] + eps)

    # Apply day validity filter
    daily = daily.loc[daily["valid_fraction"] >= daily_valid_fraction_min].copy()

    # Stability: fill std NaNs for constant days
    for col in ["kwh_std", "current_std"]:
        daily[col] = daily[col].fillna(0.0)

    return daily

