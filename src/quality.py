from __future__ import annotations

import pandas as pd


def mark_quality_flags(
    df: pd.DataFrame,
    *,
    freq_hard_low: float,
    freq_hard_high: float,
) -> pd.DataFrame:
    out = df.copy()
    kwh = out["t_kWh"]
    v = out["z_Avg Voltage (Volt)"]
    i = out["z_Avg Current (Amp)"]
    f = out["y_Freq (Hz)"]

    out["bad_row_outage"] = ((kwh == 0) & (v == 0) & (i == 0) & (f == 0)) | (
        (f < freq_hard_low) | (f > freq_hard_high)
    )

    out["invalid_for_modeling"] = (v == 0) | (f == 0)
    return out


def remove_outage_segments(
    df: pd.DataFrame,
    *,
    outage_run_min_rows: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove rows that belong to "outage segments": consecutive bad_row_outage runs (per meter)
    of length >= outage_run_min_rows.

    Returns:
      (df_post_outage, outage_events)
    """
    d = df.sort_values(["meter", "x_Timestamp"], kind="mergesort").copy()

    # Build run ids within each meter where bad_row_outage changes
    bad = d["bad_row_outage"].astype(bool)
    meter = d["meter"]
    change = bad.ne(bad.shift()) | meter.ne(meter.shift())
    run_id = change.cumsum()
    d["_run_id"] = run_id

    run_len = d.groupby("_run_id", sort=False)["bad_row_outage"].transform("size")
    d["_run_len"] = run_len

    outage_mask = bad & (run_len >= outage_run_min_rows)
    d["is_outage_row"] = outage_mask

    # Outage events: summarize each outage run per meter
    outage_runs = d.loc[d["is_outage_row"]].groupby(["meter", "_run_id"], sort=False).agg(
        start_ts=("x_Timestamp", "min"),
        end_ts=("x_Timestamp", "max"),
        rows=("x_Timestamp", "size"),
        month=("month", "first"),
    )
    outage_runs = outage_runs.reset_index(drop=False)
    outage_runs["duration_minutes"] = outage_runs["rows"] * 3

    # Remove outage rows
    kept = d.loc[~d["is_outage_row"]].drop(columns=["_run_id", "_run_len"])

    return kept, outage_runs

