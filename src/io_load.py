from __future__ import annotations

from pathlib import Path

import pandas as pd

from .features import add_time_columns


def load_city_csv(path: Path) -> pd.DataFrame:
    # Use moderately memory-friendly dtypes; keep meter as category for grouping speed.
    df = pd.read_csv(
        path,
        dtype={
            "t_kWh": "float32",
            "z_Avg Voltage (Volt)": "float32",
            "z_Avg Current (Amp)": "float32",
            "y_Freq (Hz)": "float32",
            "meter": "string",
        },
    )
    df = add_time_columns(df)
    # meter as category after time columns are added
    df["meter"] = df["meter"].astype("category")
    return df

