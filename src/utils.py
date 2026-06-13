from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd


def ensure_dir(path) -> None:
    from pathlib import Path

    Path(path).mkdir(parents=True, exist_ok=True)


def month_str(dt_series: pd.Series) -> pd.Series:
    # yyyy-mm
    return dt_series.dt.to_period("M").astype(str)


def safe_log1p(x: float) -> float:
    return math.log1p(max(0.0, float(x)))


def topk_mean(scores: pd.Series, k: int) -> float:
    if len(scores) == 0:
        return float("nan")
    if len(scores) <= k:
        return float(scores.mean())
    return float(scores.nlargest(k).mean())


def percentile(arr: Iterable[float], q: float) -> float:
    a = np.asarray(list(arr), dtype=float)
    if a.size == 0:
        return float("nan")
    return float(np.percentile(a, q))

