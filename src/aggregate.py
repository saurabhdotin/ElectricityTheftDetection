from __future__ import annotations

import pandas as pd

from .config import PipelineConfig
from .utils import topk_mean


def monthly_flags_from_daily_scores(
    daily_dashboard: pd.DataFrame,
    *,
    cfg: PipelineConfig,
    score_inj_col: str = "daily_score_inj",
    score_weak_col: str = "daily_score_weak",
) -> pd.DataFrame:
    d = daily_dashboard.copy()

    def _agg(group: pd.DataFrame) -> pd.Series:
        risk_inj = topk_mean(group[score_inj_col], cfg.monthly_top_k_days)
        risk_weak = topk_mean(group[score_weak_col], cfg.monthly_top_k_days)
        valid_days = int(group["date"].nunique())
        valid_fraction_month = float(group["valid_fraction"].mean())
        return pd.Series(
            {
                "risk_inj": risk_inj,
                "risk_weak": risk_weak,
                "valid_days": valid_days,
                "valid_fraction_month": valid_fraction_month,
            }
        )

    monthly = d.groupby(["meter", "month"], sort=False).apply(_agg).reset_index()
    monthly = monthly.loc[monthly["valid_days"] >= cfg.monthly_valid_days_min].copy()

    # Rank within month
    monthly["rank_inj"] = monthly.groupby("month", sort=False)["risk_inj"].rank(
        ascending=False, method="min"
    )
    monthly["rank_weak"] = monthly.groupby("month", sort=False)["risk_weak"].rank(
        ascending=False, method="min"
    )

    monthly["flag_inj_top3"] = (monthly["rank_inj"] <= cfg.monthly_flag_top_n).astype(int)
    monthly["flag_weak_top3"] = (monthly["rank_weak"] <= cfg.monthly_flag_top_n).astype(int)
    monthly["flag_intersection"] = (
        (monthly["flag_inj_top3"] == 1) & (monthly["flag_weak_top3"] == 1)
    ).astype(int)
    monthly["flag_union"] = (
        (monthly["flag_inj_top3"] == 1) | (monthly["flag_weak_top3"] == 1)
    ).astype(int)

    return monthly

