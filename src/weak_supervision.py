from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PipelineConfig


def compute_rolling_baselines(daily_base: pd.DataFrame, *, cfg: PipelineConfig) -> pd.DataFrame:
    """
    Compute 14-day rolling baselines per meter per day using previous cfg.baseline_days valid days.

    Returns daily_base with added columns:
      base_kwh_med, base_evening_ratio_med, base_peak_p95, base_n
    """
    df = daily_base.copy()
    df["date_dt"] = pd.to_datetime(df["date"].astype(str))
    df = df.sort_values(["meter", "date_dt"], kind="mergesort")

    base_cols = {
        "base_kwh_med": [],
        "base_evening_ratio_med": [],
        "base_peak_p95": [],
        "base_n": [],
    }

    out_parts = []
    for meter, g in df.groupby("meter", sort=False):
        g = g.copy().reset_index(drop=True)
        kwh = g["kwh_day"].to_numpy()
        eve = g["evening_ratio"].to_numpy()
        peak = g["peak_kwh_3min"].to_numpy()

        base_kwh = np.full(len(g), np.nan, dtype=float)
        base_eve = np.full(len(g), np.nan, dtype=float)
        base_peak = np.full(len(g), np.nan, dtype=float)
        base_n = np.zeros(len(g), dtype=int)

        # Sliding window over previous rows (days are already filtered for validity)
        for i in range(len(g)):
            start = max(0, i - cfg.baseline_days)
            window_idx = np.arange(start, i)
            n = len(window_idx)
            base_n[i] = n
            if n < cfg.baseline_min_days:
                continue
            base_kwh[i] = float(np.median(kwh[window_idx]))
            base_eve[i] = float(np.median(eve[window_idx]))
            base_peak[i] = float(np.percentile(peak[window_idx], 95))

        g["base_kwh_med"] = base_kwh
        g["base_evening_ratio_med"] = base_eve
        g["base_peak_p95"] = base_peak
        g["base_n"] = base_n
        out_parts.append(g)

    out = pd.concat(out_parts, ignore_index=True)
    out = out.drop(columns=["date_dt"])
    return out


def label_weak_supervision(daily_with_base: pd.DataFrame, *, cfg: PipelineConfig) -> pd.DataFrame:
    """
    Create month-level LF votes using daily comparisons, then map back to days:
      weak_label_day in {0,1,NaN(abstain)}
    Also returns LF vote columns at month-level merged into daily rows:
      lf1, lf2, lf3, lf4, weak_label_month
    """
    d = daily_with_base.copy()
    d["date_dt"] = pd.to_datetime(d["date"].astype(str))

    has_base = d["base_n"] >= cfg.baseline_min_days
    # Daily conditions
    lf1_day = has_base & (d["kwh_day"] < 0.6 * d["base_kwh_med"])
    lf2_day = has_base & (d["base_evening_ratio_med"] >= 0.20) & (
        d["evening_ratio"] < (d["base_evening_ratio_med"] - 0.15)
    )
    lf3_day = has_base & (d["kwh_day"] >= 0.85 * d["base_kwh_med"]) & (
        d["peak_kwh_3min"] < 0.7 * d["base_peak_p95"]
    )
    lf4_day = has_base & (d["kwh_day"] < 0.5 * d["base_kwh_med"])

    d["_lf1_day"] = lf1_day
    d["_lf2_day"] = lf2_day
    d["_lf3_day"] = lf3_day
    d["_lf4_day"] = lf4_day

    month_stats = d.groupby(["meter", "month"], sort=False).agg(
        valid_days=("date", "nunique"),
        base_days=("_lf1_day", lambda s: int(has_base.loc[s.index].sum())),
        lf1_days=("_lf1_day", "sum"),
        lf2_days=("_lf2_day", "sum"),
        lf3_days=("_lf3_day", "sum"),
        lf4_days=("_lf4_day", "sum"),
    ).reset_index()

    # Votes
    month_stats["lf1"] = (month_stats["lf1_days"] >= cfg.lf_required_days).astype(int)
    month_stats["lf2"] = (month_stats["lf2_days"] >= cfg.lf_required_days).astype(int)
    month_stats["lf3"] = (month_stats["lf3_days"] >= cfg.lf_required_days).astype(int)
    month_stats["lf4"] = (month_stats["lf4_days"] >= cfg.lf_required_days).astype(int)

    votes = month_stats[["lf1", "lf2", "lf3", "lf4"]].sum(axis=1)

    # Abstain guards
    abstain = (month_stats["valid_days"] < cfg.monthly_valid_days_min) | (
        month_stats["base_days"] < cfg.baseline_min_days
    )

    # For "exactly one vote" months, inject small label noise to avoid perfect separability.
    rng = np.random.default_rng(cfg.random_seed + 99)
    one_vote = votes == 1
    one_vote_label = (rng.random(len(month_stats)) < cfg.weak_one_vote_positive_prob).astype(int)

    weak_label_month = np.where(
        abstain,
        np.nan,
        np.where(
            votes >= cfg.weak_positive_votes_min,
            1,
            np.where(votes == 0, 0, np.where(one_vote, one_vote_label, np.nan)),
        ),
    )
    # Optional additional label flips (to reduce determinism on small datasets)
    if (cfg.weak_label_flip_pos_to_neg > 0) or (cfg.weak_label_flip_neg_to_pos > 0):
        mask = ~np.isnan(weak_label_month)
        wl = weak_label_month.copy()
        idx = np.where(mask)[0]
        if idx.size:
            r = rng.random(idx.size)
            pos = idx[wl[idx] == 1]
            neg = idx[wl[idx] == 0]
            if pos.size:
                rp = rng.random(pos.size)
                wl[pos[rp < cfg.weak_label_flip_pos_to_neg]] = 0
            if neg.size:
                rn = rng.random(neg.size)
                wl[neg[rn < cfg.weak_label_flip_neg_to_pos]] = 1
        weak_label_month = wl
    month_stats["weak_label_month"] = weak_label_month

    # Merge month labels back to daily
    d = d.merge(
        month_stats[["meter", "month", "lf1", "lf2", "lf3", "lf4", "weak_label_month"]],
        on=["meter", "month"],
        how="left",
    )
    d["weak_label_day"] = d["weak_label_month"]

    d = d.drop(columns=["date_dt", "_lf1_day", "_lf2_day", "_lf3_day", "_lf4_day"])
    return d

