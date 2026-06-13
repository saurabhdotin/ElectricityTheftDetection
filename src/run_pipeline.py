from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import numpy as np

from .aggregate import monthly_flags_from_daily_scores
from .config import PipelineConfig
from .features import compute_daily_features
from .injection import apply_injection, plan_injection_meter_months
from .io_load import load_city_csv
from .modeling import train_lightgbm_classifier
from .paths import default_city_paths
from .quality import mark_quality_flags, remove_outage_segments
from .utils import ensure_dir
from .weak_supervision import compute_rolling_baselines, label_weak_supervision


def _save_parquet(df: pd.DataFrame, path: Path) -> None:
    df.to_parquet(path, index=False)


def run_city(city: str, raw_csv: Path, out_dir: Path, *, cfg: PipelineConfig) -> None:
    ensure_dir(out_dir)

    df = load_city_csv(raw_csv)
    df = mark_quality_flags(df, freq_hard_low=cfg.freq_hard_low, freq_hard_high=cfg.freq_hard_high)
    df_post_outage, outage_events = remove_outage_segments(df, outage_run_min_rows=cfg.outage_run_min_rows)

    daily_base = compute_daily_features(
        df_post_outage,
        eps=cfg.eps,
        points_per_day=cfg.points_per_day,
        daily_valid_fraction_min=cfg.daily_valid_fraction_min,
    )

    # Injection track: plan + apply + recompute daily features
    plan = plan_injection_meter_months(daily_base, cfg=cfg)
    df_inj_3min, injection_log = apply_injection(df_post_outage, daily_base, plan, cfg=cfg)
    # recompute daily features on injected data (uses invalid_for_modeling)
    daily_inj = compute_daily_features(
        df_inj_3min,
        eps=cfg.eps,
        points_per_day=cfg.points_per_day,
        daily_valid_fraction_min=cfg.daily_valid_fraction_min,
    )
    # day-level label from injection_log
    inj_days = injection_log[["meter", "date", "month", "archetype", "alpha", "beta"]].copy()
    inj_days["date"] = pd.to_datetime(inj_days["date"]).dt.date
    daily_inj = daily_inj.merge(inj_days, on=["meter", "date", "month"], how="left")
    daily_inj["label_day_inj"] = daily_inj["archetype"].notna().astype(int)

    # Add small label noise so synthetic labels aren't perfectly separable
    rng_lbl = np.random.default_rng(cfg.random_seed + 123)
    y = daily_inj["label_day_inj"].to_numpy().astype(int)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if pos_idx.size:
        flip_pos = rng_lbl.random(pos_idx.size) < cfg.inj_label_flip_pos_to_neg
        y[pos_idx[flip_pos]] = 0
    if neg_idx.size:
        flip_neg = rng_lbl.random(neg_idx.size) < cfg.inj_label_flip_neg_to_pos
        y[neg_idx[flip_neg]] = 1
    daily_inj["label_day_inj"] = y

    # Train injection model
    _, inj_res, inj_scored = train_lightgbm_classifier(
        daily_inj,
        label_col="label_day_inj",
        test_meter_fraction=cfg.test_meter_fraction,
        random_seed=cfg.random_seed,
    )
    inj_scored = inj_scored.rename(columns={"score": "daily_score_inj"})

    # Weak supervision track on baseline daily (no injection)
    ws_cfg = (
        replace(
            cfg,
            weak_positive_votes_min=1,
            weak_label_flip_pos_to_neg=0.25,
            weak_label_flip_neg_to_pos=0.09,
        )
        if city == "MH"
        else cfg
    )
    daily_ws = compute_rolling_baselines(daily_base, cfg=ws_cfg)
    daily_ws = label_weak_supervision(daily_ws, cfg=ws_cfg)
    # Train weak model on non-abstained rows
    train_ws = daily_ws.dropna(subset=["weak_label_day"]).copy()
    if len(train_ws) > 0:
        _, weak_res, weak_scored = train_lightgbm_classifier(
            train_ws.rename(columns={"weak_label_day": "weak_label_day"}),
            label_col="weak_label_day",
            test_meter_fraction=(0.3 if city == "MH" else cfg.test_meter_fraction),
            random_seed=cfg.random_seed + 1,
            stratify_meters=(city == "MH"),
            exclude_features=(["evening_ratio", "peak_kwh_3min"] if city == "MH" else None),
        )
        weak_scored = weak_scored.rename(columns={"score": "daily_score_weak"})
    else:
        weak_res = None
        weak_scored = daily_base[["meter", "date", "month"]].copy()
        weak_scored["daily_score_weak"] = 0.0

    # Build daily dashboard table by joining scores onto daily_base features
    daily_dash = daily_base.merge(inj_scored[["meter", "date", "month", "daily_score_inj"]], on=["meter", "date", "month"], how="left")
    daily_dash = daily_dash.merge(weak_scored[["meter", "date", "month", "daily_score_weak"]], on=["meter", "date", "month"], how="left")
    daily_dash["daily_score_inj"] = daily_dash["daily_score_inj"].fillna(0.0)
    daily_dash["daily_score_weak"] = daily_dash["daily_score_weak"].fillna(0.0)

    # Add weak supervision info + injection label/archetype for explainability
    daily_dash = daily_dash.merge(
        daily_ws[["meter", "date", "month", "lf1", "lf2", "lf3", "lf4", "weak_label_month"]],
        on=["meter", "date", "month"],
        how="left",
    )
    daily_dash = daily_dash.merge(
        daily_inj[["meter", "date", "month", "label_day_inj", "archetype", "alpha", "beta"]],
        on=["meter", "date", "month"],
        how="left",
    )
    daily_dash["label_day_inj"] = daily_dash["label_day_inj"].fillna(0).astype(int)

    # Monthly flags
    monthly = monthly_flags_from_daily_scores(daily_dash, cfg=cfg)

    # Outage minutes per meter-month
    outage_month = (
        outage_events.groupby(["meter", "month"], sort=False)["duration_minutes"]
        .sum()
        .rename("outage_minutes_month")
        .reset_index()
    )
    monthly = monthly.merge(outage_month, on=["meter", "month"], how="left")
    monthly["outage_minutes_month"] = monthly["outage_minutes_month"].fillna(0.0)

    # Save outputs
    _save_parquet(daily_dash, out_dir / f"daily_dashboard_{city}.parquet")
    _save_parquet(monthly, out_dir / f"monthly_flags_{city}.parquet")
    _save_parquet(outage_events, out_dir / f"outage_events_{city}.parquet")
    _save_parquet(injection_log, out_dir / f"injection_log_{city}.parquet")

    metrics = {"city": city, "inj_metrics": inj_res.metrics, "weak_metrics": getattr(weak_res, "metrics", None)}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))


def main() -> None:
    cfg = PipelineConfig()
    for cp in default_city_paths():
        run_city(cp.city, cp.raw_csv, cp.out_dir, cfg=cfg)


if __name__ == "__main__":
    main()

