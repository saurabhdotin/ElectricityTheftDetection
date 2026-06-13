from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .utils import safe_log1p


Archetype = Literal["persistent", "evening", "intermittent", "capping"]


@dataclass(frozen=True)
class InjectionPlanRow:
    meter: str
    month: str
    archetype: Archetype


def _weighted_sample_indices(rng: np.random.Generator, weights: np.ndarray, k: int) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    weights = np.clip(weights, 0, None)
    if weights.sum() <= 0:
        p = None
    else:
        p = weights / weights.sum()
    idx = rng.choice(len(weights), size=k, replace=False, p=p)
    return idx


def plan_injection_meter_months(
    daily_base: pd.DataFrame,
    *,
    cfg: PipelineConfig,
) -> pd.DataFrame:
    """
    Select ~cfg.inject_meter_month_fraction of meter-months weighted by log1p(monthly_kwh),
    assign one archetype per selected meter-month.

    Returns a table with columns: meter, month, archetype
    """
    monthly = (
        daily_base.groupby(["meter", "month"], sort=False)["kwh_day"]
        .sum()
        .rename("monthly_kwh")
        .reset_index()
    )
    monthly["w"] = monthly["monthly_kwh"].map(safe_log1p).astype(float)

    k = int(np.ceil(cfg.inject_meter_month_fraction * len(monthly)))
    k = max(1, k) if len(monthly) > 0 else 0
    if k == 0:
        return monthly.assign(archetype=pd.Series(dtype="string"))[["meter", "month", "archetype"]]

    rng = np.random.default_rng(cfg.random_seed)
    chosen = _weighted_sample_indices(rng, monthly["w"].to_numpy(), k)
    selected = monthly.iloc[chosen].copy()

    # Archetype assignment with fixed mix
    n = len(selected)
    counts = {
        "persistent": int(round(cfg.inject_mix_persistent * n)),
        "evening": int(round(cfg.inject_mix_evening * n)),
        "intermittent": int(round(cfg.inject_mix_intermittent * n)),
        "capping": int(round(cfg.inject_mix_capping * n)),
    }
    # Fix rounding drift
    while sum(counts.values()) < n:
        counts["persistent"] += 1
    while sum(counts.values()) > n:
        # reduce largest bucket
        kmax = max(counts, key=counts.get)
        if counts[kmax] > 0:
            counts[kmax] -= 1
        else:
            break

    archetypes: list[str] = (
        ["persistent"] * counts["persistent"]
        + ["evening"] * counts["evening"]
        + ["intermittent"] * counts["intermittent"]
        + ["capping"] * counts["capping"]
    )
    rng.shuffle(archetypes)
    selected["archetype"] = archetypes
    return selected[["meter", "month", "archetype"]].reset_index(drop=True)


def _pick_days_in_month(
    rng: np.random.Generator,
    valid_days: list[pd.Timestamp],
    *,
    min_days: int,
    max_days: int,
    consecutive: bool,
) -> list[pd.Timestamp]:
    if not valid_days:
        return []
    valid_days = sorted(valid_days)
    n = len(valid_days)
    d = int(rng.integers(min_days, max_days + 1))
    d = max(1, min(d, n))

    if consecutive:
        # Choose a start index in the valid-day list and take d consecutive valid days.
        if n == d:
            return valid_days
        start = int(rng.integers(0, n - d + 1))
        return valid_days[start : start + d]

    chosen_idx = rng.choice(n, size=d, replace=False)
    return [valid_days[i] for i in sorted(chosen_idx)]


def apply_injection(
    df_post_outage: pd.DataFrame,
    daily_base: pd.DataFrame,
    injection_plan: pd.DataFrame,
    *,
    cfg: PipelineConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply injection on 3-minute series (post-outage-removed), only on days that exist in daily_base
    (valid_fraction>=threshold) and only on rows where invalid_for_modeling=False.

    Returns:
      df_injected_3min, injection_log (meter, date, month, archetype, alpha, beta, injected)
    """
    df = df_post_outage.copy()
    df["x_Timestamp"] = pd.to_datetime(df["x_Timestamp"], errors="raise")
    df["date_ts"] = df["x_Timestamp"].dt.floor("D")

    # Set of valid days per meter-month
    daily_tmp = daily_base.copy()
    daily_tmp["date_ts"] = pd.to_datetime(daily_tmp["date"].astype(str))
    valid_day_set = set(zip(daily_tmp["meter"].astype(str), daily_tmp["month"], daily_tmp["date_ts"]))

    plan = injection_plan.copy()
    if len(plan) == 0:
        log = pd.DataFrame(columns=["meter", "date", "month", "archetype", "alpha", "beta", "injected"])
        return df.drop(columns=["date_ts"]), log

    rng = np.random.default_rng(cfg.random_seed + 7)

    # Build mapping meter-month -> archetype
    plan_map = {(str(r.meter), str(r.month)): str(r.archetype) for r in plan.itertuples(index=False)}

    # For each (meter, month) in plan, pick injected days from valid days list.
    injected_days: dict[tuple[str, str], list[pd.Timestamp]] = {}
    injected_params: dict[tuple[str, str], dict] = {}

    for (m, mo), archetype in plan_map.items():
        # list valid days for this meter-month
        days = [
            d for (mm, mmo, d) in valid_day_set if mm == m and mmo == mo
        ]
        days = sorted(set(days))
        if not days:
            continue

        if archetype == "persistent":
            picked = _pick_days_in_month(
                rng,
                days,
                min_days=cfg.persistent_streak_min_days,
                max_days=cfg.persistent_streak_max_days,
                consecutive=True,
            )
            alpha = float(rng.uniform(cfg.alpha_persistent_low, cfg.alpha_persistent_high))
            injected_params[(m, mo)] = {"alpha": alpha, "beta": float("nan")}
        elif archetype == "evening":
            picked = _pick_days_in_month(
                rng,
                days,
                min_days=cfg.evening_inject_min_days,
                max_days=cfg.evening_inject_max_days,
                consecutive=False,
            )
            alpha = float(rng.uniform(cfg.alpha_evening_low, cfg.alpha_evening_high))
            injected_params[(m, mo)] = {"alpha": alpha, "beta": float("nan")}
        elif archetype == "intermittent":
            picked = _pick_days_in_month(
                rng,
                days,
                min_days=cfg.intermittent_inject_min_days,
                max_days=cfg.intermittent_inject_max_days,
                consecutive=False,
            )
            alpha = float(rng.uniform(cfg.alpha_intermittent_low, cfg.alpha_intermittent_high))
            injected_params[(m, mo)] = {"alpha": alpha, "beta": float("nan")}
        elif archetype == "capping":
            picked = _pick_days_in_month(
                rng,
                days,
                min_days=cfg.capping_inject_min_days,
                max_days=cfg.capping_inject_max_days,
                consecutive=False,
            )
            beta = float(rng.uniform(cfg.capping_beta_low, cfg.capping_beta_high))
            injected_params[(m, mo)] = {"alpha": float("nan"), "beta": beta}
        else:
            continue

        injected_days[(m, mo)] = picked

    # Precompute capping thresholds per meter using non-injected rows (roughly) from df.
    # Use per-meter quantile band randomized per meter-month injection.
    cap_q_map: dict[str, float] = {}
    if any(v == "capping" for v in plan_map.values()):
        # Use only valid rows for modeling (V!=0 and f!=0) to avoid zeros.
        base = df.loc[~df["invalid_for_modeling"]]
        for m in plan["meter"].astype(str).unique():
            s = base.loc[base["meter"].astype(str) == m, "t_kWh"].to_numpy()
            if s.size == 0:
                continue
            q = float(rng.uniform(cfg.capping_quantile_low, cfg.capping_quantile_high))
            cap_q_map[m] = float(np.quantile(s, q))

    # Apply injections
    df["meter_str"] = df["meter"].astype(str)
    df["month_str"] = df["month"].astype(str)

    df["injected"] = False
    df["inj_archetype"] = pd.Series([None] * len(df), dtype="string")
    df["inj_alpha"] = np.nan
    df["inj_beta"] = np.nan

    # For performance, operate per planned meter-month
    for (m, mo), picked_days in injected_days.items():
        archetype = plan_map[(m, mo)]
        params = injected_params[(m, mo)]

        day_set = set(picked_days)
        mm_mask = (df["meter_str"] == m) & (df["month_str"] == mo) & (df["date_ts"].isin(day_set))
        # Never modify invalid rows
        mm_mask = mm_mask & (~df["invalid_for_modeling"])
        if not mm_mask.any():
            continue

        if archetype in ("persistent", "intermittent"):
            alpha = params["alpha"]
            scale = 1.0 - alpha
            df.loc[mm_mask, "t_kWh"] = df.loc[mm_mask, "t_kWh"] * scale
            df.loc[mm_mask, "z_Avg Current (Amp)"] = df.loc[mm_mask, "z_Avg Current (Amp)"] * scale
            df.loc[mm_mask, "inj_alpha"] = alpha
        elif archetype == "evening":
            alpha = params["alpha"]
            scale = 1.0 - alpha
            evening = df.loc[mm_mask, "x_Timestamp"].dt.hour.between(18, 23, inclusive="both")
            mm2 = mm_mask & evening
            df.loc[mm2, "t_kWh"] = df.loc[mm2, "t_kWh"] * scale
            df.loc[mm2, "z_Avg Current (Amp)"] = df.loc[mm2, "z_Avg Current (Amp)"] * scale
            df.loc[mm2, "inj_alpha"] = alpha
            # Mark only actually modified rows as injected
            mm_mask = mm2
        elif archetype == "capping":
            beta = params["beta"]
            q = cap_q_map.get(m, None)
            if q is None:
                continue
            over = mm_mask & (df["t_kWh"] > q)
            if not over.any():
                continue
            raw_kwh = df.loc[over, "t_kWh"].copy()
            new_kwh = q + beta * (raw_kwh - q)
            df.loc[over, "t_kWh"] = new_kwh
            # Scale current by the same per-row ratio (capped at 1.0).
            ratio = (new_kwh / (raw_kwh + 1e-9)).clip(upper=1.0)
            df.loc[over, "z_Avg Current (Amp)"] = df.loc[over, "z_Avg Current (Amp)"] * ratio
            df.loc[over, "inj_beta"] = beta
            mm_mask = over
        else:
            continue

        df.loc[mm_mask, "injected"] = True
        df.loc[mm_mask, "inj_archetype"] = archetype
        df.loc[mm_mask, "inj_beta"] = params.get("beta", np.nan)

    # Build injection log at day-level
    inj_rows = df.loc[df["injected"], ["meter_str", "date_ts", "month_str", "inj_archetype", "inj_alpha", "inj_beta"]]
    if len(inj_rows) == 0:
        log = pd.DataFrame(columns=["meter", "date", "month", "archetype", "alpha", "beta", "injected"])
    else:
        log = (
            inj_rows.groupby(["meter_str", "date_ts", "month_str", "inj_archetype"], sort=False)
            .agg(alpha=("inj_alpha", "max"), beta=("inj_beta", "max"))
            .reset_index()
        )
        log = log.rename(
            columns={
                "meter_str": "meter",
                "date_ts": "date",
                "month_str": "month",
                "inj_archetype": "archetype",
            }
        )
        log["injected"] = 1

    df = df.drop(columns=["meter_str", "month_str", "date_ts"])
    return df, log

