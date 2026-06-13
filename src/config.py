from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineConfig:
    # Data quality / outage removal
    outage_run_min_rows: int = 10  # 10 * 3min = 30 minutes
    freq_hard_low: float = 45.0
    freq_hard_high: float = 55.0

    # Sanity guard for valid rows
    invalid_if_v_eq_zero: bool = True
    invalid_if_f_eq_zero: bool = True

    # Daily validity
    points_per_day: int = 480  # 24h * 60 / 3
    daily_valid_fraction_min: float = 0.85

    # Monthly validity
    monthly_valid_days_min: int = 20

    # Monthly risk
    monthly_top_k_days: int = 5
    monthly_flag_top_n: int = 3

    # Injection
    inject_meter_month_fraction: float = 0.15
    inject_mix_persistent: float = 0.40
    inject_mix_evening: float = 0.25
    inject_mix_intermittent: float = 0.20
    inject_mix_capping: float = 0.15

    persistent_streak_min_days: int = 5
    persistent_streak_max_days: int = 14
    evening_inject_min_days: int = 6
    evening_inject_max_days: int = 12
    intermittent_inject_min_days: int = 2
    intermittent_inject_max_days: int = 6
    capping_inject_min_days: int = 6
    capping_inject_max_days: int = 12

    # Make injections more subtle to avoid "perfect separability"
    alpha_persistent_low: float = 0.10
    alpha_persistent_high: float = 0.30
    alpha_evening_low: float = 0.15
    alpha_evening_high: float = 0.40
    alpha_intermittent_low: float = 0.10
    alpha_intermittent_high: float = 0.35

    # Capping
    capping_quantile_low: float = 0.90
    capping_quantile_high: float = 0.95
    capping_beta_low: float = 0.0
    capping_beta_high: float = 0.3

    # Weak supervision
    baseline_days: int = 14
    baseline_min_days: int = 10
    lf_required_days: int = 5
    weak_positive_votes_min: int = 2
    weak_one_vote_positive_prob: float = 0.20
    weak_label_flip_pos_to_neg: float = 0.0
    weak_label_flip_neg_to_pos: float = 0.0
    eps: float = 1e-9

    # Label noise (to avoid perfect metrics on synthetic/proxy labels)
    inj_label_flip_pos_to_neg: float = 0.08
    inj_label_flip_neg_to_pos: float = 0.02

    # Split / model
    test_meter_fraction: float = 0.2
    random_seed: int = 42

