from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


@dataclass(frozen=True)
class TrainResult:
    model_name: str
    metrics: dict[str, float]
    feature_columns: list[str]


def _pick_feature_columns(daily: pd.DataFrame) -> list[str]:
    ignore = {"meter", "date", "month", "valid_points"}
    ignore |= {c for c in daily.columns if c.startswith("label_") or c.startswith("weak_label")}
    ignore |= {"valid_fraction"}
    ignore |= {"kwh_evening", "kwh_night", "kwh_daytime"}
    cols = [c for c in daily.columns if c not in ignore]
    # Keep only numeric features
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(daily[c])]
    return numeric


def meters_only_split(
    daily: pd.DataFrame,
    *,
    test_meter_fraction: float,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    meters = daily["meter"].astype(str).unique()
    rng = np.random.default_rng(random_seed)
    rng.shuffle(meters)
    k = max(1, int(round(test_meter_fraction * len(meters))))
    test_meters = set(meters[:k])
    train = daily.loc[~daily["meter"].astype(str).isin(test_meters)].copy()
    test = daily.loc[daily["meter"].astype(str).isin(test_meters)].copy()
    return train, test


def meters_only_split_stratified(
    daily: pd.DataFrame,
    *,
    label_col: str,
    test_meter_fraction: float,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Meters-only split that tries to ensure the TEST set contains both classes.

    Strategy:
    - Compute per-meter "has_positive" based on label_col.
    - Sample test meters from both positive and negative groups (if both exist).
    - Fall back to random meters_only_split if not possible.
    """
    df = daily.dropna(subset=[label_col]).copy()
    meters = df["meter"].astype(str).unique().tolist()
    if len(meters) < 2:
        return df, df.iloc[0:0].copy()

    meter_pos = (
        df.groupby(df["meter"].astype(str), sort=False)[label_col]
        .max()
        .astype(int)
        .to_dict()
    )
    pos_meters = [m for m, v in meter_pos.items() if v == 1]
    neg_meters = [m for m, v in meter_pos.items() if v == 0]

    rng = np.random.default_rng(random_seed)
    k = max(1, int(round(test_meter_fraction * len(meters))))

    # If we can't stratify, fall back to random
    if not pos_meters or not neg_meters:
        return meters_only_split(df, test_meter_fraction=test_meter_fraction, random_seed=random_seed)

    # Ensure at least 1 from each class if k>=2
    test_meters: set[str] = set()
    if k >= 2:
        test_meters.add(rng.choice(pos_meters))
        test_meters.add(rng.choice(neg_meters))

    remaining = [m for m in meters if m not in test_meters]
    if len(test_meters) < k and remaining:
        extra = rng.choice(remaining, size=min(k - len(test_meters), len(remaining)), replace=False)
        test_meters.update(map(str, extra))

    train = df.loc[~df["meter"].astype(str).isin(test_meters)].copy()
    test = df.loc[df["meter"].astype(str).isin(test_meters)].copy()
    return train, test


def train_lightgbm_classifier(
    daily: pd.DataFrame,
    *,
    label_col: str,
    test_meter_fraction: float,
    random_seed: int,
    stratify_meters: bool = False,
    exclude_features: list[str] | None = None,
) -> tuple[object, TrainResult, pd.DataFrame]:
    import lightgbm as lgb

    df = daily.dropna(subset=[label_col]).copy()
    if stratify_meters:
        train_df, test_df = meters_only_split_stratified(
            df,
            label_col=label_col,
            test_meter_fraction=test_meter_fraction,
            random_seed=random_seed,
        )
    else:
        train_df, test_df = meters_only_split(
            df, test_meter_fraction=test_meter_fraction, random_seed=random_seed
        )

    features = _pick_feature_columns(df)
    if exclude_features:
        exclude = set(exclude_features)
        features = [c for c in features if c not in exclude]
    X_train = train_df[features]
    y_train = train_df[label_col].astype(int)
    X_test = test_df[features]
    y_test = test_df[label_col].astype(int)

    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_seed,
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1] if len(test_df) else np.array([])
    metrics: dict[str, float] = {}
    if len(test_df) and len(np.unique(y_test)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_test, proba))
        metrics["pr_auc"] = float(average_precision_score(y_test, proba))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")

    res = TrainResult(model_name="lightgbm", metrics=metrics, feature_columns=features)

    scored = df[["meter", "date", "month"]].copy()
    scored[label_col] = df[label_col].values
    scored["score"] = model.predict_proba(df[features])[:, 1]
    return model, res, scored


def train_xgboost_classifier(
    daily: pd.DataFrame,
    *,
    label_col: str,
    test_meter_fraction: float,
    random_seed: int,
) -> tuple[object, TrainResult, pd.DataFrame]:
    import xgboost as xgb

    df = daily.dropna(subset=[label_col]).copy()
    train_df, test_df = meters_only_split(
        df, test_meter_fraction=test_meter_fraction, random_seed=random_seed
    )
    features = _pick_feature_columns(df)
    X_train = train_df[features]
    y_train = train_df[label_col].astype(int)
    X_test = test_df[features]
    y_test = test_df[label_col].astype(int)

    model = xgb.XGBClassifier(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=random_seed,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1] if len(test_df) else np.array([])
    metrics: dict[str, float] = {}
    if len(test_df) and len(np.unique(y_test)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_test, proba))
        metrics["pr_auc"] = float(average_precision_score(y_test, proba))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")

    res = TrainResult(model_name="xgboost", metrics=metrics, feature_columns=features)

    scored = df[["meter", "date", "month"]].copy()
    scored[label_col] = df[label_col].values
    scored["score"] = model.predict_proba(df[features])[:, 1]
    return model, res, scored

