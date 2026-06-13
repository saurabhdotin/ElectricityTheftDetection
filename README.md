# Smart Energy Theft Detection using Usage Fingerprints Domain

This project builds a **daily usage fingerprint model** and produces a **monthly top-3 meter shortlist per city** (Mathura `MH2021`, Bareilly `BR2019`) using:

- **Synthetic tamper scenarios** (day-level injected patterns) + gradient-boosted classifier
- **Weak supervision** (14-day baseline rule votes) + gradient-boosted classifier

Outputs are exported as Parquet files and visualized in a **Streamlit dashboard** (daily aggregation only).

## Datasets

Inputs:
- `SM Cleaned Data MH2021.csv` (Mathura): ~35 meters, 3-minute sampling, Jan–Feb 2021
- `SM Cleaned Data BR2019.csv` (Bareilly): ~46 meters, 3-minute sampling, May–Dec 2019

row contains:
- Timestamp (`x_Timestamp`)
- Energy (`t_kWh`, per 3-minute interval)
- Electrical signals (average Voltage/Current/Frequency)
- Meter identifier (`meter`)



- City models are trained **separately**.
- Train/test split is **meters-only** (hold out entire meter IDs for evaluation).
- Outage removal uses **30 minutes** (≥10 consecutive 3-min rows) and an India 50 Hz sanity band (**45–55 Hz**).
- Daily validity requires `valid_fraction >= 0.85`; a row is treated as valid only if **Voltage != 0** and **Frequency != 0**.
- Dashboard defaults to **Combined** ranking (average of injection-based and weak-supervision-based monthly risks).

## Feature engineering (daily usage fingerprints)

Models operate on **daily windows** per meter (from 3-minute telemetry). Core features include:
- `kwh_day`: total daily energy
- `evening_ratio`: share of energy from 18:00–23:00
- `night_day_ratio`: ratio of 00:00–05:00 energy to 09:00–17:00 energy
- `peak_kwh_3min`: maximum 3-minute energy within the day
- `kwh_std`: within-day variability of 3-minute energy
- `current_max`: maximum current within the day
- `current_std`: within-day variability of current
- `freq_soft_out_count`: count of frequency readings outside 49–51 Hz (quality/stability indicator)
- `valid_fraction`: fraction of valid samples available that day

## Labeling strategies

This project uses two proxy labeling strategies (because confirmed theft ground truth is not available):

### 1) Synthetic tamper scenarios (injection)

We inject theft-like patterns into a limited subset of meter-months, with heterogeneous intensity and duration to reflect variability. The scenarios include:
- Persistent under-registration (multi-day streaks)
- Peak-hour under-registration (18:00–23:00)
- Intermittent under-registration (sparse days)
- Peak clipping / capping (suppresses the tail of high usage)

This produces **day-level labels** for supervised training/evaluation.

### 2) Weak supervision (rules + 14-day baseline)

We compute a rolling 14-day baseline per meter and use multiple rule signals (LF votes) that indicate persistent deviations in consumption shape. Month-level votes are mapped back to day-level proxy labels for training.

## Evaluation protocol

- **Split**: meters-only (hold out entire meter IDs)
- **Metrics**: ROC-AUC and PR-AUC
- **Scope**: metrics reflect performance on proxy labels (injected patterns and weak supervision), not confirmed theft ground truth

## What the dashboard shows
- **Monthly Overview**: top-3 shortlist, ranking plot, and a risk vs data-quality view.
- **Meter Summary**: daily usage vs risk, data validity, and daily risk components.


- Model outputs are **risk scores / rankings** (not calibrated probabilities of theft).
- Injection and weak-supervision labels are **proxies** used to train and evaluate models in the absence of confirmed theft ground truth.

