# User Conversion Prediction & Segmentation — Take-Home Assignment

## Overview

This project builds an end-to-end machine learning pipeline on `homework.db` to:
1. **Predict** which users are likely to convert (binary classification)
2. **Segment** users into reusable groups for scalable cross-client targeting

The core business problem is: rather than training a separate model per client (expensive, doesn't scale), define a fixed set of **user segments** that capture distinct behavioral and demographic profiles, and map new clients to the nearest segment.

---

## Repository Structure

```
Homework/
├── assets/
│   ├── auc-roc.png                   # ROC curve + Precision-Recall curve
│   ├── feature-imp.png               # Evaluation metrics, confusion matrix, feature importance
│   └── segmentation-1.png            # KMeans segment sizes and conversion rates
├── homework.db                       # SQLite database (source of truth)
├── homework_assignment.ipynb         # Main notebook — all analysis and code
├── requirements.txt                  # Python dependencies with pinned versions
├── deep_analysis.md                  # Line-by-line notebook walkthrough for interviews
├── Take-Home Technical Assignment Instructions.docx
└── README.md                         # This file
```

---

## Database — `homework.db`

Two tables live in the database:

| Table | Rows | Columns | Description |
|---|---|---|---|
| `homework` | 49,414 | 556 | One row per user. Demographics, financial signals, lifestyle flags, and binary `TARGET` label. |
| `homework_additional_data` | 230,000 | 4 | Event log. One row per event per user — date, campaign, and a numeric engagement signal. |

### Key data facts
- `identifier001` is the user key shared across both tables
- **5,192 users appear more than once** in `homework`; **484 have conflicting TARGET values** — deduplicated using `ROW_NUMBER() OVER (PARTITION BY identifier001 ORDER BY TARGET DESC)` (a user who ever converted is treated as a converter)
- **Target distribution**: 29% positive (converted), 71% negative — moderately imbalanced
- **Sparsity**: >90% of the 556 columns in `homework` are null/empty;
- **Campaign dirty data**: 6 raw campaign name variants normalise to 3 real campaigns via `TRIM(UPPER(...))`:  `KODAK`, `BLOCKBUSTER`, `EAST INDIA COMPANY`
- **Event date range**: 2005-01-01 to 2022-12-31 (~5.2 events per user on average)

---

## Part 1 — SQL Data Extraction

### 1.A  User Segmentation Query

A single SQL query (using CTEs) extracts a **per-user feature vector** that combines:

**Behavioral features** (from `homework_additional_data`):

| Column | Description |
|---|---|
| `total_events` | All-time event count |
| `n_distinct_campaigns` | Number of unique campaigns the user touched (max 3) |
| `recency_days` | Days since last event (reference: 2022-12-31) |
| `avg_numeric_feature` | Mean engagement score across all events |
| `events_kodak` | Events under the KODAK campaign |
| `events_blockbuster` | Events under the BLOCKBUSTER campaign |
| `events_east_india` | Events under the EAST INDIA COMPANY campaign |
| `events_last_3yr` | Events occurring after 2020-01-01 |

**Static demographic / financial features** (from `homework`):

| Column | Description |
|---|---|
| `CREDITTIER` | Credit band: `high` / `low` |
| `WEALTHRATINGDECILE` | Wealth decile: 1 (lowest) – 3 (highest present) |
| `YOYSPEND3MTHS` | Year-over-year spend trend: `increase` / `decrease` |
| `DISCRETIONARYSPEND` | Household role label (7 categories) |
| `MATCHFLAG`, `MATCHFLAG1` | Binary match flags (100% filled) |
| `is_property_owner`, `has_pool`, `has_garage` | Property ownership flags (1/0) |
| `recent_mortgage`, `new_mortgage_12m` | Mortgage activity flags (1/0) |
| `has_premium_card`, `has_travel_card`, `owns_investments` | Financial product flags (1/0) |
| `SCOREPERCENTILEV9`, `SCORECLASSV9` | Proprietary credit scores (~91% missing) |
| `STATEPROVINCEABBREVIATION`, `MAJORINDUSTRYCATEGORY` | Geographic / industry context |

Output: **44,041 rows × 29 columns** (one row per unique user after deduplication).

### 1.B  Reusable Python-Generated SQL

A Python config object (`static_tables`, `columns_config`, `time_windows`) drives SQL generation at runtime. Adding a new static table (e.g., `homework_2`) requires only editing the Python config — the SQL logic stays unchanged. Behavioral aggregations (per time window) are generated programmatically from a dict of cutoff dates.

---

## Part 2 — Exploratory Data Analysis

Five analytical dimensions explored on `seg_df` (the 44,041-user feature table):

1. **Target distribution** — bar + pie chart confirming 71/29 split
2. **Missing value audit** — horizontal bar chart coloured by severity (`< 10%`, `10–50%`, `> 50%`)
3. **Numeric feature distributions** — histogram grid for all 17 numeric columns
4. **Categorical breakdowns** — value counts for credit tier, wealth decile, spend trend, discretionary spend
5. **Correlation heatmap** — linear relationships among numeric features

**Key EDA findings used in Part 3:**
- `recency_days` has a bimodal distribution (active recent users vs. long-dormant users)
- `SCOREPERCENTILEV9` / `SCORECLASSV9` are informative but sparse (~91% missing) — need indicator flag
- Most TEXT columns are binary presence/absence flags — non-empty = trait applies
- `DISCRETIONARYSPEND` values (e.g., `grandmother`, `wife`) are household role labels, not spending amounts

---

## Part 3 — End-to-End ML Pipeline

### Architecture Overview

```
homework.db
    │
    ├─ SQL Extraction (CTE query) ──────────────────→ seg_df  (44,041 × 29)
    │                                                       │
    │                                             clean_features()
    │                                                       │
    │                                             engineer_features()
    │                                                       │
    │                                     Feature Selection (variance + XGB gain)
    │                                                       │
    │                              ┌────────────────────────┤
    │                              ↓                        ↓
    │                    XGBoost Classifier            KMeans (k=5)
    │                    (conversion score)           (segment assignment)
    │                              │                        │
    └──────────────────────────────┴────────────────────────┘
                                   │
                        score_daily() — daily scoring
```

---

### 3.1  Data Cleaning — `clean_features(df, fit_params=None)`

Designed as a **dual-mode function** (fit / transform) to prevent data leakage at daily scoring time. Training-time statistics are stored in `fit_params` and reused without refitting on new data.

| Column | Strategy | Reason |
|---|---|---|
| `recency_days` (244 missing) | Fill with `max_recency` (6,563 days) | No-event users are maximally inactive |
| `avg_numeric_feature` (244 missing) | Fill with `0` | No events → no engagement signal |
| `SCOREPERCENTILEV9` / `SCORECLASSV9` (~91% missing) | Fill with training median + add `score_data_available` flag | Distinguishes "truly missing" from "real low score" |
| `CREDITTIER` | Map `low=0`, `high=1`, missing=`-1` | Ordinal with 3 states including unknown |
| `WEALTHRATINGDECILE` | Cast to int, missing=`0` | Ordinal; 0 acts as sentinel below decile 1 |
| `YOYSPEND3MTHS` | Map `decrease=0`, `increase=1`, missing=`-1` | Binary signal |
| `DISCRETIONARYSPEND` | Fill missing as `'unknown'`, one-hot encode | Nominal; missingness is informative |
| `STATEPROVINCEABBREVIATION` | Fill missing as `'UNKNOWN'`, one-hot encode | ~90% missing; unknown is its own category |
| `MAJORINDUSTRYCATEGORY` | Fill missing as `'UNKNOWN'`, one-hot encode | Same treatment |

---

### 3.2  Feature Engineering — `engineer_features(df)`

8 derived features added to amplify signal:

| Feature | Formula / Logic | Why |
|---|---|---|
| `is_active` | `total_events > 0` | Binary flag: ever had any events |
| `is_recent` | `recency_days < 365` | Was there engagement in the past year? |
| `recent_activity_ratio` | `events_last_3yr / (total_events + 1)` | Share of activity that is recent |
| `campaign_diversity_ratio` | `n_distinct_campaigns / 3` | How broadly did the user engage? |
| `property_flag_sum` | `is_property_owner + has_pool + has_garage` | Aggregates wealth proxies |
| `financial_flag_sum` | sum of 5 financial/card flags | Aggregates financial engagement |
| `engagement_score` | `log1p(events) / log1p(recency + 1)` | Combines frequency and recency |
| `wealth_x_credit` | `WEALTHRATINGDECILE × (CREDITTIER + 2)` | Interaction term for wealth–credit combo |

---

### 3.3  Feature Selection

Two-step filter:

1. **Variance threshold** (`threshold=0.0`) — drops constant (zero-variance) columns
2. **XGBoost gain filter** — quick model fit; any feature with `importance = 0` is dropped

This eliminates redundant one-hot dummies and noisy columns, producing a compact high-signal feature set.

---

### 3.4  Modeling Strategy

#### Why XGBoost?
- Handles mixed feature types (ordinal integers, one-hot dummies, counts) natively
- Built-in `scale_pos_weight` for class imbalance — no need for SMOTE or resampling
- Fast training on tabular data; interpretable feature importances via gain
- Robust to missing values and outliers

#### Training setup

| Hyperparameter | Value | Rationale |
|---|---|---|
| `n_estimators` | 300 | Enough trees for convergence at low LR |
| `max_depth` | 5 | Controls overfitting on 44k rows |
| `learning_rate` | 0.05 | Low LR with more trees = better generalisation |
| `subsample` | 0.8 | Row subsampling reduces variance |
| `colsample_bytree` | 0.8 | Feature subsampling reduces correlation between trees |
| `scale_pos_weight` | `neg / pos ≈ 2.45` | Compensates for 71/29 class imbalance |

#### Validation strategy
- **80/20 stratified train/test split** — preserves class ratio in both sets
- **5-fold stratified cross-validation** on the 80% training set — gives a stable, out-of-fold AUC estimate before committing to final training

---

### 3.5  Model Evaluation

Metrics reported on the held-out 20% test set:

| Metric | What it measures |
|---|---|
| **ROC-AUC** | Overall ranking quality across all thresholds |
| **PR-AUC** | Positive-class ranking quality (preferred for imbalanced problems; baseline = 0.29) |
| **F1 Score** | Harmonic mean of precision and recall at threshold 0.5 |
| **Precision** | Of users predicted to convert, how many actually did? |
| **Recall** | Of users who actually converted, how many did we catch? |
| **Brier Score** | Probability calibration quality (0 = perfect) |

Plots generated:
- Confusion matrix (absolute TP/FP/TN/FN counts)
- Top-20 feature importance by XGBoost gain
- ROC curve vs. random baseline
- Precision-Recall curve vs. random baseline (= positive rate)

---

### 3.6  User Segmentation — KMeans (k=5)

#### Why segmentation on top of classification?
The assignment's core business goal is **scalable targeting across clients**. A per-user conversion score answers "should we target this person?" but KMeans answers "which type of user is this?" — enabling the same segments to be reused across new clients without retraining.

#### Approach
- Features are **standardised** (`StandardScaler`) before clustering — KMeans is distance-based and scale-sensitive
- **k=5** segments chosen for interpretability (elbow / silhouette analysis)
- Each segment is profiled by: conversion rate, average predicted probability, event frequency, recency, engagement score, wealth decile, credit tier, and financial flags
- **Segments are sorted by conversion rate** so the product team immediately knows which to prioritise for targeting

#### New client routing
A new client's users are assigned to the nearest segment centroid using Euclidean distance in the standardised feature space — no retraining required. As events accumulate, users are reassigned using the same centroid distance logic.

---

### 3.7  Daily Scoring Pipeline — `score_daily()`

Accepts a new `homework`-format DataFrame every day and returns a ranked list of users by conversion probability and segment.

```
New homework table (daily)
        │
        ▼
[SQL extraction] — join with homework_additional_data, aggregate behavioral features
        │
        ▼
clean_features(new_df, fit_params=fit_params)   ← NO REFITTING; use training-time stats
        │
        ▼
engineer_features()                              ← same derived features as training
        │
        ▼
column alignment                                 ← fill unseen one-hot dummies with 0
        │
        ▼
model.predict_proba()  →  conversion_probability per user
        │
        ▼
kmeans.predict()       →  segment_id per user    (optional routing)
        │
        ▼
Output: DataFrame sorted by conversion_probability desc
        [identifier001 | conversion_probability | predicted_label | segment_id]
```

All artifacts required for scoring (`fit_params`, `feature_cols`, `scaler`, `model`, `kmeans`) are learned at training time and should be serialised (e.g., `pickle` / `joblib`) for production reuse.

---

---

## Model Performance Analysis

### Evaluation Metrics & Confusion Matrix

![Evaluation metrics, confusion matrix and top-20 feature importance](assets/feature-imp.png)

**Test set results (8,809 held-out users):**

| Metric | Score | Interpretation |
|---|---|---|
| **ROC-AUC** | 0.5681 | Model ranks a random positive above a random negative 56.8% of the time |
| **PR-AUC** | 0.3427 | Positive-class ranking; baseline (random) = 0.29 |
| **F1 Score** | 0.3660 | Harmonic mean of precision and recall at threshold 0.50 |
| **Precision** | 0.3366 | ~1 in 3 users predicted to convert actually do |
| **Recall** | 0.4012 | The model catches 40% of all true converters |
| **Brier Score** | 0.2341 | Probability calibration (lower = better; 0 = perfect) |

**Confusion matrix breakdown:**

| | Predicted: Not Converted | Predicted: Converted |
|---|---|---|
| **Actual: Not Converted** | 4,171 (TN) | 2,048 (FP) |
| **Actual: Converted** | 1,551 (FN) | 1,039 (TP) |

**Top 5 most important features by XGBoost gain:**
1. `industry_UNKNOWN` — industry data missingness itself is predictive
2. `is_property_owner` — property ownership is a strong conversion signal
3. `disc_UNKNOWN` — missing discretionary spend category carries information
4. `MATCHFLAG1` — proprietary match flag
5. `WEALTHRATINGDECILE` — wealth tier drives conversion likelihood

> **Note on model performance:** The moderate AUC reflects the high data sparsity (~90% of columns were null/empty). The available non-sparse features — mostly binary flags and a handful of ordinal signals — carry limited discriminative power individually. Richer feature coverage would directly improve ROC-AUC.

---

### ROC Curve & Precision-Recall Curve

![ROC and Precision-Recall curves on the test set](assets/auc-roc.png)

- **ROC Curve** (left): AUC = 0.5681. The curve lifts clearly above the random diagonal, confirming the model has genuine ranking ability, though headroom for improvement exists with richer features.
- **Precision-Recall Curve** (right): PR-AUC = 0.3427 vs. a random baseline of 0.29 — the model is **1.2× better than random** at identifying converters. The sharp early precision spike indicates the model is confident on a small subset of very-likely converters.

---

### KMeans Segmentation — 5 Segments

![KMeans segmentation: user counts and conversion rates per segment](assets/segmentation-1.png)

**Segment sizes and conversion rates:**

| Segment | Users | Conversion Rate | vs. Baseline (29.4%) |
|---|---|---|---|
| **Seg 4** | 86 | **35.3%** | +5.9 pp ↑ highest value |
| **Seg 2** | 17,419 | 30.3% | +0.9 pp ↑ |
| **Seg 3** | 19,106 | 30.0% | +0.6 pp ↑ |
| **Seg 1** | 4,185 | 28.2% | −1.2 pp ↓ |
| **Seg 0** | 3,246 | **22.0%** | −7.4 pp ↓ lowest value |

**Key takeaways:**
- **Seg 4** (86 users) has the highest conversion rate at 35.3% — a small, highly targetable group. Despite tiny size, they represent the most commercially valuable cohort.
- **Seg 2 + Seg 3** together account for ~83% of all users (36,525) and sit just above the overall baseline — the core "business as usual" population.
- **Seg 0** converts at only 22.0% — targeting budget should be deprioritised here, or these users should receive re-engagement campaigns first.
- New clients are routed to the nearest segment centroid using Euclidean distance in standardised feature space — no retraining required.

---

## Key Design Decisions & Assumptions

| Decision | Rationale |
|---|---|
| Deduplicate `homework` by `TARGET DESC` | A user who ever converted should retain `TARGET=1` |
| Normalise campaign names with `TRIM(UPPER(...))` | 6 raw values → 3 real campaigns (dirty string data) |
| Recency reference date = `2022-12-31` | Max event date in the data; consistent across train and score |
| Missing TEXT columns encoded as binary 0/1 | Non-empty = trait present; consistent with sparse flag interpretation |
| `COALESCE(..., 0)` for users with no events | Users absent from `homework_additional_data` get 0 behavioural counts, not NULL |
| `score_data_available` flag for score columns | Distinguishes genuinely missing data from a real low score |
| `fit_params` pattern in `clean_features` | Prevents any data leakage — new daily data never touches training statistics |
| `scale_pos_weight` instead of oversampling | Avoids synthetic data; XGBoost handles imbalance natively during optimisation |

---

## Dependencies

```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
lightgbm   (available in environment)
sqlite3    (stdlib)
```

Install with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost
```

---

## How to Run

Open `homework_assignment.ipynb` and run all cells top to bottom. No external files are needed beyond `homework.db`, which must be in the same directory as the notebook.

The notebook is self-contained and produces all outputs inline:
- SQL query results as DataFrames
- EDA charts
- Model training logs and cross-validation AUC
- Evaluation metrics, confusion matrix, ROC/PR curves, feature importance
- Segment profile table and bar charts
- Daily scoring demonstration output
