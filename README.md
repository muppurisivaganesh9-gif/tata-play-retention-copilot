# Tata Play Subscriber Retention & Support Copilot

## Overview

This repository implements the four-part capstone using the brief's deterministic synthetic data. It is an internal analytics prototype, not a production Tata Play system. All subscriber records, tickets, prices and policy documents are fictional. All monetary amounts are INR.

The pipeline is ordered: Part A creates trusted clean tables and SQLite; Part B builds a point-in-time churn model; Part C creates segments and a spend model and ranks revenue at risk; Part D classifies and extracts support tickets, retrieves policy text and writes retention briefs.

## Reproduce

Use Python 3.11 or 3.12 and SQLite 3.25+. The supplied data generator and mock LLM are committed unchanged. A first run of Part D downloads the permitted ONNX MiniLM embedding model once; no API key or hosted LLM is needed.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python generate_data.py
python run_all.py
```

`run_all.py` runs Parts A, B, C and D in dependency order. The generator's final line is `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`. Part D uses Chroma's `ONNXMiniLM_L6_V2` embedding function to avoid the PyTorch dependency; the first model download still requires an internet connection. Set `LLM_MODE=live` and `LLM_API_KEY` only if deliberately opting into a real endpoint; the default is the offline mock. No key is stored in the repository.

The project uses fixed random seeds wherever the brief specifies them. `requirements.txt` records the brief's reference versions. If a platform cannot install one of those exact versions, use compatible versions of the same allowed libraries and record the actual versions before comparing small estimator differences.

## Part A

### Audit and cleaning

Raw audit results:

- `subscribers.csv`: 2,415 rows, 17 columns, 15 exact duplicate rows, 2,400 distinct subscriber IDs. Missing values: `age` 99 (4.10%), `payment_mode` 116 (4.80%), `next_cycle_recharge_inr` 516 (21.37%); all other columns have 0 missing. Raw age has 6 values outside 10–100. There are 22 raw city spellings and 6 raw `auto_renew` spellings.
- Raw subscriber dtypes: object for `subscriber_id`, `city`, `plan_id`, `payment_mode`, `auto_renew`, `closure_request_logged`; `int64` for `tenure_months`, `add_on_count`, `monthly_recharge_inr`, `channels_watched`, `support_calls_90d`, `churned`; `float64` for `age`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `next_cycle_recharge_inr`.
- `recharges.csv`: 13,055 rows, 6 columns, 60 exact duplicate rows, 12,995 distinct recharge IDs. No raw recharge column is missing. Raw dtypes are object for all six columns. There are 366 non-numeric `amount_inr` strings, 6 raw status spellings and 10 rows for unknown subscriber IDs.

Cleaning rules and resulting values:

1. Subscribers: remove exact duplicate rows (15 removed); trim and case-fold city values, then map aliases to the seven canonical cities; map `Y`/`yes` and `N`/`no` to `Yes`/`No`; coerce age to numeric and set values outside 10–100 to missing. No missing values are imputed in Part A.
2. Clean city counts: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156. `auto_renew`: No 1,355 and Yes 1,045. Clean age missing 104 (99 blank plus 5 invalid after de-duplication); missing payment mode 114. Churned subscribers: 514 / 2,400 = 21.42%.
3. Recharges: remove 60 exact duplicate rows and 10 orphan subscriber rows (12,985 remain); lowercase status; parse amount as numeric and rebuild 364 unparseable amounts from that subscriber's `monthly_recharge_inr`; parse dates and save as ISO dates. Status counts: success 11,442, failed 1,422, pending 121. Successful recharge amount total: INR 6,457,573.
4. `plans.csv` is copied unchanged. Clean CSVs are in `data/clean/`; the SQLite database is `data/tataplay.db`, with tables `subscribers`, `recharges`, and `plans`.

The clean tables intentionally retain missing values. Imputation is fitted only inside Part B's training pipeline so validation and test rows cannot influence learned preprocessing values.

### SQL results

**Q1 — successful revenue by plan**

| Plan | Revenue (INR) | Average recharge (INR) | Distinct subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

A pandas groupby cross-check gives Premium revenue of INR 1,471,199.

**Q2 — no successful recharge:** 76 subscribers; 68 have tenure 0. An INNER JOIN would discard subscribers with no matching successful recharge before the null condition can be inspected, hiding the very population being sought. A LEFT JOIN preserves every subscriber and makes the missing recharge key visible.

**Q3 — ranking within city:** number of subscribers with `RANK() = 1`: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4. `ROW_NUMBER() = 1` is exactly one per city. Kolkata's first four rows:

| Subscriber | Total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For exactly one top spender per city, use `ROW_NUMBER()` with the subscriber ID tie-breaker; `RANK()` and `DENSE_RANK()` retain ties and therefore can return multiple rows.

**Q4 — TP00010 running total:** five successful recharges; the running total ends at INR 2,490.

## Part B

### Problem framing

| Question | Answer |
|---|---|
| Decision | Which subscribers should receive proactive retention attention before the next cycle? |
| Who acts | Retention desk prioritises outreach and eligible offers. |
| Target | `churned` |
| Target type | Binary category (0 = stays, 1 = churns). |
| Cost of errors | Missed churner: INR 1,200; unnecessary offer: INR 300. |

Class balance: 514 / 2,400 churners (21.42%); 1,886 stayers (78.58%).

### Features, split and leakage

The 12 numeric features are `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`. The four categorical features are `city`, `plan_id`, `payment_mode`, `auto_renew`. Recharge features are computed through 2026-03-31; 76 subscribers have missing `recency_days`.

| Set | Rows | Churners | Purpose |
|---|---:|---:|---|
| Train | 1,440 | 308 | Fit preprocessing and model parameters. |
| Validation | 480 | 103 | Compare models and choose the cost-minimising alert threshold. |
| Test | 480 | 103 | One final evaluation after all choices are locked. |

The test set is not used for fitting, preprocessing, model selection or threshold selection; it is used once for final scoring. `closure_request_logged` and `next_cycle_recharge_inr` are unavailable at prediction time and are excluded from all deployable features.

The leakage experiment uses a Random Forest with both unavailable columns included only for demonstration: leakage accuracy 0.983 and churn F1 0.961; without leakage accuracy 0.823 and F1 0.514. The leaky model sees information recorded during/after the leaving event, so it cannot be reproduced at the moment the retention desk needs a prediction. Its impressive validation score is therefore not a deployable estimate of future performance.

### Preprocessing and baseline models

Numeric columns use median imputation then standard scaling; categorical columns use most-frequent imputation then one-hot encoding. The transformer is fitted on training rows only. It produces 31 output columns; the learned median age is 38.0; the scaler's tenure mean is 22.65 versus the full-data mean 22.46 because the scaler sees only the training subset. The transformed training matrix has no missing values.

| Model | Validation accuracy | Precision | Recall | Churn F1 |
|---|---:|---:|---:|---:|
| Majority baseline (always stays) | 0.785 | — | — | 0.000 |
| Logistic regression | 0.833 | 0.646 | 0.495 | 0.560 |
| Decision tree (unrestricted) | Train accuracy 1.000 | — | — | Validation F1 0.459 |
| Random forest (default) | Train accuracy 1.000 | — | — | Validation F1 0.514 |

Decision-tree depth sweep (train accuracy / validation churn F1):

| Max depth | Train accuracy | Validation F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

The growing train score alongside a declining validation score after depth 6 shows increasing memorisation rather than generalisation. A greedy tree repeatedly selects locally useful splits and can fit noise or small idiosyncrasies in this finite sample.

### Cross-validation and cost-based threshold

Five-fold stratified CV uses only the training set. The logistic grid has 5 combinations; the Random Forest grid has 45 combinations and 225 model fits.

| Model | Best parameters | Mean CV F1 | CV standard deviation |
|---|---|---:|---:|
| Logistic regression | C = 100 | 0.507 | 0.035 |
| Random forest | max_depth = 8, max_features = 5, n_estimators = 100 | 0.439 | 0.061 |

The logistic model is more consistent across folds because its F1 varies less; this matters when a retention workflow needs stable performance across different samples. Threshold search on validation used the stated cost function and 0.05 increments: Random Forest threshold 0.30, validation cost INR 53,100; logistic threshold 0.20, validation cost INR 56,400. Random Forest is selected based on validation cost, not test performance. It offers a lower validation cost and the feature-importance view gives the retention desk a practical explanation of risk drivers.

| Test result | Random forest (selected) |
|---|---:|
| TN / FP / FN / TP | 310 / 67 / 29 / 74 |
| Precision | 0.525 |
| Recall | 0.718 |
| F1 | 0.607 |
| Total cost | INR 54,900 |
| No-action cost | INR 123,600 |
| Offer-everyone reference policy cost | INR 113,100 |
| Cost as share of no-action | 44.4% |

The selected model clears the required bars: test cost is below INR 74,160, recall is above 0.55 and F1 is above 0.50. The test confusion counts are consistent with 103 churners in the test set.

### Explanation and saved artifacts

Top Random Forest feature importances: `support_calls_90d` 0.196, `recency_days` 0.091, `tenure_months` 0.082, `n_success_6m` 0.079, `hd_hours_per_week` 0.067. More support calls and longer time since a successful recharge are warning signs; longer tenure is protective in the model. Logistic-regression coefficient signs: `support_calls_90d` +1.075 (more calls increase estimated churn odds), `tenure_months` −0.511 (longer tenure lowers estimated odds), `n_failed_6m` +0.211 (failed attempts increase estimated odds).

The selected pipeline is saved to `outputs/churn_model.joblib`; reloading it reproduces the original test predictions exactly. `outputs/test_scores.csv` contains 480 test subscribers with `subscriber_id`, `churn_probability`, `churned`. No imputer, scaler, encoder or threshold search saw test rows: split first, fit preprocessing/model on train, choose parameters and threshold using train/CV and validation, then evaluate the frozen pipeline once on test.

## Part C

### K-means segmentation

K-means uses standardised `tenure_months`, `hours_watched_per_week`, `monthly_recharge_inr` for all 2,400 clean subscribers. Results:

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| 4 | 2,193.9 | 0.340 |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

K=4 is selected: it sits at a useful elbow and produces four interpretable commercial groups. Inertia always decreases as K rises because more centroids can only reduce within-cluster distances; K=2 has the best silhouette because this dataset has a strong broad separation, but it collapses useful customer profiles into only two groups. Neither metric alone captures the operational value of having actionable, understandable segments.

| Segment name | Size | Mean tenure (months) | Mean weekly hours | Mean monthly recharge (INR) | Churn rate | Recommended action |
|---|---:|---:|---:|---:|---:|---|
| Value Seekers | 593 | 23.58 | 7.08 | 301.33 | 22.4% | Offer lower-cost plan guidance and prevent failed recharges. |
| Engaged Viewers | 543 | 34.16 | 22.24 | 559.73 | 13.4% | Protect loyalty with relevant add-on recommendations. |
| Premium Loyalists (Premium) | 480 | 34.20 | 33.64 | 942.32 | 10.6% | Prioritise premium service quality and loyalty retention. |
| At-Risk Newcomers (At-Risk) | 784 | 6.32 | 14.85 | 513.51 | 32.8% | Proactive onboarding and early-life retention contact. |

Cluster IDs are arbitrary labels, not an ordinal ranking. Premium is the segment with the highest average recharge; At-Risk has the highest churn rate. For a new subscriber (tenure 4 months, 15 weekly hours, INR 520 monthly recharge), scaled Euclidean distances to clusters 0–3 are 1.708, 2.094, 3.117 and 0.153. The nearest is segment 3, At-Risk Newcomers, and `kmeans.predict` also returns 3.

### Collinearity and spend prediction

Correlation matrix:

| Feature | Hours | HD hours | Sports hours | Channels |
|---|---:|---:|---:|---:|
| Hours watched | 1.000 | 0.979 | 0.947 | 0.938 |
| HD hours | 0.979 | 1.000 | 0.927 | 0.921 |
| Sports hours | 0.947 | 0.927 | 1.000 | 0.891 |
| Channels watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs above absolute correlation 0.9: hours–HD, hours–sports, hours–channels, HD–sports, HD–channels. The sports–channels pair (0.891) is below the cutoff.

The spend target is `next_cycle_recharge_inr` among non-churners only (1,886 rows; 1,508 train and 378 test). Features: monthly recharge, tenure, viewing hours, HD hours, sports hours, channels watched and support calls. Every pipeline standardises then fits the estimator; Ridge and Lasso alpha use five-fold CV over the required grid.

| Model | Best alpha | CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| Linear regression | — | — | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

Lasso's exactly zero coefficients: `tenure_months`, `hours_watched_per_week`, `channels_watched`. These are correlated with other predictors, so Lasso can retain one representative variable and shrink redundant variables completely to zero without losing much predictive accuracy.

Coefficient stability experiment (population standard deviation of the standardised `hours_watched_per_week` coefficient across five 80% subsamples): Linear regression 1.945; Ridge(alpha=30) 0.896. The much smaller Ridge variation shows that individual linear-regression coefficients are unstable when predictors are strongly correlated, even when predictions remain accurate.

### Revenue at risk

For the 480 Part B test subscribers, the best Ridge spend model predicts next-cycle recharge, including for churned subscribers, and revenue at risk is `churn_probability × predicted_next_recharge_inr`. The top 15 sum to INR 8,716.53 of estimated revenue at risk; 12 of the 15 actually churned. This list is built from test subscribers whose outcomes are already known, so it illustrates the ranking method and is not a forward-looking evaluation. Outputs: `outputs/segments.csv` (2,400 rows), `outputs/spend_model.joblib`, and `outputs/retention_priority.csv` (15 rows).

## Part D

Part D source code is included in `llm_client.py` and `part_d.py`. It uses LangChain prompt templates/parsers, Pydantic v2, the supplied offline mock and Chroma with the allowed ONNX MiniLM embedding function. It creates `ticket_classification.csv`, `ticket_extractions.jsonl`, `rag_eval.csv` and `retention_briefs.jsonl` when `python run_all.py` is run in an environment with the dependencies in `requirements.txt` and access for the one-time ONNX model download.

**Execution status for this packaged build:** Parts A–C were executed and their outputs are committed. Part D could not be executed in the build environment because `langchain-core` and `chromadb` were not installed and package-network access was unavailable. No Part D output values are fabricated or presented as measured results. The brief's reference checks are: weak classifier 0/146 valid labels; zero-shot 146 valid and 123 correct (84.25%); few-shot 146 valid and 142 correct (97.26%); 18 recovered rate limits per classification run; extraction 118 first-attempt valid, 28 valid after retry, 4 manual review; 13 policy chunks at 400/60; semantic retrieval 12/12 top-3 and top-1 file hits; and 15 validated retention briefs. Run Part D locally and replace this execution note with the measured output from your installed environment before submission.

The client defaults to `mock_llm.post`, retries HTTP 429 only (three retries with exponential backoff), surfaces 400/401/404 errors, and warns on `finish_reason="length"`. The optional live mode reads the URL and key from environment variables and is not used during grading. The RAG assistant applies a similarity rejection threshold of 0.32 and sends the top three retrieved chunks as policy context; the ungrounded comparison is intentionally included to demonstrate why grounding matters.

## Limitations and Next Steps

1. All subscribers, transactions, tickets and policies are synthetic; the results are not evidence about real Tata Play customers or company rules.
2. Churn is measured over one April 2026 label window, so seasonality, drift and longer-term retention effects are not tested.
3. The offline mock LLM is deterministic and keyword/rule driven; a production model would need safety, quality, latency, privacy and cost evaluation.
4. The revenue-at-risk shortlist is generated from test subscribers whose outcomes are already known, so it demonstrates ranking mechanics rather than prospective lift.
5. The retrieval threshold has a narrow separation between answerable and unanswerable similarity values; borderline queries need human review and threshold monitoring.
6. The spend model predicts recharge for subscribers who stay; applying it to churners is a counterfactual approximation used only to estimate revenue at risk.

Next steps: validate the workflow on consented, time-split production-like data; back-test alert thresholds using measured retention-offer outcomes; add drift and fairness monitoring; evaluate human-reviewed ticket labels and policy updates; and replace the deterministic mock with an approved hosted model only after governance and security review.
