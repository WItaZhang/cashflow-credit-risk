# Shared XGBoost with task-specific logistic corrections

## Intended use and release status

This is source code and aggregate evidence from a development-only cashflow benchmark. The portable runtime exports the shared baseline, the preregistered main residual configuration (`task_d2_r50_mc10`) and the highest observed residual configuration (`task_d2_r50_mc1`). It includes no records, row-level predictions or trained models. Users with the exact authorized development package can reproduce these configurations or fit a new local model.

The original bounded study was frozen on 2026-12-13 UTC. It did not release a new whole-development fitted candidate or replace the previously frozen champion. Repository export and synthetic smoke checks are software validation, not another model-selection experiment. Aggregate tables retain the original study scores; they are not claimed to be a rerun of this portable CLI.

## Data contract

| Table | Field | Meaning / treatment |
|---|---|---|
| Consumer | `masked_consumer_id` | Unique complete consumer key; no ID suffix/hash feature |
| Consumer | `evaluation_date` | Supplied reference date; relative history-window anchor |
| Consumer | `task` | C01/C02/C03 matching ID prefix; product mapping unconfirmed |
| Training consumer | `FPF_TARGET` | Observed binary 0/1 benchmark target |
| Fixed folds | `cv_fold` | Immutable fold 0–4, joined by consumer and task |
| Transactions | `masked_consumer_id` | Consumer join key |
| Transactions | `posted_date` | Posting date, strictly before evaluation date |
| Transactions | `amount` | Signed amount; positive does not automatically mean salary |
| Transactions | `category` | Nominal code, not an ordinal ranking |
| Transactions | `masked_transaction_id` | Transaction key, never a predictive column |

Prediction takes unlabeled consumers and transactions. Empty-history consumers remain in the output. Same-day and later transactions are excluded. The task is derived from or checked against the full ID prefix. No cross-task identity linkage is inferred from suffixes.

Training/CV commands accept only the development package whose 14 file checksums are recorded in `development_manifest.json`. The upstream source ledger remains with the custodian. This repository distributes checksums, not download links or data copies. Features and outputs belong in ignored local artifact directories. Do not regenerate the split to improve scores.

## Training and validation

For each outer fold, fit a 600-round shared booster on the other four folds. Obtain its raw logits on those training records, then train a fresh 50-round binary-logistic correction on each task's training subset using those logits as `base_margin`. Predict the excluded fold with the same shared model and matching correction. Apply sigmoid to the native total margin exactly once.

The in-sample offsets implement sequential boosting; they are not unbiased OOF error estimates. The separate inner-OOF diagnostic used three original folds for training offsets and a four-fold shared model at outer inference, which can shift the offset distribution. Its macro AUC was 0.741287. It is a research control and is not implemented by the portable runtime.

There is no target encoding, learned imputation, standardization, feature selection, early stopping, resampling, calibration or threshold optimization in the exported configurations. Native XGBoost handles missing values; the wrapper maps nonfinite feature values to missing and rejects finite values outside float32 range. The 4,670 feature columns use each consumer's own history only.

All three tasks must contain both classes in all five validation folds. The main metric is the equal mean of 15 task-by-fold AUC cells. Task values are five-fold means. AP and trapezoidal PR-AUC are distinct. Log loss and Brier are secondary metrics, not evidence of business probability calibration.

| Development task | Consumers | Positives |
|---|---:|---:|
| C01 | 2,404 | 34 |
| C02 | 2,386 | 1,200 |
| C03 | 2,396 | 106 |

The ten original comparisons comprised shared and task-only XGBoost, a fixed mean, a strictly nested LR stack, four sequential residual capacities, an inner-OOF-offset residual and a pooled residual control. The LR comparator used shared/task-only XGBoost probabilities transformed to logits, with task-specific scaling and L2 logistic regression trained on inner OOF. It does not represent every possible LR/stacking design.

## What the evidence supports

The highest observed residual configuration has macro AUC 0.746916 versus shared 0.744569. Its conditional paired difference interval includes zero. Macro AP decreases from 0.348159 to 0.345895, including lower C01 AP. The preregistered main configuration (`mc10`) has macro AUC 0.744038 and does not improve over shared XGBoost.

The highest observed configuration beats the matched LR stack on macro AUC by 0.010224, conditional interval [0.001935, 0.019983], while losing on C02 AUC. This supports only the stated comparison. It does not establish universal superiority, stable small gains, or replacement of the existing strongest candidate.

Bootstrap intervals use fixed OOF predictions, 1,000 task × fold × label-stratified consumer resamples and seed 20261210. They omit model refitting and repeated-selection uncertainty. C01 folds contain only 6–7 positives. Correlated training folds are not five independent replications. These XGBoost variants have no independent final-test result in this publication.

## Cost accounting

The ten-comparison study took 432.682 seconds elapsed with two training processes and four threads each. Summed unique Booster fit work was 725.186 seconds; it is a different measure because work ran in parallel. A complete five-fold shared replay accounts for 98.746 Booster fit seconds; the highest-observed residual route accounts for 111.865 seconds including its shared models. These numbers use precomputed features and exclude feature building.

Mean outer-fold model size was about 1.083 MB for shared XGBoost and 2.433 MB for shared plus residuals. All-row prediction timings include training diagnostics and are not deployment latency. Runtime and exact numerical reproduction can vary with CPU architecture and library builds.

## Unresolved limits

The historical-population validation is not a time-based backtest. Event definition, prediction horizon, outcome maturity and whether evaluation date is a real decision date are unconfirmed. Cross-task real-person linkage is unverified. `total_balance` is excluded because its availability timing is unknown. The benchmark does not establish fairness, compliance, operational calibration or suitability for individual lending decisions.

Public aggregate files contain no individual IDs or predictions. Study/source hash receipts and feature-source provenance trace the export to the fresh development study. Native UBJ model files are created only by local commands and are ignored by Git.
