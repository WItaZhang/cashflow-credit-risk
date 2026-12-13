# Cashflow Credit Risk · Shared XGBoost + Task Residuals

A reproducible risk-scoring pipeline for **C01, C02 and C03**. One XGBoost model learns shared cashflow patterns; three small task-specific boosters correct its raw log-odds. The current implementation lives in [shared_residual/](shared_residual/), independently developed from the original published data.

**开发集结果：** 最高观察到的 macro ROC-AUC 为 **0.746916**，共享模型为 **0.744569**。差值的条件 95% 区间包含 0，尚不能确认稳定提升。这里提供结构图、可运行代码及完整开发指标，不包含原始数据或训练好的模型。

## Model architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="shared_residual/figures/architecture-dark.svg">
  <img src="shared_residual/figures/architecture-light.svg" width="1200" alt="4,670 historical cashflow features feed one shared XGBoost model and a task-specific residual. Each consumer uses only the C01, C02 or C03 correction matching their task. The shared raw logit is included once through base_margin, then one sigmoid produces the risk score.">
</picture>

[Open full-size diagram](shared_residual/figures/architecture-light.svg) · [Figure source](shared_residual/figures/render_architecture.py)

`risk_score = sigmoid(shared_logit(X, task) + task_correction(X))`

The residual booster keeps the **binary logistic objective** and receives the shared model's raw logit through native `base_margin` during both training and prediction. It does not regress `y − probability`. Native `output_margin=True` already includes the offset: adding the shared logit again would be incorrect.

Each outer validation fold is excluded from both training stages. The sequential variant uses the shared model's **in-sample training logits** for correction-training offsets. This differs from the inner-OOF-offset diagnostic below.

| Setting | Shared model | Task residual |
|---|---:|---:|
| Input columns | 4,670 + 3 fixed task indicators | 4,670, routed by task |
| Boosting rounds | 600 | 50 per task |
| Maximum depth | 3 | 2 |
| Learning rate | 0.03 | 0.02 |
| `min_child_weight` | 10 | 1 (highest observed) / 10 (preregistered main) |
| `reg_lambda` / `reg_alpha` | 20 / 1 | 20 / 1 |
| `subsample` / `colsample_bytree` | 0.85 / 0.75 | 1.0 / 0.75 |

Both stages use CPU histogram trees, seed `20261210`, four threads and `base_score=0.5`. No early stopping, class reweighting or feature selection is used. `min_child_weight` constrains the sum of Hessians, not consumer count.

## Run without competition data

Python **3.13** is the reference runtime. From the repository root:

```bash
python3.13 -m venv .venv-residual
source .venv-residual/bin/activate
python -m pip install -r shared_residual/requirements.txt
python -m unittest discover -s shared_residual/tests -v
python -m shared_residual demo --output artifacts/shared-residual-demo
```

On Windows, activate with `.venv-residual\Scripts\Activate.ps1`. The demo generates synthetic records, builds the real feature schema, trains reduced-round models and checks saved-model inference. It is a functionality check, not predictive-performance evidence. Use a new output directory for each run.

## Reproduce with the authorized development package

Data is not distributed. The study used **7,186 development consumers** and immutable task/label-stratified five folds. Place the authorized package locally:

```text
data/development/
  consumer_data.parquet
  cv_folds.parquet
  transactions/transactions_01.parquet ... transactions_12.parquet
```

Training commands verify every input against [development_manifest.json](shared_residual/development_manifest.json). They do not generate a new split. Feature-cache provenance is checked before training.

```bash
python -m shared_residual build-features \
  --data-dir data/development --output artifacts/residual-features

python -m shared_residual cross-validate \
  --data-dir data/development --features artifacts/residual-features \
  --variant shared_xgb --output artifacts/cv-shared

python -m shared_residual cross-validate \
  --data-dir data/development --features artifacts/residual-features \
  --variant task_d2_r50_mc10 --output artifacts/cv-residual-main

python -m shared_residual cross-validate \
  --data-dir data/development --features artifacts/residual-features \
  --variant task_d2_r50_mc1 --output artifacts/cv-residual-observed-best
```

The portable runtime exports these **three configurations**. Published tables include all ten comparisons from the original bounded study; the seven other research controls are not runnable configurations in this module.

To fit a new local model on the verified development package and predict unlabeled inputs:

```bash
python -m shared_residual fit \
  --data-dir data/development --features artifacts/residual-features \
  --variant task_d2_r50_mc1 --output artifacts/residual-model

python -m shared_residual predict \
  --model artifacts/residual-model \
  --consumers data/inference/consumers.parquet \
  --transactions 'data/inference/transactions/*.parquet' \
  --output artifacts/residual-predictions
```

Prediction needs no target or fold column and returns one score per consumer, including empty histories. Models use native UBJ and JSON metadata. No pretrained model is included; this source publication does not replace a previously frozen candidate.

## Development validation results

The main metric is **mean over five folds of the equal-weight mean of three task ROC-AUCs**. Task values below are five-fold means. AP means Average Precision; trapezoidal PR-AUC is reported separately in the downloadable tables.

| Model / diagnostic | C01 AUC | C02 AUC | C03 AUC | Macro AUC | Macro AP |
|---|---:|---:|---:|---:|---:|
| Shared XGBoost | 0.800362 | 0.714722 | 0.718623 | 0.744569 | 0.348159 |
| Task residual, depth 2 / 50 rounds / mc10 — preregistered main | 0.797267 | 0.716102 | 0.718743 | 0.744038 | 0.350681 |
| Task residual, depth 2 / 50 rounds / mc1 — highest observed | **0.805556** | 0.716134 | **0.719059** | **0.746916** | 0.345895 |
| Inner-OOF-offset residual, mc10 | 0.794876 | 0.716025 | 0.712959 | 0.741287 | **0.352369** |
| Matched nested LR stack | 0.772564 | **0.719749** | 0.717763 | 0.736692 | 0.334527 |

Highest-observed residual task AP is **0.166563 / 0.701487 / 0.169637**; shared-model AP is **0.181273 / 0.701011 / 0.162192**. The AUC increase comes with lower C01 AP and macro AP.

The highest observed macro-AUC difference from shared XGBoost is **+0.002347**, conditional 95% interval **[−0.002475, +0.007285]**. This does **not** establish a reliable improvement. The preregistered main residual configuration was slightly worse than shared XGBoost. The highest observed variant was selected after comparison, not preregistered as the winner.

The study completed **10 comparisons, 140 XGBoost fits and 15 task-level LR fits**. All figures here are development results. The paired bootstrap uses 1,000 consumer resamples within task × fixed fold × label, conditional on saved OOF scores; it excludes refitting uncertainty and repeated-selection correction.

- [Full aggregate results: CSV](shared_residual/results/results.csv) · [JSON](shared_residual/results/development_results.json)
- [All 150 task-by-fold metric rows](shared_residual/results/fold_task_metrics.csv)
- [Paired comparisons and uncertainty](shared_residual/results/paired_diagnostics.json)
- [Model card, data contract and limitations](shared_residual/MODEL_CARD.md)
- [Study provenance receipts](shared_residual/results/study_provenance.json)

## Features and scope

The fixed schema combines **1,112 base cashflow**, **2,060 advanced**, **564 dynamics** and **934 cycle** features. Features summarize only each consumer's own eligible history; no population-fitted preprocessing is used. All 4,670 columns are generated. The prior feature-ablation shortlist is not used.

`evaluation_date` anchors the windows; eligible transactions satisfy `DATE(posted_date) < DATE(evaluation_date)`, excluding the entire evaluation day. IDs are join keys. Target values, fold numbers, absolute evaluation dates and `total_balance` are not predictive columns. Fixed task indicators are added only to the shared model.

This benchmark measures generalization within the historical population, **not out-of-time performance**. C01 has only 34 development positives. Target semantics, prediction horizon, label maturity and cross-task real-person linkage remain unconfirmed. These scores should not be described as calibrated probabilities of a specified default event or as a production-ready lending policy.

The new module has independent dependencies and CI and does not import the older `src/cashflow_ml` implementation. Existing code remains available for compatibility; the commands above are the entry point for the shared-XGBoost study.
