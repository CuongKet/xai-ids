# Explainable AI for Network Intrusion Detection Systems (XAI-NIDS)

This repository implements and benchmarks **Explainable AI (SHAP, LIME, and Xplique)** methods across seven machine learning and deep learning classifiers on three network intrusion detection benchmarks:

1. **NSL-KDD** (`Framework/` and `NSL-KDD/`)
2. **CICIDS-2017** (`CICIDS-2017/`)
3. **RoEduNet-SIMARGL2021** (`RoEduNet-SIMARGL2021/`)

---

## 1. Environment Setup

 Requires **Python 3.10+**. On macOS, LightGBM needs OpenMP: `brew install libomp` (Apple Silicon terminal running under Rosetta: `arch -arm64 brew install libomp`). The runner refuses to substitute another model if LightGBM cannot load, unless `--allow-lgbm-fallback` is passed (results are then saved as `hgb_fallback`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Quickstart: Running the NSL-KDD Pipeline (`Framework/`)

### Step 1: Dataset Placement
Ensure both `KDDTrain+.txt` and `KDDTest+.txt` are inside `Framework/`:
```bash
curl -fL "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt" -o Framework/KDDTrain+.txt
```

### Step 2: Leak-Free Preprocessing
Holds out a stratified validation split (default 10%, `--val-size`) from `KDDTrain+.txt`, fits `OneHotEncoder(handle_unknown='ignore')` and `StandardScaler` on the remaining training rows only, applies them to the validation set and `KDDTest+.txt` with aligned columns, oversamples the training split only, and writes `X/Y_{train,val,test}.pkl` into `Framework/`:

```bash
.venv/bin/python Framework/NSL_preprossing.py --oversample capped
```

### Step 3: Model Training & Evaluation
Models: `ada`, `knn`, `mlp`, `rf`, `dnn`, `lgbm`, `svm` (linear SVM with sigmoid calibration), plus `logreg` (SGD logistic regression, formerly mislabelled `svm`). `all` runs the 7 benchmark models. MLP, DNN and LightGBM use early stopping on the **validation** split; `KDDTest+` is used only for final reporting.

```bash
# Random Forest with SHAP + LIME explanations of test row 0
.venv/bin/python Framework/All_models.py --model rf --explain --shap-samples 100 --row-index 0

# Benchmark the 7 models over 5 seeds (mean ± std summary)
.venv/bin/python Framework/All_models.py --model all --seeds 42 43 44 45 46 --quiet
```

Outputs in `Framework/outputs/`:
- `runs/<model>/seed<seed>/`: trained model (`model.joblib` / `model.keras`), `metrics.json` (validation + test metrics, confusion matrices, early-stopping info), `test_proba.npy`
- `results.csv`: one row per model × seed × split, appended across invocations (`invocation_id` column)
- `summary_<invocation_id>.csv`: mean ± std over seeds for that invocation
- `explanations/<model>/seed<seed>/`: SHAP bar / beeswarm / waterfall and LIME plots (first seed only). The waterfall and LIME plots for `--row-index N` explain the same test row.
- `shap_cache/`: SHAP values keyed by a fingerprint of the model, evaluation rows and explainer settings, so stale results are never reused.

All SHAP values are in probability space (TreeExplainer for RandomForest, KernelExplainer on `predict_proba` for all other models), verified by an additivity check printed at runtime.

---

## 3. CICIDS-2017 and RoEduNet-SIMARGL2021

Both suites use the same runner as NSL-KDD. Each has a leak-free preprocessing script that writes
`X/Y_{train,val,test}.pkl` and a `meta.json` (class names, feature list, settings) into `<suite>/data/<top|all>/`:
seeded stratified train/val/test split (default 60/10/30, `--test-size` / `--val-size`), scaler and one-hot encoder fit on the
training split only, optional training-only oversampling (`--oversample balance`; default `none`, since the models
use balanced class weights), and `--max-rows N` for a stratified subsample when running slow models (KNN, SVM,
KernelSHAP) on millions of rows. `top` / `all` reproduce the feature subsets of the original `*_final.py` /
`*_all_final.py` scripts, which are kept in each suite's `legacy/` folder for reference only (see the README there for
why their numbers should not be used).

```bash
# CICIDS-2017: 8 MachineLearningCVE CSVs in cicids_db/ (or Framework/cicids-2017/, or --raw-dir)
.venv/bin/python CICIDS-2017/cicids_preprocessing.py --features top
.venv/bin/python Framework/All_models.py --data-dir CICIDS-2017/data/top --model all --seeds 42 43 44 45 46 --quiet

# RoEduNet-SIMARGL2021: sensor CSVs in sensor_db/ (or Framework/sigma/, or --raw-dir)
.venv/bin/python RoEduNet-SIMARGL2021/simargl_preprocessing.py --features top
.venv/bin/python Framework/All_models.py --data-dir RoEduNet-SIMARGL2021/data/top --model all --seeds 42 43 44 45 46 --quiet
```

- **CICIDS-2017** classes: BENIGN, DoS/DDoS (incl. Heartbleed), PortScan, Brute Force (FTP/SSH-Patator),
  Web Attack, Bot, Infiltration. Blank rows and rows with inf/NaN features are dropped, then exact duplicates.
- **RoEduNet-SIMARGL2021** classes: Normal, Denial of Service, Port Scanning (`--include-malware` adds the 571-row
  malware capture). The identifier/time columns `FLOW_ID`, `TOTAL_FLOWS_EXP`, `FIRST_SWITCHED`, `LAST_SWITCHED`,
  `L4_SRC_PORT`, `L4_DST_PORT` are excluded: each capture file holds a single class, so they identify the class.

Outputs go to `<data-dir>/outputs/` with the same layout as NSL-KDD.

### Saved preprocessing

All three preprocessing scripts also save the fitted scaler and one-hot encoder as `<data-dir>/preprocessor.joblib`
(fit on the training split, before any oversampling) and record it under `meta.json["preprocessor"]`. Before saving,
each script checks that the saved object reproduces its validation and test splits exactly.

```python
from preprocessor import FittedPreprocessor          # Framework/ on sys.path
pre = FittedPreprocessor.load("Framework/data/nsl_none")
X = pre.transform(raw_flows)   # raw columns -> model features (same names, order, dtype as X_*.pkl)
raw = pre.raw_numeric(X)       # numeric model features -> raw units
```

`transform` raises on missing input columns and on inf/NaN numeric values (such rows are dropped from the training
data, so they cannot be scored); categorical values not seen in training are encoded as all zeros and counted. It
does not clean raw data (label mapping, deduplication).

To check that a fresh preprocessing run gives the same splits as an existing data directory:

```bash
.venv/bin/python Framework/NSL_preprossing.py --oversample none --output-dir /tmp/nsl_none
.venv/bin/python Framework/preprocessor.py compare --a Framework/data/nsl_none --b /tmp/nsl_none
```

## 4. Xplique

`Xplique/` requires the external `IGTD_Functions.py` module from the [IGTD repository](https://github.com/zhuyitan/IGTD) and the `xplique` package.

## 5. Two-stage pipeline

Stage 1 (LightGBM, normal vs attack) decides which flows raise an alert; Stage 2 (TabNet, trained on attack rows only)
names the attack type of each alert. The alert threshold is the most sensitive one whose false-alarm rate on the
validation split stays within `--max-fpr` (default 0.01). Resampling (`none`, `smote`, `kmeans_smote`) is applied to
the Stage 2 training split only. Each stage runs in its own process: LightGBM and PyTorch can deadlock when used in
one process on macOS.

```bash
# NSL-KDD without the default oversampling, so that Stage 2 resampling is the only one
.venv/bin/python Framework/NSL_preprossing.py --oversample none --output-dir Framework/data/nsl_none

# Stage 2 alone on attack rows (Stage 1 assumed perfect)
.venv/bin/python Framework/stage2.py --data-dir Framework/data/nsl_none --model tabnet --resample kmeans_smote --seeds 42

# Single-stage TabNet on all classes (comparison model)
.venv/bin/python Framework/stage2.py --data-dir Framework/data/nsl_none --model tabnet --resample kmeans_smote --all-classes --seeds 42

# Two-stage system: Stage 1, Stage 2 and their combination for each seed
.venv/bin/python Framework/two_stage.py run --data-dir Framework/data/nsl_none --resample kmeans_smote --seeds 42 43 44 45 46
```

`two_stage.py` writes `<data-dir>/outputs/two_stage/lgbm__tabnet_<resample>/seed<seed>/{stage1,stage2,combined}/`
(threshold, probabilities, models, metrics and an error breakdown: attacks missed by Stage 1, false alarms and the
attack type they received, detected attacks given the wrong type) and a `results.csv` with three views per seed and
split: `stage1`, `stage2_oracle` (true attack rows only) and `end_to_end`.

## 6. Experiments E1–E4

`Framework/p4_run.py` runs the four detection experiments for one dataset, each step in its own process, and
writes everything to `<data-dir>/outputs/p4/`. Every choice between experiments is made on the validation split:

- **E1** (`e1/`): the 7 models on attack-vs-normal labels (`All_models.py --binary`), with metrics at 0.5 and at
  the validation-chosen alert threshold (`--max-fpr`), training time and prediction time per 1,000 rows.
- **E2** (`e2_tune/`, `e2/`): TabNet settings searched on the validation split for each resampling option
  (`p4_tune.py`; the test files are not read), then TabNet × {none, SMOTE, k-Means SMOTE} with the chosen
  settings and a LightGBM baseline, on attack rows only.
- **E3** (`e3/`): the two-stage system with the best E2 setup against single-stage TabNet with the same setup
  (`stage2.py --all-classes`; its synthetic attack rows are made from the attack rows only, as for Stage 2) and the best
  single-stage model of the earlier benchmark.
- **E4** (`e4/`): Stage 1 threshold sweep over false-alarm budgets on the saved E3 probabilities
  (`threshold_sweep.py`, no retraining).
- **Report** (`report/`): `tables.md` + CSV tables (mean ± std, class sizes) and E3 confusion matrices
  (`p4_report.py`).

```bash
# Quick end-to-end check (1 seed, 2 epochs, small search) into <data-dir>/outputs/p4_smoke
.venv/bin/python Framework/p4_run.py --data-dir Framework/data/nsl_none --smoke --e1-models lgbm \
    --p0-results Framework/outputs/p0_baseline_v2/results.csv

# Full runs (5 seeds); commit first: the code version is recorded and checked when a run is resumed
caffeinate -i .venv/bin/python Framework/p4_run.py --data-dir Framework/data/nsl_none \
    --p0-results Framework/outputs/p0_baseline_v2/results.csv
caffeinate -i .venv/bin/python Framework/p4_run.py --data-dir CICIDS-2017/data/top
caffeinate -i .venv/bin/python Framework/p4_run.py --data-dir RoEduNet-SIMARGL2021/data/top
```

An interrupted run continues from the last finished step when started again; `--force` starts over.

## 7. Alert explanations

`Framework/alert_explainer.py` explains every test alert of a finished two-stage run (a record that Stage 1
flags as an attack): why it was flagged (Stage 1: TreeSHAP in log-odds for every alert, LIME on selected
alerts) and why it got its attack type (Stage 2: TabNet attention masks for every alert, LIME on selected
alerts). No model is retrained; the saved models are reloaded and must reproduce the saved probabilities.
LIME statistics come from real training rows only (Stage 2: real attack rows, never resampled ones).

```bash
.venv/bin/python Framework/alert_explainer.py run \
    --run-dir Framework/data/nsl_none/outputs/two_stage --data-dir Framework/data/nsl_none \
    --seed 42 --alert-sample 200 --lime sample     # --lime all explains every alert with LIME (slow)
```

Outputs in `<run>/<config>/seed<seed>/alerts/`:
- `alerts.jsonl`: one record per alert: Stage 1 P(attack), threshold, top features with SHAP values and LIME
  weights; Stage 2 type, class probabilities, top mask features and LIME weights; the `low_stage2_confidence`
  flag; a one-sentence summary; the true label (evaluation only).
- `flag_eval.json`: the flag's cut-off (from validation alerts only) and its precision/recall as a false-alarm
  warning on test, with the flag rate per attack type.
- `false_alarms.json`: false alarms among the alerts and the attack type Stage 2 gives them.
- `timing.json`: explanation time per alert for each method and stage.
- `report.html`: a self-contained report for a sample of alerts (correct detections, rare classes, false
  alarms, wrong type).

Feature values are described as percentiles of the training rows (features are scaled; the original units
are not kept). Short feature descriptions are in `Framework/feature_descriptions.json`.

## 8. Explanation quality

`Framework/xai_metrics.py` measures the alert explanations of finished runs (after `alert_explainer.py`, for
every seed to include) on a seeded sample of real test alerts per true class (default 50, plus 50 false alarms):

- **faithfulness:** each method's top 1/3/5 features are set to the median of the real training rows and the
  drop of the explained output is compared with 10 random feature sets of the same size;
- **agreement:** top-5 Jaccard and Spearman correlation of |attribution| between methods of the same stage;
- **stability:** noisy copies of each alert (1 % of the training std; binary and constant columns unchanged),
  LIME with several sampler seeds, and the same test rows explained by models trained with different seeds;
  for noisy copies the tables also give the Jaccard over the copies that keep the original decision, since a
  copy that crosses the alert threshold or changes type is explained for a different decision;
- **time per alert** for each method, and the **top features per attack type**.

Methods: Stage 1 TreeSHAP and LIME; Stage 2 TabNet masks, LIME and KernelSHAP (sample only; background from
real attack training rows).

```bash
.venv/bin/python Framework/xai_metrics.py run \
    --run-dir Framework/data/nsl_none/outputs/two_stage --data-dir Framework/data/nsl_none
# optional: --paper-features <json>  ({attack type: [feature names]}) adds an overlap column to the top features
```

Outputs: per seed `<seed dir>/xai/` (`faithfulness.csv`, `agreement.csv`, `stability.csv`, `timing.csv`,
`global_top_features.csv`); over seeds `<config dir>/xai_summary/` (mean ± std over seeds, stability across
seeds, `tables.md`). `tables.md` also states what each stage predicts for the deletion reference row: when the reference is
itself predicted as an attack type, deletion says little about alerts of that type.

**Noise variants.** `--noise std` (default) adds noise to every column with more than two training values.
`--noise realistic` uses the saved preprocessing (`preprocessor.joblib`) to work in raw units and keeps the
noisy copies plausible: code fields stay unchanged (integer fields with at most 256 training values, such as
TOS or TCP flags, and the identifier fields listed per dataset in `Framework/noise_fields.json`, such as
ports and TCP initial window sizes); other integer fields are rounded; every value stays within the training
range. Column kinds are decided on all training rows and used for both stages. Its outputs go to
`xai_realistic/` and `xai_summary_realistic/`, and `tables.md` lists the class of each column. `run` also
writes `stage1_flip_by_column.csv`: the share of Stage 1 noisy copies that fall below the alert threshold when
only one column is perturbed. For an existing run it can be computed on its own:

```bash
.venv/bin/python Framework/xai_metrics.py flip-by-column \
    --run-dir Framework/data/nsl_none/outputs/two_stage --data-dir Framework/data/nsl_none --noise std
```
