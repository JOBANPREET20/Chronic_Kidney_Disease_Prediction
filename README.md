# 🫘 Chronic Kidney Disease Prediction: a reproducible machine-learning study

[![CI](https://github.com/JOBANPREET20/Chronic_Kidney_Disease_Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/JOBANPREET20/Chronic_Kidney_Disease_Prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-orange)
![License](https://img.shields.io/badge/license-Apache%202.0-green)

> **Abstract.** Predict chronic kidney disease (CKD) from clinical and laboratory test results. We study binary classification of **CKD** vs **Not CKD** (prevalence 62.5%) on the public *Chronic Kidney Disease Dataset, UCI Machine Learning Repository* dataset
> (n = 400, 24 features). 8 model families — from a dummy baseline and
> logistic regression to gradient-boosted trees (XGBoost, LightGBM, CatBoost)
> and a stacking ensemble — were tuned with Bayesian optimisation (Optuna TPE) and compared with
> 5-fold x 3 repeats cross-validation. The best model by mean CV ROC AUC, **Logistic Regression**, achieved a held-out
> ROC AUC of **0.999 (95% CI 0.994–1.000)**, PR AUC 0.999 (95% CI 0.996–1.000), sensitivity 0.960 and specificity 1.000 at a decision threshold of 0.84. All results are reported with 95% bootstrap confidence intervals, and predictions are explained
> with SHAP. The most influential features were Urine Specific Gravity, Haemoglobin (g/dL), Packed Cell Volume (%), Albumin (0-5) and Random Blood Glucose (mg/dL).

<p align="center"><img src="reports/figures/cv_model_comparison.png" width="80%"></p>

## Contents

1. [Introduction](#1-introduction)
2. [Data](#2-data)
3. [Methods](#3-methods)
4. [Results](#4-results)
5. [Explainability](#5-explainability)
6. [Limitations and ethical considerations](#6-limitations-and-ethical-considerations)
7. [Reproducing this study](#7-reproducing-this-study)
8. [Interactive app](#8-interactive-app)
9. [Citation](#9-citation)
10. [References](#10-references)

## 1. Introduction

Machine-learning models in clinical diagnosis (nephrology) are often reported with a single accuracy number from a single
train/test split, which hides variance, miscalibration and the gap to simple baselines. This repository applies a
more rigorous protocol, following the TRIPOD reporting guideline (Collins et al., 2015) where applicable:

- every model is compared against a **dummy baseline** and a **linear model**;
- hyper-parameters are tuned **inside** the training data only; the test set is used **once**;
- performance is reported as **mean ± SD over repeated cross-validation** and with **bootstrap confidence intervals**;
- differences between models are tested with the **corrected resampled t-test** (Nadeau & Bengio, 2003);
- the deployed model is **calibrated**, has a principled decision threshold and is **explained with SHAP**;
- a [model card](docs/MODEL_CARD.md) and a [datasheet](docs/DATASHEET.md) document intended use and data provenance.

## 2. Data

| Property | Value |
|---|---|
| Source | [Chronic Kidney Disease Dataset, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease) |
| Population | patients from a hospital in Tamil Nadu, India (2-month collection) |
| Rows / features | 400 / 24 (14 numeric, 10 categorical) |
| Target | `class` — binary classification of **CKD** vs **Not CKD** (prevalence 62.5%) |
| Missing values | 10.5% of feature cells (imputed inside the CV pipeline) |
| Split | stratified 80% train (n = 320) / 20% test (n = 80), seed 42 |

![target distribution](reports/figures/target_distribution.png)

See [`docs/DATASHEET.md`](docs/DATASHEET.md) for collection details and known biases.

## 3. Methods

**Pre-processing.** Median imputation and standardisation for numeric features; most-frequent imputation and
one-hot encoding for categorical features. All steps are fitted inside each CV fold (scikit-learn `Pipeline`) to
avoid information leakage.

**Models.** Dummy baseline, Logistic Regression, SVM (RBF kernel), Random Forest, XGBoost, LightGBM, CatBoost, Stacking Ensemble. The stacking ensemble combines the tuned base learners with a
logistic-regression meta-learner trained on out-of-fold predictions.

**Hyper-parameter optimisation.** Optuna TPE sampler (Akiba et al., 2019), 20 trials per model,
3-fold CV on the training set, objective = ROC AUC.

**Model selection.** 5-fold x 3 repeats stratified cross-validation on the training set; the model with
the best mean ROC AUC is selected and refitted on the full training set.

**Evaluation.**
- Held-out test metrics with 95% percentile bootstrap confidence intervals (1,000 resamples).
- Corrected resampled t-test comparing the selected model with every other model on CV ROC AUC.
- **Calibration.** The selected model's out-of-fold training probabilities are recalibrated with Platt scaling (logistic recalibration), and calibration is reported with the Brier score, expected calibration error (ECE) and reliability diagrams.
- **Decision threshold.** Chosen on out-of-fold training predictions by Youden’s J statistic, never on the test set.
- **Clinical utility.** Decision-curve analysis (net benefit vs. threshold probability; Vickers & Elkin, 2006).
- **Caveats.** Hyper-parameters were tuned on the same training data used for repeated CV, so CV scores are
  mildly optimistic and are used only to rank models; the held-out test set gives the unbiased estimate.
  Percentile bootstrap intervals collapse to a single value when a rate is 0% or 100% on the test set
  (e.g. no false positives); such intervals understate uncertainty. The t-test p-values compare the CV winner on
  the same folds that selected it and are not adjusted for selection or multiple comparisons, so treat them as
  descriptive.

**Explainability.** Model-agnostic SHAP values (Lundberg & Lee, 2017) computed in the original feature space for the
complete deployed pipeline, using a background sample of 50 training rows.

All settings live in [`config.yaml`](config.yaml); the full pipeline is in [`src/train.py`](src/train.py).

## 4. Results

Selected model: **Logistic Regression** (highest mean CV ROC AUC).

### Cross-validation (5-fold x 3 repeats, training set, n=320)

| Model | ROC AUC | PR AUC | Brier score | Balanced accuracy | Sensitivity (recall) | Specificity | F1 score | Fit time (s) |
|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.006 ± 0.007 | 0.992 ± 0.014 | 0.993 ± 0.015 | 0.992 ± 0.023 | 0.994 ± 0.010 | 0.01 |
| SVM (RBF kernel) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.007 ± 0.004 | 0.995 ± 0.009 | 0.998 ± 0.006 | 0.992 ± 0.017 | 0.997 ± 0.006 | 0.01 |
| Stacking Ensemble | 1.000 ± 0.001 | 1.000 ± 0.000 | 0.005 ± 0.006 | 0.991 ± 0.012 | 0.997 ± 0.009 | 0.986 ± 0.020 | 0.994 ± 0.008 | 3.86 |
| LightGBM | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.007 ± 0.011 | 0.992 ± 0.013 | 0.992 ± 0.015 | 0.992 ± 0.017 | 0.993 ± 0.011 | 0.07 |
| Random Forest | 0.999 ± 0.001 | 1.000 ± 0.001 | 0.010 ± 0.006 | 0.991 ± 0.012 | 0.998 ± 0.006 | 0.983 ± 0.021 | 0.994 ± 0.008 | 0.16 |
| CatBoost | 0.999 ± 0.001 | 1.000 ± 0.001 | 0.011 ± 0.010 | 0.987 ± 0.014 | 0.982 ± 0.020 | 0.992 ± 0.017 | 0.988 ± 0.012 | 0.33 |
| XGBoost | 0.999 ± 0.002 | 0.999 ± 0.001 | 0.011 ± 0.009 | 0.985 ± 0.018 | 0.992 ± 0.012 | 0.978 ± 0.031 | 0.989 ± 0.012 | 0.04 |
| Dummy baseline | 0.500 ± 0.000 | 0.625 ± 0.000 | 0.234 ± 0.000 | 0.500 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.769 ± 0.000 | 0.01 |

### Held-out test set (n=80), 95% bootstrap CI

| Model | ROC AUC | PR AUC | Brier score | Balanced accuracy | Sensitivity (recall) | Specificity | F1 score |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.999 (0.994–1.000) | 0.999 (0.996–1.000) | 0.013 (0.000–0.028) | 0.963 (0.915–1.000) | 0.960 (0.898–1.000) | 0.967 (0.880–1.000) | 0.970 (0.931–1.000) |
| SVM (RBF kernel) | 0.999 (0.994–1.000) | 0.999 (0.996–1.000) | 0.015 (0.002–0.033) | 0.980 (0.949–1.000) | 0.960 (0.898–1.000) | 1.000 (1.000–1.000) | 0.980 (0.946–1.000) |
| Stacking Ensemble | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.001 (0.000–0.002) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| LightGBM | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.000 (0.000–0.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| Random Forest | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.009 (0.005–0.015) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| CatBoost | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.002 (0.000–0.003) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| XGBoost | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.002 (0.001–0.004) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| Dummy baseline | 0.500 (0.500–0.500) | 0.625 (0.512–0.738) | 0.234 (0.206–0.263) | 0.500 (0.500–0.500) | 1.000 (1.000–1.000) | 0.000 (0.000–0.000) | 0.769 (0.678–0.849) |
| **Final: calibrated Logistic Regression @ threshold 0.840** | 0.999 (0.994–1.000) | 0.999 (0.996–1.000) | 0.018 (0.000–0.044) | 0.980 (0.949–1.000) | 0.960 (0.898–1.000) | 1.000 (1.000–1.000) | 0.980 (0.946–1.000) |

### Statistical comparison (corrected resampled t-test on CV ROC AUC)

| Comparison | t | p-value |
|---|---|---|
| Logistic Regression vs Dummy baseline | 3303.13 | 0.0000 |
| Logistic Regression vs SVM (RBF kernel) | 0.00 | 1.0000 |
| Logistic Regression vs Random Forest | 1.12 | 0.2833 |
| Logistic Regression vs XGBoost | 1.14 | 0.2733 |
| Logistic Regression vs LightGBM | 0.96 | 0.3510 |
| Logistic Regression vs CatBoost | 1.01 | 0.3296 |
| Logistic Regression vs Stacking Ensemble | 0.86 | 0.4051 |


| | |
|---|---|
| ![roc curves](reports/figures/roc_curves.png) | ![pr curves](reports/figures/pr_curves.png) |
| ![calibration](reports/figures/calibration.png) | ![confusion matrix](reports/figures/confusion_matrix.png) |
| ![decision curve](reports/figures/decision_curve.png) |  |

Machine-readable results: [`reports/metrics.json`](reports/metrics.json), [`reports/cv_results.csv`](reports/cv_results.csv),
[`reports/test_metrics.csv`](reports/test_metrics.csv), [`reports/best_params.json`](reports/best_params.json).

## 5. Explainability

| Global importance (mean \|SHAP\|) | SHAP summary (beeswarm) |
|---|---|
| ![SHAP importance](reports/figures/shap_importance.png) | ![SHAP summary](reports/figures/shap_summary.png) |

The five most important features were **Urine Specific Gravity**, **Haemoglobin (g/dL)**, **Packed Cell Volume (%)**, **Albumin (0-5)**, **Random Blood Glucose (mg/dL)**. SHAP values describe the model's behaviour, not
causal effects. The app shows a per-prediction SHAP waterfall for every input.

## 6. Limitations and ethical considerations

- Only 400 patients collected over two months at one hospital; near-perfect scores are unlikely to transfer to other populations.
- Many values are missing and imputed; missingness itself may be informative.
- Serum creatinine, haemoglobin and specific gravity are themselves diagnostic markers, which makes the task easier than real screening.
- Results come from a single public dataset with internal validation only; **external validation** on an independent cohort has not been performed.
- This is a research and educational project. It is **not a medical device** and must not be used for diagnosis or treatment decisions.

## 7. Reproducing this study

```bash
git clone https://github.com/JOBANPREET20/Chronic_Kidney_Disease_Prediction.git && cd Chronic_Kidney_Disease_Prediction
python -m venv .venv && source .venv/bin/activate
make install     # pip install -r requirements.txt
make train       # full study: tuning, repeated CV, bootstrap CIs, SHAP (~3 min on 2 CPUs)
make test        # unit, data, model and app tests (pytest)
make app         # streamlit run app.py
```

`python -m src.train --fast --output-dir /tmp/run` runs a quick smoke version (used in CI). Results are
deterministic for a fixed `seed` in `config.yaml`. The study was run with Python 3.10.12,
scikit-learn 1.7.2, XGBoost 3.2.0, LightGBM
4.7.0, CatBoost 1.2.10, Optuna 5.1.0 and
SHAP 0.49.1.

```
Chronic_Kidney_Disease_Prediction/
├── app.py                 # Streamlit app (prediction + SHAP, model comparison, dataset, model card)
├── config.yaml            # experiment configuration (features, models, tuning, evaluation)
├── dataset/               # raw public dataset
├── src/
│   ├── data.py            # loading, target mapping, stratified split
│   ├── features.py        # leakage-safe preprocessing pipeline
│   ├── models.py          # model zoo, search spaces, stacking, Platt calibration
│   ├── tuning.py          # Optuna hyper-parameter search
│   ├── evaluation.py      # metrics, repeated CV, bootstrap CIs, corrected t-test, decision curves
│   ├── explain.py         # SHAP in the raw feature space
│   ├── plots.py           # publication-style figures
│   ├── predict.py         # inference API
│   └── train.py           # end-to-end experiment
├── reports/               # generated tables, metrics and figures
├── saved_models/          # final model bundle (joblib)
├── docs/                  # model card, datasheet, references
├── tests/                 # pytest suite
└── .github/workflows/     # continuous integration
```

## 8. Interactive app

`streamlit run app.py` opens an app with five pages: **Prediction** (with a calibrated
probability and a per-prediction SHAP explanation), **Model Comparison**, **Explainability**,
**Dataset** and **Model Card**.

## 9. Citation

If you use this code, please cite it (see also [`CITATION.cff`](CITATION.cff)) and the original dataset:

```bibtex
@software{gill2026chronic,
  author = {Gill, Jobanpreet},
  title = {Chronic Kidney Disease Prediction: a reproducible machine-learning study},
  year = {2026},
  url = {https://github.com/JOBANPREET20/Chronic_Kidney_Disease_Prediction},
  license = {Apache-2.0}
}

@misc{rubini2015ckd,
  author = {Rubini, L. and Soundarapandian, P. and Eswaran, P.},
  title = {Chronic Kidney Disease},
  howpublished = {UCI Machine Learning Repository},
  year = {2015},
  doi = {10.24432/C5G020}
}
```

## 10. References

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*.
- Collins, G. S., Reitsma, J. B., Altman, D. G., & Moons, K. G. M. (2015). Transparent reporting of a multivariable prediction model for individual prognosis or diagnosis (TRIPOD). *BMJ*, 350, g7594.
- Gebru, T., et al. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12).
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Mitchell, M., et al. (2019). Model cards for model reporting. *FAT\**.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3).
- Platt, J. (1999). Probabilistic outputs for support vector machines. *Advances in Large Margin Classifiers*.
- Prokhorenkova, L., et al. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS*.
- Vickers, A. J., & Elkin, E. B. (2006). Decision curve analysis. *Medical Decision Making*, 26(6).
- Dataset: see [`docs/references.bib`](docs/references.bib).

## License

Code is released under the [Apache 2.0 License](LICENSE). The dataset is redistributed under its original terms; see the source link above.
