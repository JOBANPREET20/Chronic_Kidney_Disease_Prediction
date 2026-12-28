# Model Card — Chronic Kidney Disease Prediction

Following Mitchell et al. (2019), *Model Cards for Model Reporting*.

## Model details
- **Developer:** Jobanpreet Gill ([@JOBANPREET20](https://github.com/JOBANPREET20)), 2026.
- **Model:** calibrated Logistic Regression, selected from 8 candidates by 5-fold x 3 repeats cross-validated ROC AUC.
- **Hyper-parameters:** tuned with Optuna (20 trials); see `reports/best_params.json`.
- **Output:** calibrated probability of CKD and a binary decision at threshold 0.840.
- **License:** Apache 2.0.

## Intended use
- **Primary use:** education, research and demonstration of a rigorous ML workflow in clinical diagnosis (nephrology).
- **Out of scope:** clinical diagnosis, triage or treatment decisions; use on populations unlike the training data.

## Factors
- Training population: patients from a hospital in Tamil Nadu, India (2-month collection).
- Performance has not been audited across demographic subgroups; subgroup sample sizes are small.

## Metrics
ROC AUC (discrimination), PR AUC (positive-class focus), Brier score and ECE (calibration), sensitivity, specificity, PPV, NPV, F1 and MCC at the chosen threshold. Uncertainty is quantified with 95% bootstrap confidence intervals.

## Training and evaluation data
- Chronic Kidney Disease Dataset, UCI Machine Learning Repository — n = 400; 320 training / 80 held-out test rows (stratified, seed 42).
- See [DATASHEET.md](DATASHEET.md).

## Quantitative analysis (held-out test set)
| Metric | Value |
|---|---|
| ROC AUC | 0.999 (95% CI 0.994–1.000) |
| PR AUC | 0.999 (95% CI 0.996–1.000) |
| Brier score | 0.018 (95% CI 0.000–0.044) |
| ECE | 0.026 (95% CI 0.001–0.057) |
| Accuracy | 0.975 (95% CI 0.938–1.000) |
| Balanced accuracy | 0.980 (95% CI 0.949–1.000) |
| Sensitivity | 0.960 (95% CI 0.898–1.000) |
| Specificity | 1.000 (95% CI 1.000–1.000) |
| PPV (precision) | 1.000 (95% CI 1.000–1.000) |
| NPV | 0.938 (95% CI 0.850–1.000) |
| F1 | 0.980 (95% CI 0.946–1.000) |
| MCC | 0.949 (95% CI 0.876–1.000) |

## Ethical considerations
- Only 400 patients collected over two months at one hospital; near-perfect scores are unlikely to transfer to other populations.
- Many values are missing and imputed; missingness itself may be informative.
- Serum creatinine, haemoglobin and specific gravity are themselves diagnostic markers, which makes the task easier than real screening.

## Caveats and recommendations
- Internal validation only; validate externally before any real-world use.
- Re-check calibration and the decision threshold when applying to a new population.
- SHAP values explain model behaviour, not causal mechanisms.
