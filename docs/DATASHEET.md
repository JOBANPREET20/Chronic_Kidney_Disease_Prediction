# Datasheet — Chronic Kidney Disease Dataset, UCI Machine Learning Repository

Following Gebru et al. (2021), *Datasheets for Datasets*. Facts are from the public source; this repository did not collect any data.

## Motivation
- **Purpose:** public benchmark for clinical diagnosis (nephrology).
- **Source:** [https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease).

## Composition
- **Instances:** 400 rows; each row is one patient.
- **Target:** `class` — 62.5% positive (CKD).
- **Population:** patients from a hospital in Tamil Nadu, India (2-month collection).
- **Missing data:** 10.5% of feature cells overall.

| Column | Description | Type | Missing |
|---|---|---|---|
| `age` | Age | numeric | 2.2% |
| `blood_pressure` | Blood Pressure (mm/Hg) | numeric | 3.0% |
| `specific_gravity` | Urine Specific Gravity | numeric | 11.8% |
| `albumin` | Albumin (0-5) | numeric | 11.5% |
| `sugar` | Sugar (0-5) | numeric | 12.2% |
| `red_blood_cells` | Red Blood Cells | categorical | 38.0% |
| `pus_cell` | Pus Cell | categorical | 16.2% |
| `pus_cell_clumps` | Pus Cell Clumps | categorical | 1.0% |
| `bacteria` | Bacteria | categorical | 1.0% |
| `blood_glucose_random` | Random Blood Glucose (mg/dL) | numeric | 11.0% |
| `blood_urea` | Blood Urea (mg/dL) | numeric | 4.8% |
| `serum_creatinine` | Serum Creatinine (mg/dL) | numeric | 4.2% |
| `sodium` | Sodium (mEq/L) | numeric | 21.8% |
| `potassium` | Potassium (mEq/L) | numeric | 22.0% |
| `haemoglobin` | Haemoglobin (g/dL) | numeric | 13.0% |
| `packed_cell_volume` | Packed Cell Volume (%) | numeric | 17.8% |
| `white_blood_cell_count` | White Blood Cell Count (cells/cumm) | numeric | 26.5% |
| `red_blood_cell_count` | Red Blood Cell Count (millions/cmm) | numeric | 32.8% |
| `hypertension` | Hypertension | categorical | 0.5% |
| `diabetes_mellitus` | Diabetes Mellitus | categorical | 0.5% |
| `coronary_artery_disease` | Coronary Artery Disease | categorical | 0.5% |
| `appetite` | Appetite | categorical | 0.2% |
| `pedal_edema` | Pedal Edema | categorical | 0.2% |
| `anemia` | Anemia | categorical | 0.2% |

## Collection process
See the original source and citation. Collection protocol, consent and sampling are as documented by the dataset authors.

## Preprocessing in this repository
- Target mapped to 0/1 (`{'ckd': 1, 'notckd': 0}`); rows with missing target and exact duplicate records dropped (so duplicates cannot straddle train/test or CV folds).
- Imputation, scaling and encoding happen inside the model pipeline (see `src/features.py`); the raw CSV in `dataset/` is unchanged.

## Uses and known limitations
- Only 400 patients collected over two months at one hospital; near-perfect scores are unlikely to transfer to other populations.
- Many values are missing and imputed; missingness itself may be informative.
- Serum creatinine, haemoglobin and specific gravity are themselves diagnostic markers, which makes the task easier than real screening.

## Distribution and maintenance
Redistributed here for reproducibility under the source's terms. Please cite the original authors:

```bibtex
@misc{rubini2015ckd,
  author = {Rubini, L. and Soundarapandian, P. and Eswaran, P.},
  title = {Chronic Kidney Disease},
  howpublished = {UCI Machine Learning Repository},
  year = {2015},
  doi = {10.24432/C5G020}
}
```
