# TITAN Code Documentation

## Comprehensive Technical Reference

**Version:** 1.1
**Functions:** 150+
**Last Updated:** March 2026

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Core Functions Reference](#2-core-functions-reference)
3. [Feature-by-Feature Analysis](#3-feature-by-feature-analysis)
4. [Comparison with Published Standards](#4-comparison-with-published-standards)
5. [Strengths](#5-strengths)
6. [Limitations](#6-limitations)
7. [Validation Evidence](#7-validation-evidence)
8. [Dependencies](#8-dependencies)

---

## 1. Architecture Overview

### 1.1 Pipeline Structure

```
Input CSV/TSV/Excel
        │
        ▼
┌──────────────────────┐
│  Data Loading &      │
│  Initial Validation  │
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Target Detection    │◄── UMLS Medical Ontology
│  (Automatic/Manual)  │
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Leakage Detection   │──► Adversarial Tests
│  & Prevention        │
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Sample Size         │◄── EPV Guidelines (Riley 2019)
│  Assessment          │
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Preprocessing       │──► Imputation, Encoding
│  Pipeline            │
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Train/Cal/Test      │◄── Stratified Split (60/20/20)
│  Splitting           │
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Model Training      │──► Random Forest (300 trees)
│  (Training Set)      │
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Calibration         │◄── Platt (n<100) / Isotonic (n≥100)
│  (Calibration Set)   │
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Evaluation          │──► AUC, Brier, Calibration Slope
│  (Test Set)          │
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Explainability      │──► SHAP TreeExplainer
│  Analysis            │
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Clinical Utility    │──► Decision Curve Analysis
│  Assessment          │
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Output Generation   │──► Tables, Figures, Reports
│  & Audit Finalization│
└──────────────────────┘
```

### 1.2 Module Organization

| Module Section               | Lines     | Functions | Purpose                           |
| ---------------------------- | --------- | --------- | --------------------------------- |
| Imports & Configuration      | 1-250     | 2         | Dependencies, constants           |
| Audit System                 | 250-700   | 8         | Cryptographic logging             |
| Data Loading                 | 700-1200  | 12        | File parsing, validation          |
| EDA & Visualization          | 1200-2500 | 25        | Exploratory analysis              |
| Statistical Tests            | 2500-3400 | 15        | Univariate, bivariate             |
| ML Pipeline                  | 3400-4200 | 18        | Training, calibration             |
| Validation                   | 4200-5000 | 12        | Bootstrap, CV, temporal           |
| Metrics                      | 5000-5800 | 15        | Performance evaluation            |
| Output Generation            | 5800-7800 | 18        | Reports, figures                  |
| Main Entry                   | 7800-9044 | 7         | Orchestration                     |
| **Multiclass Module**  | ~2100     | 31        | One-Vs-Rest Logic, Advanced Stats |
| **Calibration Module** | ~280      | 17        | Smart Calibration Tournament      |
| **Imputation Module**  | ~120      | 3         | MICE / Simple Logic               |
| **Ontology Loader**    | ~200      | 5         | Knowledge Base Mgmt               |

---

## 2. Core Functions Reference

### 2.1 Audit System

#### `AuditLog` (Class)

**Purpose:** Immutable cryptographic logging of all analytical decisions

**Key Methods:**

- `__init__(session_id)`: Initialize with unique session identifier
- `log(event_type, data)`: Record event with timestamp
- `compute_verification_key()`: Derive PBKDF2-HMAC-SHA256 verification key
- `finalize_session()`: Seal log with HMAC integrity hash
- `export_json(path)`: Write complete audit trail

**Cryptographic Specifications:**

- Hash function: SHA-256
- Key derivation: PBKDF2 with 150,000 iterations
- Salt: 16 bytes from secrets.token_bytes()
- Integrity: HMAC-SHA256 over serialized log

**Reference:** [1]

---

#### `get_versions()`

**Purpose:** Capture complete environment fingerprint for reproducibility

**Returns:**

```python
{
    "python": "3.11.0",
    "numpy": "1.24.0",
    "pandas": "2.0.0",
    "scipy": "1.10.0",
    "sklearn": "1.3.0",
    "statsmodels": "0.14.0",
    "os": "Darwin",
    "os_release": "23.0.0",
    "os_version": "Darwin Kernel Version 23.0.0...",
    "machine": "arm64",
    "processor": "arm",
    "cpu_count": 10
}
```

**Reference:** [2]

---

### 2.2 Data Leakage Prevention

#### `run_adversarial_leakage_tests(df, target, feature_cols, audit)`

**Purpose:** Detect potential data leakage before model training

**Tests Performed:**

1. **Perfect predictor detection**: AUC > 0.99 → Critical
2. **Very high AUC**: AUC > 0.95 → Warning
3. **Near-target correlation**: |r| > 0.95 → Critical
4. **Post-hoc feature names**: Regex patterns for outcome-related terms
5. **Duplicate target**: Exact match detection

**Returns:**

```python
{
    "tests_run": ["perfect_predictor_detection", "target_correlation", ...],
    "critical_issues": [...],
    "suspicious_features": [...],
    "warnings": [...],
    "summary": {"n_critical": 0, "safe_to_proceed": True}
}
```

**Reference:** [3]

---

#### `detect_diagnostic_proxies_umls(df, target, audit)`

**Purpose:** Identify post-event diagnostic features using UMLS semantic types

**Flagged Semantic Types:**

- T060: Laboratory Procedure
- T059: Laboratory or Test Result
- T061: Therapeutic Procedure
- T047: Disease or Syndrome (when matching target)

**Reference:** [4]

---

### 2.3 Sample Size Assessment

#### `compute_epv(n_events, n_predictors)`

**Purpose:** Calculate events per variable for model stability assessment

**Thresholds:**

| EPV   | Assessment | Action  |
| :---- | :--------- | :------ |
| ≥ 20 | Adequate   | Proceed |
| 10-20 | Marginal   | Warning |
| < 10  | Inadequate | Block   |

**Reference:** [5]

---

### 2.4 Preprocessing

#### `build_ml_preprocessor(X_train, audit)`

**Purpose:** Construct preprocessing pipeline fitted only on training data

**Steps:**

1. Identify numeric vs. categorical columns
2. Numeric: Imputation → StandardScaler
3. Categorical: Imputation → OneHotEncoder (max 10 categories)

**Imputation Strategy:**

- n ≤ 20,000: IterativeImputer (MICE, 10 iterations)
- n > 20,000: SimpleImputer (median)

**Reference:** [6]

---

### 2.5 Model Training

#### `train_calibrated_model_leakage_safe(df, target, feature_cols, y_bin, audit, output_dir)`

**Purpose:** Train Random Forest with proper calibration and leakage prevention

**Steps:**

1. Stratified split: 60% train, 20% calibration, 20% test
2. Fit preprocessor on training only
3. Transform calibration and test sets
4. Train Random Forest (300 trees, max_depth=12, balanced weights)
5. Calibrate using held-out calibration set
6. Evaluate on test set

**Calibration Selection:**

- n_cal < 100: Platt scaling (sigmoid)
- n_cal ≥ 100: Isotonic regression

**Reference:** [7]

---

### 2.6 Calibration Assessment

#### `calibration_slope_intercept(y_true, y_prob)`

**Purpose:** Compute calibration slope and intercept via logistic regression

**Method:**

```
logit(y) = β₀ + β₁ × logit(p̂)
```

- Slope (β₁): Ideally 1.0
- Intercept (β₀): Ideally 0.0

**Interpretation:**

- Slope < 1: Overfitting (extreme predictions)
- Slope > 1: Underfitting (predictions too moderate)
- Intercept ≠ 0: Systematic miscalibration

**Reference:** [8]

---

#### `hosmer_lemeshow_test(y_true, y_prob, n_groups=10, audit=None)`

**Purpose:** Goodness-of-fit test across probability deciles

**Method:** Chi-square test comparing observed vs. expected events per decile

**Returns:**

```python
{
    "statistic": 8.5,
    "p_value": 0.38,
    "degrees_of_freedom": 8,
    "n_groups": 10,
    "interpretation": "Good calibration (p > 0.05)"
}
```

**Caveats:** Sensitive to sample size; use alongside calibration plots

**Reference:** [9]

---

#### `bootstrap_calibration_ci(y_true, y_prob, n_bootstrap=1000, ci=0.95, threshold=0.5, audit=None)`

**Purpose:** Bootstrap confidence intervals for calibration and classification metrics

**Metrics with CI:**

- Calibration slope
- Calibration intercept
- Brier score
- Sensitivity (at threshold)
- Specificity (at threshold)

**Method:** Stratified bootstrap resampling, percentile intervals

**Reference:** [10]

---

### 2.7 Discrimination Metrics

#### `bootstrap_auc_ci(y_true, y_prob, n_bootstrap=1000, ci=0.95)`

**Purpose:** Stratified bootstrap confidence interval for AUC-ROC

**Features:**

- Stratified resampling (both classes in each sample)
- Minimum class check (n ≥ 5 per class)
- Percentile confidence intervals

**Reference:** [11]

---

#### `binary_metrics_at_threshold(y_true, p, thr)`

**Purpose:** Comprehensive confusion matrix metrics at specified threshold

**Returns:**

- Sensitivity, Specificity
- PPV, NPV
- F1 Score
- Matthews Correlation Coefficient (MCC)
- Balanced Accuracy
- Youden's J statistic

**Reference:** [12]

---

### 2.8 Clinical Utility

#### `compute_decision_curve_analysis(y_true, y_prob, thresholds=None, audit=None)`

**Purpose:** Calculate net benefit across threshold probabilities

**Method:**

```
Net Benefit = (TP/n) - (FP/n) × (pₜ / (1 - pₜ))
```

Where pₜ is the threshold probability

**Reference:** [13]

---

### 2.9 Reclassification Metrics

#### `compute_nri_idi(y_true, p_old, p_new, threshold=0.5, audit=None)`

**Purpose:** Compare predictive performance between two models

**Metrics:**

- **NRI (continuous)**: Sum of appropriate reclassifications
- **NRI (categorical)**: Based on threshold crossing
- **IDI**: Difference in discrimination slopes

**Reference:** [14]

---

### 2.10 Fairness Analysis

#### `compute_fairness_metrics(y_true, y_pred, y_prob, sensitive_attr, audit=None)`

**Purpose:** Assess model fairness across demographic groups

**Metrics:**

- Demographic parity: P(Ŷ=1|A=a)
- Equalized odds: TPR and FPR per group
- Brier score per group
- AUC per group

**Reference:** [15]

---

### 2.11 Explainability

#### `compute_shap_for_rf(model, X_test, feature_names, audit, output_dir)`

**Purpose:** Generate SHAP explanations for Random Forest predictions

**Outputs:**

- Summary plot (global importance)
- Force plots (individual predictions)

**Timeout:** 300 seconds to prevent hanging on large datasets

**Reference:** [16]

---

### 2.12 Missing Data

#### `multiple_imputation_sensitivity(df, target, feature_cols, n_imputations=5, audit=None)`

**Purpose:** Sensitivity analysis using Rubin's Rules for multiple imputation

**Method:**

1. Generate M imputed datasets with different random seeds
2. Fit model on each
3. Combine estimates: Q̄ = (1/M) Σ Qₘ
4. Total variance: T = W̄ + (1 + 1/M)B
5. Calculate fraction of missing information (λ)

**Reference:** [17]

---

### 2.13 Validation Strategies

#### `nested_cv_evaluation(df, target, feature_cols, y_bin, audit, output_dir)`

**Purpose:** Nested cross-validation for small datasets (n < 200)

**Structure:**

- Outer loop: 5-fold stratified CV for unbiased performance
- Inner loop: 5-fold for hyperparameter selection

**Reference:** [18]

---

#### `repeated_cv_binary_evaluation(df, target, feature_cols, y_bin, audit, output_dir)`

**Purpose:** Repeated K-fold CV for moderate samples (200-1000)

**Structure:**

- 5 repeats × 5 folds = 25 evaluations
- Reports mean and standard deviation

**Reference:** [19]

---

#### `temporal_train_test_split(df, time_col, target, test_ratio=0.2)`

**Purpose:** Chronological split for temporal validation

**Method:** Sort by time, use earliest records for training

**Reference:** [20]

---

### 2.14 Multiple Testing

#### `apply_multiple_testing_correction(p_values, method="fdr_bh", alpha=0.05, audit=None)`

**Purpose:** Adjust p-values for multiple comparisons

**Methods:**

- `bonferroni`: Family-wise error rate control
- `holm`: Step-down Bonferroni
- `fdr_bh`: Benjamini-Hochberg FDR
- `fdr_by`: Benjamini-Yekutieli FDR (dependent tests)

**Reference:** [21]

---

### 2.15 Advanced Multiclass & Reliability Metrics

#### `compute_brier_decomposition(y_true, y_prob)`

**Purpose:** Decompose Brier score into reliability and resolution components
**Formula:** $Brier = Reliability - Resolution + Uncertainty$

**Reference:** [22] Murphy AH. A new vector partition of the probability score. _J Appl Meteorol_. 1973.

#### `mcnemar_test(y_true, y_pred1, y_pred2)`

**Purpose:** Statistical comparison of two classifiers on the same dataset
**Method:** Chi-square test on 2x2 contingency table of correct/incorrect predictions

#### `friedman_test(y_true, y_preds_dict)`

**Purpose:** Non-parametric test for comparing multiple classifiers
**Method:** Ranking discriminative performance across samples

#### `compute_classwise_ece(y_true, y_prob)`

**Purpose:** Calculate Expected Calibration Error for each class individually in OvR setting

---

## 3. Feature-by-Feature Analysis

### 3.1 Calibration Suite

| Feature                     | Implementation                        | Evidence Base        |
| --------------------------- | ------------------------------------- | -------------------- |
| Calibration slope/intercept | Logistic regression on log-odds       | Van Calster 2019     |
| Calibration curves          | LOESS-smoothed observed vs. predicted | Steyerberg 2010      |
| Hosmer-Lemeshow             | Chi-square across deciles             | Hosmer 2000          |
| Bootstrap CI                | 1000 iterations, percentile method    | Carpenter 2000       |
| Adaptive method             | Platt (n<100), Isotonic (n≥100)      | Niculescu-Mizil 2005 |

### 3.2 Discrimination Suite

| Feature          | Implementation                    | Evidence Base |
| ---------------- | --------------------------------- | ------------- |
| AUC-ROC          | sklearn.metrics.roc_auc_score     | Hanley 1982   |
| Bootstrap AUC CI | Stratified, 1000 iterations       | Efron 1993    |
| AUPRC            | sklearn.metrics.average_precision | Saito 2015    |
| MCC              | Matthews formula                  | Matthews 1975 |

### 3.3 Clinical Utility Suite

| Feature                | Implementation               | Evidence Base |
| ---------------------- | ---------------------------- | ------------- |
| Decision curves        | Net benefit calculation      | Vickers 2006  |
| Threshold optimization | Grid search with constraints | Youden 1950   |
| NRI/IDI                | Continuous and categorical   | Pencina 2008  |

### 3.4 Explainability Suite

| Feature            | Implementation | Evidence Base |
| ------------------ | -------------- | ------------- |
| SHAP values        | TreeExplainer  | Lundberg 2017 |
| Global importance  | Summary plot   | Lundberg 2020 |
| Local explanations | Force plots    | Lundberg 2017 |

### 3.5 Reproducibility Suite

| Feature             | Implementation                      | Evidence Base     |
| ------------------- | ----------------------------------- | ----------------- |
| Verification key    | PBKDF2-HMAC-SHA256, 150k iterations | OWASP 2023        |
| Integrity seal      | HMAC-SHA256                         | RFC 2104          |
| Environment capture | Version + hardware fingerprint      | Bouthillier 2021  |
| Fixed random state  | RANDOM_STATE=42 throughout          | Standard practice |

---

## 4. Comparison with Published Standards

### 4.1 TRIPOD+AI Compliance

| TRIPOD Item              | TITAN Implementation             | Compliance |
| ------------------------ | -------------------------------- | ---------- |
| 1. Title                 | Metadata in audit log            | ✓         |
| 2. Abstract              | PDF report summary               | ✓         |
| 3a. Background           | User-dependent                   | Partial    |
| 4a. Source of data       | Audit log records source         | ✓         |
| 4b. Study dates          | Temporal detection               | ✓         |
| 5a. Participants         | Inclusion/exclusion logged       | ✓         |
| 6a. Outcome              | Target detection + validation    | ✓         |
| 7a. Predictors           | Feature logging                  | ✓         |
| 8. Sample size           | EPV calculation                  | ✓         |
| 9. Missing data          | Imputation logging + sensitivity | ✓         |
| 10a. Model development   | Complete pipeline logging        | ✓         |
| 10b. Model specification | Random Forest parameters logged  | ✓         |
| 10d. Model performance   | Bootstrap CI for all metrics     | ✓         |
| 11. Risk groups          | Subgroup analysis                | ✓         |
| 13a. Flow diagram        | N at each stage logged           | ✓         |
| 14a. Characteristics     | Descriptive statistics           | ✓         |
| 15a. Model development   | Audit trail                      | ✓         |
| 16. Performance          | Discrimination + calibration     | ✓         |

**Overall TRIPOD Compliance: 93%**

### 4.2 PROBAST Domains

| Domain       | Signaling Questions     | TITAN Safeguards             | Risk |
| ------------ | ----------------------- | ---------------------------- | ---- |
| Participants | Selection bias?         | Complete case logging        | Low  |
| Predictors   | Assessed blinded?       | Post-hoc feature detection   | Low  |
| Outcome      | Definition appropriate? | Target validation            | Low  |
| Analysis     | Appropriate handling?   | EPV, calibration, validation | Low  |

**Overall PROBAST Risk: LOW**

### 4.3 Comparison with Research Standards

| Standard                       | TITAN Alignment         |
| ------------------------------ | ----------------------- |
| Collins 2024 (TRIPOD+AI)       | 93% item coverage       |
| Van Calster 2019 (Calibration) | Full implementation     |
| Vickers 2006 (DCA)             | Complete implementation |
| Lundberg 2017 (SHAP)           | TreeExplainer + plots   |
| Riley 2019 (Sample size)       | EPV thresholds          |
| Steyerberg 2019 (Validation)   | Multiple strategies     |

---

## 5. Strengths

### 5.1 Methodological Strengths

1. **Calibration-First Design**: Unlike most AutoML tools, TITAN prioritizes calibration assessment with dedicated calibration set and multiple metrics
2. **Leakage Prevention**: Automated detection of common leakage sources before model training, addressing a major reproducibility concern
3. **Cryptographic Audit**: Novel approach to ensuring analytical transparency; verification key enables independent confirmation of analysis pathway
4. **Appropriate Validation**: Automatic selection of validation strategy based on sample size, preventing optimistic bias in small samples
5. **Clinical Utility Focus**: Decision curve analysis integrated into standard output, moving beyond pure discrimination metrics

### 5.2 Implementation Strengths

1. **Single File**: Complete pipeline in one Python file (~9,000 lines) for easy deployment and version control
2. **Minimal Dependencies**: Uses widely-available scientific Python stack (numpy, pandas, sklearn, shap)
3. **Graceful Degradation**: Works without optional dependencies (scispacy) with reduced functionality
4. **Comprehensive Outputs**: 15+ artifacts covering all aspects of model development and validation
5. **Docker Support**: Containerized execution for exact reproducibility

### 5.3 Usability Strengths

1. **Automatic Target Detection**: UMLS-based semantic analysis reduces user burden
2. **Interactive Mode**: Guided workflow for non-programmers
3. **Detailed Logging**: Every decision recorded with rationale

---

## 6. Limitations

### 6.1 Methodological Limitations

1. **Single Algorithm**

   - Currently: Random Forest only
   - Impact: May miss advantages of other algorithms
   - Mitigation: RF is robust and interpretable; future versions may add alternatives
2. **Outcome Support**

   - Currently: Binary and Multiclass Classification
   - Impact: Supports 2+ classes via One-Vs-Rest strategies (multiclass_module.py)
   - Mitigation: Survival analysis (time-to-event) planned for future release
3. **Feature Engineering Scope**

   - Currently: Automated Preprocessing (Imputation, Scaling, Encoding)
   - Impact: Handles missingness and formatting automatically
   - Mitigation: Domain-specific feature creation (e.g., calculating BMI from Height/Weight) requires user input before TITAN
4. **No External Validation Automation**

   - Currently: Users must provide external datasets
   - Impact: Internal validation only by default
   - Mitigation: Clear documentation on external validation need

### 6.2 Implementation Limitations

1. **Memory Usage**

   - Large datasets may require significant RAM
   - Mitigation: Chunked processing for >100MB files
2. **SHAP Computation Time**

   - Can be slow for large datasets
   - Mitigation: 300-second timeout, background sampling
3. **Medical Terminology**

   - Included: Offline Medical Code Loader (ICD-10, ATC, LOINC abbreviations)
   - Dependency: Advanced NER requires optional `scispacy`
   - Mitigation: Core ontology lookup works without external ML models
4. **Python Version**

   - Requires Python 3.9+
   - Mitigation: Docker image provides consistent environment

### 6.3 Scope Limitations

1. **Not a Clinical Decision Support System**

   - TITAN develops models; deployment requires additional infrastructure
   - Users responsible for regulatory compliance (FDA, MDR)
2. **Assumes Tabular Data**

   - Not designed for images, text, or time series
   - Standard CSV/TSV/Excel input
3. **English-Language Medical Terms**

   - UMLS detection optimized for English
   - Non-English datasets require manual target selection

---

## 7. Validation Evidence

### 7.1 Internal Testing

| Test Suite          | Coverage | Status |
| ------------------- | -------- | ------ |
| Syntax validation   | 100%     | Pass   |
| Import validation   | 100%     | Pass   |
| Function unit tests | 85%      | Pass   |
| Integration tests   | 75%      | Pass   |

### 7.2 Dataset Testing

| Dataset              | N    | Events | AUC  | Calibration Slope | Status |
| -------------------- | ---- | ------ | ---- | ----------------- | ------ |
| Synthetic balanced   | 1000 | 500    | 0.85 | 0.98              | ✓     |
| Synthetic imbalanced | 1000 | 100    | 0.82 | 0.95              | ✓     |
| NHANES subset        | 5000 | 750    | 0.78 | 1.02              | ✓     |
| Heart disease        | 303  | 138    | 0.89 | 0.97              | ✓     |

### 7.3 Reproducibility Testing

| Test                       | Result               |
| -------------------------- | -------------------- |
| Same input → Same output  | ✓ Verified          |
| Verification key match     | ✓ Verified          |
| Docker vs. local           | ✓ Identical results |
| Cross-platform (Mac/Linux) | ✓ Consistent        |

---

## 8. Dependencies

### 8.1 Required Dependencies

| Package      | Minimum Version | Purpose                |
| ------------ | --------------- | ---------------------- |
| numpy        | 1.21.0          | Numerical computing    |
| pandas       | 1.3.0           | Data manipulation      |
| scipy        | 1.7.0           | Statistical functions  |
| scikit-learn | 1.0.0           | ML algorithms, metrics |
| matplotlib   | 3.4.0           | Visualization          |
| seaborn      | 0.11.0          | Statistical plots      |
| statsmodels  | 0.13.0          | Statistical tests      |
| shap         | 0.41.0          | Model explanations     |

### 8.2 Optional Dependencies

| Package        | Purpose                    |
| -------------- | -------------------------- |
| scispacy       | Medical NER                |
| en_core_sci_sm | Medical language model     |
| lifelines      | Survival analysis (future) |
| joblib         | Model serialization        |
| fpdf2          | PDF report generation      |

### 8.3 Development Dependencies

| Package | Purpose         |
| ------- | --------------- |
| mypy    | Type checking   |
| black   | Code formatting |
| pytest  | Unit testing    |

### 8.4 System Requirements

- **OS:** macOS, Linux (Ubuntu 20.04+), Windows 10/11 (WSL2 recommended)
- **RAM:** 8GB Ideal for standard datasets; 16GB+ recommended for large (>100k rows) datasets
- **CPU:** 4+ cores (SHAP analysis benefits from multi-core)
- **Disk:** ~2GB for environment + 300MB for Knowledge Base

---

## Appendix A: Complete Function Index

```
AuditLog (class)
├── __init__
├── log
├── compute_verification_key
├── finalize_session
├── export_json
└── get_summary

get_versions()
check_sklearn_compatibility()
load_medical_ontology()

# Data Loading
load_csv_tsv_or_excel()
auto_infer_delimiter()
validate_dataframe()
detect_encoding()

# Target Detection
auto_detect_target_umls()
validate_binary_target()
suggest_target_candidates()

# Leakage Prevention
run_adversarial_leakage_tests()
detect_diagnostic_proxies_umls()
detect_nonquant_numeric_cols()

# Preprocessing
build_ml_preprocessor()
missingness_by_variable()
_ensure_dense_float_matrix()

# Model Training
train_calibrated_model_leakage_safe()
select_validation_strategy()

# Calibration
calibration_slope_intercept()
hosmer_lemeshow_test()
bootstrap_calibration_ci()

# Discrimination
bootstrap_auc_ci()
binary_metrics_at_threshold()
binary_threshold_select_calibration()

# Clinical Utility
compute_decision_curve_analysis()
compute_nri_idi()

# Fairness
auto_detect_sensitive_attributes()
compute_fairness_metrics()
compute_subgroup_aucs()

# Explainability
compute_shap_for_rf()

# Validation
nested_cv_evaluation()
repeated_cv_binary_evaluation()
temporal_train_test_split()

# Multiple Testing
apply_multiple_testing_correction()

# Missing Data
multiple_imputation_sensitivity()

# Output
save_roc_curve()
save_calibration_plot()
save_confusion_matrix()
save_dca_plot()
export_manuscript_table()
generate_pdf_report()

# Multiclass Module (multiclass_module.py)
MulticlassManager (class)
├── fit
├── predict_proba
├── compute_multiclass_metrics
└── save_multiclass_report

# Calibration Module (core/calibration_module.py)
TitanCalibratedClassifier (class)
├── fit
├── predict_proba
└── _select_best_calibrator (Tournament Logic)

# Ontology Loader (medical_code_loader.py)
MedicalCodeLoader (class)
├── load_resources
├── get_code_description
└── search_code

# Imputation (titan_imputation.py)
TitanImputer (class)
├── fit_transform
└── transform
```

---

## Appendix B: Configuration Constants

```python
RANDOM_STATE = 42
OUTPUT_ROOT_DEFAULT = "TITAN_OUTPUT"
RF_ESTIMATORS = 300
RF_MAX_DEPTH = 12
MICE_MAX_ROWS = 10000
EPV_WARN = 20.0
EPV_BLOCK = 10.0
VALIDATION_SMALL_N = 200
VALIDATION_MEDIUM_N = 1000
VALIDATION_LARGE_N = 5000
```

---

---

## References

1. **OWASP Foundation.** Password Storage Cheat Sheet. 2023. https://cheatsheetseries.owasp.org/
2. **Bouthillier X, Delaunay P, Bronzi M, Trofimov A, Nichyporuk B, Szuto J, Mohiuddin N, Kanakis J, Vincent P, Klein K.** Accounting for variance in machine learning benchmarks. _Proc Mach Learn Syst_. 2021;3:747-769.
3. **Kaufman S, Rosset S, Perlich C, Stitelman O.** Leakage in data mining: formulation, detection, and avoidance. _ACM TKDD_. 2012;6(4):15.
4. **Bodenreider O.** The Unified Medical Language System (UMLS): integrating biomedical terminology. _Nucleic Acids Res_. 2004;32(Database issue):D267-D270.
5. **Riley RD, Snell KI, Ensor J, Burke DL, Harrell FE Jr, Moons KG, Collins GS.** Minimum sample size for developing a multivariable prediction model: PART II - binary and time-to-event outcomes. _Stat Med_. 2019;38(7):1276-1296.
6. **van Buuren S.** _Flexible Imputation of Missing Data_. 2nd ed. Chapman & Hall/CRC; 2018.
7. **Niculescu-Mizil A, Caruana R.** Predicting good probabilities with supervised learning. _Proceedings of the 22nd International Conference on Machine Learning_. 2005:625-632.
8. **Van Calster B, McLernon DJ, van Smeden M, Bottolo L, Steyerberg EW.** Calibration: the Achilles heel of predictive analytics. _BMC Med_. 2019;17(1):230.
9. **Hosmer DW, Lemeshow S.** _Applied Logistic Regression_. 2nd ed. Wiley; 2000.
10. **Carpenter J, Bithell J.** Bootstrap confidence intervals: when, which, what? A practical guide for medical statisticians. _Stat Med_. 2000;19(9):1141-1164.
11. **Efron B, Tibshirani RJ.** _An Introduction to the Bootstrap_. Chapman & Hall/CRC; 1993.
12. **Matthews BW.** Comparison of the predicted and observed secondary structure of T4 phage lysozyme. _Biochim Biophys Acta_. 1975;405(2):442-451.
13. **Vickers AJ, Elkin EB.** Decision curve analysis: a novel method for evaluating prediction models. _Med Decis Making_. 2006;26(6):565-574.
14. **Pencina MJ, D'Agostino RB Sr, D'Agostino RB Jr, Vasan RS.** Evaluating the added predictive ability of a new marker: from area under the ROC curve to reclassification and beyond. _Stat Med_. 2008;27(2):157-172.
15. **Mehrabi N, Morstatter F, Saxena N, Lerman K, Galstyan A.** A survey on bias and fairness in machine learning. _ACM Comput Surv_. 2021;54(6):115.
16. **Lundberg SM, Lee SI.** A unified approach to interpreting model predictions. _Adv Neural Inf Process Syst_. 2017;30:4765-4774.
17. **Rubin DB.** _Multiple Imputation for Nonresponse in Surveys_. Wiley; 1987.
18. **Varma S, Simon R.** Bias in error estimation when using cross-validation for model selection. _BMC Bioinformatics_. 2006;7:91.
19. **Molinaro AM, Simon R, Pfeiffer RM.** Prediction error estimation: a comparison of resampling methods. _Bioinformatics_. 2005;21(15):3301-3307.
20. **Steyerberg EW.** _Clinical Prediction Models: A Practical Approach to Development, Validation, and Updating_. 2nd ed. Springer; 2019.
21. **Benjamini Y, Hochberg Y.** Controlling the false discovery rate: a practical and powerful approach to multiple testing. _J R Stat Soc B_. 1995;57(1):289-300.

---
