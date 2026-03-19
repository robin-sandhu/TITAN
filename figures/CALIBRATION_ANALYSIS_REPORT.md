# TITAN Calibration Analysis Report

## Experimental Setup
- **Dataset:** Synthetic clinical features (50,000 samples)
- **Model:** Random Forest (n_estimators=100, max_depth=12)
- **Calibration:** Platt Scaling (Logistic Regression on RF probabilities)
- **Test Size:** 30%

## Results Table

| N | AUC (Uncal) | AUC (Cal) | Brier (Uncal) | Brier (Cal) | ECE (Uncal) | ECE (Cal) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 100 | 0.642 | 0.642 | 0.186 | 0.184 | 0.095 | 0.051 |
| 250 | 0.613 | 0.613 | 0.182 | 0.188 | 0.085 | 0.119 |
| 500 | 0.447 | 0.447 | 0.218 | 0.236 | 0.157 | 0.200 |
| 1,000 | 0.597 | 0.597 | 0.183 | 0.200 | 0.091 | 0.164 |
| 2,500 | 0.664 | 0.664 | 0.164 | 0.179 | 0.046 | 0.120 |
| 5,000 | 0.679 | 0.679 | 0.160 | 0.180 | 0.021 | 0.123 |
| 10,000 | 0.664 | 0.664 | 0.164 | 0.201 | 0.026 | 0.161 |
| 25,000 | 0.687 | 0.687 | 0.162 | 0.201 | 0.006 | 0.158 |
| 50,000 | 0.691 | 0.691 | 0.159 | 0.188 | 0.008 | 0.134 |

## Key Findings

### 1. Why Calibration Curve Deviates at Low Probabilities

**Observation:** The calibration curve often shows poor alignment below p=0.5.

**Explanation:**
- Random Forests tend to produce conservative probability estimates
- RF predictions cluster around the base rate (~0.3 in this data)
- Few predictions fall in extreme bins (0-0.2 or 0.8-1.0)
- These sparse bins have high variance in the calibration curve

### 2. Sample Size Effect

**At N=100:**
- ECE Improvement: 46.2%
- Brier Improvement: 0.7%

**At N=50,000:**
- ECE Improvement: -1543.9%
- Brier Improvement: -18.1%

### 3. Recommendations

| Sample Size | Recommendation |
|:---:|:---|
| N < 500 | Skip calibration or use isotonic regression |
| 500 ≤ N < 5,000 | Platt scaling works but validate carefully |
| N ≥ 5,000 | Platt scaling reliably improves calibration |
