# Utility Scripts

Helper scripts for data acquisition, stress testing, calibration analysis, and output analysis.

## Data Fetching

### `fetch_resources.py`

Downloads public datasets from UCI, Kaggle, and other sources:

- Automated CSV retrieval
- SHA-256 verification
- Saves to `../data/`

## Stress Testing

### `stress_test_suite.py`

Tests framework scalability across a range of conditions:

- Large N (50,000+ rows)
- High dimensionality (100+ features)
- Missing data patterns (0-90%)
- Geographic generalization tests across multiple countries

## Calibration Analysis

### `calibration_analysis.py`

Runs ablation studies measuring calibration improvement across sample sizes.

### `calibration_competition.py`

Head-to-head tournament comparing calibration methods (Isotonic, Platt, Beta).

### `comprehensive_calibration_ablation.py`

Full ablation study across calibration strategies, dataset types, and sample sizes.

### `large_scale_calibration_test.py`

Tests calibration reliability on large-N datasets (N > 10,000).

### `validate_calibration_datasets.py`

Validates calibration outputs against ground-truth probability distributions.

### `diagnose_calibration.py`

Standalone diagnostic tool for calibration curve issues:

- Identifies sparse bins
- Suggests recalibration strategies

### `diagnose_multiclass_calibration.py`

Multiclass-specific calibration diagnostic tool.

### `plot_calibration_results.py`

Generates summary plots from calibration benchmarking runs.

## Analysis Tools

### `result_harvester.py`

Extracts metrics from `TITAN_Audit_Log.jsonl` into CSV summaries.

### `generate_figures.py`

Produces publication-ready figures from saved TITAN output directories.

## Usage

```bash
cd utilities

# Fetch data
python fetch_resources.py

# Run stress test
python stress_test_suite.py

# Extract metrics
python result_harvester.py --log ../path/to/TITAN_Audit_Log.jsonl
```

---

**Purpose:** Development and validation support  
**Dependencies:** Same as core framework
