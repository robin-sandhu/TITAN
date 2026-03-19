# TITAN

**Developed by Robin Sandhu**

## A Standardized Framework for Clinical Prediction Model Development

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

---

## Overview

TITAN is a **standardized algorithmic framework** for developing rigorous, well-calibrated clinical prediction models. In contrast to AutoML tools that prioritize raw discrimination (AUC), TITAN enforces strict calibration and methodological transparency at every stage of the pipeline, ensuring that predicted risks correspond to observed clinical probabilities.

**Core Principles:**

- **Calibration-First Architecture**: Prioritizes reliability (ECE/Brier Score) over hyper-optimized discrimination [1].
- **Reproducibility by Design**: Enforces fixed hyperparameters and deterministic execution paths [2].
- **Statistical Safety Guardrails**: Automated Events Per Variable (EPV) checks [3], leakage detection, and fairness auditing.
- **Transparent Auditing**: Comprehensive logging of all methodological decisions (e.g., imputation strategies, variable selection).

---

## Quick Start

### Installation

```bash
# Option A: Using Pip (Standard)
python3 -m venv titan_env
source titan_env/bin/activate
pip install -r config/requirements.txt

# Option B: Using Conda (Recommended for Data Science)
conda env create -f config/environment.yml
conda activate titan_env

# Verify installation
python3 -c "import TITAN; print('TITAN ready')"
```

### System Requirements

- **OS:** macOS, Linux, or Windows (WSL2)
- **Memory:** 8GB RAM minimum (16GB+ for large datasets)
- **Storage:** ~2GB disk space

### Basic Usage

```python
from TITAN import run_titan_analysis

results = run_titan_analysis(
    input_data="your_data.csv",
    target_column="outcome",
    output_dir="./output"
)
```

### Command Line

```bash
python3 core/TITAN.py /path/to/your/dataset.csv
```

---

## Framework Component Mapping

### 1. Essential Core (Required for Production)

These modules constitute the functional TITAN pipeline.

- **`core/TITAN.py`**: The central orchestrator. Handles CLI arguments, data loading, pipeline execution, and PDF report generation.
- **`core/calibration_module.py`**: The `TitanCalibrator` engine. Implements the "Tournament Mode" to select the optimal calibrator (Isotonic vs Platt) via internal cross-validation.
- **`core/multiclass_module.py`**: Extensions for handling >2 class outcomes (Macro-AUC, One-vs-Rest logic).
- **`core/titan_imputation.py`**: Adaptive imputation logic (switches between MICE and Median based on dataset size).
- **`core/medical_code_loader.py`**: The **Integrated Clinical Ontology** loader. Handles fuzzy matching of medical terms (ICD-10, CPT) in column headers.
- **`requirements.txt`**: Strict dependency list for reproducibility.

### 2. Validation & Benchmarking (Research/Optional)

Scripts used to validate the framework against SOTA benchmarks.

- **`benchmarks/`**:
  - `benchmark_final_rigorous.py`: Head-to-head comparison of TITAN vs FLAML vs TPOT across 22 clinical benchmark datasets.
- **`tests/`**:
  - `test_titan.py`: Unit tests for core functions.
  - `test_multiclass_regression.py`: Specific regression checks.
- **`utilities/diagnose_calibration.py`**: Standalone tool to debug calibration curves.
- **`utilities/result_harvester.py`**: Utility to parse `TITAN_Audit_Log.jsonl` into CSV summaries.

### 3. Utilities & Data Fetching

- **`utilities/fetch_resources.py`**: Downloader for UCI/Kaggle datasets.
- **`utilities/stress_test_suite.py`**: Scripts for load testing and memory profiling.

---

---

## Key Features

| Feature                         | Description                                    |
| ------------------------------- | ---------------------------------------------- |
| **Random Forest + Calibration** | Isotonic/Platt calibration with nested CV      |
| **MICE Imputation**             | Multiple imputation with MAR mechanism testing |
| **EPV Guardrails**              | Automatic overfitting prevention               |
| **Bootstrap CI**                | Stratified bootstrap for all metrics           |
| **SHAP Explainability**         | Feature importance with timeout protection     |
| **Fairness Auditing**           | Subgroup analysis with disparity metrics       |
| **Decision Curve Analysis**     | Net benefit across threshold probabilities     |
| **Immutable Audit Log**         | HMAC-verified tamper-evident logging           |

---

## Documentation

- **[USER_MANUAL.md](USER_MANUAL.md)** - Getting started guide
- **[CODE_DOCUMENTATION.md](CODE_DOCUMENTATION.md)** - Technical reference
- **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)** - Reproduction instructions
- **[LIMITATIONS_AND_DISCLAIMERS.md](LIMITATIONS_AND_DISCLAIMERS.md)** - Important limitations
- **[TROUBLESHOOTING.md](TROUBLESHOOTING.md)** - Common issues
- **[REFERENCES.md](REFERENCES.md)** - Academic references

---

## ⚠️ Important Disclaimers

**TITAN IS NOT A MEDICAL DEVICE AND IS NOT APPROVED FOR CLINICAL USE.**

- Research and educational purposes only
- External validation required before any deployment
- See LIMITATIONS_AND_DISCLAIMERS.md for full details

---

## Citation

If you use TITAN in your research, please cite:

```
Sandhu, R. (2026). TITAN: A Standardized Framework for Clinical Prediction Model Development.
```

---

## License

Apache License 2.0 - See LICENSE file for details.

---

## Author

**Robin Sandhu, MBBS**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/robin-sandhu-mbbs/)
[![ORCID](https://img.shields.io/badge/ORCID-A6CE39?style=flat&logo=orcid&logoColor=white)](https://orcid.org/0009-0002-2871-4630)

Developer and Maintainer

---

## References

1. **Van Calster B, McLernon DJ, van Smeden M, Bottolo L, Steyerberg EW.** Calibration: the Achilles heel of predictive analytics. _BMC Med_. 2019;17(1):230.
2. **Bouthillier X, Delaunay P, Bronzi M, Trofimov A, Nichyporuk B, Szuto J, Mohiuddin N, Kanakis J, Vincent P, Klein K.** Accounting for variance in machine learning benchmarks. _Proc Mach Learn Syst_. 2021;3:747-769.
3. **Riley RD, Snell KI, Ensor J, Burke DL, Harrell FE Jr, Moons KG, Collins GS.** Minimum sample size for developing a multivariable prediction model: PART II - binary and time-to-event outcomes. _Stat Med_. 2019;38(7):1276-1296.
