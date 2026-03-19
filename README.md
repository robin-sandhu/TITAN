# TITAN

**Developed by Robin Sandhu, MBBS Candidate**

## A Standardized Framework for Clinical Prediction Model Development

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

---

## Overview

TITAN is a **standardized algorithmic framework** for developing rigorous, well-calibrated clinical prediction models. Unlike AutoML tools that prioritize discrimination (AUC), TITAN enforces strict calibration and methodological transparency at every pipeline stage.

**Core Principles:**

- **Calibration-First Architecture**: Prioritizes reliability (ECE/Brier) over hyper-optimized discrimination
- **Reproducibility by Design**: Fixed hyperparameters and deterministic execution
- **Statistical Safety Guardrails**: Automated EPV checks, leakage detection, fairness auditing
- **Transparent Auditing**: Comprehensive logging of all methodological decisions

---

## Repository Structure

```
TITAN/
├── core/                   # Main pipeline modules (TITAN.py, calibration, multiclass)
├── tests/                  # Unit and integration tests
├── benchmarks/             # Validation against SOTA methods
├── utilities/              # Data fetching, stress tests, metric extraction
├── docs/                   # Comprehensive documentation
├── config/                 # requirements.txt, environment.yml
├── docker/                 # Dockerfile for reproducible environments
├── knowledge_base/         # Medical ontologies (ICD-10, ATC, LOINC)
├── figures/                # Generated charts and analysis reports
├── testing/                # AI development logs and context
├── LICENSE                 # Apache 2.0 License
└── CITATION.cff            # Citation metadata
```

---

## Quick Start

### Installation

```bash
# Option A: Using Conda (Recommended)
conda env create -f config/environment.yml
conda activate titan_env

# Option B: Using Pip
pip install -e .
# OR for development:
pip install -e ".[dev]"
```

### Option C: Using Docker (Recommended for Reproducibility)

Run TITAN in an isolated environment without manual dependency management.

**Method 1: Docker Compose (Easiest)**

```bash
# Start interactive mode
docker-compose run --rm titan

# Run headless on specific file
docker-compose run --rm titan python core/TITAN.py --data /app/data/my_dataset.csv --headless
```

**Method 2: Manual Docker Build**

```bash
# Build image
docker build -f docker/Dockerfile -t titan .

# Run container (mount data volume)
docker run -it \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/outputs:/app/output \
  titan:latest
```

### System Requirements

- **OS**: macOS, Linux, or Windows (WSL2 recommended)
- **RAM**: 8GB minimum (16GB+ for large datasets)
- **Storage**: ~2GB disk space

### Basic Usage

```python
from core.TITAN import run_titan_analysis

results = run_titan_analysis(
    input_data="data/uci_heart_disease_cleveland.csv",
    target_column="outcome",
    output_dir="./output"
)
```

**Command Line:**

```bash
python core/TITAN.py <dataset>
```

---

## Key Features

| Feature                         | Description                                    |
| ------------------------------- | ---------------------------------------------- |
| **Random Forest + Calibration** | Isotonic/Platt calibration with nested CV      |
| **MICE Imputation**             | Multiple imputation with MAR mechanism testing |
| **EPV Guardrails**              | Automatic overfitting prevention (Block <10)   |
| **Bootstrap CI**                | Stratified bootstrap for all metrics           |
| **SHAP Explainability**         | Feature importance with timeout protection     |
| **Fairness Auditing**           | Subgroup analysis with disparity metrics       |
| **Decision Curve Analysis**     | Net benefit across threshold probabilities     |
| **Immutable Audit Log**         | HMAC-verified tamper-evident logging           |

---

## Documentation

- **[docs/USER_MANUAL.md](docs/USER_MANUAL.md)** - Getting started guide
- **[docs/CODE_DOCUMENTATION.md](docs/CODE_DOCUMENTATION.md)** - Technical reference
- **[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)** - Reproduction instructions
- **[docs/LIMITATIONS_AND_DISCLAIMERS.md](docs/LIMITATIONS_AND_DISCLAIMERS.md)** - Important limitations
- **[docs/REFERENCES.md](docs/REFERENCES.md)** - Academic references

---

## ⚠️ Important Disclaimers

**TITAN IS NOT A MEDICAL DEVICE AND IS NOT APPROVED FOR CLINICAL USE.**

- Research and educational purposes only
- External validation required before any deployment
- See `docs/LIMITATIONS_AND_DISCLAIMERS.md` for full details

---

## Citation

If you use TITAN in your research, please cite:

```bibtex
@software{sandhu2026titan,
  author = {Sandhu, Robin},
  title = {TITAN: A Standardized Framework for Clinical Prediction Model Development},
  year = {2026},
  version = {1.1},
  url = {https://github.com/robin-sandhu/TITAN}
}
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

**Version:** 1.1  
**Last Updated:** March 2026
