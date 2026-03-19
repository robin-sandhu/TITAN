# Core Pipeline Modules

This directory contains the essential modules that constitute the TITAN prediction model development framework.

## Module Descriptions

### `TITAN.py`

Main orchestrator and command-line interface. Handles:

- Data loading and validation
- Pipeline execution
- Output generation (PDF reports, figures)
- Audit log management

**Usage:**

```bash
python core/TITAN.py /path/to/data.csv
```

### `calibration_module.py`

Implements the **TitanCalibratedClassifier** with smart calibration selection:

- Tournament-based calibrator selection (Isotonic vs Platt)
- Internal cross-validation for method comparison
- Automatic fallback logic for small sample sizes

### `multiclass_module.py`

Extensions for multiclass classification (>2 classes):

- One-vs-Rest (OvR) strategy
- Multiclass calibration (ECE, macro-averaged metrics)
- Cohen's Kappa, Matthews MCC

### `titan_imputation.py`

Adaptive imputation module:

- Switches between MICE (n ≤ 20,000) and Simple Imputation (n > 20,000)
- Missing data pattern analysis
- Rubin's Rules for multiple imputation

### `medical_code_loader.py`

**Integrated Clinical Ontology** loader:

- ICD-10, ATC, LOINC code lookups
- Fuzzy matching for merged medical terms (e.g., "hadheartattack" → "heart attack")
- Loads compressed knowledge base (~200MB RAM overhead)

## Dependencies

All modules require the packages listed in `../config/requirements.txt`.

## Import Structure

From the repository root:

```python
from core.TITAN import run_titan_analysis
from core.calibration_module import TitanCalibratedClassifier
from core.multiclass_module import MulticlassManager
```

---

**Version:** 1.1  
**Last Updated:** March 2026
