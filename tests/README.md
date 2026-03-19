# Test Suite

Unit and integration tests for the TITAN framework.

## Test Files

### `test_titan.py`

Main test suite covering:

- Data loading functions
- Preprocessing pipeline
- Model training
- Calibration assessment
- Output generation

### `test_multiclass_regression.py`

Specific tests for:

- Multiclass classification (>2 classes)
- Regression support
- Edge cases (e.g., single-class datasets)

### `test_loader.py`

Tests for `medical_code_loader.py`:

- Knowledge base loading
- Fuzzy term matching
- Performance benchmarks

### `debug_loader.py`

Diagnostic utilities for troubleshooting ontology loading issues.

## Running Tests

```bash
# Run all tests
cd tests
python -m pytest test_titan.py -v

# Run specific test
python -m pytest test_titan.py::test_data_loading -v

# With coverage
python -m pytest --cov=../core --cov-report=html
```

## Test Data

Small synthetic datasets are generated on-the-fly to avoid dependency on external files.

---

**Coverage Target:** 85%+  
**Framework:** pytest
