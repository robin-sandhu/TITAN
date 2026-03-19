# Benchmark Scripts

Validation scripts used to assess TITAN's performance against state-of-the-art AutoML methods.

## Scripts

### `benchmark_final_rigorous.py` *(Primary Benchmark)*

Journal-grade head-to-head comparison of **TITAN vs FLAML vs TPOT** across 22 clinical benchmark datasets.

**Tools compared:**
- TITAN (this framework)
- FLAML (Microsoft's cost-frugal AutoML)
- TPOT (Evolutionary genetic programming AutoML)

**Datasets (22 total, from manuscript validation):**

| Tier | Datasets |
|------|----------|
| Small (<1K) | Zoo, Iris, Wine, Sonar, Glass, Heart_Statlog, Ionosphere, Dermatology, BreastCancer, Balance_Scale, Australian_Credit, Blood_Transfusion, Diabetes_Pima, Vehicle, TicTacToe, Vowel |
| Medium (1K–10K) | German_Credit, Phoneme, Satimage |
| Large (10K–100K) | Bank_Marketing |
| Very Large (≥100K) | Covertype, BRFSS_2022 |

**Metrics:** AUC, Brier, ECE, Calibration Slope, Execution Time

## Usage

```bash
cd benchmarks

# Run all 22 datasets (TITAN vs FLAML vs TPOT)
python benchmark_final_rigorous.py

# Run a single tier
python benchmark_final_rigorous.py --tier small

# Run a single dataset
python benchmark_final_rigorous.py --dataset Iris

# Run a single tool on all datasets
python benchmark_final_rigorous.py --tool FLAML
```

## Outputs

Results are saved to:

- CSV summaries in `benchmark_v10_results/`
- Per-dataset prediction files
- Benchmark log file

---

**Purpose:** Research validation only  
**License:** Same as main framework (Apache 2.0)
