# TITAN Benchmark Report: TITAN vs FLAML vs TPOT

Validation across **22 clinical benchmark datasets** (UCI Machine Learning Repository / OpenML / CDC BRFSS).

## Predictive and Calibration Performance

| Dataset | AUC | Brier | ECE | Status |
| :--- | :---: | :---: | :---: | :---: |
| Australian_Credit | 0.935 | 0.089 | N/A | ✅ Completed |
| BRFSS_2022 | 0.833 | 0.163 | N/A | ✅ Completed |
| Balance_Scale | 0.989 | 0.051 | N/A | ✅ Completed |
| Bank_Marketing | 0.935 | 0.085 | N/A | ✅ Completed |
| Blood_Transfusion | 0.736 | 0.176 | N/A | ✅ Completed |
| BreastCancer | 0.998 | 0.019 | N/A | ✅ Completed |
| Covertype | 0.929 | 0.114 | N/A | ✅ Completed |
| Dermatology | 1.000 | 0.043 | 0.038 | ✅ Completed |
| Diabetes_Pima | 0.826 | 0.161 | N/A | ✅ Completed |
| German_Credit | 0.848 | 0.147 | N/A | ✅ Completed |
| Glass | 0.925 | 0.425 | 0.093 | ✅ Completed |
| Heart_Statlog | 0.887 | 0.128 | N/A | ✅ Completed |
| Ionosphere | 0.972 | 0.076 | N/A | ✅ Completed |
| Iris | 1.000 | 0.074 | 0.046 | ✅ Completed |
| Phoneme | 0.941 | 0.086 | N/A | ✅ Completed |
| Satimage | 0.988 | 0.143 | 0.022 | ✅ Completed |
| Sonar | 0.802 | 0.193 | N/A | ✅ Completed |
| TicTacToe | 0.973 | 0.091 | N/A | ✅ Completed |
| Vehicle | 0.935 | 0.304 | 0.067 | ✅ Completed |
| Vowel | 0.998 | 0.249 | 0.062 | ✅ Completed |
| Wine | 1.000 | 0.066 | 0.101 | ✅ Completed |
| Zoo | 1.000 | 0.088 | 0.060 | ✅ Completed |

**TITAN completion rate: 100% (22/22)**

## Comparative Summary (17 Paired Datasets)

| Framework | Completion | Mean AUC | Mean Time |
| :--- | :---: | :---: | :---: |
| **TITAN** | **22/22** | 0.930 | **17.6 s** |
| FLAML | 19/22 | 0.939 | ~1,725 s |
| TPOT | 18/22 | 0.933 | ~1,694 s |

*Friedman test: χ² = 0.29, p = 0.87 — statistically equivalent predictive discrimination.*

For full comparative results, see [`docs/TITAN_vs_FLAML_TPOT_BENCHMARK.md`](TITAN_vs_FLAML_TPOT_BENCHMARK.md).