#!/usr/bin/env python3
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Add core to path
sys.path.append(str(Path(__file__).parent.parent))
from core.TITAN import run_titan_analysis


def generate_synthetic_data(n_rows=1000, n_cols=20, task="binary"):
    np.random.seed(42)
    data = pd.DataFrame(
        np.random.randn(n_rows, n_cols), columns=[f"feat_{i}" for i in range(n_cols)]
    )

    if task == "binary":
        # Linear combo + noise
        logits = data["feat_0"] + data["feat_1"] - 0.5 * data["feat_2"]
        probs = 1 / (1 + np.exp(-logits))
        data["outcome"] = (np.random.rand(n_rows) < probs).astype(int)
    else:
        # Multiclass (3 classes)
        logits1 = data["feat_0"] + data["feat_1"]
        logits2 = -data["feat_0"] + 0.5 * data["feat_2"]
        logits3 = np.zeros(n_rows)
        exp_logits = np.exp(np.vstack([logits1, logits2, logits3]).T)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        data["outcome"] = [np.random.choice([0, 1, 2], p=p) for p in probs]

    return data


def run_stress_test(mode, n_rows, output_dir):
    print(f"=== Starting Stress Test: Mode={mode}, N={n_rows} ===")
    start_time = time.time()

    if mode == "synthetic":
        df = generate_synthetic_data(n_rows=n_rows)
        temp_file = "temp_stress_test.csv"
        df.to_csv(temp_file, index=False)
        input_file = temp_file
    elif mode == "real":
        # Example: use heart disease if available
        input_file = "../data/uci_heart_disease_cleveland.csv"
        if not Path(input_file).exists():
            print("Real world data not found. Run fetch_resources.py data first.")
            return

    try:
        run_titan_analysis(
            Path(input_file),
            Path(output_dir),
            "full",  # eda_level
            False,  # interactive
            {"target_override": "outcome"},  # session_config
        )
        duration = time.time() - start_time
        print(f"=== Test Completed in {duration:.2f}s ===")
    except Exception as e:
        print(f"=== Test FAILED: {e} ===")
    finally:
        if mode == "synthetic" and Path("temp_stress_test.csv").exists():
            os.remove("temp_stress_test.csv")


def main():
    parser = argparse.ArgumentParser(description="TITAN Stress Test Suite")
    parser.add_argument(
        "--mode", choices=["synthetic", "real"], default="synthetic", help="Test mode"
    )
    parser.add_argument(
        "--rows", type=int, default=1000, help="Number of rows for synthetic test"
    )
    parser.add_argument(
        "--output", default="stress_test_output", help="Output directory"
    )
    args = parser.parse_args()

    run_stress_test(args.mode, args.rows, args.output)


if __name__ == "__main__":
    import os

    main()
