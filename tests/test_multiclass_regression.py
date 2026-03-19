#!/usr/bin/env python3
"""
Multiclass Regression Test for TITAN
-------------------------------------
This script tests whether TITAN properly handles multiclass classification tasks.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent))

from core import TITAN


def generate_multiclass_data(n_samples=1000, n_classes=5, n_features=15):
    """Generate synthetic multiclass classification dataset."""
    np.random.seed(42)

    # Generate target with multiple classes
    y = np.random.randint(0, n_classes, n_samples)

    data = {}

    # Informative features
    for i in range(10):
        noise = np.random.normal(0, 1, n_samples)
        signal = y * np.random.uniform(0.3, 0.8)
        data[f"feature_{i + 1}"] = signal + noise

    # Noise features
    for i in range(n_features - 10):
        data[f"noise_{i + 1}"] = np.random.normal(0, 1, n_samples)

    # Categorical features
    data["category_a"] = np.random.choice(["A", "B", "C"], n_samples)
    data["category_b"] = np.random.choice(["X", "Y"], n_samples)

    df = pd.DataFrame(data)
    df["target_class"] = y  # Target column with n_classes unique values

    return df


def test_multiclass():
    print("=" * 60)
    print("TITAN MULTICLASS REGRESSION TEST")
    print("=" * 60)

    start_time = time.time()

    # Generate multiclass data
    print("\n[Step 1] Generating multiclass dataset...")
    n_classes = 5
    df = generate_multiclass_data(n_samples=2000, n_classes=n_classes)

    input_path = Path("multiclass_test_data.csv")
    df.to_csv(input_path, index=False)
    print(f"Generated data with {n_classes} classes, shape: {df.shape}")
    print(f"Target distribution:\n{df['target_class'].value_counts()}")

    # Run TITAN
    print("\n[Step 2] Running TITAN analysis...")
    output_dir = Path("multiclass_test_output")
    output_dir.mkdir(exist_ok=True)

    session_config = {
        "enable_column_selection": False,
    }

    try:
        result = TITAN.run_titan_analysis(
            filepath=input_path,
            output_root=output_dir,
            eda_level="basic",
            interactive_target=False,
            session_config=session_config,
        )

        print("\n" + "=" * 60)
        if result["status"] == "success":
            print("RESULT: Analysis completed")
            print(f"Output: {result['output_dir']}")

            # Check if model was trained
            models_dir = Path(result["output_dir"]) / "Models"
            if models_dir.exists() and list(models_dir.glob("*.joblib")):
                print("✓ Model was trained and saved")
            else:
                print("⚠️ WARNING: No model was trained (multiclass not supported?)")
        else:
            print("RESULT: Analysis returned non-success")

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback

        traceback.print_exc()

    end_time = time.time()
    print(f"\nCompleted in {end_time - start_time:.2f} seconds")
    print("=" * 60)


if __name__ == "__main__":
    test_multiclass()
