#!/usr/bin/env python3
"""
TITAN Benchmark — A Journal-Grade Comprehensive Analysis
======================================================
22 datasets (12 binary + 10 multiclass), 3 tools (TITAN, FLAML, TPOT).
Stratified by size: Small (<1K), Medium (1K-10K), Large (10K-100K), Very Large (≥100K).

Datasets (from manuscript validation):
  Small:   Zoo, Iris, Wine, Sonar, Glass, Heart_Statlog, Ionosphere, Dermatology,
           BreastCancer, Balance_Scale, Australian_Credit, Blood_Transfusion,
           Diabetes_Pima, Vehicle, TicTacToe, Vowel
  Medium:  German_Credit, Phoneme, Satimage
  Large:   Bank_Marketing
  VLarge:  Covertype, BRFSS_2022

Features:
  1. Task-aware metrics (binary vs multiclass)
  2. Train-only preprocessing (no leakage)
  3. Fair time decomposition (Time_Fit vs Time_Overhead)
  4. Atomic CSV writes
  5. Proper variable reset per iteration
  6. Multicore execution (N_JOBS = cpu_count() - 2)
  7. TITAN model reload for predictions
  8. Robust error handling

Usage:
  python benchmark_final_rigorous.py                  # Run all 22 datasets
  python benchmark_final_rigorous.py --tier small     # Run only Tier 1
  python benchmark_final_rigorous.py --dataset Iris   # Run single dataset
  python benchmark_final_rigorous.py --tool FLAML     # Run single tool on all
"""

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime
from multiprocessing import Process, Queue, cpu_count
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

warnings.filterwarnings("ignore")

# ===========================================================================
# Configuration
# ===========================================================================
DATA_DIR = Path("benchmark_v10_data")
OUTPUT_DIR = Path("benchmark_v10_results")
RESULTS_CSV = OUTPUT_DIR / "benchmark_v10_summary.csv"
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"
CHARTS_DIR = OUTPUT_DIR / "charts"
LOG_FILE = OUTPUT_DIR / "benchmark_v10.log"

# Timeout (seconds) — AMLB Size-Proportionate Standard
# Reference: Gijsbers et al., "AMLB: an AutoML Benchmark", JMLR, 2022.
# The AMLB categorises time budgets by dataset size:
#   - Small datasets:  ~10 minutes (tools converge quickly)
#   - Medium datasets: ~1 hour    (standard benchmark budget)
#   - Large datasets:  1-4 hours  (complex problems need time)
# We adopt: Small=10min, Medium=1h, Large=1h, VLarge=4h.
TIMEOUT_DEFAULT = 3600  # 1 hour — AMLB standard default
TIMEOUT_BY_TIER = {
    "small": 600,  # 10 min — AMLB "small" upper bound (N < 1K)
    "medium": 3600,  #  1 hr  — AMLB "medium" (1K ≤ N < 10K)
    "large": 3600,  #  1 hr  — AMLB "medium-to-large" (10K ≤ N < 100K)
    "vlarge": 14400,  #  4 hr  — AMLB "large" (N ≥ 100K)
}

# Multicore: leave 2 cores for user
try:
    N_JOBS = max(1, cpu_count() - 2)
except Exception:
    N_JOBS = 4

# TITAN paths — use CLONE only
TITAN_CLONE_PATH = Path("/app")

# Tool order
TOOL_ORDER = ["TITAN", "FLAML", "TPOT"]

# Random seed for reproducibility
SEED = 42

# ===========================================================================
# Dataset Registry (40 Datasets)
# ===========================================================================
DATASETS = {
    # --- Tier 1: Small (N < 1,000) ---
    "Zoo": {"openml_id": 62, "task": "multiclass", "tier": "small"},
    "Iris": {"loader": "iris", "task": "multiclass", "tier": "small"},
    "Wine": {"loader": "wine", "task": "multiclass", "tier": "small"},
    "Sonar": {"openml_id": 40, "task": "binary", "tier": "small"},
    "Glass": {"openml_id": 41, "task": "multiclass", "tier": "small"},
    "Heart_Statlog": {"openml_id": 53, "task": "binary", "tier": "small"},

    "Ionosphere": {"openml_id": 59, "task": "binary", "tier": "small"},
    "Dermatology": {"openml_id": 35, "task": "multiclass", "tier": "small"},
    "BreastCancer": {"loader": "breast_cancer", "task": "binary", "tier": "small"},
    "Balance_Scale": {"openml_id": 11, "task": "multiclass", "tier": "small"},
    "Australian_Credit": {"openml_id": 40981, "task": "binary", "tier": "small"},
    "Blood_Transfusion": {"openml_id": 1464, "task": "binary", "tier": "small"},
    "Diabetes_Pima": {"openml_id": 37, "task": "binary", "tier": "small"},
    "Vehicle": {"openml_id": 54, "task": "multiclass", "tier": "small"},
    "TicTacToe": {"openml_id": 50, "task": "binary", "tier": "small"},
    "Vowel": {"openml_id": 307, "task": "multiclass", "tier": "small"},
    # --- Tier 2: Medium (1,000 ≤ N < 10,000) ---
    "German_Credit": {
        "openml_id": 31,
        "task": "binary",
        "tier": "medium",
    },  # Already running
    "Phoneme": {
        "openml_id": 1489,
        "task": "binary",
        "tier": "medium",
    },  # Largest Medium Binary
    "Satimage": {
        "openml_id": 182,
        "task": "multiclass",
        "tier": "medium",
    },  # Largest Medium Multiclass
    # --- Tier 3: Large (10,000 ≤ N < 100,000) ---
    # "Pendigits": {"openml_id": 32, "task": "multiclass", "tier": "large"},
    # "EEG_Eye_State": {"openml_id": 1471, "task": "binary", "tier": "large"},
    # "Letter": {"openml_id": 6, "task": "multiclass", "tier": "large"},
    # "Nomao": {"openml_id": 1486, "task": "binary", "tier": "large"},
    "Bank_Marketing": {
        "openml_id": 1461,
        "task": "binary",
        "tier": "large",
    },  # Largest Large Binary
    # "Electricity": {"openml_id": 151, "task": "binary", "tier": "large"},
    # "Volkert": {"openml_id": 41166, "task": "multiclass", "tier": "large"},

    # --- Tier 4: Very Large (N ≥ 100,000) ---
    # "Higgs_98K": {"openml_id": 23512, "task": "binary", "tier": "vlarge"},
    # "MiniBooNE": {"openml_id": 41150, "task": "binary", "tier": "vlarge"},
    "Covertype": {
        "openml_id": 1596,
        "task": "multiclass",
        "tier": "vlarge",
    },  # Largest VLarge Multiclass
    "BRFSS_2022": {
        "loader": "brfss",
        "task": "binary",
        "tier": "vlarge",
    },  # Largest VLarge Binary
}

# CSV Schema — comprehensive, task-appropriate
CSV_COLUMNS = [
    "Dataset",
    "Tier",
    "Task",
    "N_Samples",
    "N_Features",
    "N_Classes",
    "Tool",
    "Status",
    # Discrimination
    "AUC",
    "LogLoss",
    "Accuracy",
    "F1_Macro",
    # Binary-only
    "Sensitivity",
    "Specificity",
    "PPV",
    "NPV",
    "Brier",
    "Cal_Slope",
    "Cal_Intercept",
    "ICI",
    "E50",
    "E90",
    "NB_02",
    "NB_05",
    # Time decomposition
    "Time_Fit",
    "Time_Predict",
    "Time_Modeling",
    "Time_Overhead",
    "Time_Total",
    # Metadata
    "Timestamp",
    "Seed",
]


# ===========================================================================
# Logging
# ===========================================================================
class Logger:
    def __init__(self, log_path):
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, msg, level="INFO"):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] [{level}] {msg}"
        print(line)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")


# ===========================================================================
# Dataset Loading
# ===========================================================================
def load_dataset(name, config, data_dir, logger):
    """Load a dataset from OpenML, sklearn, or custom source."""
    cache_path = data_dir / f"{name}.csv"

    # Return cached CSV if exists
    if cache_path.exists():
        df = pd.read_csv(cache_path)
        target_col = df.columns[-1]  # target is always last column
        logger.log(f"  Loaded {name} from cache ({len(df)} rows)")
        return df, target_col

    logger.log(f"  Downloading {name}...")

    if "loader" in config:
        # sklearn built-in or custom
        if config["loader"] == "iris":
            from sklearn.datasets import load_iris

            data = load_iris(as_frame=True)
            df = data.frame
            target_col = "target"
        elif config["loader"] == "wine":
            from sklearn.datasets import load_wine

            data = load_wine(as_frame=True)
            df = data.frame
            target_col = "target"
        elif config["loader"] == "breast_cancer":
            from sklearn.datasets import load_breast_cancer

            data = load_breast_cancer(as_frame=True)
            df = data.frame
            target_col = "target"
        elif config["loader"] == "digits":
            from sklearn.datasets import load_digits

            data = load_digits(as_frame=True)
            df = data.frame
            target_col = "target"
        elif config["loader"] == "brfss":
            df, target_col = _load_brfss(data_dir, logger)
        else:
            raise ValueError(f"Unknown loader: {config['loader']}")
    elif "openml_id" in config:
        from sklearn.datasets import fetch_openml

        data = fetch_openml(
            data_id=config["openml_id"],
            as_frame=True,
            parser="auto",
        )
        df = data.frame
        target_col = (
            data.target_names
            if isinstance(data.target_names, str)
            else data.target.name
        )
        # If target column is separate, merge
        if target_col not in df.columns:
            df[target_col] = data.target
    else:
        raise ValueError(f"No loader or openml_id for {name}")

    # Ensure target is last column
    cols = [c for c in df.columns if c != target_col] + [target_col]
    df = df[cols]

    # Cache
    df.to_csv(cache_path, index=False)
    logger.log(f"  Downloaded {name}: {len(df)} rows, {len(df.columns) - 1} features")
    return df, target_col


def _load_brfss(data_dir, logger):
    """Load the official BRFSS Diabetes dataset (OpenML ID: 46598)."""
    import pandas as pd
    from sklearn.datasets import fetch_openml
    
    brfss_path = data_dir / "BRFSS_2022.csv"
    
    if brfss_path.exists():
        df = pd.read_csv(brfss_path)
        target_col = "Diabetes_binary" if "Diabetes_binary" in df.columns else df.columns[-1]
        df = df.dropna(subset=[target_col])
        return df, target_col

    logger.log("  BRFSS: Fetching official CDC dataset from OpenML (ID: 46598)...", "INFO")
    
    try:
        dataset = fetch_openml(data_id=46598, as_frame=True, parser='auto')
        df = dataset.frame
        target_col = dataset.target_names[0]
        
        df = df.dropna(subset=[target_col])
        df.to_csv(brfss_path, index=False)
        logger.log(f"  BRFSS processed: {len(df)} rows, {df.shape[1]-1} features")
        
        return df, target_col
        
    except Exception as e:
        raise RuntimeError(f"Failed to fetch BRFSS from OpenML: {e}")


# ===========================================================================
# Preprocessing (Train-Only Fit — No Leakage)
# ===========================================================================
def preprocess_split(df, target_col, seed=SEED):
    """
    Split data and preprocess with train-only fitting.
    Returns: X_train, X_test, y_train, y_test, metadata dict
    """
    y = df[target_col].copy()
    X = df.drop(columns=[target_col]).copy()

    # Encode target
    le_target = LabelEncoder()

    # Train/test split FIRST (before any preprocessing)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    # Fit target encoder on train only
    le_target.fit(y_train.astype(str))
    y_train_enc = le_target.transform(y_train.astype(str))
    y_test_enc = le_target.transform(y_test.astype(str))

    # Identify column types
    cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

    # Encode categoricals (fit on TRAIN only)
    if cat_cols:
        oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_train[cat_cols] = oe.fit_transform(X_train[cat_cols].astype(str))
        X_test[cat_cols] = oe.transform(X_test[cat_cols].astype(str))

    # Impute numerics (fit on TRAIN only)
    if num_cols:
        imp = SimpleImputer(strategy="median")
        X_train[num_cols] = imp.fit_transform(X_train[num_cols])
        X_test[num_cols] = imp.transform(X_test[num_cols])

    # Convert all to float
    X_train = X_train.astype(float)
    X_test = X_test.astype(float)

    n_classes = len(le_target.classes_)
    task_type = "binary" if n_classes == 2 else "multiclass"

    meta = {
        "n_samples": len(df),
        "n_features": X_train.shape[1],
        "n_classes": n_classes,
        "task": task_type,
        "le_target": le_target,
    }

    return X_train, X_test, y_train_enc, y_test_enc, meta


# ===========================================================================
# Metrics Computation (Task-Aware)
# ===========================================================================
def compute_metrics(y_true, y_prob, y_pred, task, n_classes):
    """Compute all metrics with proper binary vs multiclass handling."""
    metrics = {}

    # --- Universal metrics ---
    metrics["Accuracy"] = accuracy_score(y_true, y_pred)
    metrics["F1_Macro"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
    metrics["LogLoss"] = log_loss(y_true, y_prob, labels=list(range(n_classes)))

    # --- AUC ---
    try:
        if task == "binary":
            metrics["AUC"] = roc_auc_score(y_true, y_prob)
        else:
            # Multiclass: macro OVR
            metrics["AUC"] = roc_auc_score(
                y_true,
                y_prob,
                multi_class="ovr",
                average="macro",
                labels=list(range(n_classes)),
            )
    except Exception:
        metrics["AUC"] = np.nan

    # --- Binary-specific metrics ---
    if task == "binary":
        # Sensitivity = Recall for positive class
        metrics["Sensitivity"] = recall_score(
            y_true, y_pred, pos_label=1, zero_division=0
        )
        # Specificity = Recall for negative class
        metrics["Specificity"] = recall_score(
            y_true, y_pred, pos_label=0, zero_division=0
        )
        metrics["PPV"] = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        metrics["NPV"] = precision_score(y_true, y_pred, pos_label=0, zero_division=0)

        # Calibration metrics (binary only, y_prob is 1D)
        prob_1d = y_prob if y_prob.ndim == 1 else y_prob[:, 1]
        metrics["Brier"] = brier_score_loss(y_true, prob_1d)

        # ICI, E50, E90
        try:
            frac_pos, mean_pred = calibration_curve(
                y_true, prob_1d, n_bins=10, strategy="quantile"
            )
            abs_diff = np.abs(frac_pos - mean_pred)
            metrics["ICI"] = np.mean(abs_diff)
            metrics["E50"] = np.median(abs_diff)
            metrics["E90"] = np.percentile(abs_diff, 90)
        except Exception:
            metrics["ICI"] = metrics["E50"] = metrics["E90"] = np.nan

        # Calibration Slope & Intercept (Cox method)
        try:
            logit_p = np.log(
                np.clip(prob_1d, 1e-10, 1 - 1e-10)
                / (1 - np.clip(prob_1d, 1e-10, 1 - 1e-10))
            )
            lr = LogisticRegression(penalty=None, max_iter=1000)
            lr.fit(logit_p.reshape(-1, 1), y_true)
            metrics["Cal_Slope"] = float(lr.coef_[0][0])
            metrics["Cal_Intercept"] = float(lr.intercept_[0])
        except Exception:
            metrics["Cal_Slope"] = metrics["Cal_Intercept"] = np.nan

        # Net Benefit
        for threshold, key in [(0.2, "NB_02"), (0.5, "NB_05")]:
            try:
                y_pred_t = (prob_1d >= threshold).astype(int)
                tp = np.sum((y_pred_t == 1) & (y_true == 1))
                fp = np.sum((y_pred_t == 1) & (y_true == 0))
                n = len(y_true)
                metrics[key] = (tp / n) - (fp / n) * (threshold / (1 - threshold))
            except Exception:
                metrics[key] = np.nan
    else:
        # Multiclass: set binary-only fields to NaN
        for key in [
            "Sensitivity",
            "Specificity",
            "PPV",
            "NPV",
            "Brier",
            "Cal_Slope",
            "Cal_Intercept",
            "ICI",
            "E50",
            "E90",
            "NB_02",
            "NB_05",
        ]:
            metrics[key] = np.nan

    return metrics


# ===========================================================================
# Multiprocessing Helpers
# ===========================================================================
def _worker_target(queue, func, args, kwargs):
    """Run func in a subprocess, put result in queue."""
    try:
        result = func(*args, **kwargs)
        queue.put(("OK", result))
    except Exception as e:
        queue.put(("ERROR", f"{type(e).__name__}: {e}"))


def run_with_timeout(func, timeout, *args, **kwargs):
    """Run func with timeout via multiprocessing."""
    q = Queue()
    p = Process(target=_worker_target, args=(q, func, args, kwargs))
    p.start()
    p.join(timeout=timeout)

    if p.is_alive():
        p.terminate()
        p.join(5)
        if p.is_alive():
            p.kill()
            p.join(5)
        raise TimeoutError(f"Exceeded {timeout}s timeout")

    if q.empty():
        raise RuntimeError("Worker process died without returning result")

    status, result = q.get()
    if status == "ERROR":
        raise RuntimeError(result)
    return result


# ===========================================================================
# Tool Runners (Fair Time Measurement)
# ===========================================================================


# --- TITAN ---
def _titan_job(train_csv_path, target_col, output_dir, titan_lib_path, test_csv_path):
    """Run TITAN in subprocess."""
    sys.path.insert(0, str(titan_lib_path))
    from core.TITAN import run_titan_analysis

    session_config = {"target_override": target_col}
    run_titan_analysis(
        filepath=Path(train_csv_path),
        output_root=Path(output_dir),
        eda_level="minimal",
        interactive_target=False,
        session_config=session_config,
        external_validation_path=Path(test_csv_path) if test_csv_path else None,
    )
    return True


def run_titan(
    X_train, y_train, X_test, y_test, meta, ds_name, logger, timeout=TIMEOUT_DEFAULT
):
    """
    Run TITAN with fair time decomposition.
    Returns: dict with titan_metrics (parsed from TITAN's output), times, status.
    TITAN doesn't export raw y_prob; instead we parse its computed metrics directly.
    """
    result = {
        "y_prob": None,
        "y_pred": None,
        "titan_metrics": {},  # Parsed directly from TITAN's CSV output
        "time_fit": np.nan,
        "time_predict": np.nan,
        "time_modeling": np.nan,
        "time_overhead": np.nan,
        "time_total": np.nan,
        "status": "Error",
    }

    out_dir = OUTPUT_DIR / f"TITAN_{ds_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save train/test CSVs for TITAN
    le = meta["le_target"]
    train_df = X_train.copy()
    train_df["target"] = le.inverse_transform(y_train)
    test_df = X_test.copy()
    test_df["target"] = le.inverse_transform(y_test)

    train_csv = DATA_DIR / f"{ds_name}_Train.csv"
    test_csv = DATA_DIR / f"{ds_name}_Test.csv"
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    start_total = time.perf_counter()
    try:
        run_with_timeout(
            _titan_job,
            timeout,
            str(train_csv),
            "target",
            str(out_dir),
            str(TITAN_CLONE_PATH),
            str(test_csv),
        )
        time_total = time.perf_counter() - start_total

        # Revised Parse logic for TITAN V10 Audit Logs
        time_fit = np.nan
        audit_files = list(out_dir.rglob("TITAN_Audit_Log.jsonl"))
        if audit_files:
            audit_files.sort(key=os.path.getmtime)
            with open(audit_files[-1]) as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        # Check multiple possible keys for modeling duration
                        details = data.get("details", {})
                        
                        # V10 Structure: details -> performance_metrics -> modeling_time
                        if "performance_metrics" in details:
                            mt = details["performance_metrics"].get("modeling_time")
                        # Fallback: direct modeling_time key
                        else:
                            mt = details.get("modeling_time")
                            
                        if mt is not None:
                            time_fit = float(mt)
                    except (json.JSONDecodeError, TypeError, ValueError):
                        continue

        # ===== Parse TITAN's own metrics from its output CSVs =====
        titan_metrics = {}

        # Strategy 1: Multiclass_Metrics_Summary.csv (multiclass datasets)
        mc_files = list(out_dir.rglob("Multiclass_Metrics_Summary.csv"))
        if mc_files:
            mc_files.sort(key=os.path.getmtime)
            mc = pd.read_csv(mc_files[-1])
            # Format: metric,value
            if "metric" in mc.columns and "value" in mc.columns:
                mc_dict = dict(zip(mc["metric"], mc["value"]))
                # Fallback for AUC in multiclass: macro > weighted > OVO
                auc = _safe_float(mc_dict.get("auc_ovr_macro"))
                if np.isnan(auc):
                    auc = _safe_float(mc_dict.get("auc_ovr_weighted"))
                if np.isnan(auc):
                    auc = _safe_float(mc_dict.get("auc_ovo_macro"))

                titan_metrics["AUC"] = auc
                titan_metrics["Accuracy"] = _safe_float(mc_dict.get("accuracy"))
                titan_metrics["F1_Macro"] = _safe_float(mc_dict.get("macro_f1"))
                titan_metrics["LogLoss"] = _safe_float(mc_dict.get("log_loss"))
                titan_metrics["Brier"] = _safe_float(mc_dict.get("brier_multiclass"))
                titan_metrics["Cal_Slope"] = np.nan
                titan_metrics["Cal_Intercept"] = np.nan
                titan_metrics["ICI"] = _safe_float(mc_dict.get("mean_classwise_ece"))

        # Strategy 2: TABLE_Model_Performance.csv (binary datasets)
        perf_files = list(out_dir.rglob("TABLE_Model_Performance.csv"))
        if perf_files and not titan_metrics:
            perf_files.sort(key=os.path.getmtime)
            perf = pd.read_csv(perf_files[-1])
            if "Metric" in perf.columns and "Value" in perf.columns:
                perf_dict = dict(zip(perf["Metric"], perf["Value"]))
                titan_metrics["AUC"] = _safe_float(perf_dict.get("AUC-ROC"))
                titan_metrics["Brier"] = _safe_float(perf_dict.get("Brier Score"))
                titan_metrics["Accuracy"] = _safe_float(perf_dict.get("Accuracy"))
                titan_metrics["Sensitivity"] = _safe_float(perf_dict.get("Sensitivity"))
                titan_metrics["Specificity"] = _safe_float(perf_dict.get("Specificity"))
                titan_metrics["PPV"] = _safe_float(perf_dict.get("PPV"))
                titan_metrics["NPV"] = _safe_float(perf_dict.get("NPV"))

        # Strategy 3: Also look for calibration data
        cal_files = list(out_dir.rglob("*Calibration*Slope*")) + list(
            out_dir.rglob("*cal_slope*")
        )
        if cal_files:
            for cf in cal_files:
                try:
                    cal_df = pd.read_csv(cf)
                    if "Cal_Slope" in cal_df.columns:
                        titan_metrics["Cal_Slope"] = float(cal_df["Cal_Slope"].iloc[0])
                    if "Cal_Intercept" in cal_df.columns:
                        titan_metrics["Cal_Intercept"] = float(
                            cal_df["Cal_Intercept"].iloc[0]
                        )
                except Exception:
                    pass

        if titan_metrics:
            result["titan_metrics"] = titan_metrics
            result["status"] = "Completed"
        else:
            result["status"] = "Metrics_Parse_Failed"
            logger.log("  TITAN: No metrics found in output files", "WARN")

        # Time decomposition
        result["time_total"] = time_total
        result["time_fit"] = time_fit
        result["time_predict"] = 0.0  # TITAN predicts internally
        result["time_modeling"] = time_fit if not np.isnan(time_fit) else np.nan
        result["time_overhead"] = (
            time_total - time_fit if not np.isnan(time_fit) else np.nan
        )

    except TimeoutError:
        result["time_total"] = time.perf_counter() - start_total
        result["status"] = "Timeout"
    except Exception as e:
        result["time_total"] = time.perf_counter() - start_total
        result["status"] = f"Error: {e}"
        logger.log(f"  TITAN Error: {e}", "ERROR")

    return result


def _safe_float(val):
    """Safely convert a value to float, returning np.nan on failure."""
    try:
        if val is None or val == "" or (isinstance(val, float) and np.isnan(val)):
            return np.nan
        return float(val)
    except (ValueError, TypeError):
        return np.nan


# --- FLAML ---
def _flaml_job(X_tr, y_tr, X_te, task, timeout, n_jobs):
    """Run FLAML in subprocess with precise timing."""
    from flaml import AutoML

    automl = AutoML()

    # Time: Fit
    t0 = time.perf_counter()
    automl.fit(
        X_tr,
        y_tr,
        task="classification",
        time_budget=timeout - 30,  # Buffer for overhead
        verbose=0,
        n_jobs=n_jobs,
    )
    time_fit = time.perf_counter() - t0

    # Time: Predict
    t1 = time.perf_counter()
    y_prob = automl.predict_proba(X_te)
    time_predict = time.perf_counter() - t1

    return y_prob, time_fit, time_predict


def run_flaml(
    X_train, y_train, X_test, y_test, meta, ds_name, logger, timeout=TIMEOUT_DEFAULT
):
    """Run FLAML with fair time decomposition."""
    result = {
        "y_prob": None,
        "y_pred": None,
        "time_fit": np.nan,
        "time_predict": np.nan,
        "time_modeling": np.nan,
        "time_overhead": 0.0,
        "time_total": np.nan,
        "status": "Error",
    }

    start = time.perf_counter()
    try:
        y_prob, time_fit, time_predict = run_with_timeout(
            _flaml_job,
            timeout + 60,
            X_train.values,
            y_train,
            X_test.values,
            meta["task"],
            timeout,
            N_JOBS,
        )
        time_total = time.perf_counter() - start

        # Handle binary vs multiclass probabilities
        if meta["task"] == "binary" and y_prob.ndim == 2:
            y_prob_final = y_prob[:, 1]
        else:
            y_prob_final = y_prob

        result["y_prob"] = y_prob_final
        if meta["task"] == "binary":
            result["y_pred"] = (y_prob_final >= 0.5).astype(int)
        else:
            result["y_pred"] = np.argmax(y_prob, axis=1)

        result["time_fit"] = time_fit
        result["time_predict"] = time_predict
        result["time_modeling"] = time_fit + time_predict
        result["time_overhead"] = 0.0
        result["time_total"] = time_total
        result["status"] = "Completed"

    except TimeoutError:
        result["time_total"] = time.perf_counter() - start
        result["status"] = "Timeout"
    except Exception as e:
        result["time_total"] = time.perf_counter() - start
        result["status"] = f"Error: {e}"
        logger.log(f"  FLAML Error: {e}", "ERROR")

    return result


# --- TPOT ---
def _tpot_job(X_tr, y_tr, X_te, task, timeout, n_jobs):
    """Run TPOT in subprocess with precise timing. (TPOT v2 API)"""
    from tpot import TPOTClassifier

    tpot = TPOTClassifier(
        max_time_mins=timeout / 60,
        max_eval_time_mins=2,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Time: Fit
    t0 = time.perf_counter()
    tpot.fit(X_tr, y_tr)
    time_fit = time.perf_counter() - t0

    # Time: Predict
    t1 = time.perf_counter()
    y_prob = tpot.predict_proba(X_te)
    time_predict = time.perf_counter() - t1

    return y_prob, time_fit, time_predict


def run_tpot(
    X_train, y_train, X_test, y_test, meta, ds_name, logger, timeout=TIMEOUT_DEFAULT
):
    """Run TPOT with fair time decomposition."""
    result = {
        "y_prob": None,
        "y_pred": None,
        "time_fit": np.nan,
        "time_predict": np.nan,
        "time_modeling": np.nan,
        "time_overhead": 0.0,
        "time_total": np.nan,
        "status": "Error",
    }

    start = time.perf_counter()
    try:
        y_prob, time_fit, time_predict = run_with_timeout(
            _tpot_job,
            timeout + 60,
            X_train.values,
            y_train,
            X_test.values,
            meta["task"],
            timeout,
            N_JOBS,
        )
        time_total = time.perf_counter() - start

        if meta["task"] == "binary" and y_prob.ndim == 2:
            y_prob_final = y_prob[:, 1]
        else:
            y_prob_final = y_prob

        result["y_prob"] = y_prob_final
        if meta["task"] == "binary":
            result["y_pred"] = (y_prob_final >= 0.5).astype(int)
        else:
            result["y_pred"] = np.argmax(y_prob, axis=1)

        result["time_fit"] = time_fit
        result["time_predict"] = time_predict
        result["time_modeling"] = time_fit + time_predict
        result["time_overhead"] = 0.0
        result["time_total"] = time_total
        result["status"] = "Completed"

    except TimeoutError:
        result["time_total"] = time.perf_counter() - start
        result["status"] = "Timeout"
    except Exception as e:
        result["time_total"] = time.perf_counter() - start
        result["status"] = f"Error: {e}"
        logger.log(f"  TPOT Error: {e}", "ERROR")

    return result


# ===========================================================================
# Atomic CSV Write
# ===========================================================================
def save_result_atomic(row_dict, csv_path):
    """Atomically append a result row to CSV (crash-safe)."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Ensure consistent column order
    row = {col: row_dict.get(col, np.nan) for col in CSV_COLUMNS}
    new_df = pd.DataFrame([row])

    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    # Atomic write: temp file → rename
    tmp_path = csv_path.with_suffix(".tmp")
    combined.to_csv(tmp_path, index=False)
    os.replace(str(tmp_path), str(csv_path))


def save_predictions(tool, ds_name, y_true, y_prob, pred_dir):
    """Save raw predictions for auditability."""
    pred_dir = Path(pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)
    try:
        df = pd.DataFrame({"y_true": y_true})
        if isinstance(y_prob, np.ndarray):
            if y_prob.ndim == 1:
                df["y_prob"] = y_prob
            else:
                for i in range(y_prob.shape[1]):
                    df[f"y_prob_class_{i}"] = y_prob[:, i]
        df.to_csv(pred_dir / f"{tool}_{ds_name}_predictions.csv", index=False)
    except Exception:
        pass


# ===========================================================================
# Check if run already completed
# ===========================================================================
def is_run_done(tool, ds_name, csv_path):
    """Check if a (tool, dataset) combination already has a completed result."""
    if not Path(csv_path).exists():
        return False
    try:
        df = pd.read_csv(csv_path)
        match = df[(df["Dataset"] == ds_name) & (df["Tool"] == tool)]
        if not match.empty:
            return match.iloc[0]["Status"] == "Completed"
    except Exception:
        pass
    return False


# ===========================================================================
# Main Benchmark Loop
# ===========================================================================
def run_benchmark(args):
    """Main benchmark entry point."""
    # Setup directories
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    logger = Logger(LOG_FILE)
    logger.log("=" * 70)
    logger.log(f"Benchmark V10 — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.log(f"CPUs: {cpu_count()}, Workers: {N_JOBS}, Timeout: tier-based")
    logger.log(f"TITAN Clone: {TITAN_CLONE_PATH}")
    logger.log("=" * 70)

    # Filter datasets by args
    datasets_to_run = {}
    for name, config in DATASETS.items():
        if args.tier and config["tier"] != args.tier:
            continue
        if args.dataset and args.dataset != name:
            continue
        datasets_to_run[name] = config

    # Filter tools
    tools = [args.tool] if args.tool else TOOL_ORDER

    total_runs = len(datasets_to_run) * len(tools)
    completed = 0
    skipped = 0
    errors = 0

    logger.log(
        f"Datasets: {len(datasets_to_run)}, Tools: {len(tools)}, Total Runs: {total_runs}"
    )

    for ds_name, ds_config in datasets_to_run.items():
        logger.log(f"\n{'─' * 50}")
        logger.log(
            f"Dataset: {ds_name} (Tier: {ds_config['tier']}, Task: {ds_config['task']})"
        )

        # Load dataset
        try:
            df, target_col = load_dataset(ds_name, ds_config, DATA_DIR, logger)
        except Exception as e:
            logger.log(f"  FAILED to load {ds_name}: {e}", "ERROR")
            errors += len(tools)
            continue

        # Preprocess with train-only fit
        try:
            X_train, X_test, y_train, y_test, meta = preprocess_split(df, target_col)
        except Exception as e:
            logger.log(f"  FAILED to preprocess {ds_name}: {e}", "ERROR")
            errors += len(tools)
            continue

        # Set tier-based timeout
        timeout = TIMEOUT_BY_TIER.get(ds_config["tier"], TIMEOUT_DEFAULT)
        logger.log(
            f"  N={meta['n_samples']}, Features={meta['n_features']}, Classes={meta['n_classes']}, Timeout={timeout}s"
        )

        for tool in tools:
            completed += 1

            # Skip if already done
            if is_run_done(tool, ds_name, RESULTS_CSV):
                skipped += 1
                logger.log(
                    f"  [{completed}/{total_runs}] {tool} — SKIPPED (already done)"
                )
                continue

            logger.log(f"  [{completed}/{total_runs}] {tool} — Running...")

            # ===== RESET all metric vars (V9 Bug #6 fix) =====
            run_result = None
            metrics = {}

            # Run tool
            try:
                if tool == "TITAN":
                    run_result = run_titan(
                        X_train,
                        y_train,
                        X_test,
                        y_test,
                        meta,
                        ds_name,
                        logger,
                        timeout=timeout,
                    )
                elif tool == "FLAML":
                    run_result = run_flaml(
                        X_train,
                        y_train,
                        X_test,
                        y_test,
                        meta,
                        ds_name,
                        logger,
                        timeout=timeout,
                    )
                elif tool == "TPOT":
                    run_result = run_tpot(
                        X_train,
                        y_train,
                        X_test,
                        y_test,
                        meta,
                        ds_name,
                        logger,
                        timeout=timeout,
                    )
            except Exception as e:
                logger.log(f"  {tool} CRASHED: {e}", "ERROR")
                run_result = {
                    "status": f"Crash: {e}",
                    "time_total": np.nan,
                    "y_prob": None,
                }

            # Compute metrics if successful
            if run_result["status"] == "Completed":
                if tool == "TITAN":
                    # TITAN: Use pre-computed metrics from TITAN's own output
                    metrics = run_result.get("titan_metrics", {})
                elif run_result["y_prob"] is not None:
                    # FLAML/TPOT: Compute metrics from raw predictions
                    try:
                        metrics = compute_metrics(
                            y_test,
                            run_result["y_prob"],
                            run_result["y_pred"],
                            meta["task"],
                            meta["n_classes"],
                        )
                        # Save predictions
                        save_predictions(
                            tool, ds_name, y_test, run_result["y_prob"], PREDICTIONS_DIR
                        )
                    except Exception as e:
                        logger.log(f"  Metrics Error: {e}", "ERROR")
                        metrics = {"AUC": np.nan}
                else:
                    metrics = {"AUC": np.nan}

            # Build result row
            row = {
                "Dataset": ds_name,
                "Tier": ds_config["tier"],
                "Task": meta["task"],
                "N_Samples": meta["n_samples"],
                "N_Features": meta["n_features"],
                "N_Classes": meta["n_classes"],
                "Tool": tool,
                "Status": run_result["status"],
                "Time_Fit": run_result.get("time_fit", np.nan),
                "Time_Predict": run_result.get("time_predict", np.nan),
                "Time_Modeling": run_result.get("time_modeling", np.nan),
                "Time_Overhead": run_result.get("time_overhead", np.nan),
                "Time_Total": run_result.get("time_total", np.nan),
                "Timestamp": datetime.now().isoformat(),
                "Seed": SEED,
            }
            row.update(metrics)

            # Save atomically
            save_result_atomic(row, RESULTS_CSV)

            auc_str = (
                f"{metrics.get('AUC', np.nan):.4f}"
                if not np.isnan(metrics.get("AUC", np.nan))
                else "N/A"
            )
            logger.log(
                f"  {tool} | {run_result['status']} | AUC={auc_str} | "
                f"Time_Fit={run_result.get('time_fit', np.nan):.1f}s | "
                f"Time_Total={run_result.get('time_total', np.nan):.1f}s"
            )

    logger.log(f"\n{'=' * 70}")
    logger.log(f"DONE. Completed={completed}, Skipped={skipped}, Errors={errors}")
    logger.log(f"Results: {RESULTS_CSV}")
    logger.log(f"{'=' * 70}")


# ===========================================================================
# CLI
# ===========================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark V10 — Journal-Grade")
    parser.add_argument(
        "--tier",
        choices=["small", "medium", "large", "vlarge"],
        help="Run only datasets of this tier",
    )
    parser.add_argument("--dataset", type=str, help="Run only this dataset name")
    parser.add_argument("--tool", choices=TOOL_ORDER, help="Run only this tool")
    args = parser.parse_args()

    run_benchmark(args)
