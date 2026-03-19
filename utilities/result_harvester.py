#!/usr/bin/env python3
import argparse
import glob
import json
from pathlib import Path

import pandas as pd


def harvest_metrics(log_file):
    metrics = []
    print(f"Reading log: {log_file}")
    with open(log_file, "r") as f:
        for line in f:
            try:
                entry = json.loads(line)
                if entry["event_type"] == "model_evaluation":
                    metrics.append(entry["data"])
            except Exception:
                continue

    return pd.DataFrame(metrics)


def consolidate_results(result_dir):
    all_metrics = []
    for log_path in glob.glob(f"{result_dir}/**/TITAN_Audit_Log.jsonl", recursive=True):
        df = harvest_metrics(log_path)
        df["source_log"] = log_path
        all_metrics.append(df)

    if all_metrics:
        final_df = pd.concat(all_metrics)
        output_csv = Path(result_dir) / "consolidated_metrics.csv"
        final_df.to_csv(output_csv, index=False)
        print(f"Saved consolidated metrics to {output_csv}")
    else:
        print("No metrics found.")


def main():
    parser = argparse.ArgumentParser(description="TITAN Result Harvester")
    parser.add_argument("target", help="Log file path OR Directory to scan")
    parser.add_argument(
        "--mode",
        choices=["single", "batch"],
        default="single",
        help="Harvest single log or batch scan directory",
    )
    args = parser.parse_args()

    if args.mode == "single":
        df = harvest_metrics(args.target)
        print(df.to_string())
        df.to_csv(f"{args.target}_metrics.csv", index=False)
    else:
        consolidate_results(args.target)


if __name__ == "__main__":
    main()
