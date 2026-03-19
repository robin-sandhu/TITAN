#!/usr/bin/env python3
import argparse
import gzip
import os
import shutil
from pathlib import Path

import requests

# Configuration
DATA_DIR = Path("../data")
KB_DIR = Path("../knowledge_base")

UCI_DATASETS = {
    "heart_disease_cleveland": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    "diabetes": "https://archive.ics.uci.edu/ml/machine-learning-databases/pima-indians-diabetes/pima-indians-diabetes.data",
    "breast_cancer": "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/breast-cancer-wisconsin.data",
}

MEDICAL_CODES = {
    "icd10": "https://raw.githubusercontent.com/kamranahmedse/dr-dataset/master/datasets/icd10.json",
    "atc": "https://raw.githubusercontent.com/fabkobus/atc-codes/master/atc.json",
}


def download_file(url, dest_path):
    print(f"Downloading {url} to {dest_path}...")
    response = requests.get(url, stream=True)
    if response.status_code == 200:
        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024):
                f.write(chunk)
        print("Success.")
        return True
    else:
        print(f"Failed. Status: {response.status_code}")
        return False


def fetch_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in UCI_DATASETS.items():
        dest = DATA_DIR / f"uci_{name}.csv"
        if not dest.exists():
            download_file(url, dest)
        else:
            print(f"Skipping {name}, already exists.")


def fetch_codes():
    KB_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in MEDICAL_CODES.items():
        dest = KB_DIR / f"{name}_global.json"
        if not dest.exists():
            download_file(url, dest)
            # Gzip it
            with open(dest, "rb") as f_in:
                with gzip.open(f"{dest}.gz", "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
            os.remove(dest)
            print(f"Compressed to {dest}.gz")
        else:
            print(f"Skipping {name}, already exists.")


def main():
    parser = argparse.ArgumentParser(description="TITAN Resource Fetcher")
    parser.add_argument(
        "resource", choices=["data", "codes", "all"], help="Type of resource to fetch"
    )
    args = parser.parse_args()

    if args.resource in ["data", "all"]:
        fetch_data()
    if args.resource in ["codes", "all"]:
        fetch_codes()


if __name__ == "__main__":
    main()
