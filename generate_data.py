from __future__ import annotations
import argparse
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from triad_guard.synthetic_data import generate_synthetic_transactions
from triad_guard.config import DATA_DIR, RAW_DATA_PATH


def main():
    parser = argparse.ArgumentParser(description="Generate fictional UPI-style transaction data.")
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--fraud-rate", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_transactions(args.rows, args.fraud_rate, args.seed)
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Created {len(df):,} synthetic transactions: {RAW_DATA_PATH}")
    print("Class counts:")
    print(df["label"].value_counts().rename(index={0: "genuine", 1: "fraud"}).to_string())
    print("This is fictional data, not real UPI/Google Pay transaction information.")


if __name__ == "__main__":
    main()
