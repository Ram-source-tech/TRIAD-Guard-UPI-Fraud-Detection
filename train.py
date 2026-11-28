from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from triad_guard.config import RAW_DATA_PATH, FEATURE_DATA_PATH
from triad_guard.features import build_features
from triad_guard.modeling import train_and_evaluate


def main():
    if not RAW_DATA_PATH.exists():
        raise SystemExit("Dataset not found. Run: python generate_data.py --rows 20000")
    print("Loading synthetic transaction data...")
    raw = pd.read_csv(RAW_DATA_PATH, parse_dates=["timestamp"])
    print("Building time-aware behavioural and NetworkX graph features...")
    feature_df = build_features(raw)
    feature_df.to_csv(FEATURE_DATA_PATH, index=False)
    print(f"Feature table saved: {FEATURE_DATA_PATH}")
    train_and_evaluate(feature_df)


if __name__ == "__main__":
    main()
