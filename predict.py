from __future__ import annotations
import argparse
import sys
from pathlib import Path
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from triad_guard.config import FEATURE_DATA_PATH, BUNDLE_PATH, REPORT_DIR
from triad_guard.modeling import score_engineered_features


def main():
    parser = argparse.ArgumentParser(description="Score the generated engineered transaction dataset.")
    parser.add_argument("--input", default=str(FEATURE_DATA_PATH), help="Engineered feature CSV")
    args = parser.parse_args()
    if not BUNDLE_PATH.exists():
        raise SystemExit("Model not found. Run: python train.py")
    features = pd.read_csv(args.input, parse_dates=["timestamp"])
    bundle = joblib.load(BUNDLE_PATH)
    scored = score_engineered_features(features, bundle)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / "batch_scored_transactions.csv"
    scored.to_csv(out, index=False)
    print(scored.head(10).to_string(index=False))
    print(f"\nSaved all scored rows to: {out}")
    print("Note: this batch helper omits the live River component; the training report contains the full fusion evaluation.")


if __name__ == "__main__":
    main()
