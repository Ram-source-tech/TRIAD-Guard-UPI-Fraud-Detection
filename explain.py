from __future__ import annotations
import sys
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from triad_guard.config import BUNDLE_PATH, FEATURE_DATA_PATH, FEATURE_COLUMNS, REPORT_DIR


def main():
    if not BUNDLE_PATH.exists() or not FEATURE_DATA_PATH.exists():
        raise SystemExit("Run generate_data.py and train.py before explain.py")
    bundle = joblib.load(BUNDLE_PATH)
    data = pd.read_csv(FEATURE_DATA_PATH)
    # A small sample keeps SHAP practical on a CPU-only laptop.
    sample = data[FEATURE_COLUMNS].astype(float).sample(n=min(500, len(data)), random_state=42)
    import shap
    explainer = shap.TreeExplainer(bundle["classifier"])
    values = explainer.shap_values(sample)
    # Binary LightGBM SHAP can be returned as either a list or an array depending on SHAP version.
    if isinstance(values, list):
        values = values[-1]
    shap.summary_plot(values, sample, show=False, max_display=15)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"SHAP summary saved to: {REPORT_DIR / 'shap_summary.png'}")
    print("SHAP explains the LightGBM component; it is not a separate fraud detector.")


if __name__ == "__main__":
    main()
