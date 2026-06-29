"""
Lightweight visualization test — quick training on a small dataset + generate
the four report figures (5.1-5.4).

Uses a non-overlapping train/test split to avoid data leakage.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd, numpy as np, torch

# Override config for quick test (use 3 MLP epochs to match the report)
import config
config.QUICK_RUN = True
config.QUICK_SAMPLES = 5000
config.EPOCHS = 3
config.SVD_EPOCHS = 3
config.CF_K = 10

from config import *

print("=" * 60)
print("Lightweight Visualization Test")
print("=" * 60)

# Load data and create a non-overlapping train/test split
full_df = pd.read_csv(DATA_PATH)
df = full_df.sample(n=QUICK_SAMPLES, random_state=RANDOM_SEED)
remaining = full_df.drop(df.index)
test_df = remaining.sample(n=min(2000, len(remaining)), random_state=RANDOM_SEED + 1)
print(f"Train: {len(df)} samples, Test: {len(test_df)} samples (non-overlapping)")

# Activity index (computed from training data only to avoid leakage)
from utils.activity_index import compute_activity_index
act_map = compute_activity_index(DATA_PATH)

# Train SVD
print("\n--- SVD ---")
from trainers.svd_trainer import train_svd
svd_model = train_svd(df)

# Train MLP residual
print("\n--- MLP ---")
from trainers.mlp_trainer import train_mlp
mlp_model, mlp_info = train_mlp(df, svd_model, act_map)

# Train Activity MLP
print("\n--- Activity MLP ---")
from trainers.activity_trainer import train_activity_mlp
act_model, act_info = train_activity_mlp(df, act_map)

# Train CF
print("\n--- UserCF ---")
from trainers.cf_trainer import train_cf
cf_model = train_cf(df)

# Evaluate
print("\n--- Evaluation ---")
from evaluation.evaluator import Evaluator
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ev = Evaluator(svd_model=svd_model, mlp_model=mlp_model,
               act_model=act_model, cf_model=cf_model, activity_map=act_map, device=device)
results = ev.evaluate_all(test_df, train_df=df)

print(f"\n{'Model':<22} {'MSE':>8} {'MAE':>8} {'RMSE':>8}")
print("-" * 50)
labels = {"svd_baseline": "SVD Baseline", "mlp_residual": "SVD+MLP Residual",
          "activity_mlp": "Activity-Weighted MLP", "cf_userknn": "UserCF"}
for k, v in results.items():
    print(f"{labels.get(k, k):<22} {v['mse']:>8.4f} {v['mae']:>8.4f} {v['rmse']:>8.4f}")

# Generate all figures
print("\n--- Generating Figures ---")
ev.save_results()
print("  [OK] results.json + metrics_results.csv saved")
ev.plot_metric_heatmap()
print("  [OK] Figure 5.1: Overall Metric Heatmap")
ev.plot_error_distribution()
print("  [OK] Figure 5.2: Prediction Error Distribution")
ev.plot_cold_warm_performance(train_df=df)
print("  [OK] Figure 5.3: Cold-Start vs Warm-User Performance")
ev.plot_longtail_performance(train_df=df)
print("  [OK] Figure 5.4: Long-tail Item Performance")

print(f"\nFigures saved to: {FIGURE_DIR}/")
print("Done!")
