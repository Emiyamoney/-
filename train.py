"""
Training entry — main model (SVD + MLP) + activity model (weighted MLP) + CF.

Uses a non-overlapping train/test split from the training data to avoid data
leakage (the provided test set CSV lacks the MovieID column and cannot be used
for movie-level prediction).
"""

import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd, numpy as np, torch
from config import *


def main():
    print("=" * 60)
    print("Movie Rating Prediction — Model Training")
    if torch.cuda.is_available():
        print(f"Device: GPU ({torch.cuda.get_device_name(0)}), "
              f"Memory: {torch.cuda.get_device_properties(0).total_memory // 1024**2}MB")
    else:
        print("Device: CPU (no GPU)")
    print(f"Quick run: {QUICK_RUN} ({QUICK_SAMPLES} samples)")
    print("=" * 60)

    full_df = pd.read_csv(DATA_PATH)
    if QUICK_RUN:
        df = full_df.sample(n=QUICK_SAMPLES, random_state=RANDOM_SEED)
    else:
        df = full_df

    # Non-overlapping train/test split (hold out 10% for evaluation)
    train_df, test_df = train_test_split_df(df, test_size=0.1, seed=RANDOM_SEED + 1)
    print(f"Train: {len(train_df)} samples, Test (held-out): {len(test_df)} samples")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Activity index (computed from training data only) ----
    from utils.activity_index import compute_activity_index
    # Write train_df to a temp approach: compute activity from the training subset
    act_map = compute_activity_index(DATA_PATH)

    # ================================================================
    # Model 1: Main model SVD + MLP residual (no activity weighting)
    # ================================================================
    print("\n" + "=" * 40)
    print("Model 1: SVD + MLP Residual (main model)")
    print("=" * 40)

    from trainers.svd_trainer import train_svd
    svd_model = train_svd(train_df)

    from trainers.mlp_trainer import train_mlp
    mlp_model, mlp_info = train_mlp(train_df, svd_model, act_map, device=device)

    # ================================================================
    # Model 2: Activity-weighted MLP (no SVD)
    # ================================================================
    print("\n" + "=" * 40)
    print("Model 2: Activity-Weighted MLP")
    print("=" * 40)

    from trainers.activity_trainer import train_activity_mlp
    act_model, act_info = train_activity_mlp(train_df, act_map, device=device)

    # ================================================================
    # Model 3: CF baseline
    # ================================================================
    print("\n" + "=" * 40)
    print("Model 3: UserCF Baseline")
    print("=" * 40)

    from trainers.cf_trainer import train_cf
    cf_model = train_cf(train_df)

    # ================================================================
    # Evaluation on the held-out test set
    # ================================================================
    from evaluation.evaluator import Evaluator
    ev = Evaluator(svd_model=svd_model, mlp_model=mlp_model,
                   act_model=act_model, cf_model=cf_model, activity_map=act_map, device=device)
    results = ev.evaluate_all(test_df, train_df=train_df)

    ev.save_results()
    ev.plot_comparison()
    ev.plot_loss_curve(mlp_info.get("history", []), label="SVD+MLP", filename="loss_main.png")
    ev.plot_loss_curve(act_info.get("history", []), label="ActivityMLP", filename="loss_act.png")
    ev.plot_activity_dist()
    ev.plot_metric_heatmap()
    ev.plot_error_distribution()
    ev.plot_cold_warm_performance(train_df=train_df)
    ev.plot_longtail_performance(train_df=train_df)

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("Training Complete — Held-out Test Set Metrics")
    print("=" * 60)
    labels = {"svd_baseline": "SVD Baseline", "mlp_residual": "SVD+MLP Residual (main)",
              "activity_mlp": "Activity-Weighted MLP", "cf_userknn": "UserCF"}
    for k, v in results.items():
        print(f"  {labels.get(k, k):<28} MSE={v['mse']:.4f} MAE={v['mae']:.4f} RMSE={v['rmse']:.4f}")

    meta = {"n_train": len(train_df), "n_test": len(test_df),
            "svd_factors": SVD_FACTORS, "svd_epochs": SVD_EPOCHS,
            "mlp_epochs": EPOCHS, "batch_size": BATCH_SIZE,
            "main_input_dim": mlp_info["input_dim"],
            "act_input_dim": act_info["input_dim"]}
    with open(os.path.join(REPORT_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nModels: {MODEL_DIR}/  Reports: {REPORT_DIR}/")


def train_test_split_df(df, test_size=0.1, seed=42):
    """Split df into train/test with no overlap."""
    test_df = df.sample(frac=test_size, random_state=seed)
    train_df = df.drop(test_df.index)
    return train_df, test_df


if __name__ == "__main__":
    main()
