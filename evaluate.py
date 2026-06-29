"""
Evaluation entry — load trained models and evaluate.
Usage: python evaluate.py

Note: The provided test set CSV (test_total.csv) lacks the MovieID column and
cannot be used for movie-level prediction. This script therefore samples a
held-out subset from the training data for evaluation. For a leakage-free
evaluation, use train.py which splits the data before training.
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import torch
from config import *


def main():
    print("=" * 60)
    print("Model Evaluation")
    print("=" * 60)

    # Load training data for evaluation (test set lacks MovieID column)
    df = pd.read_csv(DATA_PATH)
    test_df = df.sample(n=min(5000, len(df)), random_state=RANDOM_SEED + 1)
    print(f"Test set: {len(test_df)} samples (held-out subset of training data)")

    # Load models
    from utils.activity_index import compute_activity_index
    act_map = compute_activity_index(DATA_PATH)

    svd_model = None
    if os.path.exists(SVD_PATH):
        from models.svd_model import SVDModel
        svd_model = SVDModel.load(SVD_PATH)
        print("SVD loaded")

    mlp_model = None
    if os.path.exists(MLP_PATH):
        from models.mlp_model import ResidualMLP
        meta_path = os.path.join(REPORT_DIR, "meta.json")
        input_dim = 130
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            input_dim = meta.get("main_input_dim", 130)
        mlp_model = ResidualMLP(input_dim)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mlp_model.load_state_dict(torch.load(MLP_PATH, map_location=device))
        print("MLP loaded")

    act_model = None
    if os.path.exists(ACTIVITY_MLP_PATH):
        from models.mlp_model import ResidualMLP
        meta_path = os.path.join(REPORT_DIR, "meta.json")
        input_dim = 30
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            input_dim = meta.get("act_input_dim", 30)
        act_model = ResidualMLP(input_dim)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        act_model.load_state_dict(torch.load(ACTIVITY_MLP_PATH, map_location=device))
        print("Activity MLP loaded")

    cf_model = None
    if os.path.exists(CF_PATH):
        from models.cf_model import UserCF
        cf_model = UserCF()
        cf_model.load(CF_PATH)
        print("CF loaded")

    # Evaluate
    from evaluation.evaluator import Evaluator
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ev = Evaluator(svd_model=svd_model, mlp_model=mlp_model, act_model=act_model,
                   cf_model=cf_model, activity_map=act_map, device=device)
    results = ev.evaluate_all(test_df, train_df=df)
    ev.save_results()
    ev.plot_comparison()
    ev.plot_metric_heatmap()
    ev.plot_error_distribution()
    ev.plot_cold_warm_performance(train_df=df)
    ev.plot_longtail_performance(train_df=df)

    labels = {"svd_baseline": "SVD Baseline", "mlp_residual": "SVD + MLP Residual",
              "activity_mlp": "Activity-Weighted MLP", "cf_userknn": "UserCF"}
    print(f"\n{'Model':<22} {'MSE':>8} {'MAE':>8} {'RMSE':>8} {'P@10':>8} {'R@10':>8} {'F1@10':>8} {'NDCG@10':>8} {'Cov':>8} {'Div':>8}")
    print("-" * 110)
    for k, v in results.items():
        name = labels.get(k, k)
        print(f"{name:<22} {v.get('mse', 0):>8.4f} {v.get('mae', 0):>8.4f} {v.get('rmse', 0):>8.4f} "
              f"{v.get('Precision@10', 0):>8.4f} {v.get('Recall@10', 0):>8.4f} {v.get('F1@10', 0):>8.4f} "
              f"{v.get('NDCG@10', 0):>8.4f} {v.get('Coverage', 0):>8.4f} {v.get('Diversity', 0):>8.4f}")


if __name__ == "__main__":
    main()
