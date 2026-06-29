"""
Evaluation + Visualization — supports main model + activity model + CF.
Ranking metrics use the positive-sample + negative-sampling candidate-set paradigm.
All per-sample predictions are aligned across models on a common valid sample set,
so that global metrics and figure-level metrics are consistent.
"""

import sys, os, json, math, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
from config import *
from data.dataset import RatingDataset


class Evaluator:
    def __init__(self, svd_model=None, mlp_model=None, act_model=None,
                 cf_model=None, activity_map=None, device=None):
        self.svd = svd_model
        self.mlp = mlp_model       # main model (SVD + MLP residual)
        self.act = act_model       # activity-weighted MLP
        self.cf = cf_model
        self.activity_map = activity_map or {}
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.results = {}
        self._ds_cache = {}
        self.per_sample = {}
        self._train_group_avg = None

    def _compute_train_group_avg(self, train_df):
        """Compute group_avg from the training set so that test-set ratings
        never leak into the group-average feature during evaluation."""
        ref = RatingDataset(train_df, activity_map=self.activity_map, svd_model=self.svd)
        self._train_group_avg = ref.group_avg
        return self._train_group_avg

    def _build_valid_pairs(self, test_df):
        """Build the common set of valid (uid, mid, true) pairs.

        A pair is valid when all MLP/Act features are available (movie vector,
        user preference, user demographics, user group). Restricting ALL models
        to this common set ensures that global metrics and figure-level metrics
        are computed on the same samples and are directly comparable.
        """
        ds = RatingDataset(test_df, activity_map=self.activity_map,
                           svd_model=self.svd, group_avg=self._train_group_avg)
        valid_pairs = []
        for _, row in test_df.iterrows():
            uid, mid = int(row["UserID"]), int(row["MovieID"])
            if (ds.movie_map.get(mid) is not None
                    and ds.user_pref.get(uid) is not None
                    and ds.user_age_gen.get(uid) is not None
                    and ds.user_group.get(uid) is not None):
                valid_pairs.append((uid, mid, float(row["Rating"])))
        return valid_pairs

    def evaluate_all(self, test_df, train_df=None):
        """Evaluate all models on a common valid sample set.

        Predictions for every model are collected on the SAME set of valid
        (uid, mid) pairs, so per-sample data is aligned across models and
        figure-level metrics are consistent with global metrics.
        """
        if train_df is not None and self._train_group_avg is None:
            self._compute_train_group_avg(train_df)

        valid_pairs = self._build_valid_pairs(test_df)
        if not valid_pairs:
            return self.results

        trues = np.array([t for _, _, t in valid_pairs])
        uid_mids = [(uid, mid) for uid, mid, _ in valid_pairs]

        # --- SVD regression predictions ---
        preds_svd, svd_items = [], []
        if self.svd:
            for uid, mid, true in valid_pairs:
                pred = self.svd.predict(uid, mid)
                preds_svd.append(pred)
                svd_items.append((uid, mid, pred, true))

        # --- CF regression predictions (batched to avoid per-pair KNN) ---
        preds_cf, cf_items = [], []
        if self.cf:
            cf_preds_dict = self._predict_batch_cf(uid_mids, self.cf)
            gm = self.cf.global_mean()
            for uid, mid, true in valid_pairs:
                pred = cf_preds_dict.get((uid, mid), gm)
                preds_cf.append(pred)
                cf_items.append((uid, mid, pred, true))

        # --- Main model: SVD + MLP residual (batched) ---
        preds_mlp, mlp_items = [], []
        if self.mlp:
            mlp_preds_dict = self._predict_batch_mlp(
                uid_mids, self.mlp, self.device, source_df=test_df)
            for uid, mid, true in valid_pairs:
                pred = mlp_preds_dict.get((uid, mid), self.svd.predict(uid, mid) if self.svd else 3.0)
                preds_mlp.append(pred)
                mlp_items.append((uid, mid, pred, true))

        # --- Activity model: pure MLP (no SVD, batched) ---
        preds_act, act_items = [], []
        if self.act:
            act_preds_dict = self._predict_batch_act(
                uid_mids, self.act, self.device, source_df=test_df)
            for uid, mid, true in valid_pairs:
                pred = act_preds_dict.get((uid, mid), 3.0)
                preds_act.append(pred)
                act_items.append((uid, mid, pred, true))

        # --- Regression metrics (MSE / MAE / RMSE) on the common set ---
        models = []
        if self.svd:
            models.append(("svd_baseline", preds_svd, trues))
        if preds_mlp:
            models.append(("mlp_residual", preds_mlp, trues))
        if preds_act:
            models.append(("activity_mlp", preds_act, trues))
        if preds_cf:
            models.append(("cf_userknn", preds_cf, trues))

        for name, preds, t in models:
            if len(preds) == 0 or len(t) == 0:
                continue
            p = np.array(preds)
            mse = mean_squared_error(t, p)
            self.results[name] = {
                "mse": round(mse, 4),
                "mae": round(mean_absolute_error(t, p), 4),
                "rmse": round(np.sqrt(mse), 4),
            }

        # --- Collect aligned per-sample predictions (for grouped figures) ---
        self.per_sample = {
            "svd_baseline": svd_items,
            "mlp_residual": mlp_items,
            "activity_mlp": act_items,
            "cf_userknn": cf_items,
        }

        # --- Ranking metrics: positive + negative-sampling candidate-set paradigm ---
        movie_vectors = {}
        if os.path.exists(MOVIE_VEC_PATH):
            mv_df = pd.read_csv(MOVIE_VEC_PATH)
            for _, r in mv_df.iterrows():
                movie_vectors[int(r["MovieID"])] = np.array([
                    r["Vector_Male_Dim"], r["Vector_Female_Dim"],
                    r["Vector_Age_1-34"], r["Vector_Age_35-55"], r["Vector_Age_56+"]
                ], dtype=np.float32)

        model_predictors = {}
        if self.svd:
            model_predictors["svd_baseline"] = ("svd", self.svd)
        if self.mlp:
            model_predictors["mlp_residual"] = ("mlp", self.mlp)
        if self.act:
            model_predictors["activity_mlp"] = ("act", self.act)
        if self.cf:
            model_predictors["cf_userknn"] = ("cf", self.cf)

        for name in model_predictors:
            if name in self.results:
                rank_metrics = self._compute_ranking_metrics(
                    test_df, movie_vectors, model_predictors[name], train_df)
                self.results[name].update(rank_metrics)

        return self.results

    def _get_dataset(self, for_mlp=True, source_df=None):
        """Get a cached RatingDataset.

        On first call, build from source_df (or fall back to a dummy df).
        The training group_avg is used so that test-set ratings do not leak
        into the group-average feature.
        """
        cache_key = (for_mlp, id(source_df) if source_df is not None else None)
        if cache_key not in self._ds_cache:
            df = source_df if source_df is not None else pd.DataFrame({
                "UserID": [0], "MovieID": [0], "Rating": [0.0],
                "Gender": ["M"], "Age": [25]})
            svd = self.svd if for_mlp else None
            self._ds_cache[cache_key] = RatingDataset(
                df, activity_map=self.activity_map, svd_model=svd,
                group_avg=self._train_group_avg)
        return self._ds_cache[cache_key]

    def _build_features(self, uid, mid, ds):
        mv = ds.movie_map.get(mid)
        up = ds.user_pref.get(uid)
        ag = ds.user_age_gen.get(uid)
        gn = ds.user_group.get(uid)
        if mv is None or up is None or ag is None or gn is None:
            return None
        ga = ds.group_avg.get((gn, mid), 3.0)
        feats = np.concatenate([mv, up, ag, [ga]]).astype(np.float32)
        if self.svd is not None:
            svd_feat = self.svd.get_pair_features(uid, mid)
            feats = np.concatenate([feats, svd_feat])
        return feats

    def _build_act_features(self, uid, mid, ds):
        mv = ds.movie_map.get(mid)
        up = ds.user_pref.get(uid)
        ag = ds.user_age_gen.get(uid)
        gn = ds.user_group.get(uid)
        if mv is None or up is None or ag is None or gn is None:
            return None
        ga = ds.group_avg.get((gn, mid), 3.0)
        base = np.concatenate([mv, up, ag, [ga]]).astype(np.float32)
        act = self.activity_map.get(uid, 0.5)
        return np.concatenate([base, [act]]).astype(np.float32)

    def _predict_batch_mlp(self, uid_mids, model, device, source_df=None):
        ds = self._get_dataset(for_mlp=True, source_df=source_df)
        feats = []
        valid_pairs = []
        for uid, mid in uid_mids:
            f = self._build_features(uid, mid, ds)
            if f is not None:
                feats.append(f)
                valid_pairs.append((uid, mid))
        if not feats:
            return {}
        X = torch.tensor(np.array(feats), dtype=torch.float32).to(device)
        model.eval()
        with torch.no_grad():
            residuals = model(X).cpu().tolist()
        results = {}
        for (uid, mid), res in zip(valid_pairs, residuals):
            svd_base = self.svd.predict(uid, mid)
            results[(uid, mid)] = svd_base + res
        return results

    def _predict_batch_act(self, uid_mids, model, device, source_df=None):
        ds = self._get_dataset(for_mlp=False, source_df=source_df)
        feats = []
        valid_pairs = []
        for uid, mid in uid_mids:
            f = self._build_act_features(uid, mid, ds)
            if f is not None:
                feats.append(f)
                valid_pairs.append((uid, mid))
        if not feats:
            return {}
        X = torch.tensor(np.array(feats), dtype=torch.float32).to(device)
        model.eval()
        with torch.no_grad():
            preds = model(X).cpu().tolist()
        return {(uid, mid): p for (uid, mid), p in zip(valid_pairs, preds)}

    def _predict_batch_cf(self, uid_mids, cf_model):
        """Batch CF prediction: one KNN per user + vectorized neighbor aggregation."""
        user_pairs = {}
        for uid, mid in uid_mids:
            user_pairs.setdefault(uid, []).append(mid)

        results = {}

        for uid, mids in user_pairs.items():
            if uid not in cf_model.user_idx:
                gm = cf_model.global_mean()
                for mid in mids:
                    results[(uid, mid)] = gm
                continue

            ui = cf_model.user_idx[uid]
            mu = cf_model.user_mean.get(uid, 3.0)

            dist, idx = cf_model.knn.kneighbors(cf_model.centered[ui].reshape(1, -1))
            dist, idx = dist[0], idx[0]

            mask = (idx != ui) & ((1.0 - dist) > 0)
            n_idx = idx[mask]
            n_sim = (1.0 - dist[mask])

            if len(n_idx) == 0:
                for mid in mids:
                    results[(uid, mid)] = mu
                continue

            n_means = np.array([cf_model.user_mean.get(int(cf_model.user_ids[j]), 3.0) for j in n_idx])

            for mid in mids:
                mj = cf_model.movie_idx.get(mid)
                if mj is None:
                    results[(uid, mid)] = mu
                    continue
                vals = cf_model.rating_matrix[n_idx, mj]
                ok = ~np.isnan(vals)
                if not ok.any():
                    results[(uid, mid)] = mu
                    continue
                s = n_sim[ok]
                pred = mu + (s @ (vals[ok] - n_means[ok])) / s.sum()
                results[(uid, mid)] = float(np.clip(pred, 1.0, 5.0))

        return results

    def _compute_ranking_metrics(self, test_df, movie_vectors, model_info, train_df=None,
                                  k=10, threshold=4.0, n_neg=19, seed=42):
        """Ranking metrics: positive (test high-score items) + negative-sampling candidate set.

        test_df      : test set DataFrame
        movie_vectors: {mid: np.array} for Diversity
        model_info   : (model_type, model_object) — ("svd"|"mlp"|"act"|"cf", model)
        train_df     : train set DataFrame, for the full item pool and user-rated items
        k            : Top-K
        threshold    : positive-sample threshold
        n_neg        : number of negative samples per user
        """
        model_type, model_obj = model_info

        # Full item pool
        if train_df is not None:
            all_movies = list(set(train_df["MovieID"].astype(int).unique()))
        else:
            all_movies = list(set(test_df["MovieID"].astype(int).unique()))

        # User-rated items in train set (excluded from negative sampling)
        user_train_movies = {}
        if train_df is not None:
            for uid, grp in train_df.groupby("UserID"):
                user_train_movies[int(uid)] = set(grp["MovieID"].astype(int).unique())

        # Group test set by user
        user_test = {}
        for _, row in test_df.iterrows():
            uid = int(row["UserID"])
            mid = int(row["MovieID"])
            true = row["Rating"]
            user_test.setdefault(uid, []).append((mid, true))

        rng = random.Random(seed)

        # === Phase 1: build candidate sets for all users, collect all (uid, mid) pairs ===
        user_candidates = {}
        all_pairs = []
        sampled_users = sorted(user_test.keys())[:200]
        for uid in sampled_users:
            test_items = user_test[uid]
            pos_mids = [mid for mid, t in test_items if t >= threshold]
            if not pos_mids:
                continue
            neg_pool = list(set(all_movies) - user_train_movies.get(uid, set()) - set(mid for mid, _ in test_items))
            n_sample = min(n_neg, len(neg_pool))
            neg_mids = rng.sample(neg_pool, n_sample) if n_sample > 0 else []
            candidate_mids = pos_mids + neg_mids
            user_candidates[uid] = (pos_mids, candidate_mids)
            for mid in candidate_mids:
                all_pairs.append((uid, mid))

        if not user_candidates:
            return {}

        # === Phase 2: batch-predict all (uid, mid) pairs ===
        if model_type == "mlp":
            batch_preds = self._predict_batch_mlp(all_pairs, model_obj, self.device, source_df=train_df)
        elif model_type == "act":
            batch_preds = self._predict_batch_act(all_pairs, model_obj, self.device, source_df=train_df)
        elif model_type == "svd":
            batch_preds = {(uid, mid): self.svd.predict(uid, mid) for uid, mid in all_pairs}
        elif model_type == "cf":
            batch_preds = self._predict_batch_cf(all_pairs, model_obj)
        else:
            return {}

        # === Phase 3: per-user ranking metrics ===
        precisions, recalls, f1s, ndcgs = [], [], [], []
        all_rec_movies = set()
        all_candidate_movies = set()
        user_diversities = []

        for uid, (pos_mids, candidate_mids) in user_candidates.items():
            pos_set = set(pos_mids)
            all_candidate_movies.update(candidate_mids)

            scores = {mid: batch_preds.get((uid, mid), 0.0) for mid in candidate_mids}

            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
            top_k_mids = [mid for mid, _ in ranked]

            hits = sum(1 for mid in top_k_mids if mid in pos_set)
            n_relevant = len(pos_set)

            prec = hits / k
            rec = hits / n_relevant if n_relevant > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

            dcg = 0.0
            for i, (mid, _) in enumerate(ranked):
                rel = 1 if mid in pos_set else 0
                dcg += (2 ** rel - 1) / math.log2(i + 2)

            ideal_sorted = sorted(scores.items(), key=lambda x: 1 if x[0] in pos_set else 0, reverse=True)[:k]
            idcg = 0.0
            for i, (mid, _) in enumerate(ideal_sorted):
                rel = 1 if mid in pos_set else 0
                idcg += (2 ** rel - 1) / math.log2(i + 2)

            ndcg = dcg / idcg if idcg > 0 else 0.0

            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)
            ndcgs.append(ndcg)
            all_rec_movies.update(top_k_mids)

            if len(top_k_mids) >= 2:
                vecs = [movie_vectors.get(mid) for mid in top_k_mids]
                vecs = [v for v in vecs if v is not None]
                if len(vecs) >= 2:
                    arr = np.array(vecs)
                    norms = np.linalg.norm(arr, axis=1, keepdims=True)
                    arr = arr / np.where(norms > 0, norms, 1)
                    sim = arr @ arr.T
                    n = len(arr)
                    distances = 1 - sim[np.triu_indices(n, k=1)]
                    user_diversities.append(np.mean(distances))

        coverage = len(all_rec_movies) / len(all_candidate_movies) if len(all_candidate_movies) > 0 else 0.0
        diversity = np.mean(user_diversities) if user_diversities else 0.0

        return {
            f"Precision@{k}": round(np.mean(precisions), 4) if precisions else 0.0,
            f"Recall@{k}": round(np.mean(recalls), 4) if recalls else 0.0,
            f"F1@{k}": round(np.mean(f1s), 4) if f1s else 0.0,
            f"NDCG@{k}": round(np.mean(ndcgs), 4) if ndcgs else 0.0,
            "Coverage": round(coverage, 4),
            "Diversity": round(diversity, 4),
        }

    def plot_comparison(self, save_path=None):
        if not self.results:
            return
        names = {"svd_baseline": "SVD\nBaseline", "mlp_residual": "SVD+MLP\nResidual",
                 "activity_mlp": "Activity-Weighted\nMLP", "cf_userknn": "UserCF"}
        labels, mse_v, mae_v = [], [], []
        colors = ["#f39c12", "#2ecc71", "#e74c3c", "#3498db"]
        for k, v in self.results.items():
            labels.append(names.get(k, k))
            mse_v.append(v.get("mse", 0))
            mae_v.append(v.get("mae", 0))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        for ax, vals, t in [(ax1, mse_v, "MSE"), (ax2, mae_v, "MAE")]:
            bars = ax.bar(labels, vals, color=colors[:len(labels)], edgecolor="white")
            ax.set_title(t, fontweight="bold")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{v:.3f}",
                        ha="center", fontweight="bold", fontsize=10)
        fig.suptitle("Model Comparison", fontweight="bold", fontsize=14)
        plt.tight_layout()
        sp = save_path or os.path.join(FIGURE_DIR, "comparison.png")
        fig.savefig(sp, dpi=150, bbox_inches="tight")
        plt.close()

    def plot_loss_curve(self, history, label="", filename="loss_curve.png", save_path=None):
        if not history:
            return
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(history, linewidth=1, color="#e74c3c")
        ax.set_xlabel("Batch")
        ax.set_ylabel("Loss")
        ax.set_title(f"Training Loss — {label}", fontweight="bold")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(True, alpha=0.3, linestyle="--")
        plt.tight_layout()
        sp = save_path or os.path.join(FIGURE_DIR, filename)
        fig.savefig(sp, dpi=150, bbox_inches="tight")
        plt.close()

    def plot_activity_dist(self, save_path=None):
        if not self.activity_map:
            return
        vals = list(self.activity_map.values())
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.hist(vals, bins=50, color="#2ecc71", edgecolor="white", alpha=0.8)
        ax.set_xlabel("Activity Index (normalized)")
        ax.set_ylabel("User Count")
        ax.set_title("User Activity Distribution", fontweight="bold")
        plt.tight_layout()
        sp = save_path or os.path.join(FIGURE_DIR, "activity_dist.png")
        fig.savefig(sp, dpi=150, bbox_inches="tight")
        plt.close()

    def save_results(self, path=None):
        sp = path or os.path.join(REPORT_DIR, "results.json")

        def default_conv(o):
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.floating,)):
                return float(o)
            raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")

        with open(sp, "w") as f:
            json.dump(self.results, f, indent=2, default=default_conv)

        csv_labels = {"svd_baseline": "SVD Baseline", "mlp_residual": "SVD + MLP Residual",
                      "activity_mlp": "Activity-Weighted MLP", "cf_userknn": "UserCF"}
        all_cols = ["MSE", "MAE", "RMSE", "Precision@10", "Recall@10", "F1@10",
                    "NDCG@10", "Coverage", "Diversity"]
        key_map = {"MSE": "mse", "MAE": "mae", "RMSE": "rmse",
                   "Precision@10": "Precision@10", "Recall@10": "Recall@10",
                   "F1@10": "F1@10", "NDCG@10": "NDCG@10",
                   "Coverage": "Coverage", "Diversity": "Diversity"}
        csv_rows = []
        for k, v in self.results.items():
            row = {"Model": csv_labels.get(k, k)}
            for col in all_cols:
                val = v.get(key_map[col], None)
                row[col] = val if val is not None else ""
            csv_rows.append(row)
        pd.DataFrame(csv_rows, columns=["Model"] + all_cols).to_csv(
            os.path.join(PROJECT_DIR, "metrics_results.csv"), index=False)

    # ================================================================
    # Figure 5.1 — Overall Metric Heatmap
    # ================================================================
    def plot_metric_heatmap(self, save_path=None):
        if not self.results:
            return
        model_order = ["svd_baseline", "mlp_residual", "activity_mlp", "cf_userknn"]
        model_labels = ["SVD Baseline", "SVD + MLP Residual", "Activity-Weighted MLP", "UserCF"]
        present_models = [m for m in model_order if m in self.results]
        present_labels = [model_labels[model_order.index(m)] for m in present_models]

        reg_keys = ["mse", "mae", "rmse"]
        rank_keys = ["Precision@10", "Recall@10", "F1@10", "NDCG@10", "Coverage", "Diversity"]
        reg_labels = ["MSE", "MAE", "RMSE"]
        rank_labels = ["Precision@10", "Recall@10", "F1@10", "NDCG@10", "Coverage", "Diversity"]

        reg_data = np.array([
            [self.results[m].get(k, np.nan) for k in reg_keys]
            for m in present_models
        ], dtype=float)
        rank_data = np.array([
            [self.results[m].get(k, np.nan) for k in rank_keys]
            for m in present_models
        ], dtype=float)

        # Per-column min-max normalization for color (robust to different metric scales).
        # For regression metrics, invert so that lower (better) gets a darker color.
        def col_normalize(mat, invert=False):
            norm = np.zeros_like(mat, dtype=float)
            for j in range(mat.shape[1]):
                col = mat[:, j]
                valid = ~np.isnan(col)
                if valid.sum() < 2:
                    norm[:, j] = 0.5
                    continue
                cmin, cmax = col[valid].min(), col[valid].max()
                rng = cmax - cmin
                if rng < 1e-8:
                    norm[:, j] = 0.5
                else:
                    norm[:, j] = (col - cmin) / rng
                    if invert:
                        norm[:, j] = 1.0 - norm[:, j]
                norm[~valid, j] = np.nan
            return norm

        reg_norm = col_normalize(reg_data, invert=True)
        rank_norm = col_normalize(rank_data, invert=False)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5),
                                        gridspec_kw={"width_ratios": [len(reg_keys), len(rank_keys)]})

        cmap = sns.color_palette("YlGn", as_cmap=True)
        cmap.set_bad(color="#eeeeee")

        sns.heatmap(reg_norm, annot=reg_data, fmt=".4f", cmap=cmap, linewidths=0.5,
                    xticklabels=reg_labels, yticklabels=present_labels, ax=ax1,
                    cbar=False, vmin=0, vmax=1)
        ax1.set_title("Regression Metrics (Lower is Better)", fontweight="bold", fontsize=12, pad=12)
        ax1.tick_params(axis="x", rotation=0)

        sns.heatmap(rank_norm, annot=rank_data, fmt=".4f", cmap=cmap, linewidths=0.5,
                    xticklabels=rank_labels, yticklabels=present_labels, ax=ax2,
                    cbar=True, cbar_kws={"shrink": 0.8}, vmin=0, vmax=1)
        ax2.set_title("Ranking Metrics (Higher is Better)", fontweight="bold", fontsize=12, pad=12)
        ax2.tick_params(axis="x", rotation=0)
        ax2.set_yticks([])

        fig.suptitle("Figure 5.1 — Overall Metric Heatmap", fontweight="bold", fontsize=14, y=1.02)
        plt.tight_layout()
        sp = save_path or os.path.join(FIGURE_DIR, "figure_5_1_heatmap.png")
        fig.savefig(sp, dpi=150, bbox_inches="tight")
        plt.close()

    # ================================================================
    # Figure 5.2 — Prediction Error Distribution (2x2 grid)
    # ================================================================
    def plot_error_distribution(self, save_path=None):
        model_keys = ["svd_baseline", "mlp_residual", "activity_mlp", "cf_userknn"]
        model_titles = ["SVD Baseline", "SVD + MLP Residual", "Activity-Weighted MLP", "UserCF"]
        colors = ["#f39c12", "#2ecc71", "#e74c3c", "#3498db"]
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes_flat = axes.flatten()
        for i, (key, title) in enumerate(zip(model_keys, model_titles)):
            ax = axes_flat[i]
            items = self.per_sample.get(key, [])
            if not items:
                ax.set_title(title, fontweight="bold")
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
                continue
            errors = np.array([p - t for _, _, p, t in items])
            rmse = np.sqrt(np.mean(errors ** 2))
            mae = np.mean(np.abs(errors))
            within_mae = np.mean(np.abs(errors) <= mae) * 100
            ax.hist(errors, bins=50, color=colors[i], edgecolor="white", alpha=0.85)
            ax.axvline(0, color="gray", linestyle="--", linewidth=1.2)
            ax.axvspan(-mae, mae, alpha=0.12, color="#2ecc71")
            ax.set_title(title, fontweight="bold", fontsize=12)
            ax.set_xlabel("Prediction Error")
            ax.set_ylabel("Frequency")
            textstr = f"RMSE: {rmse:.4f}\nMAE: {mae:.4f}\n±MAE: {within_mae:.0f}%"
            props = dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.9)
            ax.text(0.97, 0.95, textstr, transform=ax.transAxes, fontsize=9,
                    verticalalignment="top", horizontalalignment="right", bbox=props)
        fig.suptitle("Figure 5.2 — Prediction Error Distribution by Model",
                     fontweight="bold", fontsize=14)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        sp = save_path or os.path.join(FIGURE_DIR, "figure_5_2_error_dist.png")
        fig.savefig(sp, dpi=150, bbox_inches="tight")
        plt.close()

    # ================================================================
    # Figure 5.3 — Cold-Start vs Warm-User Performance (MAE)
    # ================================================================
    def plot_cold_warm_performance(self, train_df, save_path=None):
        user_counts = train_df.groupby("UserID").size().to_dict()
        model_keys = ["svd_baseline", "mlp_residual", "activity_mlp", "cf_userknn"]
        model_labels = ["SVD Baseline", "SVD + MLP Residual", "Activity-Weighted MLP", "UserCF"]
        colors = ["#b0b0b0", "#4a90d9", "#e8836b", "#d4a843"]
        groups = {
            "Cold\n(<=20 ratings)": (0, 20),
            "Medium\n(21-100 ratings)": (21, 100),
            "Warm\n(>100 ratings)": (101, 99999),
        }
        group_mae = {g: {} for g in groups}
        for key in model_keys:
            items = self.per_sample.get(key, [])
            for gname, (lo, hi) in groups.items():
                errs = []
                for uid, mid, pred, true in items:
                    uc = user_counts.get(uid, 0)
                    if lo <= uc <= hi:
                        errs.append(abs(pred - true))
                group_mae[gname][key] = np.mean(errs) if errs else np.nan
        n_groups = len(groups)
        n_models = len(model_keys)
        x = np.arange(n_groups)
        width = 0.18
        fig, ax = plt.subplots(figsize=(12, 6))
        for j, (key, label, color) in enumerate(zip(model_keys, model_labels, colors)):
            vals = [group_mae[g].get(key, 0) for g in groups]
            offset = (j - n_models / 2 + 0.5) * width
            bars = ax.bar(x + offset, vals, width, label=label, color=color, edgecolor="white")
            for b, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
                            f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(list(groups.keys()), fontsize=11)
        ax.set_ylabel("MAE", fontsize=12)
        ax.set_title("Figure 5.3 — Cold-Start vs Warm-User Performance (MAE by Activity Group)",
                     fontweight="bold", fontsize=13)
        ax.legend(loc="upper right", fontsize=10)
        all_vals = [v for g in group_mae.values() for v in g.values() if not np.isnan(v)]
        if all_vals:
            ax.set_ylim(0, max(all_vals) * 1.25)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        plt.tight_layout()
        sp = save_path or os.path.join(FIGURE_DIR, "figure_5_3_cold_warm.png")
        fig.savefig(sp, dpi=150, bbox_inches="tight")
        plt.close()

    # ================================================================
    # Figure 5.4 — Long-tail Item Performance (RMSE)
    # ================================================================
    def plot_longtail_performance(self, train_df, save_path=None):
        item_counts = train_df.groupby("MovieID").size()
        total = len(item_counts)
        sorted_items = item_counts.sort_values(ascending=False)
        head_n = int(total * 0.20)
        mid_n = int(total * 0.30)
        head_set = set(sorted_items.index[:head_n])
        mid_set = set(sorted_items.index[head_n:head_n + mid_n])
        tail_set = set(sorted_items.index[head_n + mid_n:])
        model_keys = ["svd_baseline", "mlp_residual", "activity_mlp", "cf_userknn"]
        model_labels = ["SVD Baseline", "SVD+MLP Residual", "Activity-Weighted MLP", "UserCF"]
        colors = ["#b0b0b0", "#4a90d9", "#e8836b", "#d4a843"]
        groups = {
            "Tail Items\n(low popularity)": tail_set,
            "Mid Items\n(medium popularity)": mid_set,
            "Head Items\n(high popularity)": head_set,
        }
        group_rmse = {g: {} for g in groups}
        for key in model_keys:
            items = self.per_sample.get(key, [])
            for gname, item_set in groups.items():
                sq_errs = []
                for uid, mid, pred, true in items:
                    if mid in item_set:
                        sq_errs.append((pred - true) ** 2)
                group_rmse[gname][key] = np.sqrt(np.mean(sq_errs)) if sq_errs else np.nan
        n_groups = len(groups)
        n_models = len(model_keys)
        x = np.arange(n_groups)
        width = 0.18
        fig, ax = plt.subplots(figsize=(12, 6))
        for j, (key, label, color) in enumerate(zip(model_keys, model_labels, colors)):
            vals = [group_rmse[g].get(key, 0) for g in groups]
            offset = (j - n_models / 2 + 0.5) * width
            bars = ax.bar(x + offset, vals, width, label=label, color=color, edgecolor="white")
            for b, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
                            f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(list(groups.keys()), fontsize=11)
        ax.set_ylabel("RMSE", fontsize=12)
        ax.set_title("Figure 5.4 — Long-tail Item Performance (RMSE by Popularity)",
                     fontweight="bold", fontsize=13)
        ax.legend(loc="upper right", fontsize=10)
        all_vals = [v for g in group_rmse.values() for v in g.values() if not np.isnan(v)]
        if all_vals:
            ax.set_ylim(0, max(all_vals) * 1.2)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        plt.tight_layout()
        sp = save_path or os.path.join(FIGURE_DIR, "figure_5_4_longtail.png")
        fig.savefig(sp, dpi=150, bbox_inches="tight")
        plt.close()
