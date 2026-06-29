import sys
import os
import pickle
import numpy as np
import pandas as pd
import torch
import json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)


class ModelService:
    def __init__(self):
        self.svd_model = None
        self.mlp_model = None
        self.activity_mlp_model = None
        self.cf_model = None
        self.movies_df = None
        self.movie_vectors = {}
        self.user_preferences = {}
        self.activity_map = {}
        self.ratings_df = None
        self.device = torch.device("cpu")
        self._loaded = False

    def load_all(self):
        if self._loaded:
            return
        self._load_data()
        self._load_svd()
        self._load_mlp()
        self._load_activity_mlp()
        self._load_cf()
        self._loaded = True
        print("[ModelService] All models loaded.")

    def _load_data(self):
        data_path = os.path.join(PROJECT_ROOT, "training set", "training_total.csv")
        self.ratings_df = pd.read_csv(data_path)
        self.movies_df = self.ratings_df[["MovieID", "Title", "Genres"]].drop_duplicates().reset_index(drop=True)

        mv_path = os.path.join(PROJECT_ROOT, "training set", "movie_audience_vector_net_attitude.csv")
        mv_df = pd.read_csv(mv_path)
        for _, r in mv_df.iterrows():
            self.movie_vectors[int(r["MovieID"])] = np.array(
                [r["Vector_Male_Dim"], r["Vector_Female_Dim"],
                 r["Vector_Age_1-34"], r["Vector_Age_35-55"], r["Vector_Age_56+"]],
                dtype=np.float32
            )

        self._movie_id_list = np.array(list(self.movie_vectors.keys()))
        self._movie_vec_matrix = np.array(list(self.movie_vectors.values()), dtype=np.float32)
        self._movie_id_to_idx = {int(mid): i for i, mid in enumerate(self._movie_id_list)}

        uv_path = os.path.join(PROJECT_ROOT, "training set", "training_user_genre_preference.csv")
        uv_df = pd.read_csv(uv_path)
        for _, r in uv_df.iterrows():
            self.user_preferences[int(r["UserID"])] = r.drop("UserID").values.astype(np.float32)

        self._user_id_list = np.array(list(self.user_preferences.keys()))
        self._user_pref_matrix = np.array(list(self.user_preferences.values()), dtype=np.float32)
        self._user_id_to_idx = {int(uid): i for i, uid in enumerate(self._user_id_list)}

        user_counts = self.ratings_df.groupby("UserID").size()
        index_vals = np.log2(1.0 + user_counts.values / 20.0)
        index_vals = index_vals / index_vals.max()
        self.activity_map = {int(uid): float(v) for uid, v in zip(user_counts.index, index_vals)}

        self.user_demographics = {}
        for uid, grp in self.ratings_df.groupby("UserID"):
            age = grp["Age"].iloc[0]
            av = [1, 0, 0] if age <= 34 else ([0, 1, 0] if age <= 55 else [0, 0, 1])
            gv = [1, 0] if grp["Gender"].iloc[0] == "M" else [0, 1]
            self.user_demographics[int(uid)] = np.array(gv + av, dtype=np.float32)

        print(f"[Data] Loaded {len(self.ratings_df)} ratings, {len(self.movies_df)} movies, "
              f"{len(self.user_preferences)} users")

    def _load_svd(self):
        path = os.path.join(PROJECT_ROOT, "checkpoints", "svd_model.pkl")
        with open(path, "rb") as f:
            self.svd_model = pickle.load(f)
        print("[SVD] Model loaded.")

    def _load_mlp(self):
        from models.mlp_model import ResidualMLP
        path = os.path.join(PROJECT_ROOT, "checkpoints", "mlp_residual.pth")
        self.mlp_model = ResidualMLP(input_dim=129).to(self.device)
        self.mlp_model.load_state_dict(torch.load(path, map_location=self.device))
        self.mlp_model.eval()
        print("[MLP] Residual model loaded.")

    def _load_activity_mlp(self):
        from models.mlp_model import ResidualMLP
        path = os.path.join(PROJECT_ROOT, "checkpoints", "activity_mlp.pth")
        self.activity_mlp_model = ResidualMLP(input_dim=30).to(self.device)
        self.activity_mlp_model.load_state_dict(torch.load(path, map_location=self.device))
        self.activity_mlp_model.eval()
        print("[Activity MLP] Model loaded.")

    def _load_cf(self):
        path = os.path.join(PROJECT_ROOT, "checkpoints", "cf_model.pkl")
        with open(path, "rb") as f:
            data = pickle.load(f)
        from models.cf_model import UserCF
        self.cf_model = UserCF(k=data["k"], min_common=data["min_common"])
        for k, v in data.items():
            setattr(self.cf_model, k, v)
        from sklearn.neighbors import NearestNeighbors
        self.cf_model.knn = NearestNeighbors(
            n_neighbors=min(self.cf_model.k + 1, len(self.cf_model.user_ids)),
            metric="cosine", n_jobs=-1
        )
        self.cf_model.knn.fit(self.cf_model.centered)
        print("[CF] Model loaded.")

    def predict_rating(self, user_id: int, movie_id: int, model_type: str = "auto") -> dict:
        svd_pred = self.svd_model.predict(user_id, movie_id)

        mlp_pred = None
        if self.mlp_model and self.svd_model:
            mv = self.movie_vectors.get(movie_id)
            up = self.user_preferences.get(user_id)
            ag = self.user_demographics.get(user_id)
            if mv is not None and up is not None and ag is not None:
                base_feats = np.concatenate([mv, up, ag, [3.0]]).astype(np.float32)
                svd_feats = self.svd_model.get_pair_features(user_id, movie_id)
                feats = np.concatenate([base_feats, svd_feats])
                x = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    residual = self.mlp_model(x).item()
                mlp_pred = svd_pred + residual

        act_pred = None
        if self.activity_mlp_model:
            mv = self.movie_vectors.get(movie_id)
            up = self.user_preferences.get(user_id)
            ag = self.user_demographics.get(user_id)
            if mv is not None and up is not None and ag is not None:
                act = self.activity_map.get(user_id, 0.5)
                feats = np.concatenate([mv, up, ag, [3.0], [act]]).astype(np.float32)
                x = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    act_pred = self.activity_mlp_model(x).item()

        cf_pred = self.cf_model.predict(user_id, movie_id) if self.cf_model else None

        results = {
            "svd_baseline": round(float(svd_pred), 4),
            "mlp_residual": round(float(mlp_pred), 4) if mlp_pred is not None else None,
            "activity_mlp": round(float(act_pred), 4) if act_pred is not None else None,
            "cf_userknn": round(float(cf_pred), 4) if cf_pred is not None else None,
        }
        return results

    def _batch_svd_predict(self, user_id: int, movie_ids: np.ndarray) -> np.ndarray:
        u = self.svd_model.user_idx.get(int(user_id))
        if u is None:
            return np.full(len(movie_ids), self.svd_model.global_mean)
        bu = self.svd_model.bu[u]
        pu = self.svd_model.P[u]
        movie_indices = np.array([self.svd_model.movie_idx.get(int(mid), -1) for mid in movie_ids])
        valid = movie_indices >= 0
        preds = np.full(len(movie_ids), self.svd_model.global_mean + bu)
        if valid.any():
            valid_indices = movie_indices[valid]
            preds[valid] = self.svd_model.global_mean + bu + self.svd_model.bi[valid_indices] + self.svd_model.Q[valid_indices] @ pu
        return preds

    def _batch_mlp_predict(self, user_id: int, movie_ids: np.ndarray) -> np.ndarray:
        up = self.user_preferences.get(user_id)
        ag = self.user_demographics.get(user_id)
        if up is None or ag is None or self.mlp_model is None:
            return None
        svd_u = self.svd_model.user_idx.get(int(user_id))
        movie_idx_arr = np.array([self._movie_id_to_idx.get(int(mid), -1) for mid in movie_ids])
        svd_m_arr = np.array([self.svd_model.movie_idx.get(int(mid), -1) for mid in movie_ids])
        valid = (movie_idx_arr >= 0) & (svd_m_arr >= 0)
        if not valid.any():
            return None
        n = int(valid.sum())
        valid_mv_idx = movie_idx_arr[valid]
        valid_svd_idx = svd_m_arr[valid]
        mv_arr = self._movie_vec_matrix[valid_mv_idx]
        up_tiled = np.tile(up, (n, 1))
        ag_tiled = np.tile(ag, (n, 1))
        group_avg = np.full((n, 1), 3.0)
        base_feats = np.hstack([mv_arr, up_tiled, ag_tiled, group_avg]).astype(np.float32)
        if svd_u is not None:
            u_vec = self.svd_model.P[svd_u]
        else:
            u_vec = np.zeros(self.svd_model.k, dtype=np.float32)
        m_vecs = self.svd_model.Q[valid_svd_idx]
        svd_feats = np.hstack([np.tile(u_vec, (n, 1)), m_vecs])
        X = torch.tensor(np.hstack([base_feats, svd_feats]), dtype=torch.float32).to(self.device)
        self.mlp_model.eval()
        with torch.no_grad():
            residuals = self.mlp_model(X).cpu().numpy()
        svd_preds = self._batch_svd_predict(user_id, movie_ids)
        result = np.full(len(movie_ids), np.nan)
        valid_indices = np.where(valid)[0]
        for vi, res in zip(valid_indices, residuals):
            result[vi] = svd_preds[vi] + res
        return result

    def _batch_act_predict(self, user_id: int, movie_ids: np.ndarray) -> np.ndarray:
        up = self.user_preferences.get(user_id)
        ag = self.user_demographics.get(user_id)
        if up is None or ag is None or self.activity_mlp_model is None:
            return None
        act = self.activity_map.get(user_id, 0.5)
        movie_idx_arr = np.array([self._movie_id_to_idx.get(int(mid), -1) for mid in movie_ids])
        valid = movie_idx_arr >= 0
        if not valid.any():
            return None
        n = int(valid.sum())
        valid_mv_idx = movie_idx_arr[valid]
        mv_arr = self._movie_vec_matrix[valid_mv_idx]
        up_tiled = np.tile(up, (n, 1))
        ag_tiled = np.tile(ag, (n, 1))
        group_avg = np.full((n, 1), 3.0)
        act_col = np.full((n, 1), act)
        feats = np.hstack([mv_arr, up_tiled, ag_tiled, group_avg, act_col]).astype(np.float32)
        X = torch.tensor(feats, dtype=torch.float32).to(self.device)
        self.activity_mlp_model.eval()
        with torch.no_grad():
            preds = self.activity_mlp_model(X).cpu().numpy()
        result = np.full(len(movie_ids), np.nan)
        valid_indices = np.where(valid)[0]
        for vi, p in zip(valid_indices, preds):
            result[vi] = p
        return result

    def get_recommendations(self, user_id: int, model_type: str = "auto", top_k: int = 10,
                            preferred_genres: list = None) -> list:
        user_data = self.ratings_df[self.ratings_df["UserID"] == user_id]
        rated_movies = set(user_data["MovieID"].astype(int).unique()) if not user_data.empty else set()

        movie_popularity = self.ratings_df.groupby("MovieID").size()
        popular_movies = set(movie_popularity.nlargest(500).index.astype(int))

        candidate_movies = self.movies_df[
            (~self.movies_df["MovieID"].isin(rated_movies)) &
            (self.movies_df["MovieID"].isin(popular_movies))
        ]
        if preferred_genres:
            genre_mask = candidate_movies["Genres"].apply(
                lambda g: any(genre.lower() in g.lower() for genre in preferred_genres)
            )
            genre_movies = candidate_movies[genre_mask]
            if len(genre_movies) >= top_k * 2:
                candidate_movies = genre_movies

        movie_ids = candidate_movies["MovieID"].values.astype(int)
        if len(movie_ids) == 0:
            return []

        svd_preds = self._batch_svd_predict(user_id, movie_ids)
        mlp_preds = self._batch_mlp_predict(user_id, movie_ids)
        act_preds = self._batch_act_predict(user_id, movie_ids)

        if model_type == "svd":
            scores = svd_preds
        elif model_type == "mlp":
            scores = np.where(mlp_preds is not None, mlp_preds, svd_preds)
        elif model_type == "activity":
            scores = np.where(act_preds is not None, act_preds, svd_preds)
        else:
            scores = np.where(mlp_preds is not None, mlp_preds, svd_preds)

        top_indices = np.argsort(-scores)[:top_k]

        results = []
        movie_lookup = {int(row["MovieID"]): row for _, row in candidate_movies.iterrows()}
        for idx in top_indices:
            mid = int(movie_ids[idx])
            row = movie_lookup.get(mid)
            if row is None:
                continue
            results.append({
                "movie_id": mid,
                "title": row["Title"],
                "genres": row["Genres"],
                "predicted_rating": round(float(scores[idx]), 4),
                "model_used": model_type,
                "svd_pred": round(float(svd_preds[idx]), 4),
                "mlp_pred": round(float(mlp_preds[idx]), 4) if mlp_preds is not None and not np.isnan(mlp_preds[idx]) else None,
                "act_pred": round(float(act_preds[idx]), 4) if act_preds is not None and not np.isnan(act_preds[idx]) else None,
                "cf_pred": None,
            })
        return results

    def search_movies(self, query: str = "", genre: str = "", limit: int = 20) -> list:
        df = self.movies_df.copy()
        if query:
            df = df[df["Title"].str.contains(query, case=False, na=False)]
        if genre:
            df = df[df["Genres"].str.contains(genre, case=False, na=False)]
        return df.head(limit).to_dict("records")

    def get_all_users(self) -> list:
        users = self.ratings_df.groupby("UserID").agg(
            rating_count=("Rating", "count"),
            avg_rating=("Rating", "mean"),
            gender=("Gender", "first"),
            age=("Age", "first"),
        ).reset_index()
        return users.to_dict("records")

    def get_all_movies(self, limit: int = 100) -> list:
        return self.movies_df.head(limit).to_dict("records")

    def get_user_profile(self, user_id: int) -> dict:
        user_data = self.ratings_df[self.ratings_df["UserID"] == user_id]
        if user_data.empty:
            return None
        return {
            "user_id": user_id,
            "gender": user_data["Gender"].iloc[0],
            "age": int(user_data["Age"].iloc[0]),
            "rating_count": len(user_data),
            "avg_rating": round(float(user_data["Rating"].mean()), 2),
            "activity_index": round(self.activity_map.get(user_id, 0.0), 4),
        }


model_service = ModelService()
