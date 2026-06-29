"""
Collaborative filtering baseline (UserCF).
"""

import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from config import CF_K, CF_MIN_COMMON, RANDOM_SEED


class UserCF:
    def __init__(self, k=None, min_common=None):
        self.k = k or CF_K
        self.min_common = min_common or CF_MIN_COMMON
        self.user_mean = None
        self.rating_matrix = None
        self.user_ids = None
        self.movie_ids = None
        self.user_idx = {}
        self.movie_idx = {}
        self.knn = None

    def fit(self, df, verbose=True):
        if verbose:
            print("[CF] Building rating matrix...")
        pivot = df.pivot_table(index="UserID", columns="MovieID", values="Rating")
        self.user_ids = pivot.index.values
        self.movie_ids = pivot.columns.values
        self.rating_matrix = pivot.values
        self.user_mean = {int(uid): np.nanmean(self.rating_matrix[i])
                          for i, uid in enumerate(self.user_ids)}
        self.user_idx = {int(uid): i for i, uid in enumerate(self.user_ids)}
        self.movie_idx = {int(mid): j for j, mid in enumerate(self.movie_ids)}

        # Center + fill NaN
        centered = self.rating_matrix.copy()
        for i in range(len(self.user_ids)):
            row = centered[i]
            mask = ~np.isnan(row)
            centered[i, mask] = row[mask] - self.user_mean.get(int(self.user_ids[i]), 3.0)
            centered[i, ~mask] = 0.0

        self.knn = NearestNeighbors(n_neighbors=min(self.k + 1, len(self.user_ids)),
                                     metric="cosine", n_jobs=-1)
        self.knn.fit(centered)
        self.centered = centered
        if verbose:
            print(f"[CF] Ready: {len(self.user_ids)} users, {len(self.movie_ids)} movies")

    def predict(self, user_id, movie_id):
        uid, mid = int(user_id), int(movie_id)
        if uid not in self.user_idx or mid not in self.movie_idx:
            return self.global_mean() if hasattr(self, 'global_mean') else 3.0
        ui, mj = self.user_idx[uid], self.movie_idx[mid]
        mu = self.user_mean.get(uid, 3.0)

        dist, idx = self.knn.kneighbors(self.centered[ui].reshape(1, -1))
        numer, denom = 0.0, 0.0
        for d, j in zip(dist[0], idx[0]):
            if j == ui:
                continue
            sim = 1.0 - d
            if sim <= 0:
                continue
            val = self.rating_matrix[j, mj]
            if np.isnan(val):
                continue
            numer += sim * (val - self.user_mean.get(int(self.user_ids[j]), 3.0))
            denom += abs(sim)
        pred = mu + numer / denom if denom > 0 else mu
        return np.clip(pred, 1.0, 5.0)

    def global_mean(self):
        return np.nanmean(self.rating_matrix)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"k": self.k, "min_common": self.min_common,
                         "user_mean": self.user_mean, "rating_matrix": self.rating_matrix,
                         "user_ids": self.user_ids, "movie_ids": self.movie_ids,
                         "user_idx": self.user_idx, "movie_idx": self.movie_idx,
                         "centered": self.centered}, f)

    def load(self, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        for k, v in d.items():
            setattr(self, k, v)
        self.knn = NearestNeighbors(n_neighbors=min(self.k + 1, len(self.user_ids)),
                                     metric="cosine", n_jobs=-1)
        self.knn.fit(self.centered)
