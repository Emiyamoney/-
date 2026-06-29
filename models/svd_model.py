"""
SVD bias model: r_ui ~ mu + b_u + b_i + p_u . q_i
"""

import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from config import SVD_FACTORS, SVD_LR, SVD_REG, RANDOM_SEED


class SVDModel:
    def __init__(self, n_users, n_movies, k=None, lr=None, reg=None):
        self.k = k or SVD_FACTORS
        self.lr = lr or SVD_LR
        self.reg = reg or SVD_REG
        self.global_mean = 3.0

        rng = np.random.RandomState(RANDOM_SEED)
        self.bu = np.zeros(n_users)
        self.bi = np.zeros(n_movies)
        self.P = rng.normal(0, 0.1, (n_users, self.k))
        self.Q = rng.normal(0, 0.1, (n_movies, self.k))

        self.user_idx = {}
        self.movie_idx = {}

    def fit(self, df, epochs=5, verbose=True):
        """Train SVD via SGD."""
        data = df[["UserID", "MovieID", "Rating"]].copy()
        data["UserID"] = data["UserID"].astype(int)
        data["MovieID"] = data["MovieID"].astype(int)

        users = sorted(data["UserID"].unique())
        movies = sorted(data["MovieID"].unique())
        self.user_idx = {u: i for i, u in enumerate(users)}
        self.movie_idx = {m: j for j, m in enumerate(movies)}
        self.global_mean = data["Rating"].mean()

        rows = [(self.user_idx[int(r.UserID)], self.movie_idx[int(r.MovieID)], r.Rating)
                for r in data.itertuples()]

        for epoch in range(epochs):
            np.random.shuffle(rows)
            total_loss = 0.0
            for u, i, r in rows:
                pred = (self.global_mean + self.bu[u] + self.bi[i] +
                        np.dot(self.P[u], self.Q[i]))
                err = r - pred
                total_loss += err * err

                self.bu[u] += self.lr * (err - self.reg * self.bu[u])
                self.bi[i] += self.lr * (err - self.reg * self.bi[i])
                pu = self.P[u].copy()
                self.P[u] += self.lr * (err * self.Q[i] - self.reg * self.P[u])
                self.Q[i] += self.lr * (err * pu - self.reg * self.Q[i])

            if verbose:
                print(f"  SVD Epoch {epoch+1}/{epochs}: loss={total_loss/len(rows):.4f}")

    def predict(self, user_id, movie_id):
        u = self.user_idx.get(int(user_id))
        i = self.movie_idx.get(int(movie_id))
        if u is None or i is None:
            return self.global_mean
        return self.global_mean + self.bu[u] + self.bi[i] + np.dot(self.P[u], self.Q[i])

    def get_user_vector(self, user_id):
        u = self.user_idx.get(int(user_id))
        return self.P[u].astype(np.float32) if u is not None else np.zeros(self.k, dtype=np.float32)

    def get_movie_vector(self, movie_id):
        i = self.movie_idx.get(int(movie_id))
        return self.Q[i].astype(np.float32) if i is not None else np.zeros(self.k, dtype=np.float32)

    def get_pair_features(self, user_id, movie_id):
        return np.concatenate([self.get_user_vector(user_id), self.get_movie_vector(movie_id)])

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
