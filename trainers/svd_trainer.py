"""
SVD trainer.
"""

import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from config import SVD_EPOCHS, SVD_PATH


def train_svd(df, verbose=True):
    from models.svd_model import SVDModel
    n_users = df["UserID"].nunique()
    n_movies = df["MovieID"].nunique()

    if verbose:
        print(f"\n[Stage 1] SVD: {n_users} users, {n_movies} movies, epochs={SVD_EPOCHS}")

    t0 = time.time()
    model = SVDModel(n_users, n_movies)
    model.fit(df, epochs=SVD_EPOCHS, verbose=verbose)
    model.save(SVD_PATH)

    if verbose:
        print(f"  SVD done in {time.time()-t0:.0f}s, saved to {SVD_PATH}")
    return model
