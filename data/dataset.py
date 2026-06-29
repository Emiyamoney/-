"""
Feature engineering Dataset — builds MLP input features.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from config import *


class RatingDataset(Dataset):
    """Builds (features, target) pairs for MLP training.

    The group-average feature is computed from the training set only. When a
    pre-computed ``group_avg`` dict is supplied (evaluation mode), it is used
    directly so that test-set ratings never leak into the input features.
    """

    def __init__(self, df, activity_map=None, svd_model=None, group_avg=None):
        self.df = df.reset_index(drop=True)
        self.activity_map = activity_map or {}
        self.svd = svd_model

        # ---- Build lookup indices ----
        mv = pd.read_csv(MOVIE_VEC_PATH)
        self.movie_map = {}
        for _, r in mv.iterrows():
            self.movie_map[int(r["MovieID"])] = np.array(
                [r["Vector_Male_Dim"], r["Vector_Female_Dim"],
                 r["Vector_Age_1-34"], r["Vector_Age_35-55"], r["Vector_Age_56+"]],
                dtype=np.float32)

        uv = pd.read_csv(USER_VEC_PATH)
        self.user_pref = {}
        for _, r in uv.iterrows():
            self.user_pref[int(r["UserID"])] = r.drop("UserID").values.astype(np.float32)

        self.user_age_gen = {}
        for uid, grp in df.groupby("UserID"):
            age = grp["Age"].iloc[0]
            av = [1, 0, 0] if age <= 34 else ([0, 1, 0] if age <= 55 else [0, 0, 1])
            gv = [1, 0] if grp["Gender"].iloc[0] == "M" else [0, 1]
            self.user_age_gen[int(uid)] = np.array(gv + av, dtype=np.float32)

        self.user_group = {}
        has_groups = False
        for gpath in GROUP_FILE_PATHS:
            if os.path.exists(gpath):
                has_groups = True
                gdf = pd.read_csv(gpath)
                for uid in gdf["user_id"]:
                    self.user_group[int(uid)] = gpath

        if not has_groups:
            default_group = "default_group"
            for uid in df["UserID"].unique():
                self.user_group[int(uid)] = default_group

        # ---- Group-average rating per (group, movie) ----
        # Use the supplied group_avg (from training data) if available to avoid
        # test-set leakage; otherwise compute from df (training mode).
        if group_avg is not None:
            self.group_avg = group_avg
        else:
            self.group_avg = {}
            for gpath in GROUP_FILE_PATHS:
                if os.path.exists(gpath):
                    gdf = pd.read_csv(gpath)
                    gids = set(gdf["user_id"])
                    gr = df[df["UserID"].isin(gids)]
                    for mid, avg in gr.groupby("MovieID")["Rating"].mean().items():
                        self.group_avg[(gpath, int(mid))] = float(avg)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        uid, mid = int(row["UserID"]), int(row["MovieID"])
        rating = float(row["Rating"])

        mv = self.movie_map.get(mid)
        up = self.user_pref.get(uid)
        ag = self.user_age_gen.get(uid)
        gn = self.user_group.get(uid)
        if mv is None or up is None or ag is None or gn is None:
            return None

        ga = self.group_avg.get((gn, mid), 3.0)

        # Main model features: movie(5) + user preference(18) + demographics(5) + group avg(1) = 29
        feats = np.concatenate([mv, up, ag, [ga]]).astype(np.float32)

        if self.svd is not None:
            svd_feat = self.svd.get_pair_features(uid, mid)
            feats = np.concatenate([feats, svd_feat])
            svd_base = self.svd.predict(uid, mid)
            return torch.tensor(feats), torch.tensor(rating, dtype=torch.float32), torch.tensor(svd_base, dtype=torch.float32)

        # Without SVD: used by the activity-weighted model, returns (feat + act, rating, weight)
        act = self.activity_map.get(uid, 0.5)
        feats = np.concatenate([feats, [act]]).astype(np.float32)
        weight = self.activity_map.get(uid, 1.0)
        return torch.tensor(feats), torch.tensor(rating, dtype=torch.float32), torch.tensor(weight, dtype=torch.float32)


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return torch.empty(0), torch.empty(0)
    if len(batch[0]) == 2:
        x, y = zip(*batch)
        return torch.stack(x), torch.stack(y)
    x, y, svd = zip(*batch)
    return torch.stack(x), torch.stack(y), torch.tensor(svd, dtype=torch.float32)
