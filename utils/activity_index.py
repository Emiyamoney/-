"""
Activity index computation (used as an MLP input feature, not for loss weighting).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import numpy as np
from config import WEIGHT_SCALE


def compute_activity_index(data_path: str) -> dict:
    """Per-user rating count -> log2(1+n/scale) normalized to [0, 1]."""
    df = pd.read_csv(data_path)
    counts = df.groupby("UserID").size()
    index_vals = np.log2(1.0 + counts.values / WEIGHT_SCALE)
    index_vals = index_vals / index_vals.max()  # normalize to [0, 1]
    return {int(uid): float(v) for uid, v in zip(counts.index, index_vals)}
