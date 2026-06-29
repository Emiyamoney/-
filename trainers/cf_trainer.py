"""
CF trainer.
"""

import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CF_PATH


def train_cf(df, verbose=True):
    from models.cf_model import UserCF

    if verbose:
        print(f"\n[Model B] UserCF training...")

    t0 = time.time()
    model = UserCF()
    model.fit(df, verbose=verbose)
    model.save(CF_PATH)

    if verbose:
        print(f"  CF done in {time.time()-t0:.0f}s, saved to {CF_PATH}")
    return model
