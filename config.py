"""
============================================================
Movie Rating Prediction System — Global Configuration
============================================================
"""

import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# Training mode
# ============================================================
QUICK_RUN: bool = False           # True = 5000-sample quick run, False = full 670k
QUICK_SAMPLES: int = 5000
EPOCHS: int = 3                   # MLP training epochs
BATCH_SIZE: int = 2048            # large batch for stable gradients
LEARNING_RATE: float = 0.005
RANDOM_SEED: int = 42

# ============================================================
# Model A: SVD-bias + MLP residual
# ============================================================
SVD_FACTORS: int = 50             # latent factor dimension
SVD_LR: float = 0.01              # SVD learning rate
SVD_REG: float = 0.02             # SVD regularization
SVD_EPOCHS: int = 5               # SVD training epochs

MLP_HIDDEN_1: int = 128
MLP_HIDDEN_2: int = 64
MLP_DROPOUT: float = 0.3

# Activity index as a feature (not used for loss weighting)
USE_ACTIVITY_FEATURE: bool = True
WEIGHT_SCALE: float = 20.0

# ============================================================
# Model B: Collaborative filtering
# ============================================================
CF_K: int = 30
CF_MIN_COMMON: int = 5

# ============================================================
# KMeans clustering
# ============================================================
N_CLUSTERS: int = 5

# ============================================================
# Data paths
# ============================================================
DATA_PATH: str = r"training set\training_total.csv"
MOVIE_VEC_PATH: str = r"training set\movie_audience_vector_net_attitude.csv"
USER_VEC_PATH: str = r"training set\training_user_genre_preference.csv"
TEST_DATA_PATH: str = r"test set\test_total.csv"
TEST_USER_VEC_PATH: str = r"test set\test_user_genre_preference.csv"

GROUP_FILE_PATHS: list = [
    r"group_0_data.csv", r"group_1_data.csv",
    r"group_2_data.csv", r"group_3_data.csv", r"group_4_data.csv",
]
TEST_GROUP_FILE_PATHS: list = [
    r"group_0_test.csv", r"group_1_test.csv",
    r"group_2_test.csv", r"group_3_test.csv", r"group_4_test.csv",
]

# ============================================================
# Output paths
# ============================================================
REPORT_DIR: str = "reports"
FIGURE_DIR: str = os.path.join(REPORT_DIR, "figures")
MODEL_DIR: str = "checkpoints"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

SVD_PATH: str = os.path.join(MODEL_DIR, "svd_model.pkl")
MLP_PATH: str = os.path.join(MODEL_DIR, "mlp_residual.pth")
ACTIVITY_MLP_PATH: str = os.path.join(MODEL_DIR, "activity_mlp.pth")
CF_PATH: str = os.path.join(MODEL_DIR, "cf_model.pkl")
KNN_PATH: str = "knn_model.pkl"
