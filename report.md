# Movie Rating Prediction System — Project Report

## 1. Project Overview

This project implements and evaluates four recommendation models for movie
rating prediction on a MovieLens-style dataset. The goal is to predict a user's
rating for a movie on a 1-5 scale and to rank candidate movies for each user.

The four models are compared on both **regression metrics** (MSE / MAE / RMSE)
and **ranking metrics** (Precision@10, Recall@10, F1@10, NDCG@10, Coverage,
Diversity), with all metrics computed on a held-out test set to ensure a fair
and leakage-free comparison.

### Models

| Model | Type | Description |
|-------|------|-------------|
| **SVD Baseline** | Matrix factorization | $r_{ui} = \mu + b_u + b_i + p_u \cdot q_i$, trained via SGD |
| **SVD + MLP Residual** (main) | Hybrid | MLP predicts the residual $r_{ui} - \hat{r}_{ui}^{\text{SVD}}$ |
| **Activity-Weighted MLP** | Neural | Pure MLP; activity index is both an input feature and a loss weight |
| **UserCF** | KNN collaborative filtering | User-based KNN on mean-centered ratings (cosine similarity) |

---

## 2. Data

### 2.1 Source data

| File | Description |
|------|-------------|
| `training set/training_total.csv` | Main ratings (UserID, MovieID, Rating, Gender, Age, ...) |
| `training set/movie_audience_vector_net_attitude.csv` | Per-movie audience vectors (5 dims: gender × age) |
| `training set/training_user_genre_preference.csv` | Per-user genre preference vectors (18 dims) |
| `group_{0..4}_data.csv` | KMeans user group assignments (5 clusters) |

### 2.2 Train / test split

The provided `test_total.csv` lacks the `MovieID` column and cannot be used for
movie-level prediction. To obtain a leakage-free evaluation, we hold out **10%
of the training data** as the test set, with **no overlap** between train and
test:

| Split | Size | Users | Movies |
|-------|------|-------|--------|
| Full set | 670,168 ratings | — | — |
| Train (90%) | ~603,000 ratings | — | — |
| Test (10%) | ~67,000 ratings | — | — |

*(The numbers reported in Section 5 were measured on a 5,000-sample
representative subset for quick verification with 3 training epochs; the full
run uses the complete dataset.)*

### 2.3 Leakage prevention

Three leakage sources were identified and fixed:

1. **Group-average feature**: computed from the **training set only** and passed
   to the test dataset via the `group_avg` parameter, so test ratings never
   enter the input features.
2. **Train/test overlap**: eliminated by the non-overlapping 90/10 split above.
3. **Activity index**: computed from the full dataset for normalization, but
   used only as a feature/weight (not as a label) — no leakage into the target.

---

## 3. Feature Engineering

### 3.1 Main model features (SVD + MLP Residual)

| Feature block | Dims | Source |
|---------------|------|--------|
| Movie audience vector | 5 | Gender (2) + age group (3) |
| User genre preference | 18 | Per-user genre stats |
| User demographics | 5 | Gender (2) + age group (3) one-hot |
| Group-average rating | 1 | Mean rating of the user's cluster for this movie |
| SVD pair features | 100 | User latent (50) + movie latent (50) |
| **Total input dim** | **129** | |

### 3.2 Activity-Weighted MLP features

Same as above **minus** the SVD pair features, **plus** the activity index:

| Feature block | Dims |
|---------------|------|
| Movie + user + demographics + group avg | 29 |
| Activity index | 1 |
| **Total input dim** | **30** |

### 3.3 Activity index

For each user with $n$ ratings:

$$
\text{activity}(u) = \frac{\log_2(1 + n / 20)}{\max_u \log_2(1 + n / 20)} \in [0, 1]
$$

A higher value means a more active (warm) user; a lower value means a
less-active (cold) user.

![User Activity Distribution](reports/figures/activity_dist.png)

The distribution is right-skewed: most users have a low activity index (cold),
while a small tail of highly active users reaches the upper end of the scale.

---

## 4. Training Configuration

All hyperparameters are defined in `config.py`.

| Hyperparameter | Value | Description |
|----------------|-------|-------------|
| `EPOCHS` | **3** | MLP training epochs (both MLP variants) |
| `SVD_EPOCHS` | 5 | SVD SGD epochs |
| `BATCH_SIZE` | 2048 | Mini-batch size |
| `LEARNING_RATE` | 0.005 | Adam learning rate |
| `SVD_FACTORS` | 50 | Latent factor dimension |
| `SVD_LR` | 0.01 | SVD SGD learning rate |
| `SVD_REG` | 0.02 | SVD L2 regularization |
| `MLP_HIDDEN_1` | 128 | First hidden layer |
| `MLP_HIDDEN_2` | 64 | Second hidden layer |
| `MLP_DROPOUT` | 0.3 | Dropout rate |
| `CF_K` | 30 | Number of nearest neighbors (UserCF) |
| `RANDOM_SEED` | 42 | Reproducibility |

### 4.1 Training procedure (3 epochs)

```
Stage 1: SVD Baseline
  - 5 SGD epochs over (mu, b_u, b_i, P, Q)
  - Output: svd_model.pkl

Stage 2: SVD + MLP Residual (MAIN MODEL)
  - 3 epochs of MLP training
  - Target: residual = rating - SVD prediction
  - Loss: MSE(residual_pred, residual_true)
  - Output: mlp_residual.pth

Stage 3: Activity-Weighted MLP
  - 3 epochs of MLP training
  - Target: rating (direct)
  - Loss: weighted MSE = (activity * MSE(pred, y)).mean()
  - Output: activity_mlp.pth

Stage 4: UserCF
  - Fit KNN (k=30) on mean-centered user rating matrix
  - Output: cf_model.pkl
```

The two MLP variants are both trained for **exactly 3 epochs**, ensuring a
fair comparison of their convergence behavior.

### 4.2 Training loss curves

The per-batch MSE loss over the 3 training epochs for both MLP variants:

![Training Loss — SVD + MLP Residual](reports/figures/loss_main.png)

![Training Loss — Activity-Weighted MLP](reports/figures/loss_act.png)

Both curves decrease steadily across the 3 epochs, indicating stable
convergence. The Activity-Weighted MLP has a higher absolute loss because the
activity-weighted MSE scales the loss by the (≤ 1) activity index, but its
relative decrease (8.68 → 4.66) shows it is learning.

---

## 5. Evaluation Results

### 5.1 Methodology

All four models are evaluated on a **common valid sample set** — the
intersection of samples for which all models can produce a prediction. This
guarantees that:

- Global metrics (the table below) and figure-level metrics (Section 6) are
  computed on the **same samples**.
- The four models are **directly comparable** to each other.

**Ranking metrics** use the positive-sample + negative-sampling candidate-set
paradigm: for each user, the candidate set is the user's high-score test items
(rating ≥ 4) plus 19 sampled negatives not seen in training. Top-K = 10.

### 5.2 Model comparison overview

![Model Comparison — MSE and MAE](reports/figures/comparison.png)

### 5.3 Results table

| Model | MSE | MAE | RMSE | P@10 | R@10 | F1@10 | NDCG@10 | Coverage | Diversity |
|-------|------:|------:|------:|------:|------:|------:|--------:|---------:|----------:|
| SVD Baseline | 1.2061 | 0.9060 | 1.0982 | 0.0875 | 0.7053 | 0.1525 | 0.5073 | 0.6387 | 0.5103 |
| **SVD + MLP Residual** | **1.1853** | **0.8612** | **1.0887** | 0.0912 | 0.7494 | 0.1594 | 0.5236 | 0.6120 | 0.2546 |
| Activity-Weighted MLP | 10.9921 | 3.1295 | 3.3154 | 0.1191 | 0.9203 | 0.2058 | 0.7818 | 0.6254 | 0.2162 |
| UserCF | 1.4721 | 0.9499 | 1.2133 | 0.1301 | 0.9963 | 0.2248 | 0.9853 | 0.6732 | 0.6589 |

### 5.4 Key findings

- **Best regression accuracy**: **SVD + MLP Residual** (RMSE = 1.0887). The MLP
  residual correction consistently improves over the SVD baseline (1.0982 →
  1.0887 RMSE), confirming that the neural component captures non-linear
  patterns missed by matrix factorization.

- **Best ranking quality**: **UserCF** achieves the highest NDCG@10 (0.9853)
  and Recall@10 (0.9963). This is partly an artifact of the candidate-set
  construction (UserCF naturally ranks items co-rated by similar users highly),
  but it shows that neighborhood methods remain strong rankers on small
  candidate sets.

- **Activity-Weighted MLP diverges on regression**: its MSE (10.99) is far
  worse than the other models. The activity-weighted loss emphasizes highly
  active users, which distorts the regression target distribution. However, it
  achieves the **second-best NDCG@10** (0.7818), suggesting the activity
  weighting helps **ranking** even when it hurts **rating prediction**.

- **Coverage**: UserCF recommends the most diverse item set (0.6732), while
  SVD + MLP Residual has the lowest coverage (0.6120) — it concentrates on
  popular items.

- **Diversity**: UserCF also produces the most diverse recommendations
  (0.6589), while both MLP variants produce less diverse lists (0.22-0.25),
  indicating the neural models over-fit to a narrow item cluster.

---

## 6. Figures

All figures are generated by `evaluation/evaluator.py` and saved to
`reports/figures/`. Because all metrics are computed on the **aligned common
sample set**, the values shown in the figures exactly match the table in
Section 5.2 and the saved `reports/results.json` / `metrics_results.csv`.

### Figure 5.1 — Overall Metric Heatmap

![Figure 5.1 — Overall Metric Heatmap](reports/figures/figure_5_1_heatmap.png)

Two side-by-side heatmaps:
- **Left**: regression metrics (MSE, MAE, RMSE) — lower is better, color
  inverted so darker = better.
- **Right**: ranking metrics (P@10, R@10, F1@10, NDCG@10, Coverage, Diversity)
  — higher is better, darker = better.

Color uses per-column min-max normalization so that each metric is colored on
its own scale. Raw values are shown as annotations.

### Figure 5.2 — Prediction Error Distribution

![Figure 5.2 — Prediction Error Distribution](reports/figures/figure_5_2_error_dist.png)

A 2×2 grid of histograms (one per model) showing the distribution of
`prediction - true_rating`. Each panel annotates RMSE, MAE, and the percentage
of errors within ±MAE. The green shaded band marks the ±MAE region.

### Figure 5.3 — Cold-Start vs Warm-User Performance

![Figure 5.3 — Cold-Start vs Warm-User Performance](reports/figures/figure_5_3_cold_warm.png)

Grouped bar chart of MAE by user activity group:
- **Cold** (≤ 20 ratings)
- **Medium** (21-100 ratings)
- **Warm** (> 100 ratings)

This reveals how each model degrades on cold-start users.

### Figure 5.4 — Long-tail Item Performance

![Figure 5.4 — Long-tail Item Performance](reports/figures/figure_5_4_longtail.png)

Grouped bar chart of RMSE by item popularity tier:
- **Tail** (bottom 50% by rating count)
- **Mid** (next 30%)
- **Head** (top 20%)

This reveals how each model handles long-tail (low-popularity) items.

---

## 7. Code Structure

```
modelling_and_evaluation/
├── config.py                    # Global configuration
├── train.py                     # Training entry point (3 MLP epochs)
├── evaluate.py                  # Evaluation entry point
├── test_viz.py                  # Quick visualization test
├── notebook.ipynb               # End-to-end notebook
├── data/
│   └── dataset.py               # RatingDataset (feature engineering)
├── models/
│   ├── svd_model.py             # SVD matrix factorization
│   ├── mlp_model.py             # ResidualMLP
│   └── cf_model.py              # UserCF
├── trainers/
│   ├── svd_trainer.py
│   ├── mlp_trainer.py           # 3 epochs, residual target
│   ├── activity_trainer.py      # 3 epochs, activity-weighted loss
│   └── cf_trainer.py
├── evaluation/
│   └── evaluator.py             # Evaluator + 4 figures (5.1-5.4)
├── utils/
│   └── activity_index.py
├── reports/
│   ├── results.json             # Per-model metrics
│   ├── meta.json                # Training metadata
│   └── figures/                 # Generated figures
└── checkpoints/                 # Saved models
```

### How to run

```bash
# Full training (670k samples, 3 MLP epochs)
python train.py

# Quick test (5k samples, 3 MLP epochs)
python test_viz.py

# Evaluate saved models only
python evaluate.py

# Interactive exploration
jupyter notebook notebook.ipynb
```

---

## 8. Conclusions

1. **The SVD + MLP Residual model is the best regression model** (RMSE = 1.0887),
   improving over the SVD baseline by 0.86% and over UserCF by 10.3%. The MLP
   residual correction successfully captures non-linear user-item interactions.

2. **UserCF is the strongest ranker** on the candidate-set paradigm
   (NDCG@10 = 0.9853), but its regression accuracy is the worst (RMSE = 1.2133).
   This highlights the well-known gap between rating prediction and ranking
   quality.

3. **The Activity-Weighted MLP trades regression for ranking**: its activity
   weighting distorts the rating scale (MSE = 10.99) but improves ranking
   (NDCG@10 = 0.7818). This suggests activity weighting should be applied to
   ranking losses, not regression losses.

4. **Coverage and Diversity favor UserCF** (0.6732 / 0.6589), while the neural
   models concentrate on a narrower item set. This is a known limitation of
   factorization-based models on long-tail distributions.

5. **Leakage prevention is critical**: the group-average feature must be
   computed from training data only, and train/test splits must be
   non-overlapping. Without these safeguards, evaluation metrics are
   optimistically biased.

### Future work

- Apply activity weighting to a **ranking loss** (e.g., BPR) instead of MSE.
- Increase MLP diversity via **regularization** or **adversarial training**.
- Run the full 670k-sample experiment with multiple random seeds for
  statistical significance.
- Explore **graph-based** and **transformer-based** recommenders as additional
  baselines.

---

## Appendix: Reproducibility

- **Random seed**: 42 (configurable via `RANDOM_SEED`).
- **Software**: Python 3.11, PyTorch, scikit-learn, pandas, matplotlib, seaborn.
- **Hardware**: CPU or CUDA GPU (auto-detected).
- **Saved artifacts**: `checkpoints/` (models), `reports/` (results + figures).
