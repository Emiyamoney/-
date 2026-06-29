"""
Activity-weighted MLP trainer — activity index is used as a sample weight
multiplied into the loss.
"""

import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from config import *
from data.dataset import RatingDataset


def collate_weighted(batch):
    """Unpack (feat, rating, weight) triples."""
    batch = [b for b in batch if b is not None]
    if not batch:
        return torch.empty(0), torch.empty(0), torch.empty(0)
    x, y, w = zip(*batch)
    return torch.stack(x), torch.stack(y), torch.tensor(w, dtype=torch.float32)


def train_activity_mlp(df, activity_map, device=None, verbose=True):
    from models.mlp_model import ResidualMLP
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Use a SVD-free Dataset (returns feat+act, rating, weight)
    dataset = RatingDataset(df, activity_map=activity_map, svd_model=None)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_weighted)
    input_dim = dataset[0][0].shape[0]  # 29 + 1 = 30

    model = ResidualMLP(input_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss(reduction="none")

    if verbose:
        print(f"\n[Activity Model] Weighted MLP: input_dim={input_dim}, batches={len(loader)}")

    model.train()
    history = []
    t0 = time.time()

    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        for x, y, w in loader:
            if x.size(0) == 0:
                continue
            x, y, w = x.to(device), y.to(device), w.to(device)
            pred = model(x)
            loss = (w * criterion(pred, y)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            history.append(loss.item())
            epoch_loss += loss.item()
        if verbose:
            print(f"  Epoch {epoch+1}/{EPOCHS}: loss={epoch_loss/max(len(loader),1):.4f}")

    avg_loss = sum(history) / max(len(history), 1)
    if verbose:
        print(f"  Done: avg_loss={avg_loss:.4f}, time={time.time()-t0:.0f}s")

    torch.save(model.state_dict(), ACTIVITY_MLP_PATH)
    return model, {"loss": avg_loss, "history": history, "input_dim": input_dim}
