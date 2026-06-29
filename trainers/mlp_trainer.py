"""
MLP residual trainer — Dataset returns (X, y, svd_base) triples.
"""

import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from config import *
from data.dataset import RatingDataset


def collate_three(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return torch.empty(0), torch.empty(0), torch.empty(0)
    x, y, svd = zip(*batch)
    return torch.stack(x), torch.stack(y), torch.tensor(svd, dtype=torch.float32)


def train_mlp(df, svd_model, activity_map, device=None, verbose=True):
    from models.mlp_model import ResidualMLP
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = RatingDataset(df, activity_map=activity_map, svd_model=svd_model)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_three)
    input_dim = dataset[0][0].shape[0]

    model = ResidualMLP(input_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    if verbose:
        print(f"\n[Stage 2] MLP residual: input_dim={input_dim}, batches={len(loader)}")

    model.train()
    history = []
    t0 = time.time()

    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        for x, y, svd_base in loader:
            if x.size(0) == 0:
                continue
            x, y, svd_base = x.to(device), y.to(device), svd_base.to(device)
            residual = model(x)
            loss = criterion(residual, y - svd_base)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            history.append(loss.item())
            epoch_loss += loss.item()
        if verbose:
            print(f"  Epoch {epoch+1}/{EPOCHS}: loss={epoch_loss/max(len(loader),1):.4f}")

    avg_loss = sum(history) / max(len(history), 1)
    if verbose:
        print(f"  MLP done: avg_loss={avg_loss:.4f}, time={time.time()-t0:.0f}s")

    torch.save(model.state_dict(), MLP_PATH)
    return model, {"loss": avg_loss, "history": history, "input_dim": input_dim}
