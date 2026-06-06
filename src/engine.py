"""
engine.py - Training and evaluation loops.

Provides:
  - train_and_eval         : standard multi-seed training with early stopping.
  - train_and_eval_pcgrad  : same protocol but with PCGrad gradient surgery
                             across the four per-task losses.

Both return (all_preds, all_trues) with shape [num_seeds, N_test, 4].
"""

import random
import numpy as np
import torch
import torch.nn as nn


def _device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def _evaluate(model, loader, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            preds.append(model(X_batch).cpu().numpy())
            trues.append(y_batch.numpy())
    return np.concatenate(preds), np.concatenate(trues)


def train_and_eval(model_class, model_kwargs, loaders, criterion,
                   lr=1e-3, epochs=300, patience=20, n_runs=5,
                   weight_decay=0.0, base_seed=42, verbose=False):
    """Standard training: minimize criterion (MSE + optional physics term)."""
    device = _device()
    all_preds, all_trues = [], []

    for run in range(n_runs):
        _set_seed(base_seed + run)
        model = model_class(**model_kwargs).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        best_val, patience_ctr, best_state = float('inf'), 0, None
        for epoch in range(epochs):
            model.train()
            for X_batch, y_batch in loaders['train']:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                loss, _, _ = criterion(model(X_batch), y_batch)
                loss.backward()
                optimizer.step()

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for X_batch, y_batch in loaders['val']:
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                    loss, _, _ = criterion(model(X_batch), y_batch)
                    val_loss += loss.item() * len(X_batch)
            val_loss /= len(loaders['val'].dataset)

            if val_loss < best_val:
                best_val, patience_ctr = val_loss, 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_ctr += 1
                if patience_ctr >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        p, t = _evaluate(model, loaders['test'], device)
        all_preds.append(p)
        all_trues.append(t)
        if verbose:
            print(f"  run {run}: test RMSE = {np.sqrt(np.mean((p - t) ** 2)):.4f}")

    return np.stack(all_preds, axis=0), np.stack(all_trues, axis=0)


def _pcgrad_merge(model, task_losses, optimizer):
    """Compute PCGrad-merged gradients for a list of per-task losses and
    write them into model parameter .grad fields."""
    flats = []
    for i, loss in enumerate(task_losses):
        optimizer.zero_grad()
        loss.backward(retain_graph=(i < len(task_losses) - 1))
        flats.append(torch.cat([
            (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)).reshape(-1)
            for p in model.parameters()
        ]))

    pc = [f.clone() for f in flats]
    n = len(flats)
    for i in range(n):
        order = list(range(n))
        random.shuffle(order)
        for j in order:
            if i == j:
                continue
            dot = torch.dot(pc[i], flats[j])
            if dot < 0:
                pc[i] = pc[i] - (dot / (flats[j].norm() ** 2 + 1e-12)) * flats[j]
    merged = torch.stack(pc, dim=0).sum(dim=0)

    optimizer.zero_grad()
    idx = 0
    for p in model.parameters():
        num = p.numel()
        p.grad = merged[idx:idx + num].view_as(p).clone()
        idx += num


def train_and_eval_pcgrad(model_class, model_kwargs, loaders,
                          lr=1e-3, epochs=300, patience=20, n_runs=5,
                          base_seed=42, verbose=False):
    """Training with PCGrad gradient surgery over the four per-task MSE losses."""
    device = _device()
    mse = nn.MSELoss()
    all_preds, all_trues = [], []

    for run in range(n_runs):
        _set_seed(base_seed + run)
        model = model_class(**model_kwargs).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        best_val, patience_ctr, best_state = float('inf'), 0, None
        for epoch in range(epochs):
            model.train()
            for X_batch, y_batch in loaders['train']:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                pred = model(X_batch)
                task_losses = [mse(pred[:, i], y_batch[:, i]) for i in range(pred.shape[1])]
                _pcgrad_merge(model, task_losses, optimizer)
                optimizer.step()

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for X_batch, y_batch in loaders['val']:
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                    val_loss += mse(model(X_batch), y_batch).item() * len(X_batch)
            val_loss /= len(loaders['val'].dataset)

            if val_loss < best_val:
                best_val, patience_ctr = val_loss, 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_ctr += 1
                if patience_ctr >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        p, t = _evaluate(model, loaders['test'], device)
        all_preds.append(p)
        all_trues.append(t)
        if verbose:
            print(f"  run {run}: test RMSE = {np.sqrt(np.mean((p - t) ** 2)):.4f}")

    return np.stack(all_preds, axis=0), np.stack(all_trues, axis=0)
