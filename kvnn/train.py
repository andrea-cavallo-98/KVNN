"""Training loop, batching and metrics.

One loop is shared by every model family.

The reported metric is MAE on STANDARDISED targets. 
Original-unit metrics are also returned, prefixed raw_.
"""
import math
from copy import deepcopy

import numpy as np
import torch
from torch import nn, optim

from .sparsity import prox_group_l2, prune_kron_blocks


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #

def regression_metrics(Ytrue, Ypred, prefix=""):
    """MAE / RMSE / MAPE over all horizons, plus per-horizon MAE."""
    Ytrue = Ytrue.detach().cpu().float()
    Ypred = Ypred.detach().cpu().float().reshape(Ytrue.shape)
    err = Ypred - Ytrue
    out = {f"{prefix}MAE": float(err.abs().mean()),
           f"{prefix}RMSE": float(torch.sqrt((err ** 2).mean()))}
    if Ytrue.dim() >= 2:
        for j in range(Ytrue.shape[1]):
            out[f"{prefix}MAE_step_{j + 1}"] = float(
                (Ypred[:, j] - Ytrue[:, j]).abs().mean())
    return out


def denormalize(t, scaler):
    """Undo the target StandardScaler, for original-unit metrics."""
    shape = t.shape
    flat = t.detach().cpu().numpy().reshape(-1, shape[-1])
    return torch.tensor(scaler.inverse_transform(flat)).reshape(shape)


def all_metrics(Ytrue, Ypred, scaler):
    m = regression_metrics(Ytrue, Ypred)
    if scaler is not None:
        m.update(regression_metrics(denormalize(Ytrue, scaler),
                                    denormalize(Ypred, scaler), prefix="raw_"))
    return m


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# batching
# --------------------------------------------------------------------------- #

def select_batch(batch, batch_size, L, T, n_samples, device, X, Y, vnn_type):
    """One batch, with the extra history STVNN needs.

    STVNN aggregates over the SAMPLE axis inside the model, so its input needs
    L*(T-1) leading rows of context beyond the batch itself; the targets are
    still only the batch's own rows. Every other family just slices.

    When the batch starts too early for that context to exist, the first index
    of the batch is replicated to fill it -- the same convention the published
    runs used. 
    """
    idx = np.arange(n_samples)[batch * batch_size:(batch + 1) * batch_size]
    if vnn_type == "st":
        pad = L * (T - 1)
        lo = batch * batch_size
        if lo < pad:
            x_idx = np.concatenate([np.full(pad, lo), idx])
        else:
            x_idx = np.arange(n_samples)[lo - pad:(batch + 1) * batch_size]
    else:
        x_idx = idx
    x = X[torch.as_tensor(x_idx, dtype=torch.long)]
    y = Y[torch.as_tensor(idx, dtype=torch.long)]
    return x.to(device), y.to(device)


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #

def train_model(model, C, data, cfg, device, epochs=600, patience=40,
                lr_schedule=True, verbose=False):
    """Adam + MSE, plateau LR schedule, early stopping on validation MAE.

    SPARSITY ACTS IN TWO PLACES:

      1. a PROXIMAL step after every gradient update (kvnn/sparsity.py), which
         is what produces exact zeros rather than merely small coefficients;
      2. for lambda_g > 0, a relative PRUNE applied to a COPY of the model
         before each validation pass. The copy is what is scored, what the
         early-stopping rule sees, and -- via best_state -- what the function
         returns. 

    The prune is on a copy so that training continues from the unpruned
    weights: a block zeroed at epoch e must be free to come back at e+1, since
    the proximal step, not the threshold, is what decides the support. 

    At lambda_g = 0 neither step runs and this is an ordinary training loop.

    Args:
        model: any of the families in kvnn.models.
        C: the covariance representation (matrix, list of Kronecker terms, or
           None for the LSTM), held FIXED throughout training.
        data: (Xtr, ytr, Xval, yval) tensors.
        cfg: dict with lr, batch, lambda_group, prune_alpha, vnn_type,
           hidden_sizes.
        lr_schedule: keep the ReduceLROnPlateau schedule (see below).
    Returns:
        (best_val_mae, epochs_run). The model is left holding the best weights,
        PRUNED when lambda_g > 0.
    """
    Xtr, ytr, Xv, yv = data
    L = len(cfg["hidden_sizes"])
    T = cfg["T"]
    vt = cfg["vnn_type"]
    loss_fn = nn.MSELoss()
    opt = optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=1e-5)
    # lr_schedule=False holds the learning rate constant. 
    sched = (optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=max(5, patience // 4))
        if lr_schedule else None)

    lam = float(cfg.get("lambda_group", 0.0) or 0.0)
    bs = min(cfg["batch"], Xtr.shape[0])
    n_batches = int(np.ceil(Xtr.shape[0] / bs))
    best, best_state, bad = math.inf, None, 0

    for ep in range(epochs):
        model.train()
        for b in range(n_batches):
            xb, yb = select_batch(b, bs, L, T, Xtr.shape[0], device,
                                  Xtr, ytr, vt)
            opt.zero_grad()
            loss_fn(model(xb, C).squeeze(), yb.squeeze()).backward()
            opt.step()
            # The penalty is applied by a PROXIMAL step, not added to the loss;
            # see kvnn/sparsity.py for why that distinction matters.
            if lam > 0:
                prox_group_l2(model, lam, opt.param_groups[0]["lr"])

        model.eval()
        with torch.no_grad():
            # Score the model that would actually be deployed: with the
            # penalty on, that is the pruned copy.
            scored = model
            if lam > 0:
                scored = deepcopy(model)
                scored.eval()
                prune_kron_blocks(scored, alpha=cfg.get("prune_alpha", 0.1))
            xb, yb = select_batch(0, Xv.shape[0], L, T, Xv.shape[0], device,
                                  Xv, yv, vt)
            val = float((scored(xb, C).squeeze() - yb.squeeze()).abs().mean())
        if sched is not None:
            sched.step(val)

        if val < best - 1e-6:
            best, bad = val, 0
            best_state = {k: v.detach().clone()
                          for k, v in scored.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
        if verbose and ep % 25 == 0:
            print(f"    epoch {ep:4d}  val MAE {val:.4f}  (best {best:.4f})",
                  flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    return best, ep + 1


@torch.no_grad()
def evaluate(model, C, X, y, scaler, cfg, device):
    """Test metrics for the (already trained) model."""
    model.eval()
    L = len(cfg["hidden_sizes"])
    xb, yb = select_batch(0, X.shape[0], L, cfg["T"], X.shape[0], device,
                          X, y, cfg["vnn_type"])
    return all_metrics(yb, model(xb, C), scaler)
