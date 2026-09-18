"""Loading, preprocessing and windowing for the five datasets of the paper.

Two families:

  TFB benchmark CSVs      NN5, CzeLan, AQWan     (Qiu et al., 2024)
  variance forecasting    Sectors, LargeCap      (built from daily OHLC)

For the variance sets the input X is daily log returns and the target y is the
Garman-Klass within-day variance.

Three preprocessing decisions are load-bearing and are explained where they
happen: first differencing for CzeLan/AQWan, leak-free standardisation, and
unit-stride windowing with a common window end.
"""
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data")

# Datasets read from the TFB csv dump.
TFB = ("NN5", "CzeLan", "AQWan")

# Used in FIRST DIFFERENCES. In levels these are dominated by persistence
DIFF = ("CzeLan", "AQWan")

# Variance-forecasting sets: X is returns, y is the within-day variance.
RV = ("rv_sectors9", "rv_largecap50_2021")


def _read_tfb(name):
    """Read a TFB csv into wide format, preserving channel order.

    The files are LONG (date, data, cols) with each channel stored as one
    contiguous block. 
    """
    path = os.path.join(DATA_ROOT, "forecasting", f"{name}.csv")
    d = pd.read_csv(path)
    names = d["cols"].unique()
    n_pts = d.shape[0] // len(names)
    return pd.DataFrame({nm: d.iloc[j * n_pts:(j + 1) * n_pts, 1].to_numpy()
                         for j, nm in enumerate(names)})


def load_series(name):
    """Raw (X, y) as (n_steps, N) tensors, before windowing.

    For every dataset except the variance sets, y is X itself: the target is a
    future value of the input.
    """
    if name in RV:
        d = os.path.join(DATA_ROOT, name)
        X = torch.tensor(np.load(os.path.join(d, "returns.npy")),
                         dtype=torch.float32)
        y = torch.tensor(np.load(os.path.join(d, "variances.npy")),
                         dtype=torch.float32)
        return X, y
    if name in TFB:
        X = torch.tensor(_read_tfb(name).to_numpy(), dtype=torch.float32)
        if name in DIFF:
            X = X[1:] - X[:-1]
        return X, X.clone()
    raise ValueError(f"unknown dataset {name!r}; have {TFB + RV}")


def shape_data(X, y, T, steps, train_perc=0.6, t_align=None,
               vnn_type="stationary"):
    """Window the series and standardise, leak-free.

    Window i covers raw indices [i + A - T, i + A - 1] and its target for
    horizon h is at i + A + h - 1, where A = max(T, t_align). Pinning the
    window END to a common offset means every T produces the same M windows and
    the same targets, so configurations differing only in T stay comparable.

    Windows are at UNIT STRIDE.

    The scaler is fit on the training windows only. The last training window
    reads raw indices up to (n_tr - 1) + A + max(h) - 1, so fitting on that
    prefix is exactly leak-free.
    """
    X = X.numpy() if isinstance(X, torch.Tensor) else X
    y = y.numpy() if isinstance(y, torch.Tensor) else y

    n_samples = X.shape[0]
    max_pred = max(steps)
    A = max(T, t_align if t_align is not None else T)
    M = n_samples - A - max_pred + 1
    if M <= 0:
        raise ValueError(f"T={T} (aligned to {A}) and horizon {max_pred} leave "
                         f"no windows for a series of length {n_samples}")

    n_tr = max(1, int(np.floor(train_perc * M)))
    fit_end = min(n_samples, (n_tr - 1) + A + max_pred)

    Xs = StandardScaler().fit(X[:fit_end])
    Ys = StandardScaler().fit(y[:fit_end])
    Xn = torch.FloatTensor(Xs.transform(X))
    yn = torch.FloatTensor(Ys.transform(y))

    if vnn_type in ("standard", "st"):
        # These rebuild any history they need along the sample axis, so only
        # the most recent observation of each window is stored.
        X_out = Xn[A - 1: A - 1 + M].unsqueeze(-1)
    else:
        off = A - T
        X_out = torch.stack([Xn[i + off:i + off + T] for i in range(M)], dim=0)
        X_out = X_out.reshape((M, -1)).unsqueeze(-1)

    y_out = torch.stack(
        [torch.stack([yn[i + A + h - 1] for h in steps], dim=0)
         for i in range(M)], dim=0)
    return X_out, y_out, Ys


def split(X, y, train_perc=0.6, valid_perc=0.2):
    """Chronological 60/20/20 split -- never shuffled."""
    n = y.shape[0]
    a = int(np.floor(train_perc * n))
    b = int(np.floor((train_perc + valid_perc) * n))
    return X[:a], y[:a], X[a:b], y[a:b], X[b:], y[b:]


def load_dataset(name, T, steps, n_timesteps=None, t_align=None,
                 vnn_type="stationary"):
    """Full pipeline: read, difference, truncate, window, standardise, split.

    Args:
        name: one of NN5, CzeLan, AQWan, rv_sectors9, rv_largecap50_2021.
        T: temporal window length.
        steps: forecast horizons, e.g. [1, 2, 3].
        n_timesteps: truncate the series to its first n steps BEFORE windowing,
            so the sample axis stays contiguous and lagged covariances keep
            their meaning. CzeLan and AQWan use 10000.
        t_align: pin the window end to this offset; pass max(T grid) so that
            runs with different T share identical targets.
    Returns:
        (Xtr, ytr, Xval, yval, Xte, yte, Yscaler, N)
    """
    X, y = load_series(name)
    if n_timesteps:
        X, y = X[:n_timesteps], y[:n_timesteps]
    N = X.shape[1]
    Xw, yw, Ys = shape_data(X, y, T, steps, t_align=t_align,
                            vnn_type=vnn_type)
    Xtr, ytr, Xv, yv, Xte, yte = split(Xw, yw)
    return Xtr, ytr, Xv, yv, Xte, yte, Ys, N


def naive_forecast(Xwin, steps, T, N, season=None):
    """Cheap reference predictors, on exactly the same windows and targets.

    season=None gives persistence (repeat x_t); an integer gives the seasonal
    naive, which needs more history and so reads the full window.
    """
    H = len(steps)
    if season is None:
        return Xwin[:, -N:, 0].unsqueeze(1).repeat(1, H, 1)
    Xw = Xwin[:, :, 0].reshape(Xwin.shape[0], T, N)
    preds = []
    for h in steps:
        idx = min(max(T - 1 + h - season, 0), T - 1)
        preds.append(Xw[:, idx, :])
    return torch.stack(preds, dim=1)
