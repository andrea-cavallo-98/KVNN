"""One entry point that turns a config dict into a model + its operator.
"""
import torch

from .covariance import compute_covariance, n_kron_terms
from .models import VNN, ExtVNN, STPCAForecaster, SeqBaseline

# The seven models of Table I: vnn_type -> the name used in the paper.
FAMILIES = {
    "stationary": "KVNN-S",   # symmetric/skew stationary estimator, R = 2T-1
    "k_svd": "KVNN-LR",    # low-rank Kronecker estimator, R free
    "l": "LVNN",           # full joint covariance, coefficients tied across lags
    "st": "STVNN",         # temporal window, no delayed cross-covariances
    "standard": "VNN",     # single snapshot covariance, T pinned to 1
    "stpca": "ST-PCA",     # project on top-q eigenvectors, then forecast
    "lstm": "LSTM",        # no covariance at all
}

# Buildable but NOT part of any published result. `stationary_direct` is the
# same stationary operator as `stationary`, split by shift direction instead of
# by symmetry (see kvnn/covariance.py). 
EXTRA_FAMILIES = {"stationary_direct": "KVNN-S (directed basis)"}
ALL_FAMILIES = dict(FAMILIES, **EXTRA_FAMILIES)


def build_model(cfg, F_in, F_out, N, device):
    """Instantiate the model named by cfg['vnn_type'].

    Args:
        cfg: merged shared + per-experiment config (see configs/).
        F_in: input feature count (1 for all experiments here).
        F_out: number of forecast horizons.
        N: number of channels.
    """
    vt = cfg["vnn_type"]
    R = n_kron_terms(vt, cfg["T"], cfg.get("R"))
    common = dict(input_size=F_in, output_size=F_out,
                  hidden_sizes=cfg["hidden_sizes"],
                  hidden_mlp_sizes=cfg["hidden_mlp_sizes"],
                  K=cfg["K"], bias=True, dropout=cfg["dropout"],
                  task="regression", task_level="node", node_readout=None,
                  device=device, T=cfg["T"], R=R, vnn_type=vt, N=N,
                  pred_horizon=F_out, time_readout=cfg["time_readout"],
                  ar_skip=cfg["ar_skip"])

    if vt == "lstm":
        return SeqBaseline(seq_arch="lstm", **common).to(device)

    # VNN for the two families that filter ONE matrix -- the plain VNN with an
    # N x N snapshot covariance (T pinned to 1), and LVNN with the full
    # NT x NT joint covariance and coefficients tied across lags. ExtVNN for
    # the families that filter a factored or windowed operator.
    cls = (STPCAForecaster if vt == "stpca"
           else VNN if vt in ("l", "standard") else ExtVNN)
    return cls(use_batch_norms=False, use_layer_norms=False,
               **common).to(device)


def build_operator(cfg, Xtr, N, device):
    """Estimate the covariance representation this family filters with.

    Always estimated from the TRAINING windows only.
    """
    vt = cfg["vnn_type"]
    C = compute_covariance(Xtr, cfg["cov_norm"], vt, T=cfg["T"],
                           R=cfg.get("R"), N=N)
    if C is None:
        return None
    if isinstance(C, list):
        return [(A.to(device), B.to(device)) for A, B in C]
    return C.to(device)
